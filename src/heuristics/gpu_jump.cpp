#include "gpu_jump.h"

#include "common.h"
#include "gpu_jump_host.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace mipx::heuristic_detail {

namespace {

using gpu::uint;

/// The starts of the searches and the loop around the kernel's calls.
class GpuJump {
public:
    GpuJump(const LpProblem& problem, const GpuJumpOptions& options, gpu::KernelRunner& runner)
        : problem_(problem), options_(options), host_(problem, runner) {}

    [[nodiscard]] bool setUp() {
        if (!host_.setUp(options_.searches, options_.max_bytes)) {
            return false;
        }
        start_is_point_.assign(host_.searches(), false);
        for (Index s = 0; s < host_.searches(); ++s) {
            start(s);
        }
        return true;
    }

    void search(Deadline deadline, Deadline::Clock::time_point begin, GpuJumpResult& result) {
        const gpu::JumpParams params{
            .num_rows = static_cast<uint>(problem_.num_rows),
            .num_cols = static_cast<uint>(host_.columns().size()),
            .max_steps = static_cast<uint>(std::max(1, options_.steps_per_call)),
            .max_work = static_cast<uint>(std::max(1, options_.work_per_call)),
            .seed = gpu::nextKey(static_cast<uint>(options_.seed),
                                 static_cast<uint>(options_.seed >> 32)),
            .feas_tol = static_cast<float>(kFeasTol),
            .cutoff_row = static_cast<uint>(problem_.num_rows),  // None.
            .lift_tries = 0};
        const Index searches = host_.searches();
        std::vector<uint> steps_before(searches);
        while (!deadline.passed() &&
               (options_.max_calls <= 0 || result.calls < options_.max_calls)) {
            for (Index s = 0; s < searches; ++s) {
                steps_before[s] = host_.status(s).step;
            }
            host_.run(params);
            ++result.calls;
            for (Index s = 0; s < searches; ++s) {
                result.steps += host_.status(s).step - steps_before[s];
                if (host_.status(s).num_violated == 0) {
                    take(s, begin, result);
                    result.minima += host_.status(s).minima;
                    start_is_point_[s] = start_is_point_[s] || host_.status(s).step == 0;
                    start(s);
                }
            }
            if (result.solution && !result.first_objective) {
                result.first_objective = result.solution->objective;
            }
            if (result.solution && !options_.keep_going) {
                break;
            }
        }
        for (Index s = 0; s < searches; ++s) {
            result.minima += host_.status(s).minima;
        }
    }

    [[nodiscard]] Index searches() const { return host_.searches(); }

private:
    /// Puts search s at a start, with weights of 1 and random numbers of its own. From a
    /// start it had before they mostly lead it elsewhere, but not when each of its moves is
    /// the clear best of a short row: it then finds the same point again. From a start that
    /// is a point itself they never do, so a search that had one draws a tenth of the
    /// columns, or more, anew from then on.
    void start(Index s) {
        const uint number = next_start_++;
        std::mt19937_64 rng(options_.seed ^ (std::uint64_t{number} << 32) ^ number);
        // By the search and not the start's number, so that restarts keep all kinds.
        const bool by_cost = s % 4 == 3;
        unsigned redrawn = std::array{0U, 1U, 5U, 0U}[s % 4];  // Tenths of the columns.
        if (start_is_point_[s]) {
            redrawn = std::max(redrawn, 1U);
        }
        const auto columns = host_.columns();
        for (std::size_t c = 0; c < columns.size(); ++c) {
            const JumpHost::Column& column = columns[c];
            const double lower = toReal(column.lower);
            const double upper = toReal(column.upper);
            double x = std::clamp(0.0, lower, upper);
            if (by_cost) {
                const double cost = problem_.obj[column.index];
                const double wanted = cost < 0.0 ? upper : lower;
                x = cost != 0.0 && std::isfinite(wanted) ? wanted : x;
            }
            if (redrawn > 0) {
                // Not from std::uniform_*_distribution, whose draws differ by library.
                const bool redraw = rng() % 10 < redrawn;
                const double draw = static_cast<double>(rng() >> 11) * 0x1p-53;
                if (redraw) {
                    // Near x where a bound is far off or missing.
                    const double low = std::max(lower, x - 100.0);
                    const double high = std::min(upper, x + 100.0);
                    x = column.integral ? low + std::floor(draw * (high - low + 1.0))
                                        : low + draw * (high - low);
                    x = std::clamp(x, low, high);
                }
            }
            host_.setValue(s, c, x);
        }
        host_.begin(s, number);
    }

    /// Checks the point of search s in double precision and keeps the best one.
    void take(Index s, Deadline::Clock::time_point begin, GpuJumpResult& result) {
        std::vector<Real> x = host_.point(s);
        if (!isFeasiblePoint(problem_, x)) {
            ++result.refused;
            return;
        }
        const Real objective = computeObjective(problem_, x);
        ++result.accepted;
        if (result.accepted == 1) {
            result.first_seconds =
                std::chrono::duration<double>(Deadline::Clock::now() - begin).count();
        }
        if (!result.solution || objective < result.solution->objective) {
            result.solution = HeuristicSolution{.values = std::move(x), .objective = objective};
        }
    }

    const LpProblem& problem_;
    const GpuJumpOptions& options_;
    JumpHost host_;
    std::vector<bool> start_is_point_;  // Per search: a start of it needed no move.
    uint next_start_ = 0;
};

}  // namespace

GpuJumpResult runGpuFeasibilityJump(const LpProblem& problem, const GpuJumpOptions& options,
                                    Deadline deadline) {
    const auto begin = Deadline::Clock::now();
    GpuJumpResult result;
    const auto runner = makeJumpRunner(options.device);
    if (runner == nullptr) {
        return result;
    }
    result.device = runner->deviceName();
    GpuJump jump(problem, options, *runner);
    const bool ready = jump.setUp();
    result.setup_seconds = std::chrono::duration<double>(Deadline::Clock::now() - begin).count();
    if (!ready) {
        return result;
    }
    result.searches = jump.searches();
    jump.search(deadline, begin, result);
    return result;
}

}  // namespace mipx::heuristic_detail
