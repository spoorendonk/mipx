// mipx-gpu-improve-bench: better points than a given one, by the GPU search and by the
// CPU's (#1105).
//
// Reads a model and a point of it, presolves the model with a MIP solve's root options and
// carries the point into the reduced model. When it does not hold there, the LP with its
// integer columns fixed is tried, and without a point from that either the model is refused.
// With continuous columns that LP is solved in any case, so that neither arm gets credit
// for it. Then each arm runs for --seconds from the same point:
//   cpu  LocalMIP from the best point and the feasibility jump under a cutoff on the costs,
//        each for half of the time, over and over with new seeds, on one thread,
//   gpu  runGpuImprovementSearch.
// Both solve the LP over the continuous columns for a better point, under the same limits
// (ContinuousLps), and neither gets a point from after the limit. One CSV row,
// objectives in the model's own sense, and with --trace a row for each better point. The
// CPU's searches do not say when they found a point: its times are those of their return.

#include "heuristics/common.h"
#include "heuristics/gpu_improve.h"
#include "heuristics/pre_root_feasibility_jump.h"
#include "heuristics/pre_root_local_mip.h"
#include "heuristics/rounded_point.h"
#include "mipx/mip_solver.h"
#include "mipx/presolve.h"
#include "presolve_bench_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using mipx::Deadline;
using mipx::HeuristicSolution;
using mipx::Index;
using mipx::LpProblem;
using mipx::Real;
using mipx::heuristic_detail::GpuImprovement;
using mipx::heuristic_detail::GpuImproveOptions;
using mipx::heuristic_detail::GpuImproveResult;
using mipx::heuristic_detail::JumpDevice;
using mipx::heuristic_detail::PointSource;
using mipx::presolve_bench::kExitOk;
using mipx::presolve_bench::kExitUsage;

/// The model has no start that holds, or no costs: not an error of the call, so a script can tell.
constexpr int kExitNoStart = 3;
constexpr mipx::Int kStartLpIterations = 100000;

const std::string kUsage =
    "Usage: mipx-gpu-improve-bench MODEL --start FILE.sol [--name NAME]\n"
    "           [--format auto|mps|lp] [--csv FILE] [--trace FILE] [--seconds S] [--seed N]\n"
    "           [--least-step F] [--gpu-first] [--arm both|cpu|gpu] [--device metal|cpu-lanes]\n"
    "           [--searches N] [--steps N] [--work N] [--lift-tries N] [--calls-per-start N]\n"
    "           [--lp-share F] [--lps-per-call N]\n"
    "  --start FILE       a point of the model, as mipx-solve writes it\n"
    "  --trace FILE       append a row for each better point\n"
    "  --seconds S        limit of each arm (30)\n"
    "  --least-step F     relative step that a cutoff asks for (1e-4)\n"
    "  --gpu-first        run the GPU's arm before the CPU's\n"
    "  --searches N       searches at once (256)\n"
    "  --steps N          moves of a search in one call of the kernel\n"
    "  --work N           matrix entries of a search's busiest lane in one call\n"
    "  --lift-tries N     draws without a lift move after which a point is final\n"
    "  --calls-per-start  calls after which a search without a point starts anew\n"
    "  --lp-share F       part of an arm's time for LPs over the continuous columns (0.5)\n"
    "  --lps-per-call N   of the GPU arm's, at most, after a call of the kernel\n";

struct Options {
    mipx::presolve_bench::CommonOptions common;
    GpuImproveOptions gpu;
    std::string start;
    std::string trace;
    double seconds = 30.0;
    bool gpu_first = false;
    bool run_cpu = true;
    bool run_gpu = true;
};

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if (mipx::presolve_bench::parseCommon(argc, argv, i, opt.common, kUsage)) {
            continue;
        }
        const std::string arg = argv[i];
        if (arg == "--gpu-first") {
            opt.gpu_first = true;
            continue;
        }
        if (i + 1 >= argc) {
            mipx::presolve_bench::usageError(kUsage, arg + " is unknown or needs a value");
        }
        const std::string value = argv[++i];
        if (arg == "--start") {
            opt.start = value;
        } else if (arg == "--trace") {
            opt.trace = value;
        } else if (arg == "--seconds") {
            opt.seconds = std::atof(value.c_str());
        } else if (arg == "--seed") {
            opt.gpu.seed = std::strtoull(value.c_str(), nullptr, 10);
        } else if (arg == "--least-step") {
            opt.gpu.least_step = std::atof(value.c_str());
        } else if (arg == "--searches") {
            opt.gpu.searches = std::atoi(value.c_str());
        } else if (arg == "--steps") {
            opt.gpu.steps_per_call = std::atoi(value.c_str());
        } else if (arg == "--work") {
            opt.gpu.work_per_call = std::atoi(value.c_str());
        } else if (arg == "--lift-tries") {
            opt.gpu.lift_tries = std::atoi(value.c_str());
        } else if (arg == "--calls-per-start") {
            opt.gpu.calls_per_start = std::atoi(value.c_str());
        } else if (arg == "--lp-share") {
            opt.gpu.lp_share = std::atof(value.c_str());
        } else if (arg == "--lps-per-call") {
            opt.gpu.lps_per_call = std::atoi(value.c_str());
        } else if (arg == "--arm" && (value == "both" || value == "cpu" || value == "gpu")) {
            opt.run_cpu = value != "gpu";
            opt.run_gpu = value != "cpu";
        } else if (arg == "--device" && (value == "metal" || value == "cpu-lanes")) {
            opt.gpu.device = value == "metal" ? JumpDevice::Metal : JumpDevice::CpuLanes;
        } else {
            mipx::presolve_bench::usageError(kUsage, "unknown option " + arg + " " + value);
        }
    }
    if (opt.common.path.empty() || opt.start.empty() || !(opt.seconds > 0.0)) {
        mipx::presolve_bench::usageError(kUsage, "a model, a start and a limit above 0 are needed");
    }
    if (!(opt.gpu.least_step >= 0.0 && opt.gpu.least_step < 1.0)) {
        mipx::presolve_bench::usageError(kUsage, "--least-step is at least 0 and below 1");
    }
    return opt;
}

/// The values of a solution file: "name value" lines after a "Columns:" line. A column it
/// does not name is an error.
std::vector<Real> readPoint(const std::string& path, const LpProblem& model) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::unordered_map<std::string, Index> column;
    for (Index j = 0; j < model.num_cols; ++j) {
        column.emplace(model.col_names.at(j), j);
    }
    std::vector<Real> x(model.num_cols, 0.0);
    Index read = 0;
    bool in_columns = false;
    std::string line;
    while (std::getline(in, line)) {
        if (!in_columns) {
            in_columns = line.starts_with("Columns:");
            continue;
        }
        std::istringstream fields(line);
        std::string name;
        std::string value;
        if (!(fields >> name >> value)) {
            continue;
        }
        const auto found = column.find(name);
        if (found == column.end()) {
            throw std::runtime_error(path + " names a column the model lacks: " + name);
        }
        x[found->second] = std::strtod(value.c_str(), nullptr);
        ++read;
    }
    if (read != model.num_cols) {
        throw std::runtime_error(path + " does not name each column once");
    }
    return x;
}

const char* sourceName(PointSource source) {
    switch (source) {
        case PointSource::Search:
            return "search";
        case PointSource::LpOnPoint:
            return "lp_on_point";
        case PointSource::LpOnViolated:
            return "lp_on_violated";
    }
    return "";
}

/// CPU seconds of all threads of this process.
double cpuSeconds() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& t) {
        return static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_usec);
    };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

class Problem {
public:
    explicit Problem(LpProblem reduced) : model(std::move(reduced)) {
        for (Index j = 0; j < model.num_cols; ++j) {
            if (mipx::heuristic_detail::isIntegerVar(model.col_type[j])) {
                integers.push_back(j);
            }
        }
    }

    [[nodiscard]] bool hasContinuous() const {
        return std::cmp_less(integers.size(), model.num_cols);
    }

    /// The best point with the integer columns of `x`, when it is better than `incumbent`.
    [[nodiscard]] std::optional<HeuristicSolution> solveLp(const std::vector<Real>& x,
                                                           Real incumbent,
                                                           Deadline deadline) const {
        const auto value_of = [&](Index j) {
            return std::clamp(std::round(x[j]), model.col_lower[j], model.col_upper[j]);
        };
        return mipx::heuristic_detail::solveWithIntegersFixed(model, integers, value_of, incumbent,
                                                              deadline, kStartLpIterations)
            .solution;
    }

    LpProblem model;
    std::vector<Index> integers;
};

struct ArmResult {
    HeuristicSolution best;
    std::vector<GpuImprovement> improvements;
    double seconds = 0.0;
    double cpu_seconds = 0.0;
};

struct CpuCounts {
    long long local_mips = 0;
    long long jumps = 0;
    long long refused = 0;
    long long lp_solves = 0;
    double lp_seconds = 0.0;
};

ArmResult runCpu(const Problem& problem, const HeuristicSolution& start, const Options& opt,
                 CpuCounts& counts) {
    const LpProblem& model = problem.model;
    const mipx::MipSolver defaults;
    ArmResult out{.best = start, .improvements = {}};
    const double cpu_before = cpuSeconds();
    const auto begin = Deadline::Clock::now();
    const Deadline deadline = Deadline::after(opt.seconds, begin);
    const auto elapsed = [&] {
        return std::chrono::duration<double>(Deadline::Clock::now() - begin).count();
    };
    const auto keep = [&](HeuristicSolution point, PointSource source) {
        // No check of the deadline: the searches stop at it and return what they found before.
        if (!mipx::heuristic_detail::isFeasiblePoint(model, point.values)) {
            ++counts.refused;
            return;
        }
        if (!(point.objective < out.best.objective)) {
            return;
        }
        out.improvements.push_back(
            {.seconds = elapsed(), .objective = point.objective, .source = source});
        out.best = std::move(point);
    };
    mipx::heuristic_detail::ContinuousLps lps(model, opt.gpu.lp_share, opt.gpu.lp_iterations,
                                              begin);
    auto costs = mipx::heuristic_detail::addCostRow(model);
    const auto nonzeros =
        std::max<std::uint64_t>(1, static_cast<std::uint64_t>(model.matrix.numNonzeros()));
    // The limits of a solve's LocalMIP (runPreRootSearch in mip_solver.cpp).
    const std::uint64_t work = std::min(
        static_cast<std::uint64_t>(defaults.getPreRootLocalMipWork()) * 1000000, 200000 * nonzeros);
    std::mt19937_64 seeds(opt.gpu.seed);  // So that two runs' calls share no seed.
    double local_mip_seconds = 0.0;
    double jump_seconds = 0.0;
    while (!deadline.passed()) {
        const double before = elapsed();
        const bool local_mip = local_mip_seconds <= jump_seconds;
        std::optional<HeuristicSolution> found;
        if (local_mip) {
            found = mipx::heuristic_detail::runPreRootLocalMip(model, seeds(), deadline, work,
                                                               256 * nonzeros, out.best.values)
                        .solution;
            ++counts.local_mips;
        } else {
            const double step =
                mipx::heuristic_detail::cutoffStep(costs, out.best.objective, opt.gpu.least_step);
            costs.model.row_upper.back() =
                (out.best.objective - step - model.obj_offset) * costs.scale;
            found = mipx::heuristic_detail::runPreRootFeasibilityJump(
                        costs.model, seeds(), deadline,
                        defaults.getPreRootFeasibilityJumpFreshRetries(),
                        defaults.getPreRootFeasibilityJumpFreshWork(), out.best.values,
                        defaults.getPreRootFeasibilityJumpObjectiveWork())
                        .solution;
            ++counts.jumps;
        }
        (local_mip ? local_mip_seconds : jump_seconds) += elapsed() - before;
        if (found) {
            keep(std::move(*found), PointSource::Search);
        }
        if (!deadline.passed() && lps.hasTime() && !lps.tried(out.best.values)) {
            if (auto better = lps.solve(out.best.values, out.best.objective, deadline)) {
                keep(std::move(*better), PointSource::LpOnPoint);
            }
        }
    }
    counts.lp_solves = lps.solves();
    counts.lp_seconds = lps.seconds();
    out.seconds = elapsed();
    out.cpu_seconds = cpuSeconds() - cpu_before;
    return out;
}

ArmResult runGpu(const Problem& problem, const HeuristicSolution& start, const Options& opt,
                 GpuImproveResult& result) {
    ArmResult out{.best = start, .improvements = {}};
    const double cpu_before = cpuSeconds();
    out.seconds = mipx::presolve_bench::secondsOf([&] {
        result = mipx::heuristic_detail::runGpuImprovementSearch(
            problem.model, start.values, opt.gpu, Deadline::after(opt.seconds));
    });
    out.cpu_seconds = cpuSeconds() - cpu_before;
    if (result.solution) {
        out.best = *result.solution;
    }
    out.improvements = result.improvements;
    return out;
}

int run(const Options& opt) {
    namespace bench = mipx::presolve_bench;
    LpProblem model = mipx::readModel(opt.common.path, opt.common.format);
    if (mipx::hasAdvancedModelFeatures(model)) {
        std::fprintf(stderr, "Error: semi columns, SOS or indicator constraints\n");
        return kExitUsage;
    }
    // A solve minimizes.
    const double sign = model.sense == mipx::Sense::Maximize ? -1.0 : 1.0;
    if (sign < 0.0) {
        for (double& c : model.obj) {
            c = -c;
        }
        model.obj_offset = -model.obj_offset;
        model.sense = mipx::Sense::Minimize;
    }
    const std::vector<Real> given = readPoint(opt.start, model);
    const mipx::MipSolver defaults;
    mipx::Presolver presolver;
    presolver.setOptions(defaults.getRootPresolveOptions());
    const Problem problem(presolver.presolve(model));
    if (presolver.isInfeasible() || problem.model.num_cols == 0) {
        std::fprintf(stderr, "Error: presolve leaves nothing to search\n");
        return kExitNoStart;
    }
    if (std::ranges::all_of(problem.model.obj, [](Real c) { return c == 0.0; })) {
        std::fprintf(stderr, "Error: the presolved model has no costs\n");
        return kExitNoStart;
    }

    std::vector<Real> x = presolver.mapForward(given);
    for (const Index j : problem.integers) {
        x[j] = std::round(x[j]);
    }
    HeuristicSolution start{
        .values = x, .objective = mipx::heuristic_detail::computeObjective(problem.model, x)};
    const bool holds = mipx::heuristic_detail::isFeasiblePoint(problem.model, x);
    const double mapped = start.objective;
    bool by_lp = false;
    if (problem.hasContinuous()) {
        if (auto better =
                problem.solveLp(x, holds ? start.objective : mipx::kInf, Deadline::after(60.0))) {
            start = std::move(*better);
            by_lp = true;
        }
    }
    if (!holds && !by_lp) {
        std::fprintf(stderr, "Error: the start does not hold the presolved model\n");
        return kExitNoStart;
    }

    std::optional<ArmResult> cpu;
    std::optional<ArmResult> gpu;
    CpuCounts counts;
    GpuImproveResult search;
    for (const bool gpus_turn : {opt.gpu_first, !opt.gpu_first}) {
        if (gpus_turn && opt.run_gpu) {
            gpu = runGpu(problem, start, opt, search);
            if (search.device.empty()) {
                std::fprintf(stderr, "Error: no such device in this build or on this machine\n");
                return kExitUsage;
            }
        } else if (!gpus_turn && opt.run_cpu) {
            cpu = runCpu(problem, start, opt, counts);
        }
    }

    const std::string instance =
        opt.common.name.empty() ? bench::instanceName(opt.common.path) : opt.common.name;
    bench::Row row;
    row.add("instance", instance);
    row.addSizes("presolved", problem.model);
    row.addInt("continuous", problem.model.num_cols - static_cast<Index>(problem.integers.size()));
    row.add("seed", std::to_string(opt.gpu.seed));
    row.addReal("limit", opt.seconds);
    row.addInt("gpu_first", opt.gpu_first ? 1 : 0);
    row.addReal("given_objective", sign * mapped);
    row.addInt("given_holds", holds ? 1 : 0);
    row.addReal("start_objective", sign * start.objective);
    const auto addArm = [&](const std::string& name, const std::optional<ArmResult>& arm) {
        const auto add = [&](const std::string& column, std::optional<double> value) {
            if (value) {
                row.addReal(name + column, *value);
            } else {
                row.add(name + column, std::string());
            }
        };
        // Of the first point as good as the last one, but for less than the least step.
        std::optional<double> best_seconds;
        for (const auto& point : arm ? arm->improvements : std::vector<GpuImprovement>{}) {
            const double best = arm->best.objective;
            if (!best_seconds &&
                point.objective - best <=
                    opt.gpu.least_step * std::max(std::abs(point.objective), std::abs(best))) {
                best_seconds = point.seconds;
            }
        }
        add("_objective", arm ? std::optional(sign * arm->best.objective) : std::nullopt);
        add("_best_seconds", best_seconds);
        add("_improvements",
            arm ? std::optional(static_cast<double>(arm->improvements.size())) : std::nullopt);
        add("_seconds", arm ? std::optional(arm->seconds) : std::nullopt);
        add("_cpu_seconds", arm ? std::optional(arm->cpu_seconds) : std::nullopt);
    };
    addArm("cpu", cpu);
    row.add("cpu_local_mips", counts.local_mips);
    row.add("cpu_jumps", counts.jumps);
    row.add("cpu_refused", counts.refused);
    row.add("cpu_lp_solves", counts.lp_solves);
    row.addReal("cpu_lp_seconds", counts.lp_seconds);
    addArm("gpu", gpu);
    row.add("device", search.device);
    row.addReal("gpu_setup_seconds", search.setup_seconds);
    row.addInt("searches", search.searches);
    row.add("calls", static_cast<long long>(search.calls));
    row.add("steps", static_cast<long long>(search.steps));
    row.add("points", static_cast<long long>(search.points));
    row.add("refused", static_cast<long long>(search.refused));
    row.add("lp_solves", static_cast<long long>(search.lp_solves));
    row.addReal("lp_seconds", search.lp_seconds);
    row.emit(opt.common.csv);

    if (!opt.trace.empty()) {
        std::ofstream trace(opt.trace, std::ios::app);
        if (trace.tellp() == 0) {
            trace << "instance,seed,arm,seconds,objective,source\n";
        }
        trace.precision(12);
        for (const bool is_gpu : {false, true}) {
            const auto& arm = is_gpu ? gpu : cpu;
            for (const auto& point : arm ? arm->improvements : std::vector<GpuImprovement>{}) {
                trace << instance << ',' << opt.gpu.seed << ',' << (is_gpu ? "gpu" : "cpu") << ','
                      << point.seconds << ',' << sign * point.objective << ','
                      << sourceName(point.source) << '\n';
            }
        }
        if (!trace) {
            std::fprintf(stderr, "Error: cannot write %s\n", opt.trace.c_str());
            return kExitUsage;
        }
    }
    return kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    try {
        return run(opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return kExitUsage;
    }
}
