#include "gpu_improve.h"

#include "common.h"
#include "gpu_jump_host.h"
#include "rounded_point.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace mipx::heuristic_detail {

namespace {

using gpu::uint;

/// Best points kept to start from.
constexpr std::size_t kPoolSize = 8;
/// Last LP points of the solve kept to draw from.
constexpr std::size_t kLpPoints = 8;

double secondsSince(Deadline::Clock::time_point begin) {
    return std::chrono::duration<double>(Deadline::Clock::now() - begin).count();
}

/// Not from std::uniform_*_distribution, whose draws differ by library.
double drawUnit(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1p-53;
}

std::size_t drawBelow(std::mt19937_64& rng, std::size_t n) {
    return static_cast<std::size_t>(rng() % n);
}

/// What a search does differently from the others, by its number.
struct SearchKind {
    double redrawn;  ///< Share of the integer columns that a start draws anew.
    bool by_rows;    ///< They are the columns of a few rows.
    double depth;    ///< Of the cutoff, relative to the best objective.
    float objective_weight;

    explicit SearchKind(Index s)
        : redrawn(std::array{0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}[s % 8]),
          by_rows((s / 8) % 2 == 1),
          depth(std::array{0.0, 0.003, 0.01, 0.03}[(s / 16) % 4]),
          objective_weight(std::array{0.0F, 0.1F, 1.0F, 0.01F}[(s / 64) % 4]) {}
};

class ImprovementSearch {
public:
    ImprovementSearch(const LpProblem& problem, const CostRow& costs,
                      const GpuImproveOptions& options, gpu::KernelRunner& runner,
                      Deadline::Clock::time_point begin, PointExchange* exchange)
        : problem_(problem),
          costs_(costs),
          options_(options),
          exchange_(exchange),
          host_(costs.model, runner),
          lps_(problem, options.lp_share, options.lp_iterations, begin, options.lp_work_per_call),
          begin_(begin) {}

    /// False: the kernel cannot hold the model, or no column that moves has a cost.
    [[nodiscard]] bool setUp(std::span<const Real> incumbent) {
        if (!host_.setUp(options_.searches, options_.max_bytes)) {
            return false;
        }
        bool has_cost = false;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            const Index c = host_.places()[j];
            if (c < 0) {
                constant_cost_ += problem_.obj[j] * host_.constants()[j];
            } else {
                has_cost = has_cost || problem_.obj[j] != 0.0;
            }
            if (c >= 0 && isIntegerVar(problem_.col_type[j])) {
                moving_integers_.push_back(c);
            }
        }
        if (!has_cost) {
            return false;
        }
        constant_cost_ += problem_.obj_offset;
        const std::vector<Real> x(incumbent.begin(), incumbent.end());
        pool_.push_back({.values = x, .objective = computeObjective(problem_, x)});
        addToDensity(pool_.front());
        calls_of_start_.assign(host_.searches(), 0);
        from_lp_point_.assign(host_.searches(), false);
        for (Index s = 0; s < host_.searches(); ++s) {
            start(s);
        }
        return true;
    }

    void search(Deadline deadline, GpuImproveResult& result) {
        const gpu::JumpParams params{
            .num_rows = static_cast<uint>(costs_.model.num_rows),
            .num_cols = static_cast<uint>(host_.columns().size()),
            .max_steps = static_cast<uint>(std::max(1, options_.steps_per_call)),
            .max_work = static_cast<uint>(std::max(1, options_.work_per_call)),
            .seed = gpu::nextKey(static_cast<uint>(options_.seed),
                                 static_cast<uint>(options_.seed >> 32)),
            .feas_tol = static_cast<float>(kFeasTol),
            .cutoff_row = static_cast<uint>(problem_.num_rows),
            .lift_tries = static_cast<uint>(std::max(1, options_.lift_tries))};
        result.searches = host_.searches();
        std::vector<uint> steps_before(host_.searches());
        while (!deadline.passed() &&
               (options_.max_calls <= 0 || result.calls < options_.max_calls)) {
            for (Index s = 0; s < host_.searches(); ++s) {
                steps_before[s] = host_.status(s).step;
            }
            host_.run(params);
            ++result.calls;
            lps_.countCall();
            for (Index s = 0; s < host_.searches(); ++s) {
                result.steps += host_.status(s).step - steps_before[s];
            }
            if (deadline.passed()) {
                break;  // Its points are too late.
            }
            const double before = best().objective;
            takePoints(result);
            solveLps(deadline, result);
            takeFromSolve();
            const bool improved = best().objective < before;
            for (Index s = 0; s < host_.searches(); ++s) {
                if (host_.status(s).num_violated == 0 ||
                    ++calls_of_start_[s] >= std::max(1, options_.calls_per_start)) {
                    start(s);
                } else if (improved) {
                    host_.status(s).cutoff = cutoffOf(SearchKind(s));
                }
            }
        }
        result.lp_starts = lp_starts_;
        result.lp_solves = lps_.solves();
        result.lp_seconds = lps_.seconds();
    }

private:
    [[nodiscard]] const HeuristicSolution& best() const { return pool_.front(); }

    /// The cost row's upper side for a search of this kind, under the best objective.
    [[nodiscard]] gpu::FloatPair cutoffOf(const SearchKind& kind) const {
        const double objective = best().objective;
        const double step = std::max(cutoffStep(costs_, objective, options_.least_step),
                                     kind.depth * std::abs(objective));
        return toPair((objective - step - constant_cost_) * costs_.scale);
    }

    void start(Index s) {
        const SearchKind kind(s);
        const uint number = next_start_++;
        std::mt19937_64 rng(options_.seed ^ (std::uint64_t{number} << 32) ^ number);
        const std::size_t from = rng() % 2 == 0 ? 0 : drawBelow(rng, pool_.size());
        const std::vector<Real>& values = pool_[from].values;
        const std::vector<Real>* lp = drawLpPoint(rng);
        from_lp_point_[s] = lp != nullptr;
        // A kind that redraws nothing takes the whole LP point.
        const bool whole_lp = lp != nullptr && kind.redrawn == 0.0;
        const auto columns = host_.columns();
        for (std::size_t c = 0; c < columns.size(); ++c) {
            const Real x = (whole_lp ? *lp : values)[columns[c].index];
            if (whole_lp && columns[c].integral) {
                roundFromLp(s, static_cast<Index>(c), *lp, rng);
            } else {
                host_.setValue(s, c, columns[c].integral ? std::round(x) : x);
            }
        }
        if (kind.redrawn > 0.0 && !moving_integers_.empty()) {
            const auto wanted = static_cast<std::size_t>(
                std::ceil(kind.redrawn * static_cast<double>(moving_integers_.size())));
            if (kind.by_rows) {
                redrawRows(s, wanted, values, lp, rng);
            } else {
                for (std::size_t k = 0; k < wanted; ++k) {
                    redraw(s, moving_integers_[drawBelow(rng, moving_integers_.size())], values, lp,
                           rng);
                }
            }
        }
        calls_of_start_[s] = 0;
        host_.begin(s, number, cutoffOf(kind), kind.objective_weight);
    }

    /// The LP point that a start draws from, null for none. Draws nothing from `rng` before
    /// there is one.
    const std::vector<Real>* drawLpPoint(std::mt19937_64& rng) {
        if (lp_points_.empty() || rng() % 2 == 0) {
            return nullptr;
        }
        ++lp_starts_;
        return &lp_points_[drawBelow(rng, lp_points_.size())];
    }

    void roundFromLp(Index s, Index c, const std::vector<Real>& lp, std::mt19937_64& rng) {
        host_.setValue(s, c, std::floor(lp[host_.columns()[c].index] + drawUnit(rng)));
    }

    /// Draws anew the integer columns of random rows until there are `wanted`, from a random
    /// place in each row, so that a long one gives other columns each time.
    void redrawRows(Index s, std::size_t wanted, const std::vector<Real>& values,
                    const std::vector<Real>* lp, std::mt19937_64& rng) {
        if (problem_.num_rows == 0) {
            return;
        }
        // Rows can be without integer columns, so the rows and entries visited have a limit.
        auto visits = static_cast<std::int64_t>(20 * wanted + 1000);
        for (; wanted > 0 && visits > 0; --visits) {
            const auto row =
                problem_.matrix.row(static_cast<Index>(drawBelow(rng, problem_.num_rows)));
            const auto size = static_cast<std::size_t>(row.size());
            const std::size_t first = size > 0 ? drawBelow(rng, size) : 0;
            for (std::size_t k = 0; k < size && wanted > 0 && visits > 0; ++k, --visits) {
                const Index j = row.indices[(first + k) % size];
                const Index c = host_.places()[j];
                if (c >= 0 && host_.columns()[c].integral) {
                    redraw(s, c, values, lp, rng);
                    --wanted;
                }
            }
        }
    }

    /// A binary column is drawn at its upper bound as often as the best points have binaries
    /// there: drawn evenly, a start from a sparse point would be far from every point. With an
    /// LP point the column is rounded from that instead.
    void redraw(Index s, Index c, const std::vector<Real>& values, const std::vector<Real>* lp,
                std::mt19937_64& rng) {
        if (lp != nullptr) {
            roundFromLp(s, c, *lp, rng);
            return;
        }
        const JumpHost::Column& column = host_.columns()[c];
        const double lower = toReal(column.lower);
        const double upper = toReal(column.upper);
        const double draw = drawUnit(rng);
        if (upper - lower == 1.0) {
            host_.setValue(s, c, draw < std::clamp(density_, 0.01, 0.99) ? upper : lower);
            return;
        }
        const double x = std::round(values[column.index]);
        const double low = std::max(lower, x - 10.0);
        const double high = std::min(upper, x + 10.0);
        host_.setValue(s, c, low + std::floor(draw * (high - low + 1.0)));
    }

    void addToDensity(const HeuristicSolution& point) {
        std::size_t binaries = 0;
        std::size_t at_upper = 0;
        for (const Index c : moving_integers_) {
            const JumpHost::Column& column = host_.columns()[c];
            if (toReal(column.upper) - toReal(column.lower) == 1.0) {
                ++binaries;
                at_upper += point.values[column.index] > toReal(column.upper) - 0.5 ? 1 : 0;
            }
        }
        density_ =
            binaries > 0 ? static_cast<double>(at_upper) / static_cast<double>(binaries) : 0.0;
    }

    void keep(HeuristicSolution point, PointSource source, bool from_lp_point,
              GpuImproveResult& result) {
        result.improvements.push_back({.seconds = secondsSince(begin_),
                                       .objective = point.objective,
                                       .source = source,
                                       .from_lp_point = from_lp_point});
        result.solution = point;
        if (exchange_ != nullptr) {
            exchange_->fromSearch(point);
        }
        startFrom(std::move(point));
    }

    void startFrom(HeuristicSolution point) {
        addToDensity(point);
        pool_.insert(pool_.begin(), std::move(point));
        if (pool_.size() > kPoolSize) {
            pool_.pop_back();
        }
    }

    void takeFromSolve() {
        if (exchange_ == nullptr) {
            return;
        }
        auto point = exchange_->fromSolve(best().objective);
        if (auto lp = exchange_->lpPoint(); lp && std::cmp_equal(lp->size(), problem_.num_cols)) {
            lp_points_.push_back(std::move(*lp));
            if (lp_points_.size() > kLpPoints) {
                lp_points_.erase(lp_points_.begin());
            }
        }
        if (!point || !isFeasiblePoint(problem_, point->values)) {
            return;
        }
        // The solve can count its point as worse than it is here, never as better.
        point->objective = computeObjective(problem_, point->values);
        if (point->objective < best().objective) {
            startFrom(std::move(*point));
        }
    }

    /// Checks the points of a call in double precision, the cheapest first, up to the first
    /// that holds.
    void takePoints(GpuImproveResult& result) {
        std::vector<Index> found;
        for (Index s = 0; s < host_.searches(); ++s) {
            if (host_.status(s).num_violated == 0) {
                found.push_back(s);
            }
        }
        result.points += static_cast<std::int64_t>(found.size());
        std::ranges::stable_sort(found, {}, [&](Index s) { return host_.status(s).cost; });
        for (const Index s : found) {
            std::vector<Real> x = host_.point(s);
            const Real objective = computeObjective(problem_, x);
            if (!isFeasiblePoint(problem_, x)) {
                ++result.refused;
                continue;
            }
            if (objective < best().objective) {
                keep({.values = std::move(x), .objective = objective}, PointSource::Search,
                     from_lp_point_[s], result);
            }
            return;
        }
    }

    /// LPs over the continuous columns: of the best point, and of the searches with the fewest
    /// violated rows, whose integer columns have not had one.
    void solveLps(Deadline deadline, GpuImproveResult& result) {
        if (!deadline.passed() && lps_.mayRun() && !lps_.tried(best().values)) {
            if (auto better = lps_.solve(best().values, best().objective, deadline)) {
                pool_.erase(pool_.begin());  // The same integer columns, and worse.
                keep(std::move(*better), PointSource::LpOnPoint, false, result);
            }
        }
        std::vector<Index> order(host_.searches());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::stable_sort(order, {}, [&](Index s) { return host_.status(s).num_violated; });
        Index solves = 0;
        for (const Index s : order) {
            if (solves >= options_.lps_per_call || !lps_.mayRun() || deadline.passed()) {
                break;
            }
            const std::vector<Real> x = host_.point(s);
            if (lps_.tried(x)) {
                continue;
            }
            ++solves;
            if (auto better = lps_.solve(x, best().objective, deadline)) {
                // A search that misses only its cutoff still holds the model.
                keep(std::move(*better),
                     isFeasiblePoint(problem_, x) ? PointSource::LpOnPoint
                                                  : PointSource::LpOnViolated,
                     from_lp_point_[s], result);
            }
        }
    }

    const LpProblem& problem_;
    const CostRow& costs_;
    const GpuImproveOptions& options_;
    PointExchange* exchange_;
    JumpHost host_;
    ContinuousLps lps_;
    Deadline::Clock::time_point begin_;
    std::vector<HeuristicSolution> pool_;       // Best first.
    std::vector<std::vector<Real>> lp_points_;  // Oldest first.
    std::vector<bool> from_lp_point_;           // Per search, of its start.
    std::int64_t lp_starts_ = 0;
    std::vector<Index> moving_integers_;  // Places in the host's columns.
    std::vector<Index> calls_of_start_;   // Per search, since its start.
    double constant_cost_ = 0.0;          // Offset and constants, not in the cost row.
    double density_ = 0.0;                // Share of the best point's binaries at 1.
    uint next_start_ = 0;
};

}  // namespace

CostRow addCostRow(const LpProblem& problem) {
    CostRow out;
    out.model = problem;
    double largest = 0.0;
    bool whole = true;
    std::int64_t divisor = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        const double cost = std::abs(problem.obj[j]);
        if (cost == 0.0) {
            continue;
        }
        largest = std::max(largest, cost);
        whole =
            whole && isIntegerVar(problem.col_type[j]) && cost < 0x1p53 && cost == std::floor(cost);
        if (whole) {
            divisor = std::gcd(divisor, static_cast<std::int64_t>(cost));
        }
    }
    std::vector<Index> indices;
    std::vector<Real> values;
    if (largest > 0.0) {
        out.scale = 1.0 / largest;
        out.granularity = whole ? static_cast<double>(divisor) : 0.0;
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (problem.obj[j] != 0.0) {
                indices.push_back(j);
                values.push_back(problem.obj[j] * out.scale);
            }
        }
    }
    out.model.matrix.addRow(indices, values);
    out.model.row_lower.push_back(-kInf);
    out.model.row_upper.push_back(kInf);
    if (!out.model.row_names.empty()) {
        out.model.row_names.emplace_back("cost");
    }
    ++out.model.num_rows;
    return out;
}

double cutoffStep(const CostRow& costs, double objective, double least_step) {
    const double tolerance = kFeasTol / costs.scale;
    // Relative to the larger objective, which is the better one when they are negative.
    const double relative = least_step / (1.0 - least_step) * std::abs(objective);
    return std::max({relative + tolerance, 2.0 * tolerance, 0.9 * costs.granularity});
}

ContinuousLps::ContinuousLps(const LpProblem& problem, double share, Int iteration_limit,
                             Deadline::Clock::time_point begin, double work_per_call)
    : problem_(problem),
      share_(share),
      iteration_limit_(iteration_limit),
      begin_(begin),
      work_per_call_(work_per_call) {
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (isIntegerVar(problem.col_type[j])) {
            integers_.push_back(j);
        }
    }
}

double ContinuousLps::shareSoFar() const {
    return share_ * secondsSince(begin_);
}

bool ContinuousLps::mayRun() const {
    return !integers_.empty() && std::cmp_less(integers_.size(), problem_.num_cols) &&
           (work_per_call_ > 0.0 ? work_ < work_per_call_ * static_cast<double>(calls_)
                                 : seconds_ < shareSoFar());
}

bool ContinuousLps::tried(const std::vector<Real>& x) const {
    return tried_.contains(hashIntegers(x));
}

std::optional<HeuristicSolution> ContinuousLps::solve(const std::vector<Real>& x, Real incumbent,
                                                      Deadline deadline) {
    const auto begin = Deadline::Clock::now();
    // What is left of the share and as much again as the share so far, or none would end
    // early on.
    const double so_far = shareSoFar();
    const Deadline limit = work_per_call_ > 0.0
                               ? deadline
                               : deadline.limitBy(Deadline::after(2.0 * so_far - seconds_));
    auto lp = solveWithIntegersFixed(
        problem_, integers_,
        [&](Index j) {
            return std::clamp(std::round(x[j]), problem_.col_lower[j], problem_.col_upper[j]);
        },
        incumbent, limit, iteration_limit_);
    if (lp.solution || !limit.passed()) {
        tried_.insert(hashIntegers(x));
    }
    ++solves_;
    seconds_ += secondsSince(begin);
    // The LP's own work leaves out its presolve, which is about all of it when that finds the
    // fixings infeasible: some 16 visits to each entry, by neos-4722843-widden's time.
    work_ += lp.work_units + 16e-6 * (static_cast<double>(problem_.matrix.numNonzeros()) +
                                      problem_.num_rows + problem_.num_cols);
    if (deadline.passed()) {
        return std::nullopt;
    }
    return std::move(lp.solution);
}

std::uint64_t ContinuousLps::hashIntegers(const std::vector<Real>& x) const {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const Index j : integers_) {
        hash = (hash ^ static_cast<std::uint64_t>(std::llround(x[j]))) * 0x100000001b3ULL;
        hash ^= hash >> 32;
    }
    return hash;
}

GpuImproveResult runGpuImprovementSearch(const LpProblem& problem, std::span<const Real> incumbent,
                                         const GpuImproveOptions& options, Deadline deadline,
                                         PointExchange* exchange) {
    const auto begin = Deadline::Clock::now();
    if (problem.sense != Sense::Minimize || !isFeasiblePoint(problem, incumbent)) {
        throw std::invalid_argument("the search needs a minimization and a feasible point of it");
    }
    GpuImproveResult result;
    const auto runner = makeJumpRunner(options.device);
    if (runner == nullptr) {
        return result;
    }
    result.device = runner->deviceName();
    const CostRow costs = addCostRow(problem);
    if (costs.scale == 0.0) {
        return result;
    }
    ImprovementSearch search(problem, costs, options, *runner, begin, exchange);
    const bool ready = search.setUp(incumbent);
    result.setup_seconds = secondsSince(begin);
    if (ready) {
        search.search(deadline, result);
    }
    return result;
}

}  // namespace mipx::heuristic_detail
