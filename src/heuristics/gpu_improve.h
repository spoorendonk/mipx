#pragma once

#include "gpu_jump.h"
#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace mipx::heuristic_detail {

/// The costs of a minimization as one more row, for a search under a cutoff.
struct CostRow {
    LpProblem model;     ///< The problem with the row last, without sides.
    double scale = 0.0;  ///< Of a cost in the row: the largest is 1. 0: there is no cost.
    /// The least by which a better point improves on another, from the costs: more than 0
    /// when they are whole numbers on integer columns only.
    double granularity = 0.0;
};

[[nodiscard]] CostRow addCostRow(const LpProblem& problem);

/// How far below `objective` a cutoff goes, so that a point under it is better by at least
/// `least_step`, below 1, relative to the larger of the two objectives: further when the
/// costs' granularity or the kernel's tolerance on the row says so.
[[nodiscard]] double cutoffStep(const CostRow& costs, double objective, double least_step);

/// The LPs over the continuous columns that a search solves for its points, with the integer
/// ones fixed. They get a share of the time since `begin` or, with a `work_per_call` above 0,
/// that much work for each countCall(), so that the clock decides nothing. The same integer
/// columns get no second LP, unless the clock ended the first.
class ContinuousLps {
public:
    ContinuousLps(const LpProblem& problem, double share, Int iteration_limit,
                  Deadline::Clock::time_point begin, double work_per_call = 0.0);

    void countCall() { ++calls_; }
    /// There are columns of both kinds, and something is left of the time or the work.
    [[nodiscard]] bool mayRun() const;
    [[nodiscard]] bool tried(const std::vector<Real>& x) const;
    /// The best point with the integer columns of `x`, if it is better than `incumbent` and
    /// was found by the deadline.
    [[nodiscard]] std::optional<HeuristicSolution> solve(const std::vector<Real>& x, Real incumbent,
                                                         Deadline deadline);

    [[nodiscard]] std::int64_t solves() const { return solves_; }
    [[nodiscard]] double seconds() const { return seconds_; }

private:
    [[nodiscard]] double shareSoFar() const;
    [[nodiscard]] std::uint64_t hashIntegers(const std::vector<Real>& x) const;

    const LpProblem& problem_;
    double share_;
    Int iteration_limit_;
    Deadline::Clock::time_point begin_;
    double work_per_call_;
    std::vector<Index> integers_;
    std::unordered_set<std::uint64_t> tried_;
    std::int64_t calls_ = 0;
    std::int64_t solves_ = 0;
    double seconds_ = 0.0;
    double work_ = 0.0;
};

struct GpuImproveOptions {
    JumpDevice device = JumpDevice::Metal;
    std::uint64_t seed = 1;
    Index searches = 256;  ///< At once; fewer when max_bytes does not hold them.
    Index steps_per_call = 1000;
    Index work_per_call = 40000;
    std::int64_t max_calls = 0;                    ///< 0: no limit but the deadline.
    std::size_t max_bytes = std::size_t{2} << 30;  ///< Of the searches' own memory.
    double least_step = 1e-4;   ///< Relative to the best objective, of a point worth having.
    Index lift_tries = 16;      ///< Draws without a lift move after which a point is final.
    Index calls_per_start = 8;  ///< A search without a point by then starts anew.
    /// Of the elapsed time, for LPs over the continuous columns; 0: none.
    double lp_share = 0.5;
    /// Work units of these LPs for each call, in place of lp_share; 0: lp_share.
    double lp_work_per_call = 0.0;
    Index lps_per_call = 1;  ///< At most, besides the best point's.
    Int lp_iterations = 10000;
};

/// What gave a better point.
enum class PointSource {
    Search,        ///< The search by itself.
    LpOnPoint,     ///< The LP over the continuous columns, on a point that holds the model.
    LpOnViolated,  ///< That LP on a state of the search that violates a row of the model.
};

struct GpuImprovement {
    double seconds;  ///< From the call of runGpuImprovementSearch.
    Real objective;
    PointSource source;
    bool from_lp_point = false;  ///< Of a search that started with columns from an LP point.
};

struct GpuImproveResult {
    std::optional<HeuristicSolution> solution;  ///< The search's best, if better than the start.
    std::vector<GpuImprovement> improvements;   ///< Each better than the last, by the deadline.
    std::string device;                         ///< Empty: no such device, nothing ran.
    Index searches = 0;
    std::int64_t calls = 0;
    std::int64_t steps = 0;      ///< Of all searches.
    std::int64_t points = 0;     ///< Points under their cutoff, by the kernel's arithmetic.
    std::int64_t refused = 0;    ///< Of those checked, the ones the CPU's check refused.
    std::int64_t lp_starts = 0;  ///< Starts with columns from an LP point.
    std::int64_t lp_solves = 0;
    double lp_seconds = 0.0;
    double setup_seconds = 0.0;  ///< Compiling the kernel and copying the model.
};

/// What a search and a solve that runs beside it give each other. The search calls it from its
/// own thread, after each call of the kernel.
class PointExchange {
public:
    virtual ~PointExchange() = default;
    /// The solve's point, if it has a new one better than `objective`.
    [[nodiscard]] virtual std::optional<HeuristicSolution> fromSolve(Real objective) = 0;
    /// A point of the search, better than all before it on either side.
    virtual void fromSearch(const HeuristicSolution& point) = 0;
    /// The point of an LP relaxation that the solve has solved, if there is a new one. Asked
    /// after fromSolve.
    [[nodiscard]] virtual std::optional<std::vector<Real>> lpPoint() { return std::nullopt; }
};

/// A search on a GPU for points better than `incumbent`, a feasible point of `problem`,
/// which has to be a minimization (#1105). The searches of gpu_jump_kernel.h start from the
/// best points so far with a part of the integer columns drawn anew, each under a cutoff
/// below the best objective. Searches differ in how much is drawn anew and where, in how
/// deep the cutoff is, and in the weight on the objective. After each call their points are
/// checked here in double precision, and a better one lowers all cutoffs.
///
/// With continuous columns, the LP over them is solved with the integer ones fixed as in the
/// best point and as in the searches with the fewest violated rows.
///
/// With an `exchange`, a better point of the solve becomes the one to beat and to start from,
/// and the search hands out its own. Its points are in the columns of `problem`. Once it gives
/// LP points, half of the starts draw their columns from one of the last few: an integer
/// column is rounded up as often as its fraction says.
///
/// The result depends on the model, the seed and the options alone when the deadline does
/// not end the search, `lp_share` is 0 or `lp_work_per_call` is not, as the LPs' share is of
/// the clock, and the exchange, if any, gives the same points at the same calls. Nothing runs
/// without a device, for a model runGpuFeasibilityJump does not take either, or when no column that
/// can move has a cost. Throws std::runtime_error when the device fails, and std::invalid_argument
/// when `incumbent` is not feasible.
GpuImproveResult runGpuImprovementSearch(const LpProblem& problem, std::span<const Real> incumbent,
                                         const GpuImproveOptions& options, Deadline deadline,
                                         PointExchange* exchange = nullptr);

}  // namespace mipx::heuristic_detail
