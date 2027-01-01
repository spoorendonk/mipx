// Restarts from the root.

#include "mip_solver_internal.h"
#include "mipx/work_units.h"

#include <algorithm>
#include <chrono>
#include <utility>
#include <vector>

namespace mipx {

namespace {

// HiGHS 1.16.1 restarts before its root separation at this share of inactive
// integer columns (HighsMipSolverData::evaluateRootNode).
constexpr Real kEarlyRestartShare = 0.1;

struct FixedIntegers {
    Int fixed = 0;
    Int integers = 0;
};

FixedIntegers countFixedIntegers(const LpProblem& problem) {
    FixedIntegers count;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] != VarType::Continuous) {
            ++count.integers;
            count.fixed += problem.col_lower[j] == problem.col_upper[j] ? 1 : 0;
        }
    }
    return count;
}

// HiGHS 1.16.1 restarts after its root cut loop at 2.5% of the integer columns,
// or at any of them the first time. Here the first needs 2.5% too: with 0.6%
// fixed neos-860300 got worse, and a second root costs time.
bool enoughFixed(const FixedIntegers& count) {
    return count.fixed > 0 &&
           static_cast<Real>(count.fixed) >= 0.025 * static_cast<Real>(count.integers);
}

}  // namespace

MipSolver::EarlyFixingOutcome MipSolver::fixBeforeCuts(Real incumbent, const RootPoint& root,
                                                       double& total_work) {
    const auto start = SolveClock::now();
    const Int fixed_before = countFixedIntegers(problem_).fixed;
    std::vector<Real> lower = problem_.col_lower;
    std::vector<Real> upper = problem_.col_upper;
    ReducedCostFixer fixer;
    fixer.load(problem_);
    std::vector<Index> tightened;
    // Into problem_'s own bounds, which the probing reads.
    bool feasible = !withinObjectiveStep(root.bound, incumbent) &&
                    fixer.applyGlobalFixing(root.reduced_costs, root.primals, root.bound,
                                            objectivePropagationCutoff(incumbent),
                                            problem_.col_lower, problem_.col_upper, tightened);
    const Int fixed_by_costs = countFixedIntegers(problem_).fixed;
    if (feasible && cutoff_probing_enabled_) {
        std::vector<Real> probed_lower;
        std::vector<Real> probed_upper;
        const Real cutoff = probingCutoff(currentObjectiveLattice(), incumbent);
        const auto stats = probeRootUnderCutoff(root.primals, cutoff, /*continuous_bounds=*/false,
                                                probed_lower, probed_upper, total_work);
        if (stats) {
            feasible = !stats->infeasible;
            if (feasible && stats->columns_fixed > 0) {
                problem_.col_lower = std::move(probed_lower);
                problem_.col_upper = std::move(probed_upper);
            }
        }
    }
    const double seconds = std::chrono::duration<double>(SolveClock::now() - start).count();
    cutoff_probing_stats_.time_seconds += seconds;
    cutoff_probing_stats_.incumbent_optimal = !feasible;
    const auto [fixed, integers] = countFixedIntegers(problem_);
    root_restart_stats_.columns_fixed_before_cuts += fixed - fixed_before;
    if (verbose_) {
        log_.log(
            "Fixing before the cuts: %d of %d integer columns by reduced costs, %d with probing, "
            "%.3fs%s\n",
            fixed_by_costs - fixed_before, integers, fixed - fixed_before, seconds,
            feasible ? "" : ", nothing better left");
    }
    if (!feasible) {
        return EarlyFixingOutcome::IncumbentOptimal;
    }
    if (fixed > fixed_before &&
        static_cast<Real>(fixed) >= kEarlyRestartShare * static_cast<Real>(integers)) {
        return EarlyFixingOutcome::Restart;
    }
    problem_.col_lower = std::move(lower);
    problem_.col_upper = std::move(upper);
    return EarlyFixingOutcome::TooFew;
}

bool MipSolver::rootRestartAllowed(Real incumbent, Real root_bound, bool presolved) const {
    // The per-column branch data and events are in the loaded model's
    // columns, which a restarted run cannot name.
    const bool per_column_data = serial_branch_observer_ || directional_inference_enabled_ ||
                                 inference_branch_coverage_enabled_ ||
                                 inference_branch_score_enabled_ || branch_cutoff_stats_enabled_ ||
                                 branch_cutoff_score_mode_ != BranchCutoffScoreMode::Off ||
                                 branch_subtree_history_enabled_;
    if (!root_restart_enabled_ || !presolve_ || per_column_data || problem_.hasNativeSos() ||
        incumbent == kInf || gapClosed(incumbent, root_bound) || timeLeft() <= 0.0 ||
        node_limit_ <= 1) {
        return false;
    }
    // A presolve that gave up leaves the fixed columns in, to count again.
    return root_restart_stats_.restarts == 0 || presolved;
}

// A later one fixes few columns more and solves the root LP again (#1186).
bool MipSolver::fixingRestartLeft() const {
    return root_restart_stats_.restarts == root_restart_stats_.for_big_ms;
}

bool MipSolver::wantRootRestart(Real incumbent, Real root_bound, bool presolved) const {
    if (!rootRestartAllowed(incumbent, root_bound, presolved)) {
        return false;
    }
    return (fixingRestartLeft() && enoughFixed(countFixedIntegers(problem_))) || bigMRestartDue();
}

MipResult MipSolver::runRootRestart(Real incumbent, std::vector<Real> best_solution,
                                    double root_work, Real root_bound, IncumbentObserver observer) {
    const FixedIntegers count = countFixedIntegers(problem_);
    const auto [fixed, integers] = count;
    const bool for_big_ms = !fixingRestartLeft() || !enoughFixed(count);
    ++root_restart_stats_.restarts;
    root_restart_stats_.columns_fixed += fixed;
    root_restart_stats_.for_big_ms += for_big_ms ? 1 : 0;
    if (verbose_) {
        log_.log(
            "\nRoot restart %d: %d of %d integer columns fixed (%.1f%%)%s, presolving "
            "%d rows, %d cols again (times below count from here)\n",
            root_restart_stats_.restarts, fixed, integers,
            100.0 * static_cast<double>(fixed) / static_cast<double>(integers),
            for_big_ms ? " and smaller big-Ms" : "", problem_.num_rows, problem_.num_cols);
    }
    struct RestoreRun {
        MipSolver& solver;
        double time_limit;
        double cut_share_seconds;
        Int node_limit;
        SolveClock::time_point solve_start;
        Real cutoff;
        IncumbentObserver observer;
        ~RestoreRun() {
            solver.time_limit_ = time_limit;
            solver.cut_share_seconds_ = cut_share_seconds;
            solver.node_limit_ = node_limit;
            solver.solve_start_ = solve_start;
            solver.restart_cutoff_ = cutoff;
            solver.incumbent_observer_ = std::move(observer);
        }
    } restore{*this,
              time_limit_,
              cut_share_seconds_,
              node_limit_,
              solve_start_,
              restart_cutoff_,
              std::move(incumbent_observer_)};
    time_limit_ = std::max(0.0, timeLeft());
    cut_share_seconds_ = std::max(0.0, cut_share_seconds_ - root_work / kWorkUnitsPerSecond);
    node_limit_ -= 1;  // This run's root.
    restart_cutoff_ = incumbent;
    incumbent_observer_ = std::move(observer);

    MipResult result = solveMinimizationOnce(false);
    result.nodes += 1;
    if (result.solution.empty() || result.objective >= incumbent) {
        result.solution = std::move(best_solution);
        result.objective = incumbent;
    }
    if (result.status == Status::Infeasible) {
        if (verbose_) {
            log_.log("Nothing better than the incumbent is left after the restart.\n");
        }
        result.status = Status::Optimal;
        result.best_bound = incumbent;
        result.gap_limit_reached = false;
    } else if (result.status == Status::Unbounded) {
        // This run's root LP had an optimum.
        result.status = Status::Error;
        result.best_bound = root_bound;
    }
    // Left open by a limit, or an Error: by dropped nodes, or without an
    // optimum of its root LP. The first root's bound rests on none of these.
    const bool left_open = result.status == Status::NodeLimit ||
                           result.status == Status::TimeLimit || result.status == Status::Error;
    // The run logged its gap without the first root's bound, or none where a
    // limit came in its root LP and that had no bound (#929).
    const bool logged_gap_is_weaker =
        (left_open || result.gap_limit_reached) && root_bound > result.best_bound;
    result.best_bound = std::min(std::max(result.best_bound, root_bound), result.objective);
    // The first root's bound can close the gap of a run its own left open, or
    // prove the point optimal, whatever the gap tolerance.
    const bool proved = result.best_bound >= pruneBound(result.objective);
    if (proved) {
        result.best_bound = result.objective;
    }
    result.gap = computeGap(result.objective, result.best_bound);
    if (left_open && (proved || result.gap < gap_tol_)) {
        result.status = Status::Optimal;
        result.gap_limit_reached = true;
    }
    result.gap_limit_reached = result.gap_limit_reached && !proved;
    if (verbose_ && logged_gap_is_weaker) {
        logClosingLine(result);
    }
    return result;
}

}  // namespace mipx
