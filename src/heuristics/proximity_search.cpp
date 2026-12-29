#include "common.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristics.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mipx {

using namespace heuristic_detail;

namespace {

/// Holds the integer columns at their values in `point` and lets `lp`, which
/// has the model's objective and no cutoff row, choose the others. Leaves `lp`
/// as it came but for its basis.
LpResult refineContinuous(const LpProblem& problem, DualSimplexSolver& lp,
                          std::vector<Real>& point) {
    struct SavedBound {
        Index col;
        Real lower;
        Real upper;
    };
    std::vector<SavedBound> saved;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (isIntegerVar(problem.col_type[j])) {
            SavedBound bound{j, -kInf, kInf};
            lp.getColBounds(j, bound.lower, bound.upper);
            saved.push_back(bound);
            lp.setColBounds(j, point[j], point[j]);
        }
    }
    const auto result = lp.solve();
    if (result.status == Status::Optimal) {
        const auto values = lp.getPrimalValues();
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (!isIntegerVar(problem.col_type[j])) {
                point[j] = values[j];
            }
        }
    }
    for (const auto& bound : saved) {
        lp.setColBounds(bound.col, bound.lower, bound.upper);
    }
    return result;
}

}  // namespace

std::optional<HeuristicSolution> ProximitySearchHeuristic::run(
    [[maybe_unused]] const LpProblem& problem, [[maybe_unused]] DualSimplexSolver& lp,
    [[maybe_unused]] std::span<const Real> primals, [[maybe_unused]] Real incumbent) {
    // Proximity search requires an incumbent solution.
    return std::nullopt;
}

std::optional<HeuristicSolution> ProximitySearchHeuristic::run(
    const LpProblem& problem, DualSimplexSolver& lp, [[maybe_unused]] std::span<const Real> primals,
    Real incumbent, std::span<const Real> incumbent_values) {
    last_executed_solve_ = false;
    last_lp_iterations_ = 0;
    last_work_units_ = 0.0;

    const Index n = problem.num_cols;
    if (!std::isfinite(incumbent) || static_cast<Index>(incumbent_values.size()) != n) {
        return std::nullopt;
    }

    // Collect binary variables for the Hamming-distance objective.
    std::vector<Index> bin_cols;
    bin_cols.reserve(n);
    for (Index j = 0; j < n; ++j) {
        if (isBinaryColumn(problem, j)) {
            bin_cols.push_back(j);
        }
    }
    if (static_cast<Int>(bin_cols.size()) < min_binary_vars_) {
        return std::nullopt;
    }

    // LP-based proximity rounding: replace the objective with the Hamming
    // distance to the incumbent and add a cutoff row on the original
    // objective, then solve one iteration-capped LP and round. Fischetti &
    // Monaci solve this model as a sub-MIP and recenter; the header lists
    // where this departs from them.
    // min sum_{j binary} |x_j - x*_j|
    //   = sum_{j: x*_j=1} (1 - x_j) + sum_{j: x*_j=0} x_j
    //   = sum_{j: x*_j=1} (-x_j) + sum_{j: x*_j=0} (x_j) + constant

    const Int previous_iter_limit = lp.getIterationLimit();
    const auto saved_basis = lp.getBasis();
    const std::vector<Real> original_obj(problem.obj.begin(), problem.obj.end());

    // Build Hamming distance objective. The LP keeps the model's sense, so on
    // a maximization the distance is negated to still be minimized.
    const bool maximize = problem.sense == Sense::Maximize;
    std::vector<Real> prox_obj(n, 0.0);
    for (Index j : bin_cols) {
        const bool inc_one = incumbent_values[j] >= 0.5;
        prox_obj[j] = (inc_one ? -1.0 : 1.0) * (maximize ? -1.0 : 1.0);
    }

    // Add cutoff constraint: c^T x <= incumbent - epsilon when minimizing,
    // c^T x >= incumbent + epsilon when maximizing.
    std::vector<Index> cutoff_cols;
    std::vector<Real> cutoff_vals;
    cutoff_cols.reserve(n);
    cutoff_vals.reserve(n);
    for (Index j = 0; j < n; ++j) {
        if (std::abs(problem.obj[j]) > 1e-15) {
            cutoff_cols.push_back(j);
            cutoff_vals.push_back(problem.obj[j]);
        }
    }

    const Index added_row = lp.numRows();
    std::vector<Index> starts = {0, static_cast<Index>(cutoff_cols.size())};
    std::vector<Real> lower = {-kInf};
    std::vector<Real> upper = {kInf};
    if (maximize) {
        lower[0] = incumbent + kObjectiveTol - problem.obj_offset;
    } else {
        upper[0] = incumbent - kObjectiveTol - problem.obj_offset;
    }
    lp.addRows(starts, cutoff_cols, cutoff_vals, lower, upper);

    lp.setObjective(prox_obj);
    lp.setIterationLimit(subproblem_iter_limit_);
    auto result = lp.solve();
    last_executed_solve_ = true;
    last_lp_iterations_ = result.iterations;
    last_work_units_ = result.work_units;

    std::vector<Real> candidate;
    if (result.status == Status::Optimal) {
        candidate = lp.getPrimalValues();
    }

    // Take the cutoff row and the distance out again.
    const std::vector<Index> remove_rows = {added_row};
    lp.removeRows(remove_rows);
    lp.setObjective(original_obj);
    lp.setBasis(saved_basis);

    std::optional<HeuristicSolution> best;
    if (!candidate.empty()) {
        bool integer_feasible = true;
        bool any_continuous = false;
        for (Index j = 0; j < n; ++j) {
            if (!isIntegerVar(problem.col_type[j])) {
                any_continuous = true;
            } else if (!isIntegral(candidate[j], kFeasTol)) {
                integer_feasible = false;
            }
        }

        // Judge the rounded point even where the LP's is integral within
        // kFeasTol: the LP meets the cutoff row at the least distance, so off
        // an optimal incumbent it moves a costly column by just what buys
        // kObjectiveTol, a gain that rounding takes back.
        if (integer_feasible || enable_rounding_repair_) {
            bool moved = false;
            for (Index j = 0; j < n; ++j) {
                if (!isIntegerVar(problem.col_type[j])) {
                    continue;
                }
                Real lb = -kInf;
                Real ub = kInf;
                lp.getColBounds(j, lb, ub);
                Real rounded = std::round(candidate[j]);
                if (lb != -kInf) {
                    rounded = std::max(rounded, lb);
                }
                if (ub != kInf) {
                    rounded = std::min(rounded, ub);
                }
                moved = moved || rounded != candidate[j];
                candidate[j] = rounded;
            }
            bool solved = true;
            if (moved && any_continuous) {
                // A continuous column may rest on what rounding took away, as
                // beside a big-M, by more than a row's tolerance or less:
                // solve for the continuous columns again.
                const auto refined = refineContinuous(problem, lp, candidate);
                last_lp_iterations_ += refined.iterations;
                last_work_units_ += refined.work_units;
                solved = refined.status == Status::Optimal;
                lp.setBasis(saved_basis);
            }
            if (solved && isRowFeasible(problem, candidate)) {
                const Real candidate_obj = computeObjective(problem, candidate);
                if (betterObjective(problem.sense, candidate_obj, incumbent)) {
                    best = HeuristicSolution{std::move(candidate), candidate_obj};
                }
            }
        }
    }

    lp.setIterationLimit(previous_iter_limit);
    return best;
}

}  // namespace mipx
