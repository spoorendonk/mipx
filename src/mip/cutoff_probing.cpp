#include "mipx/cutoff_probing.h"

#include "../heuristics/common.h"
#include "mipx/domain.h"
#include "mipx/implication_graph.h"
#include "mipx/lp_problem.h"
#include "mipx/objective_propagator.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mipx {

namespace {

constexpr Real kTol = DomainPropagator::kTol;

bool hasSemiColumn(const LpProblem& problem) {
    return std::ranges::any_of(problem.col_type, [](VarType type) {
        return type == VarType::SemiContinuous || type == VarType::SemiInteger;
    });
}

/// The upper bound to keep for a continuous column that had `old_upper` and that
/// propagation narrowed to [lower, upper]. The bound is only as exact as the
/// activities behind it, so it gives back the feasibility tolerance. It then goes
/// up to the next whole number, which the objective's lattice needs of a
/// continuous column with a cost, where that is at most 1% of what was gained
/// and of the width that is left. Negate and swap the bounds for a lower one.
Real keptUpper(Real old_upper, Real lower, Real upper) {
    if (upper >= old_upper) {
        return old_upper;
    }
    constexpr Real kRoundingShare = 0.01;
    const Real relaxed = upper + heuristic_detail::kFeasTol * std::max(1.0, std::abs(upper));
    const Real whole = std::ceil(relaxed);
    Real scale = std::min(old_upper - upper, upper - lower);
    if (scale == kInf) {
        scale = std::abs(upper);
    }
    return std::min(old_upper, whole - upper <= kRoundingShare * scale ? whole : relaxed);
}

/// Carries the bounds of the continuous columns through the rows in `queue`, and
/// on through those of each column that moves, as presolve's activity bound
/// tightening does at a restart. The propagator does not: it drops a bound that
/// takes less than 30% of the width. For a measure only, so in plain sums.
class ContinuousBounds {
public:
    ContinuousBounds(const LpProblem& problem, std::vector<Real>& lower, std::vector<Real>& upper)
        : problem_(problem), lower_(lower), upper_(upper), queued_(problem.num_rows, 0) {}

    void queueRow(Index row) {
        if (queued_[row] == 0) {
            queued_[row] = 1;
            queue_.push_back(row);
        }
    }
    void queueRowsOf(Index col) {
        const auto rows = problem_.matrix.col(col).indices;
        work_ += rows.size();
        for (const Index row : rows) {
            queueRow(row);
        }
    }
    /// The matrix entries read so far.
    [[nodiscard]] std::uint64_t work() const { return work_; }
    /// Until no bound moves. False if cut at `work_limit` (0 = none) or the deadline.
    [[nodiscard]] bool propagate(std::uint64_t work_limit, const Deadline& deadline) {
        DeadlinePoll poll(deadline, 10'000);
        std::uint64_t polled = work_;
        if (deadline.passed()) {
            return false;
        }
        std::vector<Index> rows;
        while (!queue_.empty()) {
            rows.clear();
            std::swap(rows, queue_);
            for (const Index row : rows) {
                const auto step = static_cast<long long>(work_ - polled);
                polled = work_;
                if ((work_limit > 0 && work_ >= work_limit) || poll.passed(step)) {
                    return false;
                }
                queued_[row] = 0;
                propagateSide(row, 1.0, problem_.row_upper[row]);
                propagateSide(row, -1.0, -problem_.row_lower[row]);
            }
        }
        return true;
    }

private:
    /// The row times `sign`, <= side.
    void propagateSide(Index i, Real sign, Real side) {
        if (side == kInf) {
            return;
        }
        const auto row = problem_.matrix.row(i);
        work_ += static_cast<std::uint64_t>(row.size());
        const auto least = [&](Index k) {
            const Real a = sign * row.values[k];
            return a == 0.0 ? 0.0 : a * (a > 0.0 ? lower_ : upper_)[row.indices[k]];
        };
        Real activity = 0.0;
        Int infinite = 0;
        for (Index k = 0; k < row.size(); ++k) {
            const Real term = least(k);
            if (term == -kInf) {
                ++infinite;
            } else {
                activity += term;
            }
        }
        if (infinite > 1) {
            return;
        }
        work_ += static_cast<std::uint64_t>(row.size());
        for (Index k = 0; k < row.size(); ++k) {
            const Index j = row.indices[k];
            const Real a = sign * row.values[k];
            const Real term = least(k);
            if (a == 0.0 || problem_.col_type[j] != VarType::Continuous ||
                infinite != (term == -kInf ? 1 : 0)) {
                continue;
            }
            const Real bound = (side - (term == -kInf ? activity : activity - term)) / a;
            tighten(j, a > 0.0, bound);
        }
    }
    void tighten(Index j, bool is_upper, Real bound) {
        if (!std::isfinite(bound)) {
            return;
        }
        // Of the width, or of the bound where the other one is infinite: less
        // could creep on for long. Small, as a step that is dropped before the
        // pass's bounds and taken with them counts for the pass, and in a chain
        // of starts those add up.
        constexpr Real kMinShare = 1e-4;
        Real& old = is_upper ? upper_[j] : lower_[j];
        const Real other = is_upper ? lower_[j] : upper_[j];
        // Not past the other bound: crossed bounds are the pass's to find.
        const Real moved = is_upper ? std::max(bound, other) : std::min(bound, other);
        const Real gain = is_upper ? old - moved : moved - old;
        const Real scale = std::isinf(other) ? std::abs(old) : std::abs(old - other);
        if (std::isinf(old) || gain > std::max(heuristic_detail::kFeasTol, kMinShare * scale)) {
            old = moved;
            queueRowsOf(j);
        }
    }

    const LpProblem& problem_;
    std::vector<Real>& lower_;
    std::vector<Real>& upper_;
    std::vector<Index> queue_;
    std::vector<char> queued_;
    std::uint64_t work_ = 0;
};

/// The big-M of a <= row (`sign` 1) or of a >= row read as one (-1), whose side
/// is `side` as a <= row: see measureBigMShrink().
Real rowBigM(const LpProblem& problem, const SparseVectorView& row, Real sign, Real side,
             std::span<const Real> lower, std::span<const Real> upper) {
    Real largest = 0.0;
    Real activity = 0.0;
    for (Index k = 0; k < row.size(); ++k) {
        const Index j = row.indices[k];
        const Real a = sign * row.values[k];
        if (a != 0.0) {
            activity += a * (a > 0.0 ? upper : lower)[j];
        }
        if (problem.col_type[j] != VarType::Continuous && lower[j] < upper[j]) {
            largest = std::max(largest, std::abs(a));
        }
    }
    return std::min(largest, std::max(activity - side, 0.0));
}

}  // namespace

CutoffProbingStats probeUnderCutoff(const LpProblem& problem, std::span<const Index> candidates,
                                    Real cutoff, std::vector<Real>& lower, std::vector<Real>& upper,
                                    const CutoffProbingConfig& config) {
    CutoffProbingStats stats;
    lower = problem.col_lower;
    upper = problem.col_upper;
    if (hasSemiColumn(problem)) {
        return stats;
    }

    std::vector<Index> binaries;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (isBinaryColumn(problem, j)) {
            binaries.push_back(j);
        }
    }
    ImplicationGraph graph;
    graph.init(problem.num_cols, binaries);
    ObjectivePropagator objective;
    objective.load(problem);

    DomainPropagator dp;
    dp.load(problem);
    dp.setObjectiveCutoff(&objective, cutoff);
    dp.setImplicationGraph(&graph);

    std::uint64_t graph_work = 0;
    const auto stop = [&] {
        stats.work = dp.entriesVisited() + graph_work;
        stats.stopped_at_work_limit = config.work_limit > 0 && stats.work >= config.work_limit;
        stats.stopped_at_deadline = config.deadline.passed();
        return stats.stopped_at_work_limit || stats.stopped_at_deadline;
    };

    // Fix a binary, with the binaries its implications reach (the propagator
    // follows those of the columns it fixes, not of one set from outside), and
    // propagate. False when no better point is left.
    std::vector<std::pair<Index, bool>> reached;
    const auto fix = [&](Index var, bool value) {
        const bool consistent = graph.propagate(var, value, reached);
        reached.emplace_back(var, value);
        for (const auto& [col, val] : reached) {
            graph_work += graph.implications(col, val).size();
        }
        if (!consistent) {
            return false;
        }
        for (const auto& [col, val] : reached) {
            const Real bound = val ? 1.0 : 0.0;
            if (dp.getLower(col) > bound + kTol || dp.getUpper(col) < bound - kTol) {
                return false;
            }
            dp.setBound(col, bound, bound);
        }
        return dp.propagate();
    };

    std::vector<Index> changed;
    std::vector<BinaryImplication> implied;
    // Whether the domain with var fixed to value can hold a better point.
    const auto probe = [&](Index var, bool value) {
        dp.pushCheckpoint();
        const bool feasible = fix(var, value);
        implied.clear();
        if (feasible) {
            dp.collectTightenedColumns(changed);
            for (const Index col : changed) {
                if (col == var || !graph.isBinary(col)) {
                    continue;
                }
                if (dp.getLower(col) > 1.0 - kTol) {
                    implied.push_back({col, true});
                } else if (dp.getUpper(col) < kTol) {
                    implied.push_back({col, false});
                }
            }
        }
        dp.popCheckpoint();
        if (feasible) {
            stats.implications += graph.addImplications(var, value, implied);
            graph_work += graph.implications(var, value).size();
        }
        return feasible;
    };

    stats.infeasible = !dp.propagate();
    for (const Index var : candidates) {
        if (stats.infeasible || stop()) {
            break;
        }
        if (!graph.isBinary(var) || dp.getUpper(var) - dp.getLower(var) < 1.0 - kTol) {
            continue;
        }
        ++stats.variables_probed;
        for (const bool value : {true, false}) {
            if (probe(var, value)) {
                continue;
            }
            ++(value ? stats.infeasible_up : stats.infeasible_down);
            // Outside any checkpoint, so later probes start from it.
            stats.infeasible = !fix(var, !value);
            break;
        }
    }
    stop();
    if (stats.infeasible) {
        return stats;
    }

    for (Index j = 0; j < problem.num_cols; ++j) {
        // The root LP gains little from a continuous bound. A restart can.
        if (problem.col_type[j] == VarType::Continuous) {
            if (config.continuous_bounds) {
                const Real lo = dp.getLower(j);
                const Real up = dp.getUpper(j);
                lower[j] = -keptUpper(-problem.col_lower[j], -up, -lo);
                upper[j] = keptUpper(problem.col_upper[j], lo, up);
            }
            continue;
        }
        lower[j] = std::max(lower[j], dp.getLower(j));
        upper[j] = std::min(upper[j], dp.getUpper(j));
        if (upper[j] - lower[j] < kTol && problem.col_upper[j] - problem.col_lower[j] >= kTol) {
            ++stats.columns_fixed;
        }
    }
    return stats;
}

BigMShrink measureBigMShrink(const LpProblem& problem, std::span<const Real> lower,
                             std::span<const Real> upper, const CutoffProbingConfig& config) {
    BigMShrink result;
    std::vector<Index> narrowed;
    Int finite_columns = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] != VarType::Continuous ||
            (lower[j] <= problem.col_lower[j] && upper[j] >= problem.col_upper[j])) {
            continue;
        }
        narrowed.push_back(j);
        const Real before = problem.col_upper[j] - problem.col_lower[j];
        const Real after = upper[j] - lower[j];
        if (before < kInf) {
            ++finite_columns;
            result.width_share += 1.0 - after / before;
        } else if (after < kInf) {
            ++result.columns_made_finite;
        }
    }
    result.columns_narrowed = static_cast<Int>(narrowed.size());
    if (finite_columns > 0) {
        result.width_share /= finite_columns;
    }
    if (narrowed.empty()) {
        return result;
    }

    // Before: the integer columns as after the pass, the continuous ones by the rows.
    std::vector<Real> old_lower(lower.begin(), lower.end());
    std::vector<Real> old_upper(upper.begin(), upper.end());
    for (const Index j : narrowed) {
        old_lower[j] = problem.col_lower[j];
        old_upper[j] = problem.col_upper[j];
    }
    {
        ContinuousBounds bounds(problem, old_lower, old_upper);
        for (Index i = 0; i < problem.num_rows; ++i) {
            bounds.queueRow(i);
        }
        result.complete = bounds.propagate(config.work_limit, config.deadline);
        result.work += bounds.work();
    }
    // Bounds that the rows give anyway would count for the pass.
    if (!result.complete || (config.work_limit > 0 && result.work >= config.work_limit)) {
        result.complete = false;
        return result;
    }
    // After: from there, with the bounds of the pass.
    std::vector<Real> new_lower = old_lower;
    std::vector<Real> new_upper = old_upper;
    {
        ContinuousBounds bounds(problem, new_lower, new_upper);
        for (const Index j : narrowed) {
            new_lower[j] = std::max(new_lower[j], lower[j]);
            new_upper[j] = std::min(new_upper[j], upper[j]);
            bounds.queueRowsOf(j);
        }
        result.complete = bounds.propagate(
            config.work_limit > 0 ? config.work_limit - result.work : 0, config.deadline);
        result.work += bounds.work();
    }
    if (!result.complete) {
        return result;
    }

    constexpr Real kMinRowShrink = 1e-6;  // Less is rounding.
    for (Index i = 0; i < problem.num_rows; ++i) {
        const bool upper_only = problem.row_lower[i] == -kInf && problem.row_upper[i] < kInf;
        const bool lower_only = problem.row_lower[i] > -kInf && problem.row_upper[i] == kInf;
        if (!upper_only && !lower_only) {
            continue;
        }
        const auto row = problem.matrix.row(i);
        result.work += 2 * static_cast<std::uint64_t>(row.size());
        const Real sign = upper_only ? 1.0 : -1.0;
        const Real side = upper_only ? problem.row_upper[i] : -problem.row_lower[i];
        const Real before = rowBigM(problem, row, sign, side, old_lower, old_upper);
        const Real after = rowBigM(problem, row, sign, side, new_lower, new_upper);
        if (after < (1.0 - kMinRowShrink) * before) {
            ++result.rows;
            result.shrink += 1.0 - after / before;
        }
    }
    if (problem.num_rows > 0) {
        result.shrink /= problem.num_rows;
    }
    return result;
}

}  // namespace mipx
