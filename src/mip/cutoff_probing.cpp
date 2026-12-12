#include "mipx/cutoff_probing.h"

#include "mipx/domain.h"
#include "mipx/implication_graph.h"
#include "mipx/lp_problem.h"
#include "mipx/objective_propagator.h"

#include <algorithm>
#include <utility>

namespace mipx {

namespace {

constexpr Real kTol = DomainPropagator::kTol;

bool hasSemiColumn(const LpProblem& problem) {
    return std::ranges::any_of(problem.col_type, [](VarType type) {
        return type == VarType::SemiContinuous || type == VarType::SemiInteger;
    });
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
        // A continuous bound is only as exact as the activities behind it, and
        // the root LP gains little from it.
        if (problem.col_type[j] == VarType::Continuous) {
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

}  // namespace mipx
