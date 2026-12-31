#pragma once

// What several of MipSolver's source files share. Not for other files.

#include "../heuristics/common.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mipx {

// The log's names and lines (mip_log.cpp).
void logPropagationSchedule(Logger& log, const char* phase, const PropagationScheduleStats& stats);
const char* rootPolicyName(RootLpPolicy p);
const char* cutEffortName(CutEffortMode mode);
const char* parallelModeName(ParallelMode mode);
const char* searchProfileName(SearchProfile profile);
const char* nodePolicyName(NodePolicy policy);
const char* exactRefinementModeName(ExactRefinementMode mode);
void logSetRows(Logger& log, const LpProblem& problem);
void logSymmetryDetection(Logger& log, const LpProblem& problem);

// Gives the next solve of `lp` `seconds` at most; negative means no limit.
inline void setLpTimeLimit(DualSimplexSolver& lp, double seconds) {
    auto opts = lp.getOptions();
    opts.max_solve_seconds = seconds;
    lp.setOptions(opts);
}

// Every later solve of `lp` stops by `deadline` (#351): the tree's node,
// re-solve, branching and heuristic LPs share the MIP's time left.
inline void setLpDeadline(DualSimplexSolver& lp, Deadline deadline) {
    auto opts = lp.getOptions();
    opts.deadline = deadline;
    lp.setOptions(opts);
}

inline void setLpPricingOptions(DualSimplexSolver& lp, const DualSimplexOptions& lp_options,
                                std::optional<bool> retain_dse) {
    auto opts = lp_options;
    // Unless setDualRetainDseWeights was called, the options' own value: an
    // LP's defaults keep the weights (#666), the search's, mip(), do not.
    opts.retain_dse_weights = retain_dse.value_or(lp_options.retain_dse_weights);
    lp.setOptions(opts);
}

inline void appendCertificateRow(LpProblem& model, std::span<const Index> indices,
                                 std::span<const Real> values, Real lower, Real upper) {
    model.matrix.addRow(indices, values);
    model.row_lower.push_back(lower);
    model.row_upper.push_back(upper);
    model.row_names.emplace_back();
    model.num_rows = model.matrix.numRows();
}

inline NodePolicy selectSearchPolicy(SearchProfile profile, Int stagnation_nodes) {
    switch (profile) {
        case SearchProfile::Stable:
            return NodePolicy::BestFirst;
        case SearchProfile::Aggressive:
            if (stagnation_nodes >= 24) {
                return NodePolicy::DepthBiased;
            }
            return NodePolicy::BestEstimate;
        case SearchProfile::Default:
        default:
            if (stagnation_nodes >= 64) {
                return NodePolicy::DepthBiased;
            }
            if (stagnation_nodes >= 20) {
                return NodePolicy::BestEstimate;
            }
            return NodePolicy::BestFirst;
    }
}

inline Int computeStrongBranchBudget(SearchProfile profile, Int node_depth, Int stagnation_nodes,
                                     Int restart_stagnation_nodes) {
    Int strong_budget = 8;
    switch (profile) {
        case SearchProfile::Stable:
            strong_budget = 4;
            break;
        case SearchProfile::Default:
            strong_budget = 8;
            break;
        case SearchProfile::Aggressive:
            strong_budget = 12;
            break;
    }
    if (node_depth >= 8) {
        strong_budget -= 2;
    }
    if (stagnation_nodes >= restart_stagnation_nodes / 2) {
        strong_budget += (profile == SearchProfile::Aggressive) ? 4 : 2;
    }
    return std::clamp<Int>(strong_budget, 4, 24);
}

inline uint64_t workUnitTicks(double work_units) {
    if (!std::isfinite(work_units) || work_units <= 0.0) {
        return 0;
    }
    return static_cast<uint64_t>(std::llround(work_units * 1e6));
}

/// The LP's objective cutoff for one scope; none outside it.
class ScopedObjectiveCutoff {
public:
    ScopedObjectiveCutoff(DualSimplexSolver& lp, std::optional<Real> cutoff) : lp_(lp) {
        lp_.setObjectiveCutoff(cutoff);
    }
    ~ScopedObjectiveCutoff() { lp_.setObjectiveCutoff(std::nullopt); }
    ScopedObjectiveCutoff(const ScopedObjectiveCutoff&) = delete;
    ScopedObjectiveCutoff& operator=(const ScopedObjectiveCutoff&) = delete;

private:
    DualSimplexSolver& lp_;
};

struct SosSplit {
    std::span<const Index> left_excluded;
    std::span<const Index> right_excluded;
};

inline std::optional<SosSplit> selectNativeSosSplit(const LpProblem& problem,
                                                    std::span<const Real> values) {
    const auto choose = [&](const auto& sets, bool overlap) -> std::optional<SosSplit> {
        std::optional<SosSplit> split;
        std::size_t widest_span = overlap ? 1 : 0;
        // Prefer clear LP activity. A tiny second member can still need a branch.
        for (Real tolerance : {1e-7, 0.0}) {
            for (const auto& members : sets) {
                const auto [first, last] = sos2Support(problem, members, values, tolerance);
                const std::size_t span = last - first;
                if (span > widest_span) {
                    widest_span = span;
                    const std::size_t position = first + (overlap ? span / 2 : (span + 1) / 2);
                    const std::span ordered(members);
                    const std::size_t left_start = overlap ? position + 1 : position;
                    split = SosSplit{ordered.subspan(left_start), ordered.first(position)};
                }
            }
            if (split) {
                return split;
            }
        }
        return std::nullopt;
    };
    if (const auto split = choose(problem.native_sos2, true)) {
        return split;
    }
    return choose(problem.native_sos1, false);
}

inline bool normalizeSosFixedZeros(const LpProblem& problem, std::span<const Real> lower,
                                   std::span<const Real> upper, std::span<Real> values) {
    bool changed = false;
    for (const auto* sets : {&problem.native_sos2, &problem.native_sos1}) {
        for (const auto& members : *sets) {
            for (Index j : members) {
                if (lower[j] == 0.0 && upper[j] == 0.0 && values[j] != 0.0 &&
                    std::abs(values[j]) <= heuristic_detail::kFeasTol) {
                    values[j] = 0.0;
                    changed = true;
                }
            }
        }
    }
    return changed;
}

inline Sos2PropagationStats propagateSos2(const LpProblem& problem, std::span<Real> lower,
                                          std::span<Real> upper,
                                          std::vector<Index>* tightened = nullptr) {
    Sos2PropagationStats stats;
    for (const auto& members : problem.native_sos2) {
        auto first = members.size();
        auto last = first;
        stats.member_visits += members.size();
        for (std::size_t p = 0; p < members.size(); ++p) {
            const Index j = members[p];
            // These are bounds, not an LP point. A tiny positive lower bound
            // (or negative upper bound) still rules out an exact zero.
            if (lower[j] > 0.0 || upper[j] < 0.0) {
                first = std::min(first, p);
                last = p;
            }
        }
        if (first == members.size()) {
            continue;
        }
        if (last - first > 1) {
            ++stats.prunes;
            break;
        }
        if (first == last) {
            first = first > 0 ? first - 1 : 0;
            last = std::min(last + 1, members.size() - 1);
        }
        const auto fixZero = [&](std::span<const Index> excluded) {
            stats.member_visits += excluded.size();
            for (Index j : excluded) {
                if (lower[j] == 0.0 && upper[j] == 0.0) {
                    continue;
                }
                lower[j] = upper[j] = 0.0;
                ++stats.fixings;
                if (tightened != nullptr) {
                    tightened->push_back(j);
                }
            }
        };
        const std::span ordered(members);
        fixZero(ordered.first(first));
        fixZero(ordered.subspan(last + 1));
    }
    // Zero fixings leave every set's forced nonzero members unchanged.
    // Thus the union of these fixings is already the SOS-only fixpoint,
    // even when columns occur in several sets.
    return stats;
}

inline void addSos2PropagationStats(Sos2PropagationStats& total,
                                    const Sos2PropagationStats& delta) {
    total.fixings += delta.fixings;
    total.member_visits += delta.member_visits;
    total.prunes += delta.prunes;
}

// Work units per unit of ProbingStats::work, about the seconds it takes.
inline constexpr double kProbingWorkUnit = 1e-8;

// The cutoff ObjectivePropagator takes, on a lattice of its own, as
// objective_lattice_ also changes how the tree prunes and can be turned off.
inline Real probingCutoff(const ObjectiveLattice& lattice, Real incumbent) {
    return lattice.detected() ? lattice.pruneBound(incumbent) + ObjectivePropagator::kPruneTol
                              : incumbent;
}

}  // namespace mipx
