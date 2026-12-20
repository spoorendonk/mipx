// Translated from HiGHS 1.16: highs/presolve/HPresolveProbing.cpp
// (HPresolve::runProbing, computeProbingScore). HiGHS's licence is in
// enumeration.h. The probe of one binary is in binary_prober.h.

#include "presolve_probing.h"

#include "binary_prober.h"
#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "presolve_clique_table.h"
#include "propagator_domain.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace mipx {

namespace {

// The caps of HiGHS's computeProbingScore.
constexpr std::int64_t kMaxImplicationProduct = 5000;
constexpr std::int64_t kMaxImplicationSum = 100;

// ProbingState::work's units, in entries read.
constexpr std::int64_t kRowVisitWork = 2;
constexpr std::int64_t kCliqueEntryWork = 4;
constexpr std::int64_t kCliqueLookupWork = 32;

std::uint64_t mix64(std::uint64_t x) {
    // splitmix64's finalizer.
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

BinaryProbing probeBinaries(const LpProblem& problem, const Deadline& deadline,
                            PresolveCliqueTable& table, CliqueExtraction extraction,
                            bool merge_cliques, ProbingState& state, std::int64_t max_lifted) {
    BinaryProbing result;
    result.lower = problem.col_lower;
    result.upper = problem.col_upper;
    const auto n = static_cast<std::size_t>(problem.num_cols);
    if (n == 0 || problem.num_rows == 0) {
        return result;
    }
    state.num_probes.resize(n, 0);

    DomainPropagator dp;
    dp.load(problem);
    if (!dp.prepareTimedPropagation(deadline)) {
        result.stopped_at_deadline = true;
        return result;
    }
    PropagatorDomain domain(dp, &table, problem.num_rows, deadline);
    domain.recordCliqueRanges(true);
    if (!prepareCliqueTable(domain, table, problem, extraction)) {
        result.infeasible = true;
        return result;
    }
    BinaryProber prober(problem, dp, domain, table, result);

    // Binaries with many implications on other binaries first.
    std::vector<std::tuple<std::int64_t, std::int64_t, std::uint64_t, Index>> binaries;
    if (!table.isFull()) {
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (!prober.isBinary(j)) {
                continue;
            }
            const auto up = static_cast<std::int64_t>(table.getNumImplications(j, true));
            const auto down = static_cast<std::int64_t>(table.getNumImplications(j, false));
            const std::int64_t product = std::min(kMaxImplicationProduct, up * down) /
                                         (1 + std::int64_t{state.num_probes[j]});
            const std::int64_t sum = std::min(kMaxImplicationSum, up + down);
            binaries.emplace_back(-product, -sum, mix64(static_cast<std::uint64_t>(j)), j);
        }
    }
    if (!binaries.empty()) {
        std::sort(binaries.begin(), binaries.end());

        // HiGHS's probingNumDelCol: each changed column counts once, if
        // fixed when first seen at the base level.
        std::vector<std::uint8_t> seen(n, 0);
        std::size_t num_changed = 0;
        const auto count_fixed = [&] {
            for (; num_changed < dp.numChanges(); ++num_changed) {
                const Index j = dp.changedColumn(num_changed);
                if (seen[static_cast<std::size_t>(j)] == 0) {
                    seen[static_cast<std::size_t>(j)] = 1;
                    if (prober.isFixed(j)) {
                        ++state.num_del_col;
                    }
                }
            }
        };
        count_fixed();

        const auto nnz = static_cast<std::int64_t>(problem.matrix.numNonzeros());
        const Index num_cliques_start = table.numCliques();
        const Index num_del_start = state.num_del_col;
        const auto calc_num_del = [&] {
            return state.num_del_col - num_del_start +
                   static_cast<Index>(result.implied_substitutions.size() +
                                      table.getSubstitutions().size());
        };
        Index num_del = calc_num_del();
        std::int64_t splay_contingent =
            table.numNeighbourhoodQueries() + std::max<std::int64_t>(100000, 10 * nnz);
        std::int64_t num_fail = 0;
        const Index old_num_probed = state.num_probed;
        const Index size = problem.num_rows + problem.num_cols;
        const std::int64_t max_new = std::max<std::int64_t>(1000000, 2 * nnz);
        const auto counted_work = [&] {
            return static_cast<std::int64_t>(dp.entriesVisited()) +
                   kRowVisitWork * static_cast<std::int64_t>(domain.rowVisits()) +
                   kCliqueEntryWork * table.numImplicationEntries() +
                   kCliqueLookupWork * table.numNeighbourhoodQueries();
        };
        const std::int64_t work_offset = state.work - counted_work();

        for (const auto& binary : binaries) {
            const Index i = std::get<3>(binary);
            if (table.getSubstitution(i) != nullptr || !prober.isBinary(i)) {
                continue;
            }
            if (deadline.passed()) {
                result.stopped_at_deadline = true;
                break;
            }
            if (static_cast<double>(state.work) >= state.work_limit) {
                break;
            }
            const bool tighten_limits = state.num_probed - old_num_probed >= 2500;
            const Index threshold = tighten_limits ? std::min<Index>(1000, size / 20)
                                                   : std::max<Index>(1000, size / 20);
            result.early_abort = num_del > threshold;
            if (result.early_abort) {
                break;
            }
            if (table.isFull() || table.numCliques() - num_cliques_start > max_new ||
                prober.numImplications() > max_new) {
                break;
            }
            if (table.numNeighbourhoodQueries() > splay_contingent) {
                break;
            }
            if (state.probing_contingent - state.num_probed < 0) {
                break;
            }

            Index num_bound_changes = 0;
            Index num_new_cliques = -table.numCliques();
            const bool probed = prober.runProbing(i, num_bound_changes);
            state.work = work_offset + counted_work();
            if (!probed) {
                continue;
            }
            state.probing_contingent += num_bound_changes;
            num_new_cliques = std::max<Index>(num_new_cliques + table.numCliques(), 0);
            count_fixed();
            const Index new_num_del = calc_num_del();
            if (new_num_del > num_del) {
                state.probing_contingent += num_del;
                splay_contingent += 100 * std::int64_t{new_num_del + num_del_start};
                splay_contingent += 1000 * std::int64_t{num_new_cliques};
                num_del = new_num_del;
                num_fail = 0;
            } else if (num_new_cliques == 0) {
                splay_contingent -= (tighten_limits ? 250 : 100) * num_fail;
                ++num_fail;
            } else {
                splay_contingent += 1000 * std::int64_t{num_new_cliques};
                num_fail = 0;
            }
            ++state.num_probed;
            ++state.num_probes[static_cast<std::size_t>(i)];
            ++result.probed;
            if (domain.infeasible()) {
                result.infeasible = true;
                return result;
            }
        }
    }

    // A failed probe's vertexInfeasible and the hull bounds are not yet
    // propagated; finaliseCliqueTable's cleanupFixed needs the domain at its
    // fixpoint.
    if (!domain.propagate()) {
        result.infeasible = true;
        return result;
    }
    // One entry per column, its tightest hull bound on each side.
    auto& hulls = result.continuous_hulls;
    std::stable_sort(hulls.begin(), hulls.end(),
                     [](const TableReductions::HullBound& a, const TableReductions::HullBound& b) {
                         return a.col < b.col;
                     });
    std::size_t kept = 0;
    for (const TableReductions::HullBound& hull : hulls) {
        if (kept > 0 && hulls[kept - 1].col == hull.col) {
            hulls[kept - 1].lower = std::max(hulls[kept - 1].lower, hull.lower);
            hulls[kept - 1].upper = std::min(hulls[kept - 1].upper, hull.upper);
        } else {
            hulls[kept++] = hull;
        }
    }
    hulls.resize(kept);
    finaliseCliqueTable(domain, dp, table, problem, extraction, merge_cliques, result, max_lifted);
    if (!result.infeasible) {
        result.row_visits = domain.rowVisits();
        result.stopped_at_deadline = result.stopped_at_deadline || domain.stoppedAtDeadline();
    }
    return result;
}

}  // namespace mipx
