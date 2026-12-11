// The clique table's domain and HiGHS 1.16's prepareProbing and
// finaliseProbing (highs/presolve/HPresolveProbingUtil.cpp), shared by the
// enumeration and probing passes. HiGHS's licence is in enumeration.h.

#include "propagator_domain.h"

#include "mipx/lp_problem.h"

namespace mipx {

void PropagatorDomain::propagate(std::vector<Index>& changed) {
    while (!infeasible_) {
        // Past the first fixpoint every bound change queues its rows, so
        // with none queued there is nothing to propagate. The propagator
        // would sweep every row instead (#736: thousands of sweeps per call
        // on ex10, one per clique added); HiGHS's propagate visits only the
        // rows its changes marked.
        if (!at_fixpoint_ || dp_.hasQueuedRows()) {
            // DomainPropagator::propagate()'s own budget, with the visits it
            // spends counted.
            Int left = row_budget_;
            const bool feasible = dp_.propagateWithRowBudget(left);
            row_visits_ += static_cast<std::uint64_t>(row_budget_ - left);
            if (!feasible) {
                infeasible_ = true;
                return;
            }
            at_fixpoint_ = true;
        }
        const std::size_t end = dp_.numChanges();
        for (std::size_t i = mark_; i < end && !infeasible_; ++i) {
            const Index col = dp_.changedColumn(i);
            changed.push_back(col);
            const Real lo = dp_.getLower(col);
            if (table_ != nullptr && lo == dp_.getUpper(col) && (lo == 0.0 || lo == 1.0)) {
                const std::size_t begin = dp_.numChanges();
                table_->addImplications(*this, col, static_cast<Index>(lo));
                if (record_ranges_ && dp_.numChanges() != begin) {
                    clique_ranges_.push_back({begin, dp_.numChanges(), col});
                }
            }
        }
        mark_ = end;
        // Propagate again only if the implications changed a bound.
        if (dp_.numChanges() == end) {
            return;
        }
    }
}

bool prepareCliqueTable(PropagatorDomain& domain, PresolveCliqueTable& table,
                        const LpProblem& problem, CliqueExtraction extraction) {
    if (!domain.propagate()) {
        return false;
    }
    if (extraction == CliqueExtraction::kAllRows) {
        // HiGHS's prepareProbing on its first call: the formulation's
        // cliques, then propagation of what they fixed.
        table.extractCliques(domain, problem);
        if (domain.infeasible() || !domain.propagate()) {
            return false;
        }
    }
    // HiGHS's prepareProbing ends with cleanupFixed.
    table.cleanupFixed(domain);
    return !domain.infeasible() && domain.propagate();
}

void finaliseCliqueTable(PropagatorDomain& domain, const DomainPropagator& dp,
                         PresolveCliqueTable& table, const LpProblem& problem,
                         CliqueExtraction extraction, bool merge_cliques, TableReductions& out) {
    // HiGHS's finaliseProbing and the start of
    // applyConflictGraphSubstitutions: after a later call's set packing rows
    // are read in, the cliques are merged (#741), a fixing of one column of
    // a substitution fixes the other, and a substitution of a fixed column is
    // dropped, the fixing kept.
    table.cleanupFixed(domain);
    if (!domain.infeasible() && extraction == CliqueExtraction::kSetPacking) {
        table.extractCliques(domain, problem, false);
    }
    if (!domain.infeasible() && merge_cliques) {
        table.runCliqueMerging(domain, problem.matrix.numNonzeros());
        out.deleted_rows = std::move(table.getDeletedRows());
        table.getDeletedRows().clear();
        for (const auto& [row, v] : table.getCliqueExtensions()) {
            out.lifted.push_back({row, v.col, v.val == 0});
        }
        table.getCliqueExtensions().clear();
    }
    if (!domain.infeasible()) {
        table.fixSubstitutedCols(domain);
    }
    if (domain.infeasible() || !domain.propagate()) {
        out.infeasible = true;
        return;
    }
    const auto n = static_cast<std::size_t>(problem.num_cols);
    for (std::size_t j = 0; j < n; ++j) {
        out.lower[j] = dp.getLower(static_cast<Index>(j));
        out.upper[j] = dp.getUpper(static_cast<Index>(j));
    }
    for (const auto& s : table.getSubstitutions()) {
        if (dp.getLower(s.substcol) == dp.getUpper(s.substcol)) {
            continue;
        }
        out.substitutions.push_back({s.substcol, s.replace.col, s.replace.val == 0});
    }
    table.clearSubstitutions();
}

}  // namespace mipx
