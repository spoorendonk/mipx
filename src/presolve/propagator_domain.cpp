// The clique table's domain, mipx's own, and prepareCliqueTable and
// finaliseCliqueTable, translated from HiGHS 1.16's prepareProbing and
// finaliseProbing (highs/presolve/HPresolveProbingUtil.cpp), shared by the
// enumeration and probing passes. HiGHS's licence is in enumeration.h.

#include "propagator_domain.h"

#include "mipx/lp_problem.h"

namespace mipx {

void PropagatorDomain::propagate(std::vector<Index>& changed) {
    // With the clique ranges recorded (probing), the table's implications
    // of the binaries fixed since mark() come before the rows, and those of
    // the binaries they fix in turn: HiGHS's changeBound applies them at
    // once, so a binary that both the table and a row would fix is the
    // table's (Reason::cliqueTable), which probing leaves out of its
    // implications. The fixpoint is the same either way. The implications of
    // a binary a row fixes wait for the rows' fixpoint (HiGHS applies them
    // inside the sweep).
    if (infeasible_ || (record_ranges_ && !addImplications(changed, true))) {
        return;
    }
    while (sweepRows()) {
        const std::size_t end = dp_.numChanges();
        if (!addImplications(changed, record_ranges_)) {
            return;
        }
        // Propagate again only if the implications changed a bound.
        if (dp_.numChanges() == end) {
            return;
        }
    }
}

bool PropagatorDomain::sweepRows() {
    // Past the first fixpoint every bound change queues its rows, so with
    // none queued there is nothing to propagate. The propagator would sweep
    // every row instead (#736: thousands of sweeps per call on ex10, one per
    // clique added); HiGHS's propagate visits only the rows its changes
    // marked.
    if (at_fixpoint_ && !dp_.hasQueuedRows()) {
        return true;
    }
    // DomainPropagator::propagate()'s own budget, with the visits it spends
    // counted. It is spent in chunks, with the deadline polled between them:
    // a quiet row's visit costs less than a clock read (#722). The queue
    // carries over, so the chunks visit the rows one call would.
    constexpr Int kVisitsPerPoll = 1000;
    Int left = row_budget_;
    while (left > 0) {
        if (pastDeadline()) {
            return true;
        }
        const Int chunk = std::min(left, kVisitsPerPoll);
        Int chunk_left = chunk;
        const bool feasible = dp_.propagateWithRowBudget(chunk_left);
        left -= chunk - chunk_left;
        row_visits_ += static_cast<std::uint64_t>(chunk - chunk_left);
        if (!feasible) {
            infeasible_ = true;
            return false;
        }
        at_fixpoint_ = true;
        if (!dp_.hasQueuedRows()) {
            return true;
        }
    }
    return true;
}

bool PropagatorDomain::addImplications(std::vector<Index>& changed, bool transitive) {
    const std::size_t end = dp_.numChanges();
    std::size_t i = mark_;
    for (; i < (transitive ? dp_.numChanges() : end) && !infeasible_; ++i) {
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
    mark_ = i;
    return !infeasible_;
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
                         CliqueExtraction extraction, bool merge_cliques, TableReductions& out,
                         std::int64_t max_lifted) {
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
        table.runCliqueMerging(
            domain, problem.matrix.numNonzeros(), [&domain] { return domain.pastDeadline(); },
            max_lifted);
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
