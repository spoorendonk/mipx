// prepareCliqueTable and finaliseCliqueTable are translated from HiGHS 1.16;
// see propagator_domain.cpp.

#pragma once

#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "presolve_clique_table.h"
#include "table_reductions.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mipx {

struct LpProblem;

/// The DomainPropagator as the clique table's domain, for the presolve
/// passes over the table (enumeration, probing). HiGHS's changeBound adds the
/// clique table's implications of each binary it fixes; here propagate()
/// alternates the propagator's fixpoint with the table's implications of the
/// binaries fixed since mark(), until neither changes a bound (HiGHS reaches
/// the same fixpoint). With the clique ranges recorded, the implications of
/// the binaries fixed since mark() come first and transitively, as in
/// HiGHS; those of a binary a row fixes still wait for the rows' fixpoint.
/// Past its deadline propagate() visits no more rows. The bounds it leaves are
/// valid but may be short of the fixpoint, and an infeasible domain is still a
/// proof.
class PropagatorDomain final : public CliqueDomain {
public:
    /// The trail entries [begin, end) that the table's implications of
    /// fixing column `col` made: HiGHS's Reason::cliqueTable(col, val).
    struct CliqueRange {
        std::size_t begin = 0;
        std::size_t end = 0;
        Index col = -1;
    };

    PropagatorDomain(DomainPropagator& dp, const PresolveCliqueTable* table, Index num_rows,
                     const Deadline& deadline = {})
        : dp_(dp),
          table_(table),
          deadline_(deadline),
          mark_(dp.numChanges()),
          row_budget_(static_cast<Int>(std::min<std::int64_t>(
              std::int64_t{DomainPropagator::kMaxRowRounds} * std::max<Index>(num_rows, 1),
              std::numeric_limits<Int>::max()))) {}

    [[nodiscard]] Real lower(Index col) const override { return dp_.getLower(col); }
    [[nodiscard]] Real upper(Index col) const override { return dp_.getUpper(col); }
    void changeLower(Index col, Real value) override {
        if (value > dp_.getUpper(col) + DomainPropagator::kTol) {
            infeasible_ = true;
            return;
        }
        dp_.setBound(col, value, dp_.getUpper(col));
    }
    void changeUpper(Index col, Real value) override {
        if (value < dp_.getLower(col) - DomainPropagator::kTol) {
            infeasible_ = true;
            return;
        }
        dp_.setBound(col, dp_.getLower(col), value);
    }
    void fixCol(Index col, Real value) override {
        if (dp_.getLower(col) < value) {
            changeLower(col, value);
        }
        if (!infeasible_ && dp_.getUpper(col) > value) {
            changeUpper(col, value);
        }
    }
    [[nodiscard]] bool infeasible() const override { return infeasible_; }
    void markInfeasible() override { infeasible_ = true; }
    void propagate(std::vector<Index>& changed) override;
    /// propagate() without the changed columns; false when infeasible.
    bool propagate() {
        scratch_.clear();
        propagate(scratch_);
        return !infeasible_;
    }
    /// The clique table's implications alone, transitively, of the binaries
    /// fixed since mark(), with no row visited; false when infeasible. The
    /// rows of every column changed stay queued for the next propagate().
    bool propagateImplications() {
        scratch_.clear();
        return !infeasible_ && addImplications(scratch_, true);
    }
    /// Start the changes propagate() reacts to at the trail's end (after a
    /// checkpoint push or pop), and drop the clique ranges past it.
    void mark() {
        mark_ = dp_.numChanges();
        while (!clique_ranges_.empty() && clique_ranges_.back().end > mark_) {
            clique_ranges_.pop_back();
        }
    }
    void clearInfeasible() { infeasible_ = false; }
    /// Whether the deadline has passed, for work that stops short at it, which
    /// stoppedAtDeadline() then reports.
    bool pastDeadline() {
        const bool passed = deadline_.passed();
        stopped_at_deadline_ = stopped_at_deadline_ || passed;
        return passed;
    }
    /// pastDeadline() has been true: a propagate() so far left rows queued or
    /// the merging left cliques.
    [[nodiscard]] bool stoppedAtDeadline() const { return stopped_at_deadline_; }
    /// Row visits of every propagate() so far.
    [[nodiscard]] std::uint64_t rowVisits() const { return row_visits_; }
    /// The trail ranges of the table's implications, in trail order, for
    /// the trail as it stands (mark() after a checkpoint pop drops those
    /// past it). Recorded only after recordCliqueRanges(true).
    [[nodiscard]] const std::vector<CliqueRange>& cliqueRanges() const { return clique_ranges_; }
    void recordCliqueRanges(bool on) {
        record_ranges_ = on;
        clique_ranges_.clear();
    }

private:
    /// The propagator's fixpoint over the queued rows (all of them the first
    /// time), short of it when the row budget or the deadline runs out; false
    /// when infeasible.
    bool sweepRows();
    /// The table's implications of each binary fixed since the last call,
    /// appending each changed column to `changed`: of the changes up to the
    /// trail's end at the call, or with `transitive` also of those the
    /// implications make. False when infeasible.
    bool addImplications(std::vector<Index>& changed, bool transitive);

    DomainPropagator& dp_;
    const PresolveCliqueTable* table_;
    Deadline deadline_;
    std::size_t mark_;
    Int row_budget_;
    std::uint64_t row_visits_ = 0;
    /// The first sweep has started, which queued every row. Rows it left
    /// queued at its budget or deadline wait for the next sweep, unless a
    /// checkpoint pop drops them, which only forgoes their deductions.
    bool at_fixpoint_ = false;
    bool infeasible_ = false;
    bool stopped_at_deadline_ = false;
    bool record_ranges_ = false;
    std::vector<Index> scratch_;
    std::vector<CliqueRange> clique_ranges_;
};

/// HiGHS's prepareProbing after its normaliseCliqueRows, for a pass whose
/// domain has `problem`'s bounds: propagate them; on the first call
/// (kAllRows) extract every row's cliques and propagate what they fixed;
/// cleanupFixed and propagate. False when that proves infeasibility.
bool prepareCliqueTable(PropagatorDomain& domain, PresolveCliqueTable& table,
                        const LpProblem& problem, CliqueExtraction extraction);

/// HiGHS's finaliseProbing and the start of applyConflictGraphSubstitutions:
/// cleanupFixed; on a later call (kSetPacking) the set packing rows read in;
/// with `merge_cliques` (#741) the cliques merged, the deleted rows and lifted
/// entries moved to `out` and cleared from the table, up to the domain's
/// deadline (#878) or until `max_lifted` entries are lifted (#985), which
/// leaves the other cliques and their rows; a fixing of one column of a
/// substitution fixes the other; propagate. Then `out` takes the domain's
/// bounds and the substitutions of unfixed columns, which leave the table.
/// Sets `out.infeasible` instead when a step proves infeasibility.
void finaliseCliqueTable(PropagatorDomain& domain, const DomainPropagator& dp,
                         PresolveCliqueTable& table, const LpProblem& problem,
                         CliqueExtraction extraction, bool merge_cliques, TableReductions& out,
                         std::int64_t max_lifted = std::numeric_limits<std::int64_t>::max());

}  // namespace mipx
