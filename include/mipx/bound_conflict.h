#pragma once

#include "mipx/bound_reasons.h"
#include "mipx/branch_decision.h"
#include "mipx/clique_propagation.h"
#include "mipx/cut_pool.h"
#include "mipx/deadline.h"

namespace mipx {

class DomainPropagator;

struct LearnedBoundConflict {
    // The conjunction of these conditions is forbidden within scope.
    std::vector<BranchDecision> literals;
    std::vector<BranchDecision> removed_literals;
    // Forbidden binary conditions for the implication between two UIPs.
    std::vector<BranchDecision> reconvergence;
    BoundReasonScope scope;
    Int lbd = 0;
};

/// Resolve a contradiction to the first unique condition at the highest
/// participating level. Bounds on continuous columns are resolved further, so
/// every literal is on a discrete column. Local or opaque proofs fall back to
/// path learning.
[[nodiscard]] std::optional<LearnedBoundConflict> analyzeBoundConflict(
    const BoundReasonTrail& trail, bool find_reconvergence = false);

/// Check a recorded contradiction using the global model and only the given
/// branch premises. Reject local rows, cutoff-dependent reasons and opaque inputs.
[[nodiscard]] bool checkGlobalBoundContradiction(const LpProblem& model,
                                                 const BoundReasonTrail& trail,
                                                 std::span<const BranchDecision> premises);

/// Allowance shared by propagation and its independent proof checker.
struct BoundProofBudget {
    Int& rows_left;
    const Deadline& deadline;
    bool interrupted = false;

    [[nodiscard]] bool stopped() const { return interrupted || deadline.passed(); }

    [[nodiscard]] bool debitRow() {
        if (rows_left <= 0 || stopped()) {
            interrupted = true;
            return false;
        }
        --rows_left;
        return true;
    }
};

/// Return the branch premises used by a checked global contradiction.
[[nodiscard]] std::optional<std::vector<BranchDecision>> checkedGlobalBoundConflict(
    const LpProblem& model, const BoundReasonTrail& trail, std::span<const BranchDecision> premises,
    BoundProofBudget* budget = nullptr);

/// Check a deduction against the global model without branch premises.
[[nodiscard]] bool checkGlobalBoundDeduction(const LpProblem& model, const BoundReasonTrail& trail,
                                             BoundReasonId id, BoundProofBudget* budget = nullptr);

/// Recheck a reconvergence clause using only the global model and return its
/// binary inequality if the forbidden assignment can be ruled out.
[[nodiscard]] std::optional<Cut> checkedReconvergenceCut(std::span<const BranchDecision> forbidden,
                                                         const LpProblem& global_model);

/// Resolve the bound premises of an independently checked contradiction.
[[nodiscard]] std::optional<LearnedBoundConflict> analyzeBoundConflict(
    const BoundReasonTrail& trail, const BoundReasonSupports& supports, BoundReasonScope scope);

struct BoundConflictInference {
    // An engaged inference without a tightening cuts off the domain.
    std::optional<BoundEndpoint> tightening;
    // Borrowed from the clause. Together these spans are the entailed premises.
    std::span<const BranchDecision> antecedents_before;
    std::span<const BranchDecision> antecedents_after;
    BoundReasonScope scope;
};

/// Check one clause against the current domain. A scheduler may call this
/// after any change to a clause column or to the active cutoff. Returns an
/// integer complement for a unit clause, or a cutoff if all literals hold.
/// Adds the literals it looked at to `literal_checks`, if given.
[[nodiscard]] std::optional<BoundConflictInference> evaluateBoundConflict(
    std::span<const BranchDecision> literals, BoundReasonScope scope, std::span<const Real> lower,
    std::span<const Real> upper, std::span<const VarType> types, Real cutoff = kInf,
    std::uint64_t* literal_checks = nullptr);

/// Bounds that learned clauses and cliques set at a node, in the order they were
/// set. Each keeps the conditions it follows from, which the domain entailed then.
class ClauseBoundTrail {
public:
    struct Entry {
        BoundEndpoint endpoint;
        Real previous;  // The bound it replaced.
        BoundReasonScope scope;
        BoundReasonSource source;
        std::size_t premises_begin;
        std::size_t premises_end;
    };

    void clear() {
        entries_.clear();
        premises_.clear();
    }

    /// Record a tightening inference and the bound it replaces.
    void record(const BoundConflictInference& inference, Real previous) {
        const auto begin = premises_.size();
        for (const auto& part : {inference.antecedents_before, inference.antecedents_after}) {
            premises_.insert(premises_.end(), part.begin(), part.end());
        }
        entries_.push_back({*inference.tightening, previous, inference.scope,
                            BoundReasonSource::LearnedClause, begin, premises_.size()});
    }

    /// Record a bound that a clique of the model sets.
    void record(const CliqueTable& table, const CliquePropagation::Fixing& fixing) {
        const auto begin = premises_.size();
        CliquePropagation::appendPremises(table, fixing, premises_);
        const auto& [col, value, is_upper, level] = fixing.bound;
        entries_.push_back({{.col = col, .is_upper = is_upper, .value = value},
                            fixing.previous,
                            {},
                            BoundReasonSource::Clique,
                            begin,
                            premises_.size()});
    }

    [[nodiscard]] std::span<const Entry> entries() const { return entries_; }
    [[nodiscard]] std::span<const BranchDecision> premises(const Entry& entry) const {
        return std::span(premises_).subspan(entry.premises_begin,
                                            entry.premises_end - entry.premises_begin);
    }

private:
    std::vector<Entry> entries_;
    std::vector<BranchDecision> premises_;
};

/// Give `dp`, which records reasons, the trail's bounds with the premises they
/// follow from. An entry is left out if `dp` has no explanation of a premise.
void explainClauseBounds(const ClauseBoundTrail& clauses, DomainPropagator& dp);

}  // namespace mipx
