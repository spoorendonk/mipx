#pragma once

#include "mipx/presolve.h"
#include "proof_interval.h"

#include <map>
#include <vector>

namespace mipx::presolve_detail {

/// Outward constraints on the original variables, followed only on a replay.
/// For every feasible input point, each row's activity with its exact
/// transformed coefficients lies inside its side interval. The stored
/// coefficient intervals enclose those exact coefficients.
///
/// The working model chooses when and where to attempt an inference.
/// Objective-based fixings, side snaps, parallel merges, coefficient
/// tightening and probing never replace proof sides, bounds or coefficients.
/// If a working reduction removes a term the proof still needs, it stays as a
/// term in the original variable and needs a certified bound at the check.
class PresolveProof {
public:
    struct ReplayResult {
        Real excess = 0.0;
        Index doubleton_changes = 0;
        Index forcing_changes = 0;
        Index aggregator_changes = 0;
    };

    explicit PresolveProof(const LpProblem& problem, Real bound_tolerance = 0.0);
    /// With a positive bound tolerance, replay widens nonfixed input bounds
    /// by that tolerance and input row sides by one ulp. An expired deadline
    /// discards the replay.
    [[nodiscard]] static ReplayResult replay(const LpProblem& problem,
                                             const PresolveOptions& options, Index max_rounds,
                                             Deadline deadline = {}, Real bound_tolerance = 0.0);

    void fold(Index row, Index col);
    void substitute(Index row, Index pivot, Index col);
    /// Row `row` takes `scale` times row `source` added (sparsify, #730).
    void addMultiple(Index row, Index source, Real scale);
    void tightenFromRow(Index row, Index col);
    void tightenAllFromRow(Index row);
    void observeEmptiedRow(Index row, Real lower, Real upper, Real tolerance);
    /// Row `row` implies bounds on `col` that miss the ones kept for it by
    /// `miss` in a row where the column's coefficient is `scale`.
    void observeCrossedBounds(Index row, Index col, Real miss, Real scale);
    [[nodiscard]] Real certifiedExcess() const { return certified_excess_; }

private:
    struct Row {
        ProofInterval sides;
        std::map<Index, ProofInterval> coefficients;
    };

    /// The bounds row `row` implies on `col`, from the other columns' bounds.
    [[nodiscard]] ProofInterval impliedBound(Index row, Index col) const;
    void intersectBound(Index col, ProofInterval implied);

    std::vector<Row> rows_;
    std::vector<ProofInterval> bounds_;
    Real certified_excess_ = 0.0;
};

}  // namespace mipx::presolve_detail
