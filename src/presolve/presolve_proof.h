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
        bool infeasible = false;
        Index doubleton_changes = 0;
        Index forcing_changes = 0;
        Index aggregator_changes = 0;
        Index parallel_integer_col_changes = 0;
    };

    /// With `use_integrality`, every bound of an integer column is rounded
    /// inward with the bound tolerance to spare, and the row sides are widened
    /// by that tolerance.
    explicit PresolveProof(const LpProblem& problem, Real bound_tolerance = 0.0,
                           bool use_integrality = false);
    /// With a positive bound tolerance, replay widens nonfixed input bounds
    /// by that tolerance and input row sides by one ulp. An expired deadline
    /// discards the replay. `infeasible` is set only under `prove_infeasible`,
    /// which uses integrality; `excess` is #709's certificate without it.
    /// `no_substitution` is the replayed run's Presolver::setNoSubstitution.
    [[nodiscard]] static ReplayResult replay(const LpProblem& problem,
                                             const PresolveOptions& options, Index max_rounds,
                                             Deadline deadline = {}, Real bound_tolerance = 0.0,
                                             bool prove_infeasible = false,
                                             const std::vector<uint8_t>& no_substitution = {});

    void fold(Index row, Index col);
    void substitute(Index row, Index pivot, Index col);
    /// Row `row` takes `scale` times row `source` added (sparsify, #730).
    void addMultiple(Index row, Index source, Real scale);
    void tightenFromRow(Index row, Index col);
    void tightenAllFromRow(Index row);
    void observeEmptiedRow(Index row, Real lower, Real upper, Real tolerance);
    /// The working bounds of `col` cross by `miss` in a row where its
    /// coefficient is `scale`. Certified as far as two bounds inferred here
    /// for `col` are disjoint.
    void observeCrossedBounds(Index col, Real miss, Real scale);
    [[nodiscard]] Real certifiedExcess() const { return certified_excess_; }
    /// Whether the enclosures leave `problem`, the one loaded here, no
    /// feasible point: two inferred bounds of a column are disjoint, or leave
    /// it only values mipx takes for infinite (#862), or a row cannot reach
    /// its sides. Propagates the transformed rows and then the
    /// loaded ones, so a miss the replay stopped short of counts too. Past
    /// the deadline it proves nothing more.
    [[nodiscard]] bool provesInfeasible(const LpProblem& problem, const Deadline& deadline);

private:
    struct Row {
        ProofInterval sides;
        std::map<Index, ProofInterval> coefficients;
    };

    /// Moved in to the outermost integers it reaches to within the tolerance,
    /// and past them by off_integer_.
    [[nodiscard]] ProofInterval roundInward(Index col, ProofInterval range) const;
    /// Keep only `implied` of `col`'s bounds, rounded inward on an integer one.
    void intersectBound(Index col, ProofInterval implied);
    [[nodiscard]] bool propagatesToInfeasible(const Deadline& deadline);
    /// Whether no value the integer terms can sum to lies in the row's sides,
    /// by their coefficients' common divisor, also of decimals (0.7 and 7).
    [[nodiscard]] bool missesLattice(Index row) const;

    std::vector<Row> rows_;
    std::vector<ProofInterval> bounds_;
    std::vector<bool> integer_;  ///< Columns whose integrality the proof uses.
    /// How far an integer column's loaded bounds lie from the integers they
    /// stand for, so that one fixed at 1 - 1e-12 keeps that value.
    std::vector<Real> off_integer_;
    Real tolerance_ = 0.0;
    bool sides_crossed_ = false;  ///< A row's loaded sides cross.
    bool tightened_ = false;      ///< A bound moved since this was last cleared.
    bool diverged_ = false;       ///< An inferred bound leaves a column no finite value.
    /// By column, the widest gap between an inferred bound and the one kept.
    std::map<Index, Real> bound_gaps_;
    Real certified_excess_ = 0.0;
};

}  // namespace mipx::presolve_detail
