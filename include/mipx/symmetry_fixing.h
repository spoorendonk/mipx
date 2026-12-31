#pragma once

#include "mipx/core.h"

#include <cstdint>

namespace mipx {

struct LpProblem;

/// Limits of fixBySymmetry(). They count work, not wall clock, so what it fixes
/// does not depend on the machine's load.
struct SymmetryFixingOptions {
    /// Steps of symmetry detection and of propagation, summed over the rounds.
    std::uint64_t work_limit = 100'000'000;
    /// The same for one round. The detection stops at half of it, and so does
    /// each later step before the fixings at half of what is left then, so that
    /// some remains to use what they found. A round that stops at any of these
    /// is the last.
    // Chosen in #1155 by the columns fixed and the time alone, on the 159 of
    // 479 models that the rule changes or that take it over 0.05 s.
    std::uint64_t round_work_limit = 20'000'000;
    /// Another round runs only after one that fixed at least this share of the
    /// integer columns.
    Real min_round_share = 0.005;
};

/// What fixBySymmetry() did.
struct SymmetryFixingResult {
    /// The model has no feasible point.
    bool infeasible = false;
    bool work_limit_reached = false;
    /// Detections that found an orbit.
    Int rounds = 0;
    /// Orbits whose first column was tried at one and at zero.
    Index orbits = 0;
    /// Integer columns it fixed.
    Index columns_fixed = 0;
    /// Propagations that the work limit stopped with rows left to visit.
    Int propagations_cut_short = 0;
    std::uint64_t work = 0;
};

/// Fix integer columns of a minimization MIP by its symmetry, before its first
/// LP. The fixings can cut off optimal points, but never all of them: if the
/// model has an optimum, the fixed one has an optimum of the same value.
///
/// In an orbit of 0/1 columns, some optimum has its largest value at the
/// orbit's first column, as a symmetry maps any optimum to one that has. So
/// either that column is one, or the whole orbit is zero. Both cases are
/// propagated, and a column that both fix at the same value is fixed; a case
/// that is infeasible leaves the other. The zero case is also dropped when it
/// cannot beat a feasible point of the one case.
///
/// Each round detects the symmetries of the model as the last one left it,
/// with only the fixings added, so its argument starts afresh from a model
/// that still has an optimum. The same holds for any symmetry handling that
/// detects on the fixed model. One round takes an orbit from each set of
/// generators that move no column of another set: one optimum then has its
/// largest value at the first column of all these orbits.
///
/// A model with SOS sets or indicator rows is left as it is.
SymmetryFixingResult fixBySymmetry(LpProblem& problem, const SymmetryFixingOptions& options = {});

}  // namespace mipx
