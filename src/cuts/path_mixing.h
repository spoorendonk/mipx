#pragma once

// The path mixing cut, translated from HiGHS 1.16.1's
// highs/mip/HighsPathSeparator.cpp (#761). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <span>
#include <vector>

namespace mipx {

class TransformedLp;

/// The inequality sum vals * z[inds] <= rhs over the columns and slacks of a
/// TransformedLp.
struct PathRow {
    std::vector<Index> inds;
    std::vector<Real> vals;
    Real rhs = 0.0;
};

/// A mixing cut of the valid inequalities `path`, each the one before it plus
/// further rows. Measured from shared bounds (TransformedLp::transform with
/// keep_bounds) row k reads sum_j a_kj z'_j >= b_k, z' >= 0. With
/// 0 <= b_0 < b_1 < ... divided by a delta above them all, f_k = b_k / delta
/// (f_{-1} = 0), and h_kj the fraction of a_kj / delta, the cut up to row k
/// is sum_j c_j z'_j >= f_k, where a continuous column has
/// c_j = max(0, max_k a_kj / delta) and an integer one
/// c_j = sum_k (f_k - f_{k-1}) floor(a_kj / delta)
///     + min(sum_{k: a_kj != 0} (f_k - f_{k-1}), max_k h_kj).
///
/// Takes the first k > 0 whose cut the point violates. True with that cut,
/// over structural columns, in `cut`. `path` is used up. Resets the bounds
/// `trans_lp` measures from.
bool pathMixingCut(TransformedLp& trans_lp, std::span<PathRow> path, PathRow& cut);

}  // namespace mipx
