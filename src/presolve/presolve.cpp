// Parts of this file are translated from HiGHS 1.16; the rest is mipx's own.
// The translated parts:
//
// - Presolver::dualFixing, its single-equation dual fixing: the lambdas
//   checkColumn, computeActivity, handleSingleEquation and fixCols of
//   HPresolve::dualFixing in highs/presolve/HPresolveDualFixing.cpp.
// - Presolver::aggregateImpliedFreeColumns, its candidate order, pivot choice,
//   fill-in limit and give-up rule: HPresolve::aggregator in
//   highs/presolve/HPresolveAggregator.cpp. How many refusals end a pass is an
//   option here (PresolveOptions::aggregator_fill_refusals), by default HiGHS's
//   3. Its implied-integral test, from
//   HPresolve::isImpliedIntegral in highs/presolve/HPresolveImpliedInts.cpp,
//   and its inequality pivot rows, from HPresolve::isDualImpliedFree,
//   dualImpliedFreeGetRhsAndRowType and the MIP rule for implied row dual
//   bounds in HPresolve::colPresolve (highs/presolve/HPresolve.cpp). The
//   implied-free test and the substitution are mipx's own.
// - Presolver::removeDominatedColumns, the dominated and forcing column tests:
//   HPresolve::detectDominatedCol in highs/presolve/HPresolve.cpp.
// - Presolver::dualFixing, its substitution: substituteCol of
//   HPresolve::dualFixing in highs/presolve/HPresolveDualFixing.cpp (1.16.1).
// - Presolver::strengthenIntegerRows and Presolver::probeSingleEquations:
//   blocks of HPresolve::rowPresolve, the first with strengthenCoefs, in
//   highs/presolve/HPresolve.cpp (1.16.1).
// - Presolver::sparsify: HPresolve::sparsify in
//   highs/presolve/HPresolveSparsify.cpp (1.16.1).
// - Presolver::normaliseCliqueRows: HPresolve::normaliseCliqueRows in
//   highs/presolve/HPresolveProbingUtil.cpp (1.16.1).
//
// HiGHS's licence:
//
// MIT License
//
// Copyright (c) 2026 HiGHS
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "mipx/presolve.h"

#include "../heuristics/common.h"
#include "cdouble.h"
#include "compensated_sum.h"
#include "dependent_equations.h"
#include "dominated_columns.h"
#include "dual_bounds.h"
#include "enumeration.h"
#include "integral_scale.h"
#include "mipx/domain.h"
#include "mipx/solve_clock.h"
#include "parity_system.h"
#include "presolve_clique_table.h"
#include "presolve_matrix.h"
#include "presolve_probing.h"
#include "presolve_proof.h"
#include "set_rows.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace mipx {

struct Presolver::WorkingState : PresolveMatrix {
    WorkingState(const SparseMatrix& matrix, presolve_detail::PresolveProof* ledger)
        : PresolveMatrix(matrix), proof(ledger) {}

    presolve_detail::PresolveProof* const proof;
    /// The enumeration presolve's clique table (#733), made at its first
    /// call and kept across its calls, as HiGHS keeps its presolve clique
    /// table for the presolve run.
    std::unique_ptr<PresolveCliqueTable> clique_table;
    /// HiGHS's cliquesExtracted: the enumeration's first call has normalised
    /// the clique rows and read every row's cliques into the table (#734).
    bool cliques_extracted = false;
    /// A substitution the table found was not applied to the model (#741):
    /// the table's literals then stand for columns the model still has,
    /// and the rows that imply the equation must stay, so from here on no
    /// row the table records as deleted is deleted.
    bool substitution_skipped = false;
    /// The row visits the enumeration's calls may make in all (#736), set
    /// at its first call.
    std::uint64_t enumeration_row_visit_budget = std::numeric_limits<std::uint64_t>::max();
    /// HiGHS's probing members (#726), kept across the probing pass's calls.
    ProbingState probing_state;
};

namespace {

// A finite bound this large (an MPS file's 1e30 for "none") counts as
// infinite where activities are summed: added in, it swallows every smaller
// term, and taking it back out leaves 0 where the rest of the row was (#300).
constexpr Real kHugeBound = 1e20;

// The cost c of a column x_k once x_j, of cost d, is substituted out of an
// equation b x_j + a x_k + ... = t: c - d a / b, taken as (c b - d a) / b
// with the numerator by Kahan's 2x2 determinant, to within 1.5 ulp: the
// cost is within about 3 units of roundoff of the data's, relatively (short
// of underflow), and exactly 0 when that is. Rounded in steps
// (c - d (a / b), c - (d a) / b), a cost the equation's row dual cancels
// exactly kept a rounding residue, 1e-16 times the cost, on a free column:
// the reduced LP was unbounded where the original had an optimum (#598).
// When c b or d a overflows, the cost is c - d (a / b), which d a's
// overflow does not reach; d = 0 leaves c as it is, not rounded through
// c b / b.
inline Real substitutedCost(Real c, Real d, Real a, Real b) {
    if (d == 0.0) {
        return c;
    }
    const Real w = d * a;
    const Real e = std::fma(-d, a, w);  // w - d a, exactly
    const Real f = std::fma(c, b, -w);  // c b - w, rounded once
    const Real cost = (f + e) / b;
    return std::isfinite(cost) ? cost : c - d * (a / b);
}

// The bound an equation a_e x_e + a_k x_k = t puts on x_k through x_e's bound
// v: (t - a_e v) / a_k, as HiGHS 1.16.0's doubletonEq takes it (in
// HighsCDouble), here rounded outward (`lower`: toward -inf) so that it
// never cuts off a point of the row. a_e v is split into its rounded value
// and its error (fma), t - a_e v by TwoSum, so the numerator is exact but
// for the last two roundings; `slack` bounds the first of them generously,
// two ulps the division's and the numerator's own. Taken through
// t / a_e and a_k / a_e instead, as before #668, the rounding of t / a_e
// came out times a_e / a_k: with a_k small against a_e it was the bound's
// whole error, and the substitution had to go through the small
// coefficient. NaN when a_e v or t - a_e v overflows; the caller then writes
// no bound.
//
// v itself is taken as good to 4 of its ulps, not exact: a bound an earlier
// pass derived is a rounded result, and the projection scales its error by
// |a_e / a_k|. #668's seed 90661: activity tightening left
// x0 >= 9999.9999989999978, 3e-13 above the optimum's x0, and through
// a_e / a_k = 1e6 / 49 the exact projection cut the optimum's x1 off by
// 7e-9. The widening applies to the model's own bounds too, as presolve does
// not track which bounds it derived; a fixed x_e then leaves x_k a width of
// about 8 ulps of v times |a_e / a_k| rather than fixed. Four ulps is what the
// sweep's well-posed test moves every bound by, so a well-posed LP keeps its
// optimum under the widening. The price: with x_k at such a bound, postsolve's
// clamp of x_e moves the row by about 1e-15 max(|a_e v|, |t - a_e v|) (the
// widening and the two final ulps), past the absolute
// heuristic_detail::kFeasTol once that nears 1e9
// (tests/data/presolve_misses_row_lp.lp); the CLI then solves again without
// presolve.
inline Real projectedBound(Real t, Real a_e, Real v, Real a_k, bool lower) {
    const Real p = a_e * v;
    const Real pe = std::fma(a_e, v, -p);  // a_e v - p, exactly
    const Real s = t - p;
    const Real bb = s - t;
    const Real se = (t - (s - bb)) + (-p - bb);  // t - p - s, exactly
    const Real numerator = s + (se - pe);
    const Real inf = std::numeric_limits<Real>::infinity();
    const Real v_ulp = std::nextafter(std::abs(v), inf) - std::abs(v);
    const Real slack = 0x1p-100 * (std::abs(p) + std::abs(s)) + 4.0 * std::abs(a_e) * v_ulp;
    const Real dir = lower ? -inf : inf;
    Real q = numerator / a_k;
    const Real widen = std::abs(slack / a_k);
    q = lower ? q - widen : q + widen;
    return std::nextafter(std::nextafter(q, dir), dir);
}

inline void markRowsTouchingCol(const PresolveMatrix& m, Index col,
                                const std::vector<bool>& row_removed,
                                std::vector<uint8_t>& dirty_rows) {
    for (const auto [row, a] : m.col(col)) {
        if (!row_removed[row]) {
            dirty_rows[row] = 1;
        }
    }
}

inline void markColsInRow(const PresolveMatrix& m, Index row, const std::vector<bool>& col_removed,
                          std::vector<uint8_t>& dirty_cols) {
    for (const auto [col, a] : m.row(row)) {
        if (!col_removed[col]) {
            dirty_cols[col] = 1;
        }
    }
}

inline uint64_t coeffBits(Real v) {
    static_assert(sizeof(uint64_t) == sizeof(Real));
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline uint64_t mixHash(uint64_t h, uint64_t x) {
    // SplitMix64-style mix for sparse-pattern hashing.
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return h ^ (x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

inline uint64_t rowPatternHash(const PresolveMatrix& m, Index row,
                               const std::vector<bool>& col_removed) {
    uint64_t h = 1469598103934665603ULL;
    Index active = 0;
    for (const auto [col, a] : m.row(row)) {
        if (col_removed[col]) {
            continue;
        }
        h = mixHash(h, static_cast<uint64_t>(col));
        h = mixHash(h, coeffBits(a));
        ++active;
    }
    return mixHash(h, static_cast<uint64_t>(active));
}

inline uint64_t rowSupportHash(const PresolveMatrix& m, Index row,
                               const std::vector<bool>& col_removed) {
    uint64_t h = 1469598103934665603ULL;
    Index active = 0;
    for (const auto [col, a] : m.row(row)) {
        if (col_removed[col]) {
            continue;
        }
        h = mixHash(h, static_cast<uint64_t>(col));
        ++active;
    }
    return mixHash(h, static_cast<uint64_t>(active));
}

struct HashedRow {
    uint64_t hash;
    Index row;
    auto operator<=>(const HashedRow&) const = default;
};

/// The rows of `rows` still in the model with hash(row), sorted: rows of equal
/// hash are adjacent, in index order. One allocation, where a map of vectors
/// takes two per distinct hash, most of them for a row on its own.
template <typename Hash>
std::vector<HashedRow> sortedRowHashes(const std::vector<Index>& rows,
                                       const std::vector<bool>& row_removed, Hash hash) {
    std::vector<HashedRow> hashed;
    hashed.reserve(rows.size());
    for (Index i : rows) {
        if (!row_removed[i]) {
            hashed.push_back({hash(i), i});
        }
    }
    std::ranges::sort(hashed);
    return hashed;
}

/// The run of equal hashes that starts at `begin` (< hashed.size()).
std::span<const HashedRow> equalHashRun(const std::vector<HashedRow>& hashed, size_t begin) {
    size_t end = begin + 1;
    while (end < hashed.size() && hashed[end].hash == hashed[begin].hash) {
        ++end;
    }
    return std::span(hashed).subspan(begin, end - begin);
}

/// Steps `it` past entries of removed lines and, optionally, stored zeros.
template <typename It>
void skipRemoved(It& it, const It& end, const std::vector<bool>& removed, bool skip_zeros = false) {
    while (it != end && (removed[(*it).index] || (skip_zeros && (*it).value == 0.0))) {
        ++it;
    }
}

bool rowsHaveOppositePattern(const PresolveMatrix& m, Index first, Index second,
                             const std::vector<bool>& col_removed) {
    const auto a = m.row(first);
    const auto b = m.row(second);
    auto i = a.begin();
    auto j = b.begin();
    while (true) {
        skipRemoved(i, a.end(), col_removed, true);
        skipRemoved(j, b.end(), col_removed, true);
        if (i == a.end() || j == b.end()) {
            return i == a.end() && j == b.end();
        }
        const auto [col_i, ai] = *i;
        const auto [col_j, bj] = *j;
        if (col_i != col_j || ai != -bj) {
            return false;
        }
        ++i;
        ++j;
    }
}

inline bool rowsHaveSamePattern(const PresolveMatrix& m, Index r1, Index r2,
                                const std::vector<bool>& col_removed, Real tol) {
    const auto a = m.row(r1);
    const auto b = m.row(r2);
    auto i = a.begin();
    auto j = b.begin();
    while (true) {
        skipRemoved(i, a.end(), col_removed);
        skipRemoved(j, b.end(), col_removed);
        const bool done_i = (i == a.end());
        const bool done_j = (j == b.end());
        if (done_i || done_j) {
            return done_i && done_j;
        }
        const auto [col_i, ai] = *i;
        const auto [col_j, bj] = *j;
        if (col_i != col_j) {
            return false;
        }
        if (std::abs(ai - bj) > tol) {
            return false;
        }
        ++i;
        ++j;
    }
}

inline bool rowsHaveScaledPattern(const PresolveMatrix& m, Index r1, Index r2,
                                  const std::vector<bool>& col_removed, Real tol, Real& scale_out) {
    const auto a = m.row(r1);
    const auto b = m.row(r2);
    auto i = a.begin();
    auto j = b.begin();
    bool have_scale = false;
    Real scale = 0.0;
    while (true) {
        skipRemoved(i, a.end(), col_removed);
        skipRemoved(j, b.end(), col_removed);
        const bool done_i = (i == a.end());
        const bool done_j = (j == b.end());
        if (done_i || done_j) {
            if (done_i && done_j && have_scale) {
                scale_out = scale;
                return true;
            }
            return false;
        }
        const auto [col_i, ai] = *i;
        const auto [col_j, bj] = *j;
        if (col_i != col_j) {
            return false;
        }
        if (std::abs(ai) <= tol && std::abs(bj) <= tol) {
            ++i;
            ++j;
            continue;
        }
        if (std::abs(ai) <= tol || std::abs(bj) <= tol) {
            return false;
        }
        if (!have_scale) {
            scale = bj / ai;
            if (std::abs(scale) <= tol) {
                return false;
            }
            have_scale = true;
        } else {
            const Real expected = scale * ai;
            if (std::abs(expected - bj) >
                tol * (1.0 + std::max(std::abs(expected), std::abs(bj)))) {
                return false;
            }
        }
        ++i;
        ++j;
    }
}

/// The largest |A_r2 x - scale A_r1 x| over the column bounds, for two rows
/// rowsHaveScaledPattern matched at some scale: its tolerance on a coefficient
/// says nothing of the activity, as 7e-9 of x = -3e9 is 21 (#990). The scale,
/// written to scale_out, is the ratio at the column with the most activity:
/// one taken at a column a rounding has touched would put that rounding on the
/// widest one. Differences within a relative 1e-12 are rounding and count 0,
/// as in colsHaveScaledPattern.
Real parallelRowError(const LpProblem& lp, const PresolveMatrix& m, Index r1, Index r2,
                      const std::vector<bool>& col_removed, Real tol, Real& scale_out) {
    constexpr Real kRelTol = 1e-12;
    const auto a = m.row(r1);
    const auto b = m.row(r2);
    const auto forEachPair = [&](auto&& visit) {
        auto i = a.begin();
        auto j = b.begin();
        while (true) {
            skipRemoved(i, a.end(), col_removed);
            skipRemoved(j, b.end(), col_removed);
            if (i == a.end() || j == b.end()) {
                return;
            }
            const auto [col, ai] = *i;
            const Real mag = std::max(std::abs(lp.col_lower[col]), std::abs(lp.col_upper[col]));
            visit(ai, (*j).value, mag < kHugeBound ? mag : std::numeric_limits<Real>::infinity());
            ++i;
            ++j;
        }
    };
    Real widest = 0.0;
    forEachPair([&](Real ai, Real bj, Real mag) {
        if (std::abs(ai) > tol && std::abs(bj) > tol && std::abs(ai) * mag > widest) {
            widest = std::abs(ai) * mag;
            scale_out = bj / ai;
        }
    });
    Real error = 0.0;
    forEachPair([&](Real ai, Real bj, Real mag) {
        const Real expected = scale_out * ai;
        const Real diff = std::abs(expected - bj);
        if (diff > kRelTol * std::max(std::abs(expected), std::abs(bj))) {
            error += diff * mag;
        }
    });
    return error;
}

inline bool rowIntervalSubsumes(Real keep_lb, Real keep_ub, Real rem_lb, Real rem_ub, Real tol) {
    // [keep_lb, keep_ub] subset [rem_lb, rem_ub] => row(rem) redundant.
    bool lb_ok = std::isinf(rem_lb) || keep_lb >= rem_lb - tol;
    bool ub_ok = std::isinf(rem_ub) || keep_ub <= rem_ub + tol;
    return lb_ok && ub_ok;
}

inline void removeActiveColumn(const PresolveMatrix& m, Index col, std::vector<bool>& col_removed,
                               const std::vector<bool>& row_removed,
                               std::vector<Index>& row_active_nnz,
                               std::vector<Index>& col_active_nnz,
                               std::vector<uint8_t>& next_dirty_rows,
                               std::vector<uint8_t>& next_dirty_cols) {
    if (col_removed[col]) {
        return;
    }
    col_removed[col] = true;
    col_active_nnz[col] = 0;
    next_dirty_cols[col] = 1;

    for (const auto [row, a] : m.col(col)) {
        if (row_removed[row]) {
            continue;
        }
        if (row_active_nnz[row] > 0) {
            --row_active_nnz[row];
        }
        next_dirty_rows[row] = 1;
    }
}

inline void removeActiveRow(const PresolveMatrix& m, Index row,
                            const std::vector<bool>& col_removed, std::vector<bool>& row_removed,
                            std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                            std::vector<uint8_t>& next_dirty_rows,
                            std::vector<uint8_t>& next_dirty_cols) {
    if (row_removed[row]) {
        return;
    }
    row_removed[row] = true;
    row_active_nnz[row] = 0;
    next_dirty_rows[row] = 1;

    for (const auto [col, a] : m.row(row)) {
        if (col_removed[col]) {
            continue;
        }
        if (col_active_nnz[col] > 0) {
            --col_active_nnz[col];
        }
        next_dirty_cols[col] = 1;
    }
}

/// Rounding tolerance for an integer column's bound implied by a row through
/// coefficient a. The row holds a * x to within kRowTol, which leaves x free
/// to within kRowTol / |a|, and the division scales the rhs and residual
/// rounding up by the same factor: with a = 1e-7 a rhs error of 1e-15 put a
/// bound 3.5e-8 above an integer, and rounding at 1e-8 moved it a whole unit
/// and emptied the column (#235). Rounding a candidate at this scale before
/// it is compared can only keep more integer points. A row that is dropped
/// afterwards must still hold at the rounded bound to within kRowTol, so it
/// rounds at no more than kRowTol / |a|; a row that stays in the model also
/// gets the propagator's 1e-6, for residuals inexact at that size. Callers add
/// what the row's charges allow (crossingAllowance, #993).
Real integerRoundTol(Real a, bool row_dropped) {
    constexpr Real kRowTol = 1e-8;
    constexpr Real kIntRoundTol = 1e-6;
    return std::max(row_dropped ? kRowTol : kIntRoundTol, kRowTol / std::abs(a));
}

/// Whether a row's sides, off by `move`, are off by too much for a column of
/// coefficient `a` in it. One of two limits is passed:
/// - 5e-8 of the coefficient, half of what the LP lets a row miss by
///   once it has scaled that coefficient to 1. A move of 1e-8 is a whole unit of
///   an integer column with a coefficient of 1e-8, and cut off the optimum
///   (#993); one of 5e-9 next to 0.01 left an infeasible LP (#944).
/// - Half the 1e-8 to which propagation and enumeration read a row, here and in
///   the search. Past that they take the moved side as exact: twelve columns of
///   width 1e-8 left x1 >= 1.00000012, which made x1 2 and not 1 (#944).
bool movesTooFarFor(Real a, Real move) {
    constexpr Real kMaxRelMove = 5e-8;
    constexpr Real kMaxRowMove = 0.5 * DomainPropagator::kTol;
    return std::abs(move) > std::min(kMaxRelMove * std::abs(a), kMaxRowMove);
}

/// Whether `row`'s sides, off by `move` in all, may cut off a value of an
/// integer column of the model. Every column left in the row is held to
/// movesTooFarFor but those it `goes` with. A continuous one hands the move on
/// to the integer columns of its other rows: y <= 0 for y <= 3e-8, with
/// x0 - y <= 0.99999997, made x0 0 and not 1.
/// Each row is looked at alone. Where two rows combine and their coefficients
/// nearly cancel, a move within both limits can still cut the point off.
template <typename Goes>
bool movesRowTooFar(const PresolveMatrix& matrix, const LpProblem& lp,
                    const std::vector<bool>& col_removed, Index row, Real move, const Goes& goes) {
    for (const auto [l, a] : matrix.row(row)) {
        if (a != 0.0 && movesTooFarFor(a, move) && !col_removed[l] &&
            lp.col_lower[l] != lp.col_upper[l] && !goes(l)) {
            return true;
        }
    }
    return false;
}

/// HiGHS's primal feasibility tolerance, which it takes relative to `unit` for
/// how far a row's side may be from a multiple of `unit` and still count as it.
constexpr Real kMultipleRelTol = 1e-7;

/// That tolerance on side / unit, here capped at the same amount in the row's
/// own units, plus the rounding of the side and the quotient. Uncapped, 1000 x0
/// + 1000 x1 <= 999.99995 over binaries was read as x0 + x1 <= 1, whose points
/// miss the row by 5e-5, 50 times the feasibility tolerance (#992).
Real multipleTol(Real side, Real unit) {
    constexpr Real kMaxRowMove = 1e-7;
    constexpr Real kRoundingRel = 4 * std::numeric_limits<Real>::epsilon();
    return std::min(kMultipleRelTol,
                    (kMaxRowMove + kRoundingRel * std::abs(side)) / std::abs(unit));
}

// x_col for a zero-cost singleton slack (#359): the x in [col_lower,
// col_upper] with row_lower <= a x + R <= row_upper, R the row's other terms
// as postsolved. A bound where one fits, so the point stays a vertex, as
// HiGHS's undo picks one; else the row side that fits. A reduced point that
// left R a hair outside the widened sides has no such x: the bound nearest
// the row's range then misses the row by that hair and no more.
Real zeroCostSingletonValue(const PostsolveZeroCostSingleton& op, const std::vector<Real>& full) {
    CompensatedSum rest;
    for (std::size_t k = 0; k < op.row_cols.size(); ++k) {
        rest.add(op.row_coeffs[k] * full[op.row_cols[k]]);
    }
    const Real a = op.coeff;
    // a x in [row_lower - R, row_upper - R], both finite.
    const Real from_lower = -rest.without(op.row_lower) / a;
    const Real from_upper = -rest.without(op.row_upper) / a;
    const Real x_lo = a > 0.0 ? from_lower : from_upper;
    const Real x_hi = a > 0.0 ? from_upper : from_lower;
    const Real l = op.col_lower;
    const Real u = op.col_upper;
    const bool l_finite = std::abs(l) < kHugeBound;
    const bool u_finite = std::abs(u) < kHugeBound;
    if (l_finite && x_hi < l) {
        return l;
    }
    if (u_finite && x_lo > u) {
        return u;
    }
    if (l_finite && x_lo <= l) {
        return l;
    }
    if (u_finite && x_hi >= u) {
        return u;
    }
    return x_lo;  // Inside (l, u): the row at its lower side over a x.
}

// x_col for a forcing column (#383), as HiGHS's ForcingColumn::undo: from
// the other bound, the nearest value in the column's free direction that
// puts every removed row at or past its side, R the row's other terms as
// postsolved. The row the value comes from is then at its side.
Real forcingColValue(const PostsolveForcingCol& op, const std::vector<Real>& full) {
    bool limited = std::abs(op.other_bound) < kHugeBound;
    Real x = op.other_bound;
    for (const auto& row : op.rows) {
        if (std::abs(row.rhs) >= kHugeBound) {
            continue;  // No limit from an infinite side.
        }
        CompensatedSum rest;
        for (std::size_t k = 0; k < row.cols.size(); ++k) {
            rest.add(row.coeffs[k] * full[row.cols[k]]);
        }
        const Real from_row = -rest.without(row.rhs) / row.coeff;
        x = !limited               ? from_row
            : op.at_infinite_upper ? std::max(x, from_row)
                                   : std::min(x, from_row);
        limited = true;
    }
    // No finite limit and no finite other bound: every value holds the rows.
    // A limit is kept whatever its size, as a tiny coefficient may need it.
    return limited ? x : 0.0;
}

// In the order presolve runs them.
constexpr PresolveRuleStat kRuleStats[] = {
    {"fixed_var", &PresolveStats::fixed_var_changes, &PresolveStats::fixed_var_seconds},
    {"singleton_row", &PresolveStats::singleton_row_changes, &PresolveStats::singleton_row_seconds},
    {"singleton_col", &PresolveStats::singleton_col_changes, &PresolveStats::singleton_col_seconds},
    {"free_col_substitution", &PresolveStats::free_col_substitution_changes,
     &PresolveStats::free_col_substitution_seconds},
    {"doubleton_eq", &PresolveStats::doubleton_eq_changes, &PresolveStats::doubleton_eq_seconds},
    {"equation_probing", &PresolveStats::equation_probing_changes,
     &PresolveStats::equation_probing_seconds},
    {"forcing_row", &PresolveStats::forcing_row_changes, &PresolveStats::forcing_row_seconds},
    {"dominated_row", &PresolveStats::dominated_row_changes, &PresolveStats::dominated_row_seconds},
    {"duplicate_row", &PresolveStats::duplicate_row_changes, &PresolveStats::duplicate_row_seconds},
    {"parallel_row", &PresolveStats::parallel_row_changes, &PresolveStats::parallel_row_seconds},
    {"mip_opposing_row", &PresolveStats::mip_opposing_row_changes,
     &PresolveStats::mip_opposing_row_seconds},
    {"parallel_col", &PresolveStats::parallel_col_changes, &PresolveStats::parallel_col_seconds},
    {"parallel_integer_col", &PresolveStats::parallel_integer_col_changes,
     &PresolveStats::parallel_integer_col_seconds},
    {"implied_equation", &PresolveStats::implied_equation_changes,
     &PresolveStats::implied_equation_seconds},
    {"dual_implied_equation", &PresolveStats::dual_implied_equation_changes,
     &PresolveStats::dual_implied_equation_seconds},
    {"activity_bound_tightening", &PresolveStats::activity_bound_tightening_changes,
     &PresolveStats::activity_bound_tightening_seconds},
    {"objective_cutoff", &PresolveStats::objective_cutoff_changes,
     &PresolveStats::objective_cutoff_seconds},
    {"dominated_col", &PresolveStats::dominated_col_changes, &PresolveStats::dominated_col_seconds},
    {"dual_fixing", &PresolveStats::dual_fixing_changes, &PresolveStats::dual_fixing_seconds},
    {"empty_col", &PresolveStats::empty_col_changes, &PresolveStats::empty_col_seconds},
    {"coeff_tightening", &PresolveStats::coeff_tightening_changes,
     &PresolveStats::coeff_tightening_seconds},
    {"integer_row_strengthening", &PresolveStats::integer_row_strengthening_changes,
     &PresolveStats::integer_row_strengthening_seconds},
    {"aggregator", &PresolveStats::aggregator_changes, &PresolveStats::aggregator_seconds},
    {"sparsify", &PresolveStats::sparsify_changes, &PresolveStats::sparsify_seconds},
    {"zero_cost_singleton", &PresolveStats::zero_cost_singleton_changes,
     &PresolveStats::zero_cost_singleton_seconds},
    // HiGHS's col_stuffing also handles cases outside this preferred-endpoint rule.
    {"mip_singleton_stuffing", &PresolveStats::mip_singleton_stuffing_changes,
     &PresolveStats::mip_singleton_stuffing_seconds},
    {"mip_singleton_exchange", &PresolveStats::mip_singleton_exchange_changes,
     &PresolveStats::mip_singleton_exchange_seconds},
    {"parity_fixing", &PresolveStats::parity_fixing_changes, &PresolveStats::parity_fixing_seconds},
    {"pairwise_dominated_col", &PresolveStats::pairwise_dominated_col_changes,
     &PresolveStats::pairwise_dominated_col_seconds},
    {"enumeration", &PresolveStats::enumeration_changes, &PresolveStats::enumeration_seconds},
    {"probing", &PresolveStats::probing_changes, &PresolveStats::probing_seconds},
    // HiGHS's bench calls the rule dependent_equations.
    {"dependent_equations", &PresolveStats::dependent_equation_changes,
     &PresolveStats::dependent_equation_seconds},
    {"implied_bounds_relaxed", &PresolveStats::implied_bounds_relaxed,
     &PresolveStats::implied_bounds_relaxed_seconds},
};

}  // namespace

std::span<const PresolveRuleStat> presolveRuleStats() {
    return kRuleStats;
}

std::string formatPresolveRuleChanges(const PresolveStats& stats) {
    std::string out;
    for (const PresolveRuleStat& rule : kRuleStats) {
        const Index n = stats.*rule.changes;
        if (n == 0) {
            continue;
        }
        if (!out.empty()) {
            out += ' ';
        }
        out += rule.name;
        out += '=';
        out += std::to_string(n);
    }
    return out.empty() ? "none" : out;
}

// =============================================================================
// PostsolveStack
// =============================================================================

void PostsolveStack::push(PostsolveOp op) {
    ops_.push_back(std::move(op));
}

void PostsolveStack::truncate(Index size) {
    ops_.erase(ops_.begin() + size, ops_.end());
}

void PostsolveStack::clear() {
    ops_.clear();
}

std::vector<Real> PostsolveStack::postsolve(const std::vector<Real>& presolved_solution,
                                            const std::vector<Index>& col_mapping,
                                            Index orig_num_cols) const {
    constexpr Real kTol = 1e-8;

    // Start with a full-size solution initialized to zero.
    std::vector<Real> full(orig_num_cols, 0.0);

    // Copy presolved solution values into their original positions.
    for (Index j = 0; j < static_cast<Index>(presolved_solution.size()); ++j) {
        if (j < static_cast<Index>(col_mapping.size())) {
            full[col_mapping[j]] = presolved_solution[j];
        }
    }

    // Apply postsolve operations in reverse order.
    for (auto it = ops_.rbegin(); it != ops_.rend(); ++it) {
        std::visit(
            [&](const auto& op) {
                using T = std::decay_t<decltype(op)>;

                if constexpr (std::is_same_v<T, PostsolveFixVariable>) {
                    full[op.orig_col] = op.value;
                } else if constexpr (std::is_same_v<T, PostsolveSingletonRow>) {
                    // Nothing to do: the row was redundant after bound tightening.
                } else if constexpr (std::is_same_v<T, PostsolveSingletonCol>) {
                    // The variable was substituted out of its single constraint.
                    // We need to compute its value from the constraint.
                    // The constraint is: row_lower <= a * x_col + (rest) <= row_upper.
                    // rest = sum of other variables in the row (already set).
                    // We don't store the other coefficients, so we set the variable
                    // to satisfy the constraint as tightly as possible.
                    //
                    // For a singleton column, x_col only appeared in one row, so
                    // its value is determined by the constraint and bounds.
                    // Set it to be within bounds and satisfy the constraint.
                    //
                    // Since we removed the variable and adjusted the row to account
                    // for it, we need to back-compute. The simplest correct approach:
                    // set it to 0 if feasible, otherwise to the nearest bound.
                    // But actually, the presolver adjusted the row bounds when removing
                    // the column, so the constraint is satisfied by the remaining vars.
                    // We just need to set this variable's value to satisfy its bounds
                    // and any objective contribution.
                    //
                    // For correctness: the value was set based on objective and bounds
                    // during presolve. We'll use the value that was implicitly chosen.
                    // Actually, singleton column removal fixes the variable at a bound.
                    // Let's use the value stored during presolve.
                    // (The presolve sets the var to a specific value and stores it.)
                    // The value is already set by PostsolveFixVariable that accompanies this.
                    // This op mainly records the row/col relationship for reference.
                    // But if we need to compute from scratch:
                    Real val = full[op.orig_col];
                    // Clamp to bounds.
                    val = std::max(val, op.col_lower);
                    val = std::min(val, op.col_upper);
                    full[op.orig_col] = val;
                } else if constexpr (std::is_same_v<T, PostsolveForcingRow>) {
                    for (const auto& fv : op.fixed_vars) {
                        full[fv.orig_col] = fv.value;
                    }
                } else if constexpr (std::is_same_v<T, PostsolveDominatedRow>) {
                    // Nothing to do: the row was redundant.
                } else if constexpr (std::is_same_v<T, PostsolveCoeffTightening>) {
                    // Nothing to do for variable values.
                    // The solution is still valid.
                } else if constexpr (std::is_same_v<T, PostsolveDoubletonEquality>) {
                    const Real denom = op.a_eliminated;
                    if (std::abs(denom) <= kTol) {
                        return;
                    }
                    const Real x_keep = full[op.kept_col];
                    Real x_elim = (op.rhs - op.a_kept * x_keep) / denom;
                    if (!std::isinf(op.eliminated_lower)) {
                        x_elim = std::max(x_elim, op.eliminated_lower);
                    }
                    if (!std::isinf(op.eliminated_upper)) {
                        x_elim = std::min(x_elim, op.eliminated_upper);
                    }
                    full[op.eliminated_col] = x_elim;
                } else if constexpr (std::is_same_v<T, PostsolveParallelCol>) {
                    // y = x_kept + scale * x_removed: pick x_removed within
                    // its bounds that leaves x_kept within its own.
                    const Real y = full[op.kept_col];
                    const Real s = op.scale;
                    Real lo = op.removed_lower;
                    Real hi = op.removed_upper;
                    // Of integer columns, a y that is whole to the solver's
                    // tolerance is split as that whole number, and what it is
                    // off by stays on x_kept, so no row moves. Any other y, an
                    // LP point's, is split as a continuous one.
                    constexpr Real kWholeTol = 1e-6;
                    const bool whole = op.integral && std::abs(y - std::round(y)) <= kWholeTol;
                    const Real split = whole ? std::round(y) : y;
                    // x_kept = y - s * x_removed in [kept_lower, kept_upper].
                    const Real from_upper = (split - op.kept_upper) / s;
                    const Real from_lower = (split - op.kept_lower) / s;
                    if (s > 0.0) {
                        lo = std::max(lo, from_upper);
                        hi = std::min(hi, from_lower);
                    } else {
                        lo = std::max(lo, from_lower);
                        hi = std::min(hi, from_upper);
                    }
                    if (whole) {
                        // The ends are multiples of 1 / |s|: this absorbs the
                        // division's rounding alone.
                        constexpr Real kDivisionTol = 1e-9;
                        lo = std::ceil(lo - kDivisionTol);
                        hi = std::floor(hi + kDivisionTol);
                    }
                    // A finite end, so the point is a vertex where it can be;
                    // rounding may cross lo and hi by a hair, lo then wins.
                    // A huge bound (1e30 from MPS) counts as infinite: at it,
                    // y - s * x loses y to rounding.
                    auto usable = [](Real v) { return std::abs(v) < kHugeBound; };
                    Real x = std::max(std::min(0.0, hi), lo);
                    if (usable(lo)) {
                        x = lo;
                    } else if (usable(hi)) {
                        x = hi;
                    }
                    x = std::max(std::min(x, op.removed_upper), op.removed_lower);
                    full[op.removed_col] = x;
                    full[op.kept_col] = y - s * x;
                } else if constexpr (std::is_same_v<T, PostsolveFreeColSubstitution>) {
                    // The row held at rhs; x_col's bounds were implied, so no clamp.
                    CompensatedSum rest;
                    for (std::size_t k = 0; k < op.row_cols.size(); ++k) {
                        rest.add(op.row_coeffs[k] * full[op.row_cols[k]]);
                    }
                    // rest.without(rhs) is rest - rhs, rounded once.
                    Real x = -rest.without(op.rhs) / op.coeff;
                    // The division scales the sum's rounding up by 1 / |a|,
                    // and a later substitution through x_col would again: two
                    // pivots of 1e-6 left an integer column 2.8e-4 off
                    // (#984). An integral x_col that close to an integer is
                    // that integer, as long as its row barely moves and no
                    // other row it was in by more than a tenth of kFeasTol.
                    constexpr Real kIntRoundTol = 1e-6;
                    constexpr Real kMaxRowMove = 1e-9;
                    constexpr Real kMaxOtherMove = 0.1 * heuristic_detail::kFeasTol;
                    const Real off = std::abs(x - std::round(x));
                    if (op.integral && off <= kIntRoundTol &&
                        std::abs(op.coeff) * off <= kMaxRowMove &&
                        op.other_coeff * off <= kMaxOtherMove) {
                        x = std::round(x);
                    }
                    full[op.orig_col] = x;
                } else if constexpr (std::is_same_v<T, PostsolveZeroCostSingleton>) {
                    full[op.orig_col] = zeroCostSingletonValue(op, full);
                } else if constexpr (std::is_same_v<T, PostsolveForcingCol>) {
                    full[op.orig_col] = forcingColValue(op, full);
                }
            },
            *it);
    }

    return full;
}

// =============================================================================
// Presolver — individual reductions
// =============================================================================

Index Presolver::removeFixedVariables(LpProblem& lp, std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      const std::vector<Index>& dirty_cols,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    MoveScan scan;

    for (Index j : dirty_cols) {
        if (col_removed[j] || isSosMember(j)) {
            continue;
        }
        ++stats_.cols_examined;
        if (boundsCross(lp.col_lower[j], lp.col_upper[j])) {
            columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
            return changes;
        }
        const Real width = lp.col_upper[j] - lp.col_lower[j];
        if (std::abs(width) > kTol) {
            continue;
        }

        // Pinning x_j at its lower bound displaces it by up to `width`, and the
        // loop below moves that displacement into every live row's bounds,
        // scaled by a_kj. A width test against a bare kTol bounds the first
        // perturbation but not the second: x0 in [1, 1 + 8e-9] with a
        // coefficient of 1e3 shifts that row's rhs by 8e-6, enough to turn a
        // row satisfiable only near x0's upper bound into an infeasibility
        // (issue #215). This is the fixed-column twin of the forcing-row
        // defect fixed in #210, and gets the same treatment: bound the
        // displacement the reduction authorizes, folding in the largest
        // coefficient over live rows. The factor is clamped at 1, so this only
        // rejects columns the plain test accepted. An exact point (width 0)
        // always passes.
        //
        // Bounds that crossed by at most kTol are held to it too: they were
        // swapped (absorbCrossing), and the model may need either (#1025).
        //
        // On an equation the shift moves the row's other columns too, by
        // |a_kj / a_kl| of x_j's displacement for a column l of coefficient
        // a_kl: through 0.001 a shift of 5e-9 moves x_l by 5e-6 and can cross
        // its bounds (#669, seed 166355, a width of 5e-15 that activity
        // tightening's outward rounding left on x_j). So there the factor
        // takes the row's smallest other coefficient in too (#599's change
        // 3). An inequality's other columns keep their room to within the
        // side's shift, which its tolerance covers, and are not held to it:
        // #621's LP B fixes y of width 2e-9 next to a coefficient of 1e-6.
        //
        // But an integer column of an inequality moves by whole units, so in a
        // MIP no row may move by a noticeable part of one (movesRowTooFar), with
        // what it has moved by already. Nor may the row's other continuous
        // columns take that on into their rows: 3.7e-9 in an equation with
        // -x6 + 2 x7 was 3.7e-8 in -0.0001 x0 - 10 x6 + 20 x7 <= -2.500098, and
        // the node LP was infeasible (#1082).
        if (width > 0.0) {
            Real amplification = 1.0;
            bool moves_too_far = false;
            for (const auto [row, a] : work_->col(j)) {
                if (row_removed[row] || a == 0.0) {
                    continue;
                }
                Real smallest_other = 1.0;
                if (lp.row_lower[row] == lp.row_upper[row]) {
                    for (const auto [l, a_l] : work_->row(row)) {
                        if (l != j && !col_removed[l] && a_l != 0.0) {
                            smallest_other = std::min(smallest_other, std::abs(a_l));
                        }
                    }
                }
                amplification = std::max(amplification, std::abs(a) / smallest_other);
                if (mip_ && moveCarriesTooFar(lp, col_removed, row_removed, row,
                                              std::abs(a) * width, j, scan)) {
                    moves_too_far = true;
                    break;
                }
            }
            const bool fixes = !moves_too_far && width * amplification <= kTol;
            settleCarries(scan, fixes);
            if (!fixes) {
                continue;
            }
        }

        // Variable is fixed.
        Real value = lp.col_lower[j];
        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.vars_removed;

        // Adjust constraint bounds: for each row containing this variable,
        // subtract the fixed contribution.
        for (const auto [row, a] : work_->col(j)) {
            if (row_removed[row]) {
                continue;
            }
            if (auto* proof = work_->proof) {
                proof->fold(row, j);
            }
            shiftRowSides(lp, row, a * value);
            chargeFixing(row, a * width);
            next_dirty_rows[row] = 1;
        }

        // Adjust objective offset.
        lp.obj_offset += lp.obj[j] * value;
        noteOffset(lp.obj_offset);

        postsolve_stack_.push(PostsolveFixVariable{j, value});
    }

    return changes;
}

Index Presolver::removeSingletonRows(LpProblem& lp, std::vector<bool>& col_removed,
                                     std::vector<bool>& row_removed,
                                     std::vector<Index>& row_active_nnz,
                                     std::vector<Index>& col_active_nnz,
                                     const std::vector<Index>& dirty_rows,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;

        // Fast path from maintained active nonzero counts.
        Index count = row_active_nnz[i];
        Index singleton_col = -1;
        Real singleton_coeff = 0.0;

        if (count == 0) {
            // Empty row: see acceptEmptiedRow.
            if (!acceptEmptiedRow(lp, i)) {
                return changes;
            }
            removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                            next_dirty_rows, next_dirty_cols);
            ++changes;
            ++stats_.rows_removed;
            postsolve_stack_.push(PostsolveDominatedRow{i});
            continue;
        }

        if (count != 1) {
            continue;
        }

        for (const auto [col, a] : work_->row(i)) {
            if (!col_removed[col]) {
                singleton_col = col;
                singleton_coeff = a;
                break;
            }
        }
        if (auto* proof = work_->proof) {
            proof->tightenFromRow(i, singleton_col);
        }

        // Singleton row: row_lower <= a * x_j <= row_upper.
        // This implies bounds on x_j.
        Real new_lb = -kInf;
        Real new_ub = kInf;

        if (singleton_coeff > 0) {
            if (!std::isinf(lp.row_lower[i])) {
                new_lb = lp.row_lower[i] / singleton_coeff;
            }
            if (!std::isinf(lp.row_upper[i])) {
                new_ub = lp.row_upper[i] / singleton_coeff;
            }
        } else {
            // Negative coefficient flips bounds.
            if (!std::isinf(lp.row_upper[i])) {
                new_lb = lp.row_upper[i] / singleton_coeff;
            }
            if (!std::isinf(lp.row_lower[i])) {
                new_ub = lp.row_lower[i] / singleton_coeff;
            }
        }

        // A continuous bound the row implies past the column's opposite bound
        // by no more, in the row's activity, than the rounding of its sides
        // (sideRounding) crosses by that rounding only: the column's
        // own bound meets the row to within it, so it is taken as the row's
        // (#599's change 4). Through a coefficient of 0.01, a side 2e-10 off
        // by the rounding of a fixed column's outward bound crossed by 2e-8
        // and read as infeasible (#669, seed 4343 with dominated columns); a
        // fixing of 1e6 x 1001.001 folded into a side at 1e9 rounds by 2e-8,
        // and through 0.3 crossed by 3e-8 (seed 114125 with single-equation
        // dual fixing). So does one past it by what the columns fixed in the
        // row have moved its activity (crossingAllowance, #846).
        if (lp.col_type[singleton_col] == VarType::Continuous) {
            const Real a_abs = std::abs(singleton_coeff);
            const Real lb = lp.col_lower[singleton_col];
            const Real ub = lp.col_upper[singleton_col];
            const Real allowance = crossingAllowance(i);
            loosenBySideError(i, singleton_coeff, new_lb, new_ub);
            if (new_lb > ub && a_abs * (new_lb - ub) <= allowance) {
                new_lb = ub;
            }
            if (new_ub < lb && a_abs * (lb - new_ub) <= allowance) {
                new_ub = lb;
            }
        }

        // The gap guard below reads the bounds as the row implies them.
        const Real implied_lb = new_lb;
        const Real implied_ub = new_ub;
        if (lp.col_type[singleton_col] != VarType::Continuous) {
            // Plus what the row's earlier changes may have moved it by, as far
            // as crossingAllowance goes (#993).
            const Real round_tol = integerRoundTol(singleton_coeff, true) +
                                   crossingAllowance(i) / std::abs(singleton_coeff);
            roundBounds(new_lb, new_ub, round_tol, lp.col_lower[singleton_col],
                        lp.col_upper[singleton_col]);
        }

        bool tightened = false;
        const Real a_abs = std::abs(singleton_coeff);
        if (new_lb > lp.col_lower[singleton_col] + kTol) {
            lp.col_lower[singleton_col] = new_lb;
            tightened = true;
            ++stats_.bounds_tightened;
            markRowsTouchingCol(*work_, singleton_col, row_removed, next_dirty_rows);
            next_dirty_cols[singleton_col] = 1;
        }
        if (new_ub < lp.col_upper[singleton_col] - kTol) {
            lp.col_upper[singleton_col] = new_ub;
            tightened = true;
            ++stats_.bounds_tightened;
            markRowsTouchingCol(*work_, singleton_col, row_removed, next_dirty_rows);
            next_dirty_cols[singleton_col] = 1;
        }

        // Integer rounding.
        if (lp.col_type[singleton_col] != VarType::Continuous) {
            Real rounded_lb = lp.col_lower[singleton_col];
            Real rounded_ub = lp.col_upper[singleton_col];
            roundBounds(rounded_lb, rounded_ub, kTol, rounded_lb, rounded_ub);
            if (rounded_lb > lp.col_lower[singleton_col] + kTol) {
                lp.col_lower[singleton_col] = rounded_lb;
                tightened = true;
                markRowsTouchingCol(*work_, singleton_col, row_removed, next_dirty_rows);
                next_dirty_cols[singleton_col] = 1;
            }
            if (rounded_ub < lp.col_upper[singleton_col] - kTol) {
                lp.col_upper[singleton_col] = rounded_ub;
                tightened = true;
                markRowsTouchingCol(*work_, singleton_col, row_removed, next_dirty_rows);
                next_dirty_cols[singleton_col] = 1;
            }
        }

        // Dropping the row leaves the column's bounds as its only record, but a
        // tightening of at most kTol in column space was not applied above, and
        // the row can still exclude a gap of up to |a| * kTol of activity: with
        // a = 1e6, x in [0, 1] and row 1e6 * x >= 5e-3, the implied bound 5e-9
        // is skipped and postsolve may return x = 0, missing the row entirely.
        // Keep such a row; it is the same displacement-versus-gap distinction
        // as the fixed-column guard (issue #215).
        {
            const bool lb_gap = implied_lb > lp.col_lower[singleton_col] &&
                                a_abs * (implied_lb - lp.col_lower[singleton_col]) > kTol;
            const bool ub_gap = implied_ub < lp.col_upper[singleton_col] &&
                                a_abs * (lp.col_upper[singleton_col] - implied_ub) > kTol;
            if (lb_gap || ub_gap) {
                absorbCrossing(lp, singleton_col);
                if (infeasible_) {
                    return changes;
                }
                if (boundsCross(lp.col_lower[singleton_col], lp.col_upper[singleton_col])) {
                    columnInfeasible(lp.col_lower[singleton_col], lp.col_upper[singleton_col]);
                    return changes;
                }
                if (tightened) {
                    ++changes;
                }
                continue;
            }
        }

        // The row-implied range can contradict the column's own bounds, or the
        // range another singleton row on the same column already imposed, and
        // integer rounding can empty a fractional range outright. This row is
        // about to be discarded, and a later pass in the same round may remove
        // the column before the end-of-round crossed-bound scan runs -- that
        // scan only looks at columns still present -- so the contradiction has
        // to be reported here or it is lost entirely.
        if (boundsCross(lp.col_lower[singleton_col], lp.col_upper[singleton_col])) {
            columnInfeasible(lp.col_lower[singleton_col], lp.col_upper[singleton_col]);
            return changes;
        }

        dropped_rows_.push_back({implied_lb, implied_ub, a_abs, last_dropped_row_[singleton_col]});
        last_dropped_row_[singleton_col] = static_cast<Index>(dropped_rows_.size()) - 1;
        absorbCrossing(lp, singleton_col);
        if (infeasible_) {
            return changes;
        }
        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.rows_removed;
        if (tightened) {
            ++changes;
        }

        postsolve_stack_.push(PostsolveSingletonRow{i});
    }

    return changes;
}

Index Presolver::removeSingletonCols(LpProblem& lp, std::vector<bool>& col_removed,
                                     std::vector<bool>& row_removed,
                                     std::vector<Index>& row_active_nnz,
                                     std::vector<Index>& col_active_nnz,
                                     const std::vector<Index>& dirty_cols,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index j : dirty_cols) {
        if (col_removed[j] || isSosMember(j)) {
            continue;
        }
        ++stats_.cols_examined;

        // Fixing a column with crossed bounds at one of them would bury the
        // contradiction in the postsolve stack, so report it instead -- the
        // same guard removeEmptyColumns already applies.
        if (boundsCross(lp.col_lower[j], lp.col_upper[j])) {
            columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
            return changes;
        }

        Index count = col_active_nnz[j];
        Index singleton_row = -1;
        Real singleton_coeff = 0.0;

        if (count != 1) {
            continue;
        }
        for (const auto [row, a] : work_->col(j)) {
            ++stats_.singleton_col_entries_visited;
            if (!row_removed[row]) {
                singleton_row = row;
                singleton_coeff = a;
                break;
            }
        }

        // Singleton column: variable appears in only one active constraint.
        // We only eliminate by bound fixing when we can prove objective-optimality
        // and preserve feasibility for remaining row variables.
        Real obj = lp.obj[j];

        bool lb_finite = !std::isinf(lp.col_lower[j]);
        bool ub_finite = !std::isinf(lp.col_upper[j]);

        if (!lb_finite && !ub_finite) {
            continue;  // Free variable — skip.
        }

        // The row's other active columns. Walking the row for this count
        // costs its length per singleton, so a row of n singletons cost
        // O(n^2) (#414); row_active_nnz holds it: it starts at the row's
        // length, removeActiveColumn takes one off for each column it
        // removes, and the fill-in sites add one for each entry they insert.
        // The count is one read; a walk of the row would read its length.
        const Index remaining_in_row = row_active_nnz[singleton_row] - 1;
        ++stats_.singleton_col_entries_visited;

        auto objective_prefers_lower = [&]() -> bool {
            if (lp.sense == Sense::Minimize) {
                return obj > kTol;
            }
            return obj < -kTol;
        };
        auto objective_prefers_upper = [&]() -> bool {
            if (lp.sense == Sense::Minimize) {
                return obj < -kTol;
            }
            return obj > kTol;
        };

        bool fix_at_lower = false;
        bool has_fix = false;

        if (remaining_in_row > 0) {
            const bool has_row_lower = !std::isinf(lp.row_lower[singleton_row]);
            const bool has_row_upper = !std::isinf(lp.row_upper[singleton_row]);

            // Ranged/equality rows cannot be safely relaxed by a one-sided fix.
            if (has_row_lower && has_row_upper) {
                continue;
            }

            bool required_lower = false;
            if (has_row_upper) {
                // <= row: only the activity-minimizing fix is safe for remaining vars.
                required_lower = singleton_coeff > 0.0;
            } else if (has_row_lower) {
                // >= row: only the activity-maximizing fix is safe.
                required_lower = singleton_coeff < 0.0;
            } else {
                // No active row bounds; choose purely by objective.
                if (objective_prefers_lower()) {
                    required_lower = true;
                } else if (objective_prefers_upper()) {
                    required_lower = false;
                } else {
                    required_lower = lb_finite;
                }
            }

            // Respect objective direction when it is nonzero.
            if (std::abs(obj) > kTol) {
                bool objective_lower = objective_prefers_lower();
                if (objective_lower != required_lower) {
                    continue;
                }
            }

            if (required_lower) {
                if (!lb_finite) {
                    continue;
                }
                fix_at_lower = true;
            } else {
                if (!ub_finite) {
                    continue;
                }
                fix_at_lower = false;
            }
            has_fix = true;
        } else {
            // Row contains only this variable. The objective picks which bound
            // to take, but the row still restricts it: earlier reductions fold
            // the values of the columns they remove into the row bounds, so
            // what is left of the row is a real constraint on this variable.
            if (objective_prefers_lower()) {
                if (!lb_finite) {
                    continue;
                }
                fix_at_lower = true;
            } else if (objective_prefers_upper()) {
                if (!ub_finite) {
                    continue;
                }
                fix_at_lower = false;
            } else if (lb_finite) {
                fix_at_lower = true;
            } else if (ub_finite) {
                fix_at_lower = false;
            } else {
                continue;
            }
            has_fix = true;
        }
        if (!has_fix) {
            continue;
        }

        const Real fix_value = fix_at_lower ? lp.col_lower[j] : lp.col_upper[j];

        if (remaining_in_row == 0) {
            // Only this variable is left in the row, so the row reduces to a
            // bound on it. Take the fix only when the chosen value satisfies
            // that bound. Singleton-row tightening narrows the column to the
            // row-implied range on a later pass, after which the same fix is
            // valid -- so skipping here costs the reduction nothing.
            //
            // The miss is taken as shiftRowSides leaves it, for that is what
            // the emptied row is judged by: 0.99999999 is not below 1 - kTol
            // in floating point, but 1 - 0.99999999 is above kTol, so the fix
            // was taken and the row it emptied read as infeasible (#937).
            const Real activity = singleton_coeff * fix_value;
            if (!std::isinf(lp.row_lower[singleton_row]) &&
                lp.row_lower[singleton_row] - activity > kTol) {
                continue;
            }
            if (!std::isinf(lp.row_upper[singleton_row]) &&
                activity - lp.row_upper[singleton_row] > kTol) {
                continue;
            }
        }

        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.vars_removed;

        // Adjust row bounds.
        shiftRowSides(lp, singleton_row, singleton_coeff * fix_value);

        // Adjust objective.
        lp.obj_offset += obj * fix_value;
        noteOffset(lp.obj_offset);

        postsolve_stack_.push(PostsolveSingletonCol{
            j, singleton_row, singleton_coeff, obj, lp.row_lower[singleton_row],
            lp.row_upper[singleton_row], lp.col_type[j], lp.col_lower[j], lp.col_upper[j]});
        postsolve_stack_.push(PostsolveFixVariable{j, fix_value});
    }

    return changes;
}

// A continuous column x_j whose one row i keeps it inside its bounds for every
// value the row's other terms R can take is implied free: x_j = (t - R) / a
// over the row then holds the row at t and x_j in its bounds, so the row and
// the column both go and c_j x_j moves onto the other columns (HiGHS's free
// column substitution, #324). t is the row's side when it is an equation;
// on an inequality it is the side x_j's cost pushes the row to, since the
// bounds never stop x_j short of it, or any finite side at zero cost.
Index Presolver::substituteFreeColSingletons(LpProblem& lp, std::vector<bool>& col_removed,
                                             std::vector<bool>& row_removed,
                                             std::vector<Index>& row_active_nnz,
                                             std::vector<Index>& col_active_nnz,
                                             const std::vector<Index>& dirty_cols,
                                             std::vector<uint8_t>& next_dirty_rows,
                                             std::vector<uint8_t>& next_dirty_cols) {
    // A pivot below this fraction of the row's largest coefficient would
    // scale the row's rounding up into x_j and the transferred costs.
    constexpr Real kPivotRatio = 1e-2;
    // How far x_j's implied range may reach past a bound and still count as
    // within it. Absolute: postsolve does not clamp, so this is this pass's
    // share of how far x_j may come out beyond its bound, and the reduced
    // model gains that sliver of the row (relative to a bound of 1000 it was
    // 1e-5). The other columns' own errors still reach x_j, times a_k / a.
    constexpr Real kFreeTol = 1e-9;
    Index changes = 0;

    for (Index j : dirty_cols) {
        if (col_removed[j] || isSosMember(j) || !maySubstitute(j) || col_active_nnz[j] != 1 ||
            lp.col_type[j] != VarType::Continuous) {
            continue;
        }
        ++stats_.cols_examined;

        Index i = -1;
        Real a = 0.0;
        for (const auto [row, value] : work_->col(j)) {
            if (!row_removed[row]) {
                i = row;
                a = value;
                break;
            }
        }
        if (i < 0 || a == 0.0 || !std::isfinite(a)) {
            continue;
        }
        const bool has_lower = std::abs(lp.row_lower[i]) < kHugeBound;
        const bool has_upper = std::abs(lp.row_upper[i]) < kHugeBound;
        // Crossed sides make the model infeasible, which holding the row at
        // one side and dropping it would hide; later passes report it.
        if ((!has_lower && !has_upper) ||
            (has_lower && has_upper && lp.row_lower[i] > lp.row_upper[i])) {
            continue;
        }

        // Activity range of the row's other terms, huge bounds infinite.
        CompensatedSum r_min;
        CompensatedSum r_max;
        Index inf_min = 0;
        Index inf_max = 0;
        Real max_abs = std::abs(a);
        std::vector<Index> row_cols;
        std::vector<Real> row_coeffs;
        for (const auto [col, ak] : work_->row(i)) {
            if (col == j || col_removed[col]) {
                continue;
            }
            if (ak == 0.0) {
                continue;
            }
            row_cols.push_back(col);
            row_coeffs.push_back(ak);
            max_abs = std::max(max_abs, std::abs(ak));
            const Real at_min = ak > 0.0 ? lp.col_lower[col] : lp.col_upper[col];
            const Real at_max = ak > 0.0 ? lp.col_upper[col] : lp.col_lower[col];
            if (std::abs(at_min) >= kHugeBound) {
                ++inf_min;
            } else {
                r_min.add(ak * at_min);
            }
            if (std::abs(at_max) >= kHugeBound) {
                ++inf_max;
            } else {
                r_max.add(ak * at_max);
            }
        }
        if (std::abs(a) < kPivotRatio * max_abs) {
            continue;
        }

        // x_j's range from the row: a x_j in [L - R_max, U - R_min].
        const Real ax_lo = has_lower && inf_max == 0 ? lp.row_lower[i] - r_max.value() : -kInf;
        const Real ax_hi = has_upper && inf_min == 0 ? lp.row_upper[i] - r_min.value() : kInf;
        const Real implied_lo = a > 0.0 ? ax_lo / a : ax_hi / a;
        const Real implied_hi = a > 0.0 ? ax_hi / a : ax_lo / a;
        const Real lj = lp.col_lower[j];
        const Real uj = lp.col_upper[j];
        const bool lower_implied =
            lj <= -kHugeBound || (std::isfinite(implied_lo) && implied_lo >= lj - kFreeTol);
        const bool upper_implied =
            uj >= kHugeBound || (std::isfinite(implied_hi) && implied_hi <= uj + kFreeTol);
        if (!lower_implied || !upper_implied) {
            continue;
        }

        // The side the row is held at.
        const Real cj = lp.obj[j];
        Real t = 0.0;
        if (has_lower && has_upper && lp.row_lower[i] == lp.row_upper[i]) {
            t = lp.row_upper[i];
        } else {
            const Real d = lp.sense == Sense::Minimize ? cj : -cj;
            bool to_lower = has_lower;
            if (d != 0.0) {
                // x_j goes down when d > 0, which takes a x_j + R down when a > 0.
                to_lower = (d > 0.0) == (a > 0.0);
            }
            if (to_lower ? !has_lower : !has_upper) {
                continue;  // Unbounded in x_j's direction; leave it to the solver.
            }
            t = to_lower ? lp.row_lower[i] : lp.row_upper[i];
        }

        if (cj != 0.0) {
            lp.obj_offset += cj * t / a;
            noteOffset(lp.obj_offset);
            for (std::size_t k = 0; k < row_cols.size(); ++k) {
                lp.obj[row_cols[k]] = substitutedCost(lp.obj[row_cols[k]], cj, row_coeffs[k], a);
                largest_cost_ = std::max(largest_cost_, std::abs(lp.obj[row_cols[k]]));
            }
            lp.obj[j] = 0.0;
        }

        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);

        ++stats_.vars_removed;
        ++stats_.rows_removed;
        ++changes;
        postsolve_stack_.push(
            PostsolveFreeColSubstitution{j, i, a, t, std::move(row_cols), std::move(row_coeffs)});
    }

    return changes;
}

// HiGHS's zero-cost singleton (HPresolve::zeroCostSingleton, #359): a
// continuous column x_j with cost 0 and one active row i, lo <= a x_j + R <= up
// with both sides finite (an equation included), is the row's slack. Over R
// alone the row is lo - max(a l, a u) <= R <= up - min(a l, a u): every R in
// that range has an x_j in [l, u] that puts the row back in [lo, up], and no
// R outside it has one. x_j goes and the row keeps those sides; an infinite
// bound of x_j makes its side infinite. As x_j costs nothing, which x_j
// postsolve picks does not change the objective. A one-sided row is left to
// dual fixing, as in HiGHS.
Index Presolver::removeZeroCostSingletons(LpProblem& lp, std::vector<bool>& col_removed,
                                          std::vector<bool>& row_removed,
                                          std::vector<Index>& row_active_nnz,
                                          std::vector<Index>& col_active_nnz,
                                          const std::vector<Index>& dirty_cols,
                                          std::vector<uint8_t>& next_dirty_rows,
                                          std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index j : dirty_cols) {
        if (col_removed[j] || isSosMember(j) || col_active_nnz[j] != 1 ||
            lp.col_type[j] != VarType::Continuous || lp.obj[j] != 0.0) {
            continue;
        }
        ++stats_.cols_examined;
        const Real l = lp.col_lower[j];
        const Real u = lp.col_upper[j];
        if (l > u) {
            continue;  // Crossed bounds: removeSingletonCols reports them.
        }

        Index i = -1;
        Real a = 0.0;
        for (const auto [row, value] : work_->col(j)) {
            if (!row_removed[row]) {
                i = row;
                a = value;
                break;
            }
        }
        if (i < 0 || a == 0.0 || !std::isfinite(a)) {
            continue;
        }
        const Real lo = lp.row_lower[i];
        const Real up = lp.row_upper[i];
        if (std::abs(lo) >= kHugeBound || std::abs(up) >= kHugeBound || lo > up) {
            continue;  // One-sided, free, or crossed (infeasible, reported elsewhere).
        }

        // a x_j over [l, u], a huge bound infinite.
        const bool l_finite = std::abs(l) < kHugeBound;
        const bool u_finite = std::abs(u) < kHugeBound;
        const Real at_l = a * l;
        const Real at_u = a * u;
        const bool max_finite = a > 0.0 ? u_finite : l_finite;
        const bool min_finite = a > 0.0 ? l_finite : u_finite;
        const Real ax_max = a > 0.0 ? at_u : at_l;
        const Real ax_min = a > 0.0 ? at_l : at_u;
        // A lower side at or below -kHugeBound, or an upper side at or above
        // it, is infinite, as the passes that test sides with std::isinf
        // take it. A side huge the other way (R >= 1e20, or <= -1e20) is a
        // row no point of sane size meets: the column is left to the passes
        // that report that, rather than the side dropped or kept at 1e20.
        const bool lo_kept = max_finite && lo - ax_max > -kHugeBound;
        const bool up_kept = min_finite && up - ax_min < kHugeBound;
        if ((lo_kept && lo - ax_max >= kHugeBound) || (up_kept && up - ax_min <= -kHugeBound)) {
            continue;
        }
        const Real new_lo = lo_kept ? lo - ax_max : -kInf;
        const Real new_up = up_kept ? up - ax_min : kInf;

        std::vector<Index> row_cols;
        std::vector<Real> row_coeffs;
        for (const auto [col, ak] : work_->row(i)) {
            if (col == j || col_removed[col] || ak == 0.0) {
                continue;
            }
            row_cols.push_back(col);
            row_coeffs.push_back(ak);
        }

        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        if (auto* proof = work_->proof) {
            proof->fold(i, j);
        }
        lp.row_lower[i] = new_lo;
        lp.row_upper[i] = new_up;
        // The sides kept finite took a x_j's extremes in, as shiftRowSides
        // folds a term: the row's tolerance scales with them.
        if (lo_kept) {
            row_scale_[i] = std::max(row_scale_[i], std::abs(ax_max));
        }
        if (up_kept) {
            row_scale_[i] = std::max(row_scale_[i], std::abs(ax_min));
        }
        addSideRounding(
            i, std::max(lo_kept ? std::abs(ax_max) : 0.0, up_kept ? std::abs(ax_min) : 0.0), new_lo,
            new_up);
        next_dirty_rows[i] = 1;
        // A side gone infinite leaves the row one-sided, which singleton
        // columns and dual fixing take: the row's columns are looked at again.
        for (const Index col : row_cols) {
            next_dirty_cols[col] = 1;
        }
        ++stats_.vars_removed;
        ++changes;
        postsolve_stack_.push(PostsolveZeroCostSingleton{
            j, i, a, lo, up, new_lo, new_up, l, u, std::move(row_cols), std::move(row_coeffs)});
    }

    return changes;
}

Index Presolver::aggregateDoubletonEqualities(LpProblem& lp, std::vector<bool>& col_removed,
                                              std::vector<bool>& row_removed,
                                              std::vector<Index>& row_active_nnz,
                                              std::vector<Index>& col_active_nnz,
                                              const std::vector<Index>& dirty_rows,
                                              std::vector<uint8_t>& next_dirty_rows,
                                              std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    // An entry, explicit zero included; none means substituting would fill in.
    auto findRowCoeff = [&](Index row, Index col, Real& coeff) -> bool {
        if (!work_->contains(row, col)) {
            return false;
        }
        coeff = work_->coeff(row, col);
        return true;
    };

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;
        if (row_active_nnz[i] != 2) {
            continue;
        }
        if (std::isinf(lp.row_lower[i]) || std::isinf(lp.row_upper[i])) {
            continue;
        }
        if (std::abs(lp.row_upper[i] - lp.row_lower[i]) > kTol) {
            continue;
        }

        std::array<Index, 2> row_cols = {-1, -1};
        std::array<Real, 2> row_coeffs = {0.0, 0.0};
        Index n_active = 0;
        for (const auto [col, a] : work_->row(i)) {
            if (col_removed[col]) {
                continue;
            }
            if (std::abs(a) <= kTol) {
                continue;
            }
            if (n_active >= 2) {
                n_active = 3;
                break;
            }
            row_cols[n_active] = col;
            row_coeffs[n_active] = a;
            ++n_active;
        }
        if (n_active != 2) {
            continue;
        }

        const Index c0 = row_cols[0];
        const Index c1 = row_cols[1];
        const Real a0 = row_coeffs[0];
        const Real a1 = row_coeffs[1];
        if (lp.col_type[c0] != VarType::Continuous || lp.col_type[c1] != VarType::Continuous) {
            continue;
        }

        // tiny_entry: with fill-in on, refused for an x_k entry it would
        // leave at or below 10 kTol, inserted or changed (#686). With fill-in
        // on every refusal in the scan below is one, so the flag does not
        // hang on the order of x_e's rows.
        auto candidateFeasible = [&](Index elim_col, Index keep_col, Real a_elim, Real a_keep,
                                     Index& score, bool& tiny_entry) -> bool {
            if (isSosMember(elim_col) || std::abs(a_elim) <= kTol || std::abs(a_keep) <= kTol) {
                return false;
            }
            score = col_active_nnz[elim_col];
            const Real ratio = a_keep / a_elim;
            const bool fill_in = options_.enable_doubleton_fill_in;

            for (const auto [row, a_row_elim] : work_->col(elim_col)) {
                if (row_removed[row] || row == i) {
                    continue;
                }

                Real a_row_keep = 0.0;
                if (!findRowCoeff(row, keep_col, a_row_keep)) {
                    if (!fill_in) {
                        return false;  // Would create fill-in.
                    }
                    // x_k enters this row as -a_row_elim * ratio, held to the
                    // rule a cancelling entry is held to below.
                    if (a_row_elim != 0.0 && std::abs(a_row_elim * ratio) <= 10.0 * kTol) {
                        tiny_entry = true;
                        return false;
                    }
                    continue;
                }
                // A zero or tiny x_k entry is as good as none: with fill-in it
                // is held to the rule on new_keep below, as an absent one is.
                if (std::abs(a_row_keep) <= kTol && !fill_in) {
                    return false;
                }
                const Real new_keep = a_row_keep - a_row_elim * ratio;
                if (new_keep == 0.0 && a_row_keep != 0.0 &&
                    options_.enable_doubleton_cancellation) {
                    continue;  // Exact cancellation: the entry is erased.
                }
                if (std::abs(new_keep) <= 10.0 * kTol) {
                    tiny_entry = fill_in;
                    return false;
                }
            }
            return true;
        };

        Index score0 = 0;
        Index score1 = 0;
        bool tiny_entry0 = false;
        bool tiny_entry1 = false;
        const bool feasible0 = candidateFeasible(c0, c1, a0, a1, score0, tiny_entry0);
        const bool feasible1 = candidateFeasible(c1, c0, a1, a0, score1, tiny_entry1);
        if (!feasible0 && !feasible1) {
            continue;
        }
        bool take_other = false;
        // Which column to substitute when both can be: HiGHS 1.16.0's rule
        // for two continuous columns (HPresolve::doubletonEq): a singleton
        // column first; else, with coefficients within a factor of 2, the
        // sparser; else the larger coefficient, so that the kept column's
        // ratio a_keep / a_elim is at most 1 in size. Substituting through
        // the smaller coefficient scales the side's rounding by the ratio
        // into every row of the substituted column (#668: 0.001 x0 + 1e6 x1
        // = 1e9 + 0.005 put an error of 1e-2 on a side of 4.9e13). A
        // candidate refused for a tiny entry has its score set, as a feasible
        // one has.
        auto ruleTakesFirst = [&]() {
            const Real abs0 = std::abs(a0);
            const Real abs1 = std::abs(a1);
            if (score0 == 1) {
                return true;
            }
            if (score1 == 1) {
                return false;
            }
            if (score0 != score1 && std::max(abs0, abs1) <= 2.0 * std::min(abs0, abs1)) {
                return score0 < score1;
            }
            return abs0 > abs1;
        };
        // A column kept by setNoSubstitution (#866) goes to neither: the other
        // one is substituted instead where the coefficients are within the
        // rule's factor of 2, as a smaller one would scale the side's rounding
        // up; else the row stays.
        if (!no_substitution_.empty()) {
            const bool pick_first = feasible0 && (!feasible1 || ruleTakesFirst());
            if (!maySubstitute(pick_first ? c0 : c1)) {
                const bool other_feasible = pick_first ? feasible1 : feasible0;
                const Real abs_pick = std::abs(pick_first ? a0 : a1);
                const Real abs_other = std::abs(pick_first ? a1 : a0);
                if (!other_feasible || !maySubstitute(pick_first ? c1 : c0) ||
                    abs_pick > 2.0 * abs_other) {
                    continue;
                }
                take_other = true;
            }
        }
        // With fill-in on, the rule's pick refused for a tiny entry leaves the
        // row: the other column is not substituted instead (#686). HiGHS
        // inserts fill of any size and drops only a sum at or below 1e-9, so
        // it always substitutes its pick; the 10 kTol refusal is mipx's own.
        // A fill-in entry -a_r a_k / a_e is that small when |a_r| or |a_k /
        // a_e| is, and a changed one also by near cancellation. Where |a_k /
        // a_e| is, the other column goes through the inverse ratio, at least
        // |a_r| / (10 kTol), and scales its side's rounding by that into
        // every row it is on: seed 159520 went through 1e8, and the 0.003 by
        // which a row of side 1e14 was infeasible fell below its ulp. In the
        // other cases the fallback may be harmless, and leaving the row only
        // forgoes a reduction; telling them apart would take a bound on the
        // ratio. This is no ratio cap, nor #244's tiny-ratio refusal that
        // #668 dropped: no pivot is refused for its ratio, the pick is taken
        // whenever its own entries pass, and only the fallback that HiGHS
        // never makes is skipped. Without fill-in nothing changes: no
        // candidate is flagged then.
        if ((tiny_entry0 && ruleTakesFirst()) || (tiny_entry1 && !ruleTakesFirst())) {
            continue;
        }
        bool elim_first = feasible0;
        if (feasible0 && feasible1) {
            elim_first = ruleTakesFirst() != take_other;
        }
        const Index best_elim = elim_first ? c0 : c1;
        const Index best_keep = elim_first ? c1 : c0;
        const Real best_a_elim = elim_first ? a0 : a1;
        const Real best_a_keep = elim_first ? a1 : a0;

        const Real rhs = lp.row_upper[i];
        // Sides up to kTol apart count as an equation, held at the upper one. In
        // a MIP x_k's bounds are projected from both: from the upper one alone
        // they cut off points that hold as written (#1093). An LP's folds are
        // not held to the limits that keep the width small in x_e's other rows.
        const Real low_side = mip_ ? std::min(rhs, lp.row_lower[i]) : rhs;
        // Postsolve's clamp of x_e then moves the objective too, by no more in
        // all than a tenth of the 1e-6 within which a node is pruned.
        constexpr Real kMaxObjectiveMove = 1e-7;
        const Real objective_move =
            low_side < rhs ? std::abs(lp.obj[best_elim] / best_a_elim) * (rhs - low_side) : 0.0;
        if (objective_displacement_ + objective_move > kMaxObjectiveMove) {
            continue;
        }
        const Real alpha = rhs / best_a_elim;
        const Real ratio = best_a_keep / best_a_elim;
        const Real beta = -ratio;
        if (!std::isfinite(alpha) || !std::isfinite(beta) || !std::isfinite(ratio)) {
            continue;
        }
        const Real elim_lb = lp.col_lower[best_elim];
        // Crossed within kTol, they are one value, or postsolve's clamp could
        // end at the one x_k was not fixed for, off this row (#863). The rows
        // dropped into them were checked at both.
        const Real elim_ub = boundsCross(elim_lb, lp.col_upper[best_elim])
                                 ? lp.col_upper[best_elim]
                                 : std::max(elim_lb, lp.col_upper[best_elim]);

        // With fill-in, a row of x_e without x_k gets x_k: at most |col_e| - 1
        // inserts against the |col_e| entries of x_e and the x_k of row i
        // that go, so one substitution shrinks the active matrix by at least
        // two entries and needs no cap on what it adds. (The working
        // matrix's pool grows by the inserts: removal is only logical.)
        struct RowUpdate {
            Index row = -1;
            Real shift = 0.0;
            Real inherited = 0.0;  // row i's side rounding, carried in by the shift
            // Row i's coefficient rounding from the implied-free aggregator,
            // which the fold carries into row r's activity likewise (#692).
            Real coef_inherited = 0.0;
            Real displaced = 0.0;  // row i's displacement, carried in likewise
            Real new_keep = 0.0;
            bool write = true;    // false: x_e's entry is an explicit zero
            bool insert = false;  // x_k is not yet an entry of this row
            bool erase = false;   // x_k cancels out of this row exactly
        };
        std::vector<RowUpdate> updates;
        bool valid_updates = true;
        // alpha carries the rounding folded into row i's side over |a_e|,
        // and each shift a_r alpha carries it times |a_r| into row r's
        // sides (#680). Only the folds': shiftRowSides widens row r's scale
        // by |a_r alpha|, which covers row i's own 4 eps x scale allowance,
        // and that allowance times a large |a_r / a_e| would accept a real
        // crossing as rounding.
        const Real pivot_rounding = row_rounding_[i];
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        Real keep_mag = 0.0;
        for (const Real b : {lp.col_lower[best_keep], lp.col_upper[best_keep]}) {
            if (std::abs(b) < kHugeBound) {
                keep_mag = std::max(keep_mag, std::abs(b));
            }
        }

        // Substitute eliminated variable into objective: x_e = alpha + beta*x_k.
        for (const auto [row, a_row_elim] : work_->col(best_elim)) {
            if (row_removed[row] || row == i) {
                continue;
            }

            const Real shift = a_row_elim * alpha;
            if (!std::isinf(lp.row_lower[row]) && !std::isfinite(shift)) {
                valid_updates = false;
                break;
            }
            if (!std::isinf(lp.row_upper[row]) && !std::isfinite(shift)) {
                valid_updates = false;
                break;
            }

            Real a_row_keep = 0.0;
            const bool has_keep = findRowCoeff(row, best_keep, a_row_keep);
            if (!has_keep && !options_.enable_doubleton_fill_in) {
                valid_updates = false;
                break;
            }
            const Real new_keep = a_row_keep - a_row_elim * ratio;
            if (!std::isfinite(new_keep)) {
                valid_updates = false;
                break;
            }
            const bool write = has_keep || a_row_elim != 0.0;
            const Real inherited = std::abs(a_row_elim / best_a_elim) * pivot_rounding;
            // Row i's carried coefficient rounding, plus this fold's own: an
            // ulp of the product and of the sum in new_keep, times |x_k| over
            // x_k's finite bounds, as the aggregator charges for its folds.
            // Only the aggregator reads it, so without it nothing is kept.
            Real coef_inherited = 0.0;
            if (options_.enable_aggregator) {
                coef_inherited =
                    std::abs(a_row_elim / best_a_elim) * row_coef_rounding_[i] +
                    kEps * (std::abs(a_row_elim * ratio) + std::abs(new_keep)) * keep_mag;
            }
            if (!std::isfinite(inherited) || !std::isfinite(coef_inherited) ||
                foldMovesTooFar(lp, col_removed, row, i, -a_row_elim / best_a_elim, best_elim)) {
                valid_updates = false;
                break;
            }
            const Real displaced = std::abs(a_row_elim / best_a_elim) * pivotDisplacement(lp, i);
            // Postsolve's clamp of x_e moves this row by up to its share of row
            // i's width, also where the check above found no column to protect:
            // the fold may leave the row none.
            if (low_side < rhs && movesTooFarFor(1.0, row_displacement_[row] + displaced)) {
                valid_updates = false;
                break;
            }
            // As candidateFeasible admitted it, on the same arithmetic.
            const bool erase = options_.enable_doubleton_cancellation && has_keep &&
                               a_row_keep != 0.0 && new_keep == 0.0;
            updates.push_back({row, shift, inherited, coef_inherited, displaced, new_keep,
                               write && !erase, !has_keep && write, erase});
        }
        if (!valid_updates) {
            continue;
        }

        objective_displacement_ += objective_move;
        lp.obj_offset += lp.obj[best_elim] * alpha;
        noteOffset(lp.obj_offset);
        lp.obj[best_keep] =
            substitutedCost(lp.obj[best_keep], lp.obj[best_elim], best_a_keep, best_a_elim);
        largest_cost_ = std::max(largest_cost_, std::abs(lp.obj[best_keep]));
        lp.obj[best_elim] = 0.0;
        next_dirty_cols[best_keep] = 1;

        for (const auto& update : updates) {
            if (auto* proof = work_->proof) {
                proof->substitute(update.row, i, best_elim);
            }
            shiftRowSides(lp, update.row, update.shift);
            row_rounding_[update.row] += update.inherited;
            row_coef_rounding_[update.row] += update.coef_inherited;
            row_displacement_[update.row] += update.displaced;
            // This fold keeps no per-entry errors (#729).
            row_coef_rel_[update.row] = std::numeric_limits<Real>::infinity();
            // Exact, however small the change: on a row of small coefficients
            // a change below kTol is still the whole substitution (#244:
            // 1.875e-6 became 1.883e-6).
            if (update.write) {
                // Safe to insert: the walk of col(best_elim) is over.
                work_->set(update.row, best_keep, update.new_keep);
            }
            if (update.insert) {
                ++row_active_nnz[update.row];
                ++col_active_nnz[best_keep];
                ++stats_.doubleton_fill_in;
            }
            if (update.erase && work_->erase(update.row, best_keep)) {
                --row_active_nnz[update.row];
                --col_active_nnz[best_keep];
                ++stats_.doubleton_cancellations;
            }
            next_dirty_rows[update.row] = 1;
            markColsInRow(*work_, update.row, col_removed, next_dirty_cols);
        }

        // Project eliminated variable bounds into kept variable bounds. Any
        // tighter projection is taken, however little: skipping one within
        // kTol let the reduced LP put x_k where x_e = alpha + beta x_k left
        // its bounds, and postsolve's clamp then moved x_e off the row; on
        // the #257 model x1 <= 1 was skipped against x1 <= 1 + 5e-9, and the
        // row missed by 5e-5 (#325).
        if (auto* proof = work_->proof) {
            proof->tightenFromRow(i, best_keep);
        }
        bool lower_projected = false;
        bool upper_projected = false;
        // This row as one dropped into x_k's bounds: past them x_e, which
        // postsolve clamps, leaves the row to miss (#863).
        DroppedRow equation{-std::numeric_limits<Real>::infinity(),
                            std::numeric_limits<Real>::infinity(), std::abs(best_a_keep),
                            last_dropped_row_[best_keep]};
        auto tightenKeptBound = [&](Real bound, bool eliminated_lower) {
            if (std::isinf(bound)) {
                return;
            }
            // x_e >= bound bounds x_k from below when beta > 0.
            const bool kept_lower = (beta > 0.0) == eliminated_lower;
            // The side that leaves x_k the most room. At the lower one, x_e =
            // alpha + beta x_k passes its bound, and postsolve's clamp then
            // puts row i between its sides.
            const Real side = kept_lower == (best_a_keep > 0.0) ? low_side : rhs;
            const Real implied = projectedBound(side, best_a_elim, bound, best_a_keep, kept_lower);
            if (std::isnan(implied)) {
                return;
            }
            (kept_lower ? equation.lower : equation.upper) = implied;
            if (kept_lower) {
                if (implied > lp.col_lower[best_keep]) {
                    lp.col_lower[best_keep] = implied;
                    lower_projected = true;
                    ++stats_.bounds_tightened;
                }
            } else if (implied < lp.col_upper[best_keep]) {
                lp.col_upper[best_keep] = implied;
                upper_projected = true;
                ++stats_.bounds_tightened;
            }
        };
        tightenKeptBound(elim_lb, true);
        tightenKeptBound(elim_ub, false);

        // A continuous x_k's bounds crossed by more than kTol, but in the
        // row's activity by no more than the rounding of its sides
        // (sideRounding), cross by that rounding only, as a singleton row's
        // may (removeSingletonRows). A fixing of 1e6 x 5 folded into the side
        // rounds it by 5e-10, and through 0.001 the projection crossed x_k's
        // own bound by 5e-7 (#669, seed 187707 with the combined opt-ins).
        const Real crossing = lp.col_lower[best_keep] - lp.col_upper[best_keep];
        const bool side_rounding_only = crossing > kTol &&
                                        lp.col_type[best_keep] == VarType::Continuous &&
                                        std::abs(best_a_keep) * crossing <= sideRounding(i);
        if (crossing > kTol && !side_rounding_only) {
            columnInfeasible(lp.col_lower[best_keep], lp.col_upper[best_keep]);
            return changes;
        }
        // Bounds crossed within kTol fix x_k, uncrossed so the reduced LP does
        // not read them as infeasible. The projected side wins: it keeps x_e
        // within its bounds but for the row's width in a MIP and the
        // projection's outward rounding (a few ulps of x_e's bound), and so,
        // once postsolve clamps x_e, the row between its sides, while x_k
        // misses its own bound by at most kTol. Its own side would put x_e off by up to
        // kTol |beta| (5e-5 on the #257 model with x1 >= 1 + 5e-9). Past
        // kTol, by the side's rounding only, x_k's own side wins when |beta|
        // < 1: x_e then misses its bound by the crossing times |beta|, less
        // than x_k would miss its own. It wins too when x_e is a singleton
        // column: postsolve clamps x_e, which moves this row only, and by no
        // more than the side's rounding, while nothing would move x_k back
        // inside its own bound (#669 review). Otherwise (|beta| >= 1 and x_e
        // on other rows) the projected side wins, and x_k stays outside its
        // own bound by the crossing, at most sideRounding(i) / |a_k|: x_k's
        // side would put x_e off its bound by |beta| times that, no less,
        // and x_e's value moves every other row it was on (#680).
        if (side_rounding_only && (std::abs(beta) < 1.0 || col_active_nnz[best_elim] == 1)) {
            if (upper_projected && !lower_projected) {
                lp.col_upper[best_keep] = lp.col_lower[best_keep];
            } else {
                lp.col_lower[best_keep] = lp.col_upper[best_keep];
            }
        } else if (crossing > 0.0) {
            // With no side projected, x_k's own bounds crossed: the nearest
            // value that keeps the row (#863).
            const Real value =
                std::max(std::min(lp.col_lower[best_keep], equation.upper), equation.lower);
            lp.col_lower[best_keep] = value;
            lp.col_upper[best_keep] = value;
            // A singleton row dropped into x_k's losing side is missed. Those
            // dropped into x_e's hold, as postsolve clamps it to its bounds.
            markDroppedRowMiss(best_keep, lp.col_lower[best_keep], lp.col_lower[best_keep]);
        }
        // Nor may a redundant row miss, and x_k's own side would put x_e off.
        if (crossing > 0.0 &&
            !redundantRowsHold(best_keep, lp.col_lower[best_keep], lp.col_upper[best_keep])) {
            emptied_row_in_band_ = true;
        }
        // A miss by the rounding of the row's sides was accepted above.
        if (!side_rounding_only) {
            dropped_rows_.push_back(equation);
            last_dropped_row_[best_keep] = static_cast<Index>(dropped_rows_.size()) - 1;
        }
        if (lower_projected || upper_projected) {
            markRowsTouchingCol(*work_, best_keep, row_removed, next_dirty_rows);
            next_dirty_cols[best_keep] = 1;
        }

        removeActiveColumn(*work_, best_elim, col_removed, row_removed, row_active_nnz,
                           col_active_nnz, next_dirty_rows, next_dirty_cols);
        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);

        ++stats_.vars_removed;
        ++stats_.rows_removed;
        ++changes;

        postsolve_stack_.push(PostsolveDoubletonEquality{best_elim, best_keep, best_a_elim,
                                                         best_a_keep, rhs, elim_lb, elim_ub, i,
                                                         rhs - low_side});
    }

    return changes;
}

// Simple probing on a single equation (#752), HiGHS 1.16.1's block in
// HPresolve::rowPresolve (Achterberg et al. 2020, section 3.6). An equation
// sum_j a_j x_j = b with finite least and greatest activity L and U, L + U =
// 2b, and a column x_k, integer with u_k - l_k = 1 and |a_k| = U - b: x_k's
// term spans half the activity range, the other columns together the other
// half. With x_k where its term is greatest, the rest must sit at their least
// activity, every x_j at the bound that gives it; with x_k at its other
// bound, at their greatest. So x_j = u_j + (l_j - u_j)(x_k - l_k) where a_j
// has a_k's sign and x_j = l_j + (u_j - l_j)(x_k - l_k) where it has the
// other, which keeps x_j in [l_j, u_j] and integral where it was. Each x_j is
// substituted out by that (a fixed one fixed), and the row, which then holds
// identically, goes. As HiGHS: its tolerances, the first such x_k in the
// row's order, the bounds taken before any substitution. HiGHS's are its
// implied bounds; here activity tightening has already written them into
// the column bounds. All or nothing: the substitutions are checked against
// substituteByBinary's refusal first, as one refused after the row went
// would leave its x_j unbound by it. With enable_continuous_equation_probing
// alone, only equations whose unfixed x_j are all continuous (#1125).
Index Presolver::probeSingleEquations(LpProblem& lp, std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      const std::vector<Index>& dirty_rows,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols) {
    // HiGHS's small_matrix_value and primal_feasibility_tolerance.
    constexpr Real kSmallMatrixValue = 1e-9;
    constexpr Real kPrimalFeasTol = 1e-7;
    struct Term {
        Index col;
        Real a;
        Real lower;
        Real upper;
    };
    std::vector<Term> terms;
    std::unordered_map<Index, Real> k_coef;
    std::vector<Index> changed_rows;
    Index changes = 0;
    for (Index i : dirty_rows) {
        if (row_removed[i] || lp.row_lower[i] != lp.row_upper[i] || row_active_nnz[i] < 2) {
            continue;
        }
        const Real b = lp.row_upper[i];
        terms.clear();
        ProductSum act_max;
        ProductSum act_both;  // L + U
        bool finite = true;
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j] || a == 0.0) {
                continue;
            }
            const Real lj = lp.col_lower[j];
            const Real uj = lp.col_upper[j];
            if (std::abs(lj) >= kHugeBound || std::abs(uj) >= kHugeBound) {
                finite = false;
                break;
            }
            terms.push_back({j, a, lj, uj});
            act_max.add(a, a > 0.0 ? uj : lj);
            act_both.add(a, lj);
            act_both.add(a, uj);
        }
        if (!finite) {
            continue;
        }
        Real err = 0.0;
        const Real off_centre = std::abs(gapTo(act_both, 2.0 * b, err));
        if (!(off_centre <= kSmallMatrixValue)) {
            continue;
        }
        const Real bin_coef = std::abs(gapTo(act_max, b, err));
        const Term* bin = nullptr;
        for (const Term& t : terms) {
            const VarType type = lp.col_type[t.col];
            if (std::abs(std::abs(t.a) - bin_coef) <= kSmallMatrixValue &&
                (type == VarType::Integer || type == VarType::Binary) &&
                std::abs(t.upper - t.lower - 1.0) <= kPrimalFeasTol) {
                bin = &t;
                break;
            }
        }
        if (bin == nullptr) {
            continue;
        }
        if (!options_.enable_equation_probing && std::ranges::any_of(terms, [&](const Term& t) {
                return &t != bin && t.lower != t.upper && lp.col_type[t.col] != VarType::Continuous;
            })) {
            continue;
        }
        // Within its tolerances the test leaves the other columns `slack` of
        // activity off their extreme, and lets x_j off its bound by slack /
        // |a_j|. A coefficient near the tolerance is then tied to x_k by
        // nothing: 1e-9 x_j in an equation 1e-9 off centre cut off the
        // optimum (#984). HiGHS does not check, but drops entries up to 1e-9
        // from its matrix. The row itself holds to within what earlier
        // passes' rewrites of it rounded off (#990).
        const Real slack = off_centre + std::abs(std::abs(bin->a) - bin_coef) + foldedRounding(i);
        if (std::ranges::any_of(terms, [&](const Term& t) {
                return &t != bin && t.lower != t.upper && slack > kPrimalFeasTol * std::abs(t.a);
            })) {
            continue;
        }
        const Index k = bin->col;
        const Real a_k = bin->a;
        const Real l_k = bin->lower;
        // x_j = offset + scale x_k, as HiGHS's remDoubletonEq.
        const auto substitution = [&](const Term& t) {
            const Real direction = std::signbit(a_k) == std::signbit(t.a) ? 1.0 : -1.0;
            const Real bound = direction > 0.0 ? t.upper : t.lower;
            const Real scale = direction * (t.lower - t.upper);
            return std::pair{bound - l_k * scale, scale};
        };
        // Replay substituteByBinary's refusal over the substitutions in turn,
        // x_k's coefficient in each row as the earlier ones leave it.
        k_coef.clear();
        bool refused = false;
        for (const Term& t : terms) {
            if (t.col == k || t.lower == t.upper) {
                continue;
            }
            const auto [offset, scale] = substitution(t);
            for (const auto [row, a_s] : work_->col(t.col)) {
                if (row_removed[row] || row == i) {
                    continue;
                }
                const auto it = k_coef.find(row);
                const Real a_r = it != k_coef.end()        ? it->second
                                 : work_->contains(row, k) ? work_->coeff(row, k)
                                                           : 0.0;
                const Real new_r = a_r + a_s * scale;
                if (binarySubstitutionRefused(new_r, a_s, offset)) {
                    refused = true;
                    break;
                }
                k_coef[row] = new_r;
            }
            if (refused) {
                break;
            }
        }
        if (refused) {
            continue;
        }

        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);
        postsolve_stack_.push(PostsolveDominatedRow{i});
        ++stats_.rows_removed;
        for (const Term& t : terms) {
            if (t.col == k) {
                continue;
            }
            if (t.lower == t.upper) {
                const Index j = t.col;
                const Real value = t.lower;
                removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz,
                                   col_active_nnz, next_dirty_rows, next_dirty_cols);
                for (const auto [row, a] : work_->col(j)) {
                    if (row_removed[row]) {
                        continue;
                    }
                    shiftRowSides(lp, row, a * value);
                    next_dirty_rows[row] = 1;
                }
                lp.obj_offset += lp.obj[j] * value;
                noteOffset(lp.obj_offset);
                postsolve_stack_.push(PostsolveFixVariable{j, value});
            } else {
                const auto [offset, scale] = substitution(t);
                [[maybe_unused]] const bool done = substituteByBinary(
                    lp, t.col, k, offset, scale, col_removed, row_removed, row_active_nnz,
                    col_active_nnz, next_dirty_rows, next_dirty_cols, &changed_rows);
                assert(done);
            }
            ++changes;
            ++stats_.vars_removed;
        }
    }
    // A changed row's columns, once a row rather than once a substitution: on
    // bab1 (#969) 23,296 substitutions land in long rows, and walking those
    // each time took most of presolve. The same columns come out dirty, as
    // the ones a row lost since are marked where they were removed, and x_k
    // always is.
    std::ranges::sort(changed_rows);
    const auto repeated = std::ranges::unique(changed_rows);
    changed_rows.erase(repeated.begin(), repeated.end());
    for (Index row : changed_rows) {
        if (!row_removed[row]) {
            markColsInRow(*work_, row, col_removed, next_dirty_cols);
        }
    }
    return changes;
}

// The state from which aggregateImpliedFreeColumns goes on past the refusals
// that end a pass, to come back to if that does not pay (#1119). The arrays
// over rows and columns are copied, which costs no more than what a pass sets
// up; the matrix and the entries' relative errors keep a record of changes.
struct Presolver::AggregatorTrial {
    AggregatorTrial(const Presolver& presolver, const LpProblem& lp,
                    const std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
                    const std::vector<Index>& row_active_nnz,
                    const std::vector<Index>& col_active_nnz,
                    const std::vector<uint8_t>& next_dirty_rows,
                    const std::vector<uint8_t>& next_dirty_cols, Index changes)
        : row_lower(lp.row_lower),
          row_upper(lp.row_upper),
          obj(lp.obj),
          obj_offset(lp.obj_offset),
          col_removed(col_removed),
          row_removed(row_removed),
          row_active_nnz(row_active_nnz),
          col_active_nnz(col_active_nnz),
          next_dirty_rows(next_dirty_rows),
          next_dirty_cols(next_dirty_cols),
          row_scale(presolver.row_scale_),
          row_rounding(presolver.row_rounding_),
          row_coef_rounding(presolver.row_coef_rounding_),
          row_displacement(presolver.row_displacement_),
          row_coef_rel(presolver.row_coef_rel_),
          row_coef_rel_abs(presolver.row_coef_rel_abs_),
          offset_terms(presolver.offset_terms_),
          noted_offset(presolver.noted_offset_),
          largest_cost(presolver.largest_cost_),
          stats(presolver.stats_),
          postsolve_size(presolver.postsolve_stack_.size()),
          changes(changes),
          entries(activeEntries(row_removed, row_active_nnz)) {
        presolver.work_->beginTrial();
    }

    static std::int64_t activeEntries(const std::vector<bool>& row_removed,
                                      const std::vector<Index>& row_active_nnz) {
        std::int64_t entries = 0;
        for (std::size_t r = 0; r < row_active_nnz.size(); ++r) {
            entries += row_removed[r] ? 0 : row_active_nnz[r];
        }
        return entries;
    }

    std::vector<Real> row_lower;
    std::vector<Real> row_upper;
    std::vector<Real> obj;
    Real obj_offset;
    std::vector<bool> col_removed;
    std::vector<bool> row_removed;
    std::vector<Index> row_active_nnz;
    std::vector<Index> col_active_nnz;
    std::vector<uint8_t> next_dirty_rows;
    std::vector<uint8_t> next_dirty_cols;
    std::vector<Real> row_scale;
    std::vector<Real> row_rounding;
    std::vector<Real> row_coef_rounding;
    std::vector<Real> row_displacement;
    std::vector<Real> row_coef_rel;
    std::vector<Real> row_coef_rel_abs;
    Real offset_terms;
    Real noted_offset;
    Real largest_cost;
    PresolveStats stats;
    Index postsolve_size;
    Index changes;
    std::int64_t entries;
    // Keys of entry_coef_rel_ and what they held, 0 for none, in order.
    std::vector<std::pair<std::uint64_t, Real>> entry_rel;
};

// HiGHS 1.16.0's aggregator (HPresolve::aggregator, HPresolveAggregator.cpp);
// the rules taken, and where they differ, are written on #348. An equation
// a x_j + sum_k a_k x_k = t with x_j continuous and implied free gives x_j =
// (t - sum_k a_k x_k) / a; every other row r of x_j gets -(a_rj / a) times
// the equation added (filling in where r lacks an x_k) and its sides moved
// by a_rj t / a, the objective takes x_j's cost over the same way, and the
// equation and x_j go. Postsolve takes x_j back from the equation.
//
// Implied free: each finite bound of x_j follows from some active row's
// activity over its other columns, row i included. That stays sound with
// row i gone: postsolve puts x_j on row i, each changed row r holds exactly
// when the original r does, so the rows that implied x_j's bounds still hold.
Index Presolver::aggregateImpliedFreeColumns(LpProblem& lp, std::vector<bool>& col_removed,
                                             std::vector<bool>& row_removed,
                                             std::vector<Index>& row_active_nnz,
                                             std::vector<Index>& col_active_nnz,
                                             std::vector<uint8_t>& next_dirty_rows,
                                             std::vector<uint8_t>& next_dirty_cols) {
    // HiGHS's presolve_pivot_threshold and presolve_substitution_maxfillin.
    constexpr Real kPivotThreshold = 1e-2;
    constexpr Index kMaxFillIn = 10;
    // The fill refusals in a row that end a pass, HiGHS's 3 unless set. On
    // neural network verification models a run of 30 to 100 refusals comes
    // before thousands of substitutions that add little (#1114).
    Index max_fill_failures = std::max<Index>(1, options_.aggregator_fill_refusals);
    // Where a pass would end at that number, it goes on to this many and keeps
    // what that brings only if it at least halves the active entries (#1119),
    // as on verification models and on no MIPLIB model measured. Not with the
    // proof log, which would have to be taken back too.
    constexpr Index kLongPassRefusals = 300;
    const bool try_long_pass = options_.enable_aggregator_long_pass && work_->proof == nullptr &&
                               max_fill_failures < kLongPassRefusals;
    std::optional<AggregatorTrial> trial;
    // How far an implied bound may reach past x_j's own and still count as
    // within it, as substituteFreeColSingletons holds it.
    constexpr Real kFreeTol = 1e-9;
    // A changed or inserted entry must come out above this, as a doubleton
    // substitution's must (#343); HiGHS drops one at or below 1e-9 instead.
    constexpr Real kMinEntry = 10.0 * kTol;
    // The most rounding, side and coefficients, a row may have spent once a
    // substitution has folded into it (#691, cumulative since #692). A
    // postsolved point may miss a row by kFeasTol (1e-6), and the reduced
    // LP's solve takes up to its primal tolerance (DualSimplexSolver's
    // kPrimalTol, 1e-7) of that. kTol (1e-8) would also refuse a side of
    // 1.6e8 (7e-8), and the pivot taken then can leave the simplex a worse
    // reduced LP (#691's sweep).
    constexpr Real kMaxShiftRounding = 0.1 * heuristic_detail::kFeasTol;
    // The budget, side and coefficients together, when the coefficients'
    // rounding is bounded through a one-signed row's side instead (#729): a
    // 9e8 row's coefficients round by u 9e8 = 1e-7 at a single ulp each, and
    // the reduced LP's 1e-7 primal tolerance plus 5e-7 stays under kFeasTol.
    // The side's own rounding keeps kMaxShiftRounding.
    constexpr Real kMaxRelCoefRounding = 0.5 * heuristic_detail::kFeasTol;
    constexpr Real kInfinity = std::numeric_limits<Real>::infinity();
    Index changes = 0;

    // Entry (r, k)'s relative error, for a row whose errors are tracked.
    auto entryKey = [](Index r, Index k) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(r)) << 32) |
               static_cast<std::uint32_t>(k);
    };
    auto entryRel = [&](Index r, Index k) -> Real {
        const auto it = entry_coef_rel_.find(entryKey(r, k));
        return it == entry_coef_rel_.end() ? 0.0 : it->second;
    };
    auto setEntryRel = [&](Index r, Index k, Real rel) {
        const std::uint64_t key = entryKey(r, k);
        if (trial) {
            trial->entry_rel.emplace_back(key, entryRel(r, k));
        }
        if (rel > 0.0) {
            entry_coef_rel_[key] = rel;
        } else {
            entry_coef_rel_.erase(key);
        }
    };

    // Each row's activity over its active columns, huge bounds infinite,
    // summed on first use and again once a substitution changes the row.
    // Column bounds do not change in this pass.
    struct Activity {
        CompensatedSum min;
        CompensatedSum max;
        Index min_inf = 0;
        Index max_inf = 0;
        bool valid = false;
    };
    std::vector<Activity> activity(lp.num_rows);
    auto rowActivity = [&](Index r) -> const Activity& {
        Activity& act = activity[r];
        if (!act.valid) {
            act = Activity{};
            for (const auto [col, a] : work_->row(r)) {
                if (col_removed[col] || a == 0.0) {
                    continue;
                }
                const Real at_min = a > 0.0 ? lp.col_lower[col] : lp.col_upper[col];
                const Real at_max = a > 0.0 ? lp.col_upper[col] : lp.col_lower[col];
                if (std::abs(at_min) >= kHugeBound) {
                    ++act.min_inf;
                } else {
                    act.min.add(a * at_min);
                }
                if (std::abs(at_max) >= kHugeBound) {
                    ++act.max_inf;
                } else {
                    act.max.add(a * at_max);
                }
            }
            act.valid = true;
        }
        return act;
    };

    // The bounds row r (x_j's coefficient a) implies on x_j over the other
    // columns' bounds, infinite where it implies none.
    auto impliedByRow = [&](Index r, Index j, Real a) -> std::pair<Real, Real> {
        const Real lj = lp.col_lower[j];
        const Real uj = lp.col_upper[j];
        const Activity& act = rowActivity(r);
        // The row's other terms: x_j's own taken back out.
        const Real j_at_min = a > 0.0 ? lj : uj;
        const Real j_at_max = a > 0.0 ? uj : lj;
        Index inf_min = act.min_inf;
        Index inf_max = act.max_inf;
        Real r_min = 0.0;
        Real r_max = 0.0;
        if (std::abs(j_at_min) >= kHugeBound) {
            --inf_min;
            r_min = act.min.value();
        } else {
            r_min = act.min.without(a * j_at_min);
        }
        if (std::abs(j_at_max) >= kHugeBound) {
            --inf_max;
            r_max = act.max.value();
        } else {
            r_max = act.max.without(a * j_at_max);
        }
        // a x_j in [L - R_max, U - R_min].
        const bool has_lower = std::abs(lp.row_lower[r]) < kHugeBound;
        const bool has_upper = std::abs(lp.row_upper[r]) < kHugeBound;
        const Real ax_lo = has_lower && inf_max == 0 ? lp.row_lower[r] - r_max : -kInf;
        const Real ax_hi = has_upper && inf_min == 0 ? lp.row_upper[r] - r_min : kInf;
        return {a > 0.0 ? ax_lo / a : ax_hi / a, a > 0.0 ? ax_hi / a : ax_lo / a};
    };

    auto impliedFree = [&](Index j) -> bool {
        const Real lj = lp.col_lower[j];
        const Real uj = lp.col_upper[j];
        bool lower_implied = lj <= -kHugeBound;
        bool upper_implied = uj >= kHugeBound;
        for (const auto [r, a] : work_->col(j)) {
            if (lower_implied && upper_implied) {
                break;
            }
            if (row_removed[r] || a == 0.0) {
                continue;
            }
            const auto [lo, hi] = impliedByRow(r, j, a);
            if (std::isfinite(lo) && lo >= lj - kFreeTol) {
                lower_implied = true;
            }
            if (std::isfinite(hi) && hi <= uj + kFreeTol) {
                upper_implied = true;
            }
        }
        return lower_implied && upper_implied;
    };

    // Held at its upper side, as a doubleton equation is.
    auto isEquation = [&](Index i) {
        return !row_removed[i] && std::abs(lp.row_lower[i]) < kHugeBound &&
               std::abs(lp.row_upper[i]) < kHugeBound &&
               std::abs(lp.row_upper[i] - lp.row_lower[i]) <= kTol;
    };

    auto isIntegerCol = [&](Index k) {
        return lp.col_type[k] == VarType::Integer || lp.col_type[k] == VarType::Binary;
    };
    // HiGHS's fractionality, small_matrix_value and primal feasibility
    // tolerance, as its isImpliedIntegral and rowCoefficientsIntegral read them.
    auto fractionality = [](Real x) { return std::abs(x - std::round(x)); };
    constexpr Real kSmallMatrixValue = 1e-9;
    constexpr Real kPrimalFeasTol = 1e-7;
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    // Inequality pivot rows (#725) are a MIP's only, as HiGHS's rule that
    // finds them is. A row held at a side is met by some optimum, not by
    // every feasible point, so with the proof log on, whose rows must hold
    // at every one, none is taken.
    const bool inequality_pivots = lp.hasIntegers() && work_->proof == nullptr;

    auto isActive = [&](Index k, Real ak) { return !col_removed[k] && ak != 0.0; };
    // HiGHS's rowsizeInteger[r] == rowsize[r], and rowsize[r] >= 2 when
    // `at_least_two`.
    auto rowAllInteger = [&](Index r, bool at_least_two) {
        Index size = 0;
        for (const auto [k, ak] : work_->row(r)) {
            if (!isActive(k, ak)) {
                continue;
            }
            if (!isIntegerCol(k)) {
                return false;
            }
            ++size;
        }
        return !at_least_two || size >= 2;
    };
    // HiGHS's rowCoefficientsIntegral takes a_rk for the multiple of `a`
    // nearest to it when they are within kSmallMatrixValue |a|. Here they must
    // also be within rounding: what is left out otherwise, 1e-9 x_k in a row
    // of 3s, lost an optimum, and an x_j that far from integral grows with
    // every substitution postsolved after it (#990).
    // x_k multiplies the rest, and terms that cancel leave x_j small next to
    // it. So the rests together, each times its column's largest value, may
    // move by kPrimalFeasTol at most both x_j, for its substitution, and the
    // row's activity, for a side rounded to a multiple of `a`. They are exact
    // (fma): a true multiple leaves none, however wide x_k is.
    // Returns the most they move the row's activity by, nothing when a_rk are
    // not integral over `a`.
    auto integralOver = [&](Index r, Real a) -> std::optional<Real> {
        constexpr Real kRoundingRel = 16 * std::numeric_limits<Real>::epsilon();
        const Real scale = 1.0 / a;
        const Real per_rest = std::max(1.0, std::abs(scale));
        Real moved = 0.0;
        for (const auto [k, ak] : work_->row(r)) {
            if (!isActive(k, ak)) {
                continue;
            }
            const Real quotient = ak * scale;
            if (fractionality(quotient) >
                std::min(kSmallMatrixValue, kRoundingRel * std::abs(quotient))) {
                return std::nullopt;
            }
            const Real rest = std::fma(-std::round(quotient), a, ak);
            if (rest != 0.0) {
                moved +=
                    std::abs(rest) * std::max(std::abs(lp.col_lower[k]), std::abs(lp.col_upper[k]));
                if (moved * per_rest > kPrimalFeasTol) {
                    return std::nullopt;
                }
            }
        }
        return moved;
    };

    // HiGHS's MIP rule in HPresolve::colPresolve ("integer columns cannot be
    // used to tighten bounds on dual multipliers"), checked fresh for each
    // pivot as impliedFree is. Column k makes one-sided row r's dual sign
    // implied when r is the only row bounding x_k on one side (the one
    // infinite term, over the rows' original dual bounds, of x_k's dual sum
    // in that direction), r implies x_k's bound on that side, and x_k's cost
    // does not push it away from that side. An integer x_k also needs r all
    // integer, with coefficients integral over a_rk. Some optimum then meets
    // r at its finite side: moving x_k toward that side, in integral steps
    // for an integer x_k, costs nothing and leaves every other row of x_k
    // satisfied until r is met. HiGHS's isLowerImplied takes its primal
    // feasibility tolerance; impliedFree's kFreeTol is used here, as it is
    // for the substituted column.
    auto dualRuleHolds = [&](Index r, Index k, Real ark) -> bool {
        if (isSosMember(k) || (lp.col_type[k] != VarType::Continuous && !isIntegerCol(k))) {
            return false;
        }
        const bool has_lower = std::abs(lp.row_lower[r]) < kHugeBound;
        const bool has_upper = std::abs(lp.row_upper[r]) < kHugeBound;
        if (has_lower == has_upper) {
            return false;  // ranged, an equation, or free: HiGHS's isRanged
        }
        // +1 when row r bounds x_k from below, -1 from above.
        const int dir = (ark > 0.0) == has_lower ? 1 : -1;
        if (dir * sense * lp.obj[k] < 0.0) {
            return false;
        }
        for (const auto [s, as] : work_->col(k)) {
            if (s == r || row_removed[s] || as == 0.0) {
                continue;
            }
            const bool s_lower = std::abs(lp.row_lower[s]) < kHugeBound;
            const bool s_upper = std::abs(lp.row_upper[s]) < kHugeBound;
            if ((as > 0.0) == (dir > 0) ? s_lower : s_upper) {
                return false;  // a second row bounds x_k on that side
            }
        }
        const auto [lo, hi] = impliedByRow(r, k, ark);
        const bool implied = dir > 0 ? std::isfinite(lo) && lo >= lp.col_lower[k] - kFreeTol
                                     : std::isfinite(hi) && hi <= lp.col_upper[k] + kFreeTol;
        if (!implied) {
            return false;
        }
        if (!isIntegerCol(k)) {
            return true;
        }
        // Integral steps reach the side only when it is integral over a_rk
        // too. HiGHS's row presolve has rounded an all-integer row's sides
        // by then; mipx's need not have (#725 review).
        const Real side = has_lower ? lp.row_lower[r] : lp.row_upper[r];
        return rowAllInteger(r, false) && integralOver(r, ark).has_value() &&
               fractionality(side / ark) <= multipleTol(side, ark);
    };

    // The side row i is held at as a pivot row, NaN when it is none (HiGHS's
    // isDualImpliedFree and dualImpliedFreeGetRhsAndRowType): an equation at
    // its upper side, and in a MIP a one-sided row that a column's dual rule
    // holds at its finite side. HiGHS also takes a row whose implied dual
    // bounds (its LP rule, mipx's DualBounds) fix its sign; computed once at
    // the start of the pass they would go stale as it substitutes, and they
    // find 2 rows where the MIP rule finds about 10,000 on physiciansched6-2.
    constexpr Real kNoSide = std::numeric_limits<Real>::quiet_NaN();
    auto pivotSide = [&](Index i) -> Real {
        if (row_removed[i]) {
            return kNoSide;
        }
        if (isEquation(i)) {
            return lp.row_upper[i];
        }
        if (!inequality_pivots) {
            return kNoSide;
        }
        for (const auto [k, ak] : work_->row(i)) {
            if (isActive(k, ak) && dualRuleHolds(i, k, ak)) {
                return std::abs(lp.row_lower[i]) < kHugeBound ? lp.row_lower[i] : lp.row_upper[i];
            }
        }
        return kNoSide;
    };

    enum class Integral { No, Yes, Infeasible };
    Index infeasible_row = -1;  // The row that gave Integral::Infeasible.
    // The least and the greatest n, as reals, for which n |a| can meet row r's
    // sides: to multipleTol, and to the rounding the row carries, which for a
    // small |a| can be more than that.
    auto multiplesWithin = [&](Index r, Real a) -> std::pair<Real, Real> {
        const Real slack = foldedRounding(r);
        const Real inv_a = 1.0 / std::abs(a);
        return {std::ceil((lp.row_lower[r] - slack) * inv_a - multipleTol(lp.row_lower[r], a)),
                std::floor((lp.row_upper[r] + slack) * inv_a + multipleTol(lp.row_upper[r], a))};
    };
    // No multiple of |a| meets row r's sides even to kMultipleRelTol |a|. An
    // x_j within the integrality tolerance can meet sides that are closer to
    // one than that, so those prove nothing infeasible (#992).
    auto missesMultiples = [&](Index r, Real a) -> bool {
        const Real slack = foldedRounding(r);
        const Real inv_a = 1.0 / std::abs(a);
        return std::ceil((lp.row_lower[r] - slack) * inv_a - kMultipleRelTol) >
               std::floor((lp.row_upper[r] + slack) * inv_a + kMultipleRelTol);
    };
    // Row r, once x_j is substituted from another row, holds to the LP's
    // tolerance only, which leaves x_j that over |a_rj| from integral: 5e-6
    // for a miss of 5e-9 and an a_rj of 0.001 (#990). So r proves x_j integral
    // for another pivot row only with an a_rj of at least this.
    // Substitutions postsolved after x_j's can still multiply the 1e-7 left.
    constexpr Real kMinOtherProof = 1.0;
    // HiGHS's isImpliedIntegral (HPresolveImpliedInts.cpp): an integer x_j
    // stays integral once substituted when some equation of x_j has every
    // other column integer, and its coefficients and side are integral over
    // a_rj; with no equation of x_j all integer, when every row of x_j is all
    // integer with coefficients integral over a_rj, whose sides it rounds
    // (its dual detection). A rounded side cuts off no integer point, and
    // one rounded past the other proves the model infeasible.
    auto impliedIntegral = [&](Index j, Index pivot_row) -> Integral {
        bool run_dual_detection = true;
        for (const auto [r, a] : work_->col(j)) {
            if (row_removed[r] || a == 0.0) {
                continue;
            }
            if (!rowAllInteger(r, true)) {
                run_dual_detection = false;
                continue;
            }
            if (!isEquation(r)) {
                continue;
            }
            run_dual_detection = false;
            if (!integralOver(r, a).has_value()) {
                continue;
            }
            // Both sides are read: an equation's may be 1e-8 apart.
            const auto [lowest, highest] = multiplesWithin(r, a);
            if (lowest > highest) {
                if (!missesMultiples(r, a)) {
                    continue;
                }
                infeasible_row = r;
                return Integral::Infeasible;
            }
            // The row is held at its upper side as a pivot.
            if (fractionality(lp.row_upper[r] * (1.0 / a)) <= multipleTol(lp.row_upper[r], a) &&
                (r == pivot_row || std::abs(a) >= kMinOtherProof)) {
                return Integral::Yes;
            }
        }
        if (!run_dual_detection) {
            return Integral::No;
        }
        for (const auto [r, a] : work_->col(j)) {
            if (row_removed[r] || a == 0.0) {
                continue;
            }
            const std::optional<Real> moved = integralOver(r, a);
            if (!moved.has_value()) {
                return Integral::No;
            }
            const auto [lowest, highest] = multiplesWithin(r, a);
            const bool has_upper = std::abs(lp.row_upper[r]) < kHugeBound;
            const bool has_lower = std::abs(lp.row_lower[r]) < kHugeBound;
            Real upper = lp.row_upper[r];
            Real lower = lp.row_lower[r];
            if (has_upper) {
                upper = std::abs(a) * highest;
            }
            if (has_lower) {
                lower = std::abs(a) * lowest;
            }
            // HiGHS leaves this to its next row presolve; mipx checks here.
            if (lower > upper + kPrimalFeasTol) {
                if (!missesMultiples(r, a)) {
                    return Integral::No;
                }
                infeasible_row = r;
                return Integral::Infeasible;
            }
            // The rounding and the tolerance can put a rounded side outside
            // the row's own, for a large |a| by more than the feasibility
            // tolerance. So each side only moves inwards, and not past the
            // row's other one.
            if (has_upper) {
                upper = std::min(lp.row_upper[r], std::max(upper, lp.row_lower[r]));
            }
            if (has_lower) {
                lower = std::max(lp.row_lower[r], std::min(lower, lp.row_upper[r]));
            }
            bool rewritten = false;
            if (lp.row_upper[r] - upper > kSmallMatrixValue) {
                lp.row_upper[r] = upper;
                rewritten = true;
            }
            if (lower - lp.row_lower[r] > kSmallMatrixValue) {
                lp.row_lower[r] = lower;
                rewritten = true;
            }
            if (rewritten) {
                next_dirty_rows[r] = 1;
                addSideRounding(r, 0.0, lp.row_lower[r], lp.row_upper[r]);
                // An integer point may be this far past the new side. The next
                // pivot's rounding of it must know (#990).
                row_rounding_[r] += *moved;
                // Sides this close are read as an equation's, held at the
                // upper one.
                if (isEquation(r)) {
                    row_rounding_[r] += std::abs(lp.row_upper[r] - lp.row_lower[r]);
                }
            }
        }
        return Integral::Yes;
    };

    struct Candidate {
        Index row;
        Index col;
        uint64_t hash;
    };
    std::vector<Candidate> candidates;
    std::vector<int8_t> free_status(lp.num_cols, -1);
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (std::isnan(pivotSide(i))) {
            continue;
        }
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j] || isSosMember(j) || !maySubstitute(j) || std::abs(a) <= kTol ||
                (lp.col_type[j] != VarType::Continuous && !isIntegerCol(j))) {
                continue;
            }
            if (free_status[j] < 0) {
                free_status[j] = impliedFree(j) ? 1 : 0;
            }
            if (free_status[j] != 0) {
                const uint64_t h =
                    mixHash(mixHash(0, static_cast<uint64_t>(i)), static_cast<uint64_t>(j));
                candidates.push_back({i, j, h});
            }
        }
    }

    // HiGHS's order: a row or column of length 2 first, then the smallest
    // product of the lengths, then the smallest of the two; ties by hash.
    std::sort(candidates.begin(), candidates.end(), [&](const Candidate& c1, const Candidate& c2) {
        const Index min1 = std::min(row_active_nnz[c1.row], col_active_nnz[c1.col]);
        const Index min2 = std::min(row_active_nnz[c2.row], col_active_nnz[c2.col]);
        if ((min1 == 2) != (min2 == 2)) {
            return min1 == 2;
        }
        const int64_t prod1 = int64_t{row_active_nnz[c1.row]} * col_active_nnz[c1.col];
        const int64_t prod2 = int64_t{row_active_nnz[c2.row]} * col_active_nnz[c2.col];
        if (prod1 != prod2) {
            return prod1 < prod2;
        }
        if (min1 != min2) {
            return min1 < min2;
        }
        return std::tie(c1.hash, c1.row, c1.col) < std::tie(c2.hash, c2.row, c2.col);
    });

    struct Update {
        Index row;
        Index col;
        Real value;
        bool insert;
        // The new entry's relative error (#729).
        Real rel;
        bool erase;  // x_k cancels out of the row exactly (#716)
    };
    // Each column of the pivot row, by its index in row_cols, and -1 for any
    // other column: set only while a candidate's folds are checked.
    std::vector<Index> pivot_pos(lp.num_cols, -1);
    std::vector<Index> row_cols;
    std::vector<Real> row_coeffs;
    std::vector<Index> other_rows;
    std::vector<Real> other_coeffs;
    std::vector<Real> shifts;
    std::vector<Real> inherited;
    std::vector<Real> coef_rounding_after;
    std::vector<Real> rel_after;
    std::vector<Real> rel_abs_after;
    std::vector<Real> bound_mags;
    std::vector<Update> updates;
    Index fill_failures = 0;

    // How far the activity of row r, x_j folded out of it by `shift` and
    // updates[first..] (pivot_pos marks their columns), can reach from 0 at a
    // point that satisfies its new sides: the side its terms all point to,
    // when every term a_rk x_k has one sign over x_k's bounds (x_k >= 0 or
    // x_k <= 0). -1 when the terms' signs are mixed or that side is infinite.
    auto oneSignedReach = [&](Index r, Index j, Real shift, std::size_t first) -> Real {
        int sign = 0;
        auto addTerm = [&](Index k, Real v) {
            if (v == 0.0) {
                return true;
            }
            int s = 0;
            if (lp.col_lower[k] >= 0.0) {
                s = v > 0.0 ? 1 : -1;
            } else if (lp.col_upper[k] <= 0.0) {
                s = v > 0.0 ? -1 : 1;
            } else {
                return false;
            }
            if (sign == 0) {
                sign = s;
            }
            return sign == s;
        };
        for (const auto [k, v] : work_->row(r)) {
            if (k == j || col_removed[k] || pivot_pos[k] >= 0) {
                continue;
            }
            if (!addTerm(k, v)) {
                return -1.0;
            }
        }
        for (std::size_t u = first; u < updates.size(); ++u) {
            if (!addTerm(updates[u].col, updates[u].value)) {
                return -1.0;
            }
        }
        if (sign == 0) {
            return 0.0;
        }
        const Real side = sign > 0 ? lp.row_upper[r] : lp.row_lower[r];
        if (std::abs(side) >= kHugeBound) {
            return -1.0;
        }
        return std::abs(side - shift);
    };

    bool trial_infeasible = false;
    for (const Candidate& cand : candidates) {
        const Index i = cand.row;
        const Index j = cand.col;
        if (col_removed[j] || !work_->contains(i, j) || std::isnan(pivotSide(i))) {
            continue;
        }
        const Real a = work_->coeff(i, j);
        if (std::abs(a) <= kTol || !std::isfinite(a) || !impliedFree(j)) {
            continue;
        }
        if (isIntegerCol(j)) {
            const Integral integral = impliedIntegral(j, i);
            if (integral == Integral::Infeasible) {
                if (trial) {
                    // Without the trial presolve would not know: the trial
                    // is taken back whole, so that only a kept one tells.
                    trial_infeasible = true;
                    break;
                }
                integerInfeasible(rowDisplaced(infeasible_row));
                return changes;
            }
            if (integral == Integral::No) {
                continue;
            }
        }
        const Index row_size = row_active_nnz[i];
        const Index col_size = col_active_nnz[j];

        row_cols.clear();
        row_coeffs.clear();
        Real row_max = std::abs(a);
        for (const auto [k, ak] : work_->row(i)) {
            if (k == j || col_removed[k] || ak == 0.0) {
                continue;
            }
            row_cols.push_back(k);
            row_coeffs.push_back(ak);
            row_max = std::max(row_max, std::abs(ak));
        }
        other_rows.clear();
        other_coeffs.clear();
        Real col_max = std::abs(a);
        for (const auto [r, ar] : work_->col(j)) {
            if (r == i || row_removed[r]) {
                continue;
            }
            col_max = std::max(col_max, std::abs(ar));
            // An explicit zero needs no row added; x_j's removal drops it.
            if (ar != 0.0) {
                other_rows.push_back(r);
                other_coeffs.push_back(ar);
            }
        }

        // A row or column of length 2 cannot fill in badly: always taken.
        if (row_size != 2 && col_size != 2) {
            // The pivot against the shorter line's largest entry, and failing
            // that against the longer one's.
            const bool row_shorter = row_size < col_size;
            if (std::abs(a) < kPivotThreshold * (row_shorter ? row_max : col_max) &&
                std::abs(a) < kPivotThreshold * (row_shorter ? col_max : row_max)) {
                continue;
            }
            Index fill = -(row_size + col_size - 1);
            for (const Index r : other_rows) {
                for (const Index k : row_cols) {
                    if (!work_->contains(r, k)) {
                        ++fill;
                    }
                }
                if (fill > kMaxFillIn) {
                    break;
                }
            }
            if (fill > kMaxFillIn) {
                // Too much fill again and again: the rows have grown too
                // dense for substitutions.
                if (++fill_failures >= max_fill_failures) {
                    if (!try_long_pass || trial) {
                        break;
                    }
                    trial.emplace(*this, lp, col_removed, row_removed, row_active_nnz,
                                  col_active_nnz, next_dirty_rows, next_dirty_cols, changes);
                    max_fill_failures = kLongPassRefusals;
                }
                continue;
            }
        }

        // The side row i is held at, read after impliedIntegral may have
        // rounded it, as HiGHS's substituteFreeCol reads it.
        const Real t = pivotSide(i);
        if (std::isnan(t)) {
            continue;
        }
        // t / a carries the rounding folded into row i's side over |a|, and
        // each shift carries it times |a_rj| into row r's sides (#680). Only
        // the folds', as in aggregateDoubletonEqualities.
        const Real pivot_rounding = row_rounding_[i];
        // Likewise the rounding of the coefficients folded into row i, which
        // each fold carries into row r's activity times |scale| (#692), and
        // the magnitude each x_k of row i can take, over its finite bounds.
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        const Real pivot_coef_rounding = row_coef_rounding_[i];
        bound_mags.clear();
        for (const Index k : row_cols) {
            Real mag = 0.0;
            for (const Real b : {lp.col_lower[k], lp.col_upper[k]}) {
                if (std::abs(b) < kHugeBound) {
                    mag = std::max(mag, std::abs(b));
                }
            }
            bound_mags.push_back(mag);
        }
        shifts.clear();
        inherited.clear();
        coef_rounding_after.clear();
        rel_after.clear();
        rel_abs_after.clear();
        updates.clear();
        for (std::size_t n = 0; n < row_cols.size(); ++n) {
            pivot_pos[row_cols[n]] = static_cast<Index>(n);
        }
        bool valid = true;
        for (std::size_t m = 0; m < other_rows.size() && valid; ++m) {
            const Index r = other_rows[m];
            const Real scale = -other_coeffs[m] / a;
            const Real shift = other_coeffs[m] * t / a;
            const Real rounding = std::abs(scale) * pivot_rounding;
            if (!std::isfinite(scale) || !std::isfinite(shift) || !std::isfinite(rounding) ||
                foldMovesTooFar(lp, col_removed, r, i, scale, j)) {
                valid = false;
                break;
            }
            // Row r's rounding after this substitution must stay within
            // kMaxShiftRounding: what the row has spent already, side and
            // coefficients, from every fold before this one (so several folds
            // into one row, each small, cannot add up past it), plus this
            // one's: addSideRounding's term when the shift is not 0
            // (shiftRowSides adds it below, full eps over |shift| and the
            // larger new side; a zero shift moves no side), each new entry's (an
            // ulp of its product and of its sum, times |x_k| over x_k's finite
            // bounds), and the pivot row's spent rounding times |scale|, which
            // the fold hands on to row r even when the shift is 0 (#680). The
            // postsolved point misses the original row r by what the reduced
            // one misses plus all that rounding, so a row whose side moves to
            // 1e11 (4.4e-5 of rounding) can hold in the reduced LP and miss
            // the original by more than the feasibility tolerance (#691).
            // With t = 0 the side does not move, but the terms scale a_ik x_k
            // still come into r at 1e11 and cancel, and LP 174381's variant
            // missed its r3 by 1.65e-6 and its optimum by 8e-5 relative
            // (#692). One allowance holds both sides of a ranged row: the side
            // term takes the larger new side, and the spent rounding is the
            // row's, not a side's. A row with no finite side holds anyway.
            // |x_k| is bounded by x_k's finite bounds only: a free x_k counts
            // 0 and a half-bounded one its finite bound, so for those the
            // estimate is a floor, not a bound (x >= 0 with no upper bound
            // counts nothing). Refusing them would refuse nearly every fold;
            // activity bounds would do better. The coefficient rounding is
            // this budget's only: sideRounding, the snaps' tolerance, reads
            // row_rounding_ alone.
            Real new_side = -1.0;
            for (const Real s : {lp.row_lower[r], lp.row_upper[r]}) {
                if (std::abs(s) < kHugeBound) {
                    new_side = std::max(new_side, std::abs(s - shift));
                }
            }
            const Real coef_carried = std::abs(scale) * pivot_coef_rounding;
            Real coef_rounding = 0.0;
            // #729: the same rounding as relative errors, entry by entry,
            // while both rows' are tracked. A new entry a_rk + scale a_ik
            // carries a_rk's error, x_j's (scale a_ik's share of a_rj's
            // error, which x_j = (t - sum a_ik x_k) / a spreads over row i)
            // and a_ik's (the pivot row's, carried as #692 carries it), plus
            // its own rounding: for an insert the product's, exactly (0 when
            // it is exact); for an update u = eps / 2 of the product and of
            // the sum; and u of the product when the scale is not exactly
            // -a_rj / a. Like the per-entry estimate, it is not a bound
            // everywhere: a column another reduction takes out of the row
            // later (a fixing) leaves its error behind uncounted, and so do
            // the pivot row's entries in columns no longer active.
            const bool tracked = std::isfinite(row_coef_rel_[r]) && std::isfinite(row_coef_rel_[i]);
            // a_rj's error and the pivot a's (carried as the rest of row i's
            // is) both reach the new entries through |a_rj x_j|.
            const Real rel_rj = tracked ? entryRel(r, j) + entryRel(i, j) : kInfinity;
            const bool scale_exact = std::fma(scale, a, other_coeffs[m]) == 0.0;
            Real rel_row = tracked ? row_coef_rel_[r] : kInfinity;
            const std::size_t first_update = updates.size();
            for (std::size_t n = 0; n < row_cols.size(); ++n) {
                const Index k = row_cols[n];
                const bool has = work_->contains(r, k);
                const Real a_rk = has ? work_->coeff(r, k) : 0.0;
                const Real value = a_rk + scale * row_coeffs[n];
                // An exact cancellation erases the entry (#716); the product's
                // rounding it drops is charged below, as a kept entry's is.
                const bool erase =
                    options_.enable_aggregator_cancellation && a_rk != 0.0 && value == 0.0;
                if (!erase && (!std::isfinite(value) || std::abs(value) <= kMinEntry)) {
                    valid = false;
                    break;
                }
                const Real prod = std::abs(scale * row_coeffs[n]);
                coef_rounding += kEps * (prod + std::abs(value)) * bound_mags[n];
                Real rel = kInfinity;
                if (erase) {
                    // No relative error describes an erased entry: unless its
                    // terms carry none and the product is exact, the row's
                    // per-entry estimate no longer covers its rounding.
                    if (tracked && (entryRel(r, k) != 0.0 || rel_rj + entryRel(i, k) != 0.0 ||
                                    std::fma(scale, row_coeffs[n], a_rk) != 0.0 || !scale_exact)) {
                        rel_row = kInfinity;
                    }
                } else if (tracked) {
                    Real own = has ? 0.5 * kEps * (prod + std::abs(value))
                                   : std::abs(std::fma(scale, row_coeffs[n], -value));
                    if (!scale_exact) {
                        own += 0.5 * kEps * prod;
                    }
                    rel =
                        (entryRel(r, k) * std::abs(a_rk) + (rel_rj + entryRel(i, k)) * prod + own) /
                        std::abs(value);
                    rel_row = std::max(rel_row, rel);
                }
                updates.push_back({r, k, value, !has, rel, erase});
            }
            if (!valid) {
                break;
            }
            const Real side_term = shift != 0.0 ? kEps * (std::abs(shift) + new_side) : 0.0;
            // In #692's order: a sum in any other could round across the
            // budget and refuse a fold this check took before #729.
            const Real total = row_rounding_[r] + row_coef_rounding_[r] + side_term + rounding +
                               coef_carried + coef_rounding;
            const Real side_spent = row_rounding_[r] + side_term + rounding;
            // Row r's coefficient rounding after the fold, as the per-entry
            // estimate keeps it.
            Real coef_after = row_coef_rounding_[r] + (coef_carried + coef_rounding);
            // Activity no coefficient carries: x_j's error term times t, and
            // the pivot row's own such error, times |scale|.
            const Real rel_abs = tracked ? row_coef_rel_abs_[r] + rel_rj * std::abs(shift) +
                                               std::abs(scale) * row_coef_rel_abs_[i]
                                         : kInfinity;
            bool accept = std::isfinite(coef_carried + coef_rounding) &&
                          (!(new_side >= 0.0) || total <= kMaxShiftRounding);
            // Refused on the per-entry estimate: when every term a_rk x_k of
            // the folded row has one sign over x_k's bounds, sum |a_rk x_k|
            // is |activity|, at most the side it is bounded by, so the
            // coefficients' rounding is at most rel_row times that side.
            if (!accept && new_side >= 0.0 && side_spent <= kMaxShiftRounding &&
                std::isfinite(rel_row) && std::isfinite(rel_abs)) {
                const Real reach = oneSignedReach(r, j, shift, first_update);
                const Real coef_bound = rel_abs + rel_row * reach;
                accept = reach >= 0.0 && side_spent + coef_bound <= kMaxRelCoefRounding;
                // The bound that took it is the row's whole coefficient
                // rounding: kept instead of the estimate, which may be
                // infinite (x_k >= 0 unbounded above) and would make the
                // doubleton fold refuse every later fold through row r.
                coef_after = coef_bound;
            }
            if (!accept) {
                valid = false;
                break;
            }
            shifts.push_back(shift);
            inherited.push_back(rounding);
            coef_rounding_after.push_back(coef_after);
            rel_after.push_back(rel_row);
            rel_abs_after.push_back(rel_abs);
        }
        for (const Index k : row_cols) {
            pivot_pos[k] = -1;
        }
        if (!valid) {
            continue;
        }
        // Only a substitution ends a run of fill refusals (as in HiGHS, where
        // nothing refuses a pair after its fill test).
        if (row_size != 2 && col_size != 2) {
            fill_failures = 0;
        }

        const Real cj = lp.obj[j];
        if (cj != 0.0) {
            lp.obj_offset += cj * t / a;
            noteOffset(lp.obj_offset);
            for (std::size_t n = 0; n < row_cols.size(); ++n) {
                lp.obj[row_cols[n]] = substitutedCost(lp.obj[row_cols[n]], cj, row_coeffs[n], a);
                largest_cost_ = std::max(largest_cost_, std::abs(lp.obj[row_cols[n]]));
            }
            lp.obj[j] = 0.0;
        }
        if (auto* proof = work_->proof) {
            // The working aggregator omits explicit zeros from other_rows.
            // A rounded zero may still carry a coefficient in the proof.
            for (const auto [r, unused] : work_->col(j)) {
                if (r != i && !row_removed[r]) {
                    proof->substitute(r, i, j);
                }
            }
        }
        for (std::size_t m = 0; m < other_rows.size(); ++m) {
            // A zero shift moves no side and rounds nothing: the check
            // charged it nothing, so nothing is recorded either.
            if (shifts[m] != 0.0) {
                shiftRowSides(lp, other_rows[m], shifts[m]);
            }
            row_rounding_[other_rows[m]] += inherited[m];
            row_coef_rounding_[other_rows[m]] = coef_rounding_after[m];
            row_displacement_[other_rows[m]] +=
                std::abs(other_coeffs[m] / a) * pivotDisplacement(lp, i);
            row_coef_rel_[other_rows[m]] = rel_after[m];
            row_coef_rel_abs_[other_rows[m]] = rel_abs_after[m];
            setEntryRel(other_rows[m], j, 0.0);
        }
        // Safe to insert: no walk of these rows or columns is open.
        for (const Update& u : updates) {
            // An erased entry's (#716) has rel infinite: its error goes too.
            setEntryRel(u.row, u.col, std::isfinite(u.rel) ? u.rel : 0.0);
            if (u.erase) {
                if (work_->erase(u.row, u.col)) {
                    --row_active_nnz[u.row];
                    --col_active_nnz[u.col];
                    ++stats_.aggregator_cancellations;
                    // Row r's walk below no longer reaches x_k.
                    next_dirty_cols[u.col] = 1;
                }
                continue;
            }
            work_->set(u.row, u.col, u.value);
            if (u.insert) {
                ++row_active_nnz[u.row];
                ++col_active_nnz[u.col];
                ++stats_.aggregator_fill_in;
            }
        }
        for (const Index r : other_rows) {
            activity[r].valid = false;
            next_dirty_rows[r] = 1;
            markColsInRow(*work_, r, col_removed, next_dirty_cols);
        }

        const bool integral = isIntegerCol(j);
        Real other_coeff = 0.0;
        if (integral) {
            for (const auto [r, a_rj] : work_->col(j)) {
                if (r != i && !row_removed[r]) {
                    other_coeff = std::max(other_coeff, std::abs(a_rj));
                }
            }
        }
        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);

        ++stats_.vars_removed;
        ++stats_.rows_removed;
        ++changes;
        postsolve_stack_.push(PostsolveFreeColSubstitution{
            j, i, a, t, std::move(row_cols), std::move(row_coeffs), integral, other_coeff});
        row_cols.clear();
        row_coeffs.clear();
    }

    if (trial) {
        const bool keep =
            !trial_infeasible &&
            2 * AggregatorTrial::activeEntries(row_removed, row_active_nnz) <= trial->entries;
        if (keep) {
            work_->keepTrial();
            ++stats_.aggregator_long_passes;
        } else {
            work_->undoTrial();
            lp.row_lower = std::move(trial->row_lower);
            lp.row_upper = std::move(trial->row_upper);
            lp.obj = std::move(trial->obj);
            lp.obj_offset = trial->obj_offset;
            col_removed = std::move(trial->col_removed);
            row_removed = std::move(trial->row_removed);
            row_active_nnz = std::move(trial->row_active_nnz);
            col_active_nnz = std::move(trial->col_active_nnz);
            next_dirty_rows = std::move(trial->next_dirty_rows);
            next_dirty_cols = std::move(trial->next_dirty_cols);
            row_scale_ = std::move(trial->row_scale);
            row_rounding_ = std::move(trial->row_rounding);
            row_coef_rounding_ = std::move(trial->row_coef_rounding);
            row_displacement_ = std::move(trial->row_displacement);
            row_coef_rel_ = std::move(trial->row_coef_rel);
            row_coef_rel_abs_ = std::move(trial->row_coef_rel_abs);
            for (const auto& [key, rel] : std::views::reverse(trial->entry_rel)) {
                if (rel > 0.0) {
                    entry_coef_rel_[key] = rel;
                } else {
                    entry_coef_rel_.erase(key);
                }
            }
            offset_terms_ = trial->offset_terms;
            noted_offset_ = trial->noted_offset;
            largest_cost_ = trial->largest_cost;
            stats_ = trial->stats;
            postsolve_stack_.truncate(trial->postsolve_size);
            changes = trial->changes;
        }
        ++stats_.aggregator_long_pass_trials;
    }
    return changes;
}

// HiGHS 1.16.1's sparsify (HPresolve::sparsify, HPresolveSparsify.cpp), #730.
// For each active equation, shortest first (HiGHS's equations set, ordered by
// row length then index, as a snapshot), every other row r holding the
// equation's sparsest column is a candidate: each entry of the equation that
// r also holds proposes the multiple -a_rk / a_eq,k (at most 1e3 in size),
// proposals within sqrt(1e-7) / |a_eq,k| of each other count as one when
// their sum is at most 1e-9 and spoil it otherwise, and the multiple that
// cancels the most entries (the smallest of equals) is taken when it cancels
// more than r misses of the equation's columns. A miss is fill-in: at most
// one, none when a continuous equation would fill an integer row, and never
// a general integer column. Row r then takes the multiple of the equation,
// its sides the multiple of the rhs, and a sum at or below 1e-9 cancels.
// HiGHS's second scan, through the second sparsest column for rows without
// the sparsest one, adds no row in 1.16.1: its loop also looks the sparsest
// column up in the row, finds it missing and skips the row. It is left out.
// Beyond HiGHS, a row whose rounding would pass the aggregator's budget
// (kMaxShiftRounding, #691) is not changed.
Index Presolver::sparsify(LpProblem& lp, std::vector<bool>& col_removed,
                          std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                          std::vector<Index>& col_active_nnz, std::vector<uint8_t>& next_dirty_rows,
                          std::vector<uint8_t>& next_dirty_cols) {
    // HiGHS's limits: the multiple's size, small_matrix_value, and
    // sqrt(primal_feasibility_tolerance) at its default 1e-7.
    constexpr Real kMaxScale = 1e3;
    constexpr Real kSmallMatrixValue = 1e-9;
    const Real min_nonzero_val = std::sqrt(1e-7);
    constexpr Real kMaxShiftRounding = 0.1 * heuristic_detail::kFeasTol;
    constexpr Real kEps = std::numeric_limits<Real>::epsilon();
    Index changes = 0;

    auto isInteger = [&](Index j) {
        return lp.col_type[j] == VarType::Integer || lp.col_type[j] == VarType::Binary;
    };
    // HiGHS's rowsizeInteger, counted when first asked and again once the
    // row changes.
    std::vector<Index> row_int(lp.num_rows, -1);
    auto rowInt = [&](Index r) {
        if (row_int[r] < 0) {
            Index n = 0;
            for (const auto [k, v] : work_->row(r)) {
                if (!col_removed[k] && v != 0.0 && isInteger(k)) {
                    ++n;
                }
            }
            row_int[r] = n;
        }
        return row_int[r];
    };

    std::vector<std::pair<Index, Index>> equations;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (!row_removed[i] && lp.row_lower[i] == lp.row_upper[i] &&
            std::abs(lp.row_lower[i]) < kHugeBound) {
            equations.emplace_back(row_active_nnz[i], i);
        }
    }
    std::sort(equations.begin(), equations.end());

    std::vector<std::pair<Index, Real>> eq_entries;
    std::vector<Real> bound_mags;
    std::map<Real, Index> possible_scales;
    std::vector<std::pair<Index, Real>> sparsify_rows;
    std::vector<Index> small_rows;
    for (const auto& [unused_size, eqrow] : equations) {
        if (infeasible_ || deadline_.passed()) {
            break;
        }
        if (row_removed[eqrow] || lp.row_lower[eqrow] != lp.row_upper[eqrow]) {
            continue;
        }
        eq_entries.clear();
        for (const auto [k, v] : work_->row(eqrow)) {
            if (!col_removed[k] && v != 0.0) {
                eq_entries.emplace_back(k, v);
            }
        }
        if (eq_entries.size() < 2) {
            continue;
        }
        // HiGHS walks the row in column order; the first of equal lengths wins.
        std::sort(eq_entries.begin(), eq_entries.end());
        Index sparsest = -1;
        Index sparsest_len = std::numeric_limits<Index>::max();
        for (const auto& [k, v] : eq_entries) {
            if (col_active_nnz[k] < sparsest_len) {
                sparsest = k;
                sparsest_len = col_active_nnz[k];
            }
        }

        sparsify_rows.clear();
        for (const auto [cand, cand_sparsest] : work_->col(sparsest)) {
            if (cand == eqrow || row_removed[cand] || cand_sparsest == 0.0) {
                continue;
            }
            possible_scales.clear();
            Index misses = 0;
            // No fill-in where a continuous equation would cancel a row that
            // has integers: HiGHS saw cut performance deteriorate.
            Index max_misses = 1;
            if (rowInt(eqrow) == 0 && rowInt(cand) != 0) {
                --max_misses;
            }
            for (const auto& [k, v] : eq_entries) {
                Real cand_val = cand_sparsest;
                if (k != sparsest) {
                    cand_val = work_->coeff(cand, k);
                    if (cand_val == 0.0) {
                        if (isInteger(k) && lp.col_upper[k] - lp.col_lower[k] > 1.5) {
                            misses = 2;  // No fill-in of general integers.
                            break;
                        }
                        ++misses;
                        if (misses > max_misses) {
                            break;
                        }
                        continue;
                    }
                }
                const Real scale = -cand_val / v;
                if (std::abs(scale) > kMaxScale) {
                    continue;
                }
                const Real tolerance = min_nonzero_val / std::abs(v);
                const auto it = possible_scales.lower_bound(scale - tolerance);
                if (it != possible_scales.end() && std::abs(it->first - scale) <= tolerance) {
                    // A scale this close could leave a value below the
                    // threshold: counted when this entry cancels under it,
                    // marked numerically bad (-1) when not.
                    if (it->second == -1) {
                        continue;
                    }
                    if (std::abs(it->first * v + cand_val) <= kSmallMatrixValue) {
                        it->second += 1;
                    } else {
                        it->second = -1;
                    }
                } else {
                    possible_scales.emplace(scale, 1);
                }
            }
            if (misses > max_misses || possible_scales.empty()) {
                continue;
            }
            Index num_cancel = 0;
            Real scale = 0.0;
            for (const auto& [s, n] : possible_scales) {
                if (n <= misses) {
                    continue;
                }
                if (n > num_cancel || (n == num_cancel && std::abs(s) < std::abs(scale))) {
                    scale = s;
                    num_cancel = n;
                }
            }
            if (num_cancel > misses) {
                sparsify_rows.emplace_back(cand, scale);
            }
        }
        if (sparsify_rows.empty()) {
            continue;
        }

        const Real rhs = lp.row_lower[eqrow];
        bound_mags.clear();
        for (const auto& [k, v] : eq_entries) {
            Real mag = 0.0;
            for (const Real b : {lp.col_lower[k], lp.col_upper[k]}) {
                if (std::abs(b) < kHugeBound) {
                    mag = std::max(mag, std::abs(b));
                }
            }
            bound_mags.push_back(mag);
        }
        small_rows.clear();
        for (const auto& [r, scale] : sparsify_rows) {
            // The rounding the row would spend, charged as the aggregator
            // charges a fold (#691): the side's, the equation's carried side
            // and coefficient rounding times |scale|, and per entry an ulp of
            // the product and of the sum times |x_k|, or for a cancelled
            // entry the value dropped and the product's ulp.
            const Real shift = scale * rhs;
            Real new_side = -1.0;
            for (const Real s : {lp.row_lower[r], lp.row_upper[r]}) {
                if (std::abs(s) < kHugeBound) {
                    new_side = std::max(new_side, std::abs(std::fma(scale, rhs, s)));
                }
            }
            const Real side_term = shift != 0.0 ? kEps * (std::abs(shift) + new_side) : 0.0;
            const Real carried_side = std::abs(scale) * row_rounding_[eqrow];
            const Real carried_coef = std::abs(scale) * row_coef_rounding_[eqrow];
            Real coef_rounding = 0.0;
            for (std::size_t n = 0; n < eq_entries.size(); ++n) {
                const Index k = eq_entries[n].first;
                const Real prod = scale * eq_entries[n].second;
                const Real a_rk = work_->coeff(r, k);
                const Real sum = a_rk + prod;
                if (a_rk != 0.0 && std::abs(sum) <= kSmallMatrixValue) {
                    coef_rounding += (std::abs(sum) + kEps * std::abs(prod)) * bound_mags[n];
                } else {
                    coef_rounding += kEps * (std::abs(prod) + std::abs(sum)) * bound_mags[n];
                }
            }
            const Real total = row_rounding_[r] + row_coef_rounding_[r] + side_term + carried_side +
                               carried_coef + coef_rounding;
            if (!std::isfinite(shift) || !std::isfinite(total) ||
                (new_side >= 0.0 && total > kMaxShiftRounding) ||
                foldMovesTooFar(lp, col_removed, r, eqrow, scale, -1)) {
                continue;
            }

            if (auto* proof = work_->proof) {
                proof->addMultiple(r, eqrow, scale);
            }
            // HiGHS adds the multiple to the sides in double-double: one
            // rounding, as fma's.
            if (!std::isinf(lp.row_lower[r])) {
                lp.row_lower[r] = std::fma(scale, rhs, lp.row_lower[r]);
            }
            if (!std::isinf(lp.row_upper[r])) {
                lp.row_upper[r] = std::fma(scale, rhs, lp.row_upper[r]);
            }
            if (shift != 0.0) {
                row_scale_[r] = std::max(row_scale_[r], std::abs(shift));
                addSideRounding(r, shift, lp.row_lower[r], lp.row_upper[r]);
            }
            row_rounding_[r] += carried_side;
            row_coef_rounding_[r] += carried_coef + coef_rounding;
            row_displacement_[r] += std::abs(scale) * row_displacement_[eqrow];
            // This fold keeps no per-entry errors (#729).
            row_coef_rel_[r] = std::numeric_limits<Real>::infinity();
            for (const auto& [k, v] : eq_entries) {
                const Real prod = scale * v;
                const bool has = work_->contains(r, k);
                const Real a_rk = has ? work_->coeff(r, k) : 0.0;
                const Real sum = a_rk + prod;
                if (a_rk != 0.0 && std::abs(sum) <= kSmallMatrixValue) {
                    if (work_->erase(r, k)) {
                        --row_active_nnz[r];
                        --col_active_nnz[k];
                        ++stats_.sparsify_nonzeros_removed;
                        next_dirty_cols[k] = 1;
                    }
                    continue;
                }
                if (sum == a_rk) {
                    continue;  // prod is 0 or below an ulp of a_rk.
                }
                work_->set(r, k, sum);
                if (!has) {
                    ++row_active_nnz[r];
                    ++col_active_nnz[k];
                    --stats_.sparsify_nonzeros_removed;
                }
            }
            row_int[r] = -1;
            next_dirty_rows[r] = 1;
            markColsInRow(*work_, r, col_removed, next_dirty_cols);
            ++changes;
            if (row_active_nnz[r] <= 2) {
                small_rows.push_back(r);
            }
        }

        // HiGHS removes the row singletons and doubleton equations this left
        // before the next equation.
        if (!small_rows.empty()) {
            // Their column fixings and substitutions change other rows'
            // integer counts: those rows all hold a column of a small row.
            for (const Index r : small_rows) {
                for (const auto [k, unused_v] : work_->row(r)) {
                    for (const auto [i, unused_a] : work_->col(k)) {
                        row_int[i] = -1;
                    }
                }
            }
            stats_.singleton_row_changes +=
                removeSingletonRows(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                    small_rows, next_dirty_rows, next_dirty_cols);
            if (options_.enable_doubleton_aggregation && !infeasible_) {
                stats_.doubleton_eq_changes += aggregateDoubletonEqualities(
                    lp, col_removed, row_removed, row_active_nnz, col_active_nnz, small_rows,
                    next_dirty_rows, next_dirty_cols);
            }
        }
    }
    return changes;
}

// The preferred-endpoint case of singleton column stuffing (#450). With the
// other columns held fixed, these continuous singletons form a fractional
// knapsack in row activity. A prefix in descending gain per unit of activity
// can be filled in an optimum if its combined capacity fits even at the worst
// activity of the other columns. Their integer values need not change.
Index Presolver::stuffMipSingletonColumns(LpProblem& lp, const std::vector<bool>& col_removed,
                                          const std::vector<bool>& row_removed,
                                          const std::vector<Index>& row_active_nnz,
                                          const std::vector<Index>& col_active_nnz,
                                          std::vector<uint8_t>& next_dirty_cols) {
    struct Candidate {
        Index col;
        Real preference;
        Real preferred_bound;
        Real coefficient_magnitude;
        Real width_upper;
    };
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    const auto addUpper = [](Real activity, Real coefficient, Real value) {
        return std::nextafter(std::fma(coefficient, value, activity), kInf);
    };
    Index changes = 0;
    std::vector<Candidate> candidates;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (row_removed[i] || row_active_nnz[i] < 2) {
            continue;
        }
        const Real lower = lp.row_lower[i];
        const Real upper = lp.row_upper[i];
        const bool upper_only = lower == -kInf && std::isfinite(upper);
        const bool lower_only = upper == kInf && std::isfinite(lower);
        if (!upper_only && !lower_only) {
            continue;
        }
        const Real direction = upper_only ? 1.0 : -1.0;
        const Real rhs = upper_only ? upper : -lower;
        Real activity_upper = 0.0;
        candidates.clear();
        for (const auto [j, coeff] : work_->row(i)) {
            if (col_removed[j] || coeff == 0.0) {
                continue;
            }
            const Real a = direction * coeff;
            const Real cost = sense * lp.obj[j];
            const Real lb = lp.col_lower[j];
            const Real ub = lp.col_upper[j];
            if (!std::isfinite(a) || !(lb <= ub)) {
                activity_upper = kInf;
                break;
            }
            const Real at_max = a > 0.0 ? ub : lb;
            const Real at_min = a > 0.0 ? lb : ub;
            const bool prefers_more_activity = a > 0.0 ? cost < 0.0 : cost > 0.0;
            if (col_active_nnz[j] == 1 && lp.col_type[j] == VarType::Continuous &&
                prefers_more_activity && std::isfinite(cost) && std::isfinite(lb) &&
                std::isfinite(ub) && lb < ub) {
                const Real width_upper = std::nextafter(ub - lb, kInf);
                candidates.push_back({j, std::abs(cost / a), at_max, std::abs(a), width_upper});
                activity_upper = addUpper(activity_upper, a, at_min);
            } else {
                activity_upper = addUpper(activity_upper, a, at_max);
            }
        }
        if (candidates.empty() || !(activity_upper < rhs)) {
            continue;
        }
        std::ranges::sort(candidates, std::greater{}, &Candidate::preference);
        // Rounded ratios preserve strict order, but equal rounded values
        // can hide distinct exact ratios. Require the whole tied group to fit.
        for (std::size_t first = 0; first < candidates.size();) {
            std::size_t end = first;
            do {
                const auto& c = candidates[end++];
                activity_upper = addUpper(activity_upper, c.coefficient_magnitude, c.width_upper);
            } while (end < candidates.size() &&
                     candidates[end].preference == candidates[first].preference);
            if (!(activity_upper < rhs)) {
                break;
            }
            for (; first < end; ++first) {
                const auto& c = candidates[first];
                lp.col_lower[c.col] = c.preferred_bound;
                lp.col_upper[c.col] = c.preferred_bound;
                next_dirty_cols[c.col] = 1;  // Ordinary fixed-column elimination and postsolve.
                ++changes;
            }
        }
    }
    return changes;
}

// Lowering x helps all its upper rows. In its lower row, raising the
// singleton by the same amount preserves activity until the singleton
// hits its cap. The box certificate covers that case, and the exchange
// never raises the objective in minimization coordinates.
Index Presolver::fixMipSingletonExchanges(LpProblem& lp, const std::vector<bool>& col_removed,
                                          const std::vector<bool>& row_removed,
                                          const std::vector<Index>& col_active_nnz,
                                          std::vector<uint8_t>& next_dirty_cols) {
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    const auto minTerm = [&](Index col, Real a) {
        return a * (a > 0.0 ? lp.col_lower[col] : lp.col_upper[col]);
    };
    const auto roundDown = [](Real value) { return std::nextafter(value, -kInf); };
    const auto isSingleton = [&](Index col, Index shared_row) {
        if (col_active_nnz[col] > 1) {
            for (const auto [row, coefficient] : work_->col(col)) {
                if (row != shared_row && !row_removed[row] && coefficient != 0.0) {
                    return false;
                }
            }
        }
        return true;
    };
    std::vector<std::pair<Index, Real>> singletons;
    std::unordered_map<Real, Real> cheapest;
    Index changes = 0;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Real rhs = lp.row_lower[i];
        if (row_removed[i] || lp.row_upper[i] != kInf || !std::isfinite(rhs)) {
            continue;
        }
        singletons.clear();
        Real minimum = 0.0;
        Index nonfinite_terms = 0;
        for (const auto [col, a] : work_->row(i)) {
            if (col_removed[col] || a == 0.0) {
                continue;
            }
            const Real lb = lp.col_lower[col];
            const Real ub = lp.col_upper[col];
            const Real cost = sense * lp.obj[col];
            if (!std::isfinite(a) || !(lb <= ub)) {
                minimum = -kInf;
                break;
            }
            const Real term = minTerm(col, a);
            if (std::isfinite(term)) {
                minimum = roundDown(minimum + roundDown(term));
            } else {
                ++nonfinite_terms;
            }
            if (a > 0.0 && lp.col_type[col] == VarType::Continuous && std::isfinite(ub) &&
                lb < ub && std::isfinite(cost) && cost >= 0.0 && isSingleton(col, i)) {
                singletons.emplace_back(col, a);
            }
        }
        if (singletons.empty() || !std::isfinite(minimum) || nonfinite_terms > 1) {
            continue;
        }

        cheapest.clear();
        for (const auto [col, a] : singletons) {
            const Real term = minTerm(col, a);
            const Real cap = a * lp.col_upper[col];
            // Remove an upper estimate of this singleton's minimum term,
            // or leave the sum alone if that term was excluded.
            const bool finite_term = std::isfinite(term);
            if (nonfinite_terms > static_cast<Index>(!finite_term) || !std::isfinite(cap)) {
                continue;
            }
            const Real rest =
                finite_term ? roundDown(minimum - std::nextafter(term, kInf)) : minimum;
            const Real activity = roundDown(rest + roundDown(cap));
            if (!std::isfinite(activity) || !(activity > rhs)) {
                continue;
            }
            const Real cost = sense * lp.obj[col];
            const auto [it, inserted] = cheapest.try_emplace(a, cost);
            if (!inserted) {
                it->second = std::min(it->second, cost);
            }
        }
        if (cheapest.empty()) {
            continue;
        }

        for (const auto [col, a] : work_->row(i)) {
            const Real lb = lp.col_lower[col];
            const Real cost = sense * lp.obj[col];
            if (col_removed[col] || col_active_nnz[col] < 2 ||
                lp.col_type[col] != VarType::Continuous || !std::isfinite(lb) ||
                !(lb < lp.col_upper[col]) || !std::isfinite(cost)) {
                continue;
            }
            const auto replacement = cheapest.find(a);
            if (replacement == cheapest.end() || !(replacement->second < cost)) {
                continue;
            }
            // The ordinary fixed-column pass folds these shifts into the
            // sides and objective. Reject huge shifts so a batch of fixes
            // cannot overflow those updates.
            if (!(std::abs(a * lb) < kHugeBound && std::abs(lp.obj[col] * lb) < kHugeBound)) {
                continue;
            }
            bool helps_other_rows = true;
            bool has_other_row = false;
            for (const auto [row, coeff] : work_->col(col)) {
                if (row == i || row_removed[row] || coeff == 0.0) {
                    continue;
                }
                has_other_row = true;
                const Real upper = lp.row_upper[row];
                if (!(coeff > 0.0 && std::isfinite(coeff)) || lp.row_lower[row] != -kInf ||
                    !std::isfinite(upper) || !(std::abs(coeff * lb) < kHugeBound)) {
                    helps_other_rows = false;
                    break;
                }
            }
            if (has_other_row && helps_other_rows) {
                lp.col_upper[col] = lb;
                next_dirty_cols[col] = 1;  // Ordinary fixed-column elimination and postsolve.
                ++changes;
            }
        }
    }
    return changes;
}

void Presolver::shiftRowSides(LpProblem& lp, Index row, Real shift) {
    if (!std::isinf(lp.row_lower[row])) {
        lp.row_lower[row] -= shift;
    }
    if (!std::isinf(lp.row_upper[row])) {
        lp.row_upper[row] -= shift;
    }
    row_scale_[row] = std::max(row_scale_[row], std::abs(shift));
    addSideRounding(row, shift, lp.row_lower[row], lp.row_upper[row]);
}

void Presolver::addSideRounding(Index row, Real shift, Real lo, Real up) {
    // The term itself is a rounded product (half an ulp of it), and each
    // side's difference rounds by half an ulp of the new side. Summed, not
    // maxed: k folds at a growing side round by up to k of them (#669 review).
    // A side at or past kHugeBound (1e30 as an MPS file stores infinity) is
    // none: it would let the rounding-only snaps accept real crossings (#680).
    Real side = 0.0;
    for (const Real s : {lo, up}) {
        if (std::abs(s) < kHugeBound) {
            side = std::max(side, std::abs(s));
        }
    }
    row_rounding_[row] += std::numeric_limits<Real>::epsilon() * (std::abs(shift) + side);
}

void Presolver::chargeFixing(Index row, Real displacement) {
    row_coef_rounding_[row] += std::abs(displacement);
    row_coef_rel_abs_[row] += std::abs(displacement);
    row_displacement_[row] += std::abs(displacement);
    row_displaced_ = row_displaced_ || rowDisplaced(row);
}

Real Presolver::pivotDisplacement(const LpProblem& lp, Index row) const {
    // Sides up to kTol apart count as an equation, held at one of them. Only a
    // MIP's folds are held to the limits, so an LP does not count it.
    const Real width = lp.row_upper[row] - lp.row_lower[row];
    return row_displacement_[row] + (mip_ && width > 0.0 && width <= kTol ? width : 0.0);
}

bool Presolver::foldMovesTooFar(const LpProblem& lp, const std::vector<bool>& col_removed,
                                Index row, Index pivot_row, Real scale, Index gone) const {
    // An entry of both rows that the fold takes to at most this has cancelled:
    // what is left of it, if the caller keeps it at all, is rounding.
    constexpr Real kCancelled = 1e-9;
    if (!mip_) {
        return false;
    }
    const Real carried = std::abs(scale) * pivotDisplacement(lp, pivot_row);
    if (carried == 0.0) {
        return false;
    }
    const Real move = row_displacement_[row] + carried;
    const auto cuts = [&](Index l, Real a) {
        return l != gone && a != 0.0 && movesTooFarFor(a, move) && !col_removed[l] &&
               lp.col_lower[l] != lp.col_upper[l];
    };
    for (const auto [l, a] : work_->row(row)) {
        const Real added = work_->contains(pivot_row, l) ? scale * work_->coeff(pivot_row, l) : 0.0;
        const Real sum = a + added;
        if ((added == 0.0 || std::abs(sum) > kCancelled) && cuts(l, sum)) {
            return true;
        }
    }
    for (const auto [l, a] : work_->row(pivot_row)) {
        if (!work_->contains(row, l) && cuts(l, scale * a)) {
            return true;
        }
    }
    return false;
}

bool Presolver::moveCarriesTooFar(const LpProblem& lp, const std::vector<bool>& col_removed,
                                  const std::vector<bool>& row_removed, Index row, Real move,
                                  Index gone, MoveScan& scan) const {
    // Entries read in one pass, some tens of milliseconds. Past that every
    // further move is refused, which only leaves a column or a row in.
    constexpr std::int64_t kMaxWork = 20'000'000;
    if (scan.smallest.empty()) {
        scan.smallest.assign(lp.num_rows, -1.0);
        scan.direct.assign(lp.num_rows, 0.0);
        scan.pending.assign(lp.num_rows, 0.0);
        scan.here.assign(lp.num_rows, 0.0);
    }
    const auto movedBefore = [&](Index r) {
        return row_displacement_[r] + row_carried_[r] + scan.pending[r];
    };
    const Real total = movedBefore(row) + move;
    if (movesRowTooFar(*work_, lp, col_removed, row, total,
                       [gone](Index l) { return l == gone; })) {
        return true;
    }
    if (scan.gone != gone) {
        for (const Index r : scan.direct_rows) {
            scan.direct[r] = 0.0;
        }
        scan.direct_rows.clear();
        scan.gone = gone;
        if (gone >= 0) {
            for (const auto [r, c] : work_->col(gone)) {
                scan.direct[r] = std::abs(c);
                scan.direct_rows.push_back(r);
            }
        }
    }
    const Real gone_move = gone >= 0 ? move / scan.direct[row] : 0.0;
    for (const auto [j, a] : work_->row(row)) {
        // The check above holds an integer column in place: the move is far
        // less than its unit.
        if (j == gone || col_removed[j] || a == 0.0 || lp.col_type[j] != VarType::Continuous ||
            lp.col_lower[j] == lp.col_upper[j]) {
            continue;
        }
        for (const auto [other, b] : work_->col(j)) {
            if (++scan.work > kMaxWork) {
                return true;
            }
            if (other == row || row_removed[other] || b == 0.0) {
                continue;
            }
            // The row's earlier moves go on through x_j too, and not all were
            // counted there: a hundred fixings, each within the limits, add up,
            // in one row or in a hundred that share a neighbour.
            const Real ratio = std::abs(b / a);
            const Real carried =
                movedBefore(other) + total * ratio + gone_move * scan.direct[other];
            Real& smallest = scan.smallest[other];
            if (smallest < 0.0) {
                smallest = kInf;
                for (const auto [l, c] : work_->row(other)) {
                    ++scan.work;
                    if (c != 0.0 && !col_removed[l] && lp.col_lower[l] != lp.col_upper[l]) {
                        smallest = std::min(smallest, std::abs(c));
                    }
                }
            }
            // The smallest may be of a column fixed since, or of these two.
            if (movesTooFarFor(smallest, carried)) {
                scan.work += static_cast<std::int64_t>(work_->rowIds(other).size());
                if (movesRowTooFar(*work_, lp, col_removed, other, carried,
                                   [j, gone](Index l) { return l == j || l == gone; })) {
                    return true;
                }
            }
            // The row's columns share its move, so the other row takes on no
            // more than the one that carries the most into it would alone.
            if (scan.here[other] == 0.0) {
                scan.here_rows.push_back(other);
            }
            scan.here[other] = std::max(scan.here[other], move * ratio);
        }
    }
    for (const Index r : scan.here_rows) {
        if (scan.pending[r] == 0.0) {
            scan.pending_rows.push_back(r);
        }
        scan.pending[r] += scan.here[r];
        scan.here[r] = 0.0;
    }
    scan.here_rows.clear();
    return false;
}

void Presolver::settleCarries(MoveScan& scan, bool made) {
    for (const Index r : scan.pending_rows) {
        if (made) {
            row_carried_[r] += scan.pending[r];
        }
        scan.pending[r] = 0.0;
    }
    scan.pending_rows.clear();
    // Left by a call that refused.
    for (const Index r : scan.here_rows) {
        scan.here[r] = 0.0;
    }
    scan.here_rows.clear();
}

bool Presolver::rowDisplaced(Index row) const {
    // Dividing the row by a small coefficient, as normaliseCliqueRows and a
    // merge of parallel rows do, grows the displacement with no charge here.
    constexpr Real kLargestGrowth = 1e3;
    return row_coef_rounding_[row] > DomainPropagator::kTol / kLargestGrowth;
}

Real Presolver::sideRounding(Index row) const {
    return 4.0 * std::numeric_limits<Real>::epsilon() * row_scale_[row] + row_rounding_[row];
}

// What the aggregator's fold budget takes at most (kMaxShiftRounding).
constexpr Real kMaxCoefCharge = 0.1 * heuristic_detail::kFeasTol;

Real Presolver::crossingAllowance(Index row) const {
    return sideRounding(row) + std::min(row_coef_rounding_[row], kMaxCoefCharge);
}

Real Presolver::foldedRounding(Index row) const {
    return row_rounding_[row] + std::min(row_coef_rounding_[row], kMaxCoefCharge);
}

void Presolver::loosenBySideError(Index row, Real a, Real& lb, Real& ub) const {
    // Below this integerRoundTol's 1e-8 of a row covers the error.
    constexpr Real kNegligible = 1e-9;
    // A point on the moved bound is past the row by the rounding. On a row
    // with terms of 1e9 that is 8e-6, past the feasibility tolerance.
    constexpr Real kMaxRowMove = 1e-9;
    const Real side_error = std::min(row_rounding_[row], kMaxRowMove) / std::abs(a);
    if (side_error > kNegligible) {
        lb -= side_error;
        ub += side_error;
    }
}

Index Presolver::removeForcingRows(LpProblem& lp, std::vector<bool>& col_removed,
                                   std::vector<bool>& row_removed,
                                   std::vector<Index>& row_active_nnz,
                                   std::vector<Index>& col_active_nnz,
                                   const std::vector<Index>& dirty_rows,
                                   std::vector<uint8_t>& next_dirty_rows,
                                   std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    // What a forcing row's fixings move each other row by.
    struct RowMove {
        Real sum = 0.0;        // each column's move on its own, added up
        Real max_ratio = 0.0;  // the largest |a_kj / a_ij|
    };

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;

        const auto rv = work_->row(i);

        // Compute min/max activity for this row, each kept with its rounding:
        // the tests below take the gap to a side from the exact sum (#669).
        ProductSum act_min;
        ProductSum act_max;
        bool has_inf_min = false;
        bool has_inf_max = false;
        // The row's magnitude: its sides, the terms folded into them, and
        // its largest finite term.
        Real scale = row_scale_[i];

        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }

            Real lb = lp.col_lower[j];
            Real ub = lp.col_upper[j];

            if (!std::isinf(lb)) {
                scale = std::max(scale, std::abs(a * lb));
            }
            if (!std::isinf(ub)) {
                scale = std::max(scale, std::abs(a * ub));
            }
            if (a > 0) {
                if (std::isinf(lb)) {
                    has_inf_min = true;
                } else {
                    act_min.add(a, lb);
                }
                if (std::isinf(ub)) {
                    has_inf_max = true;
                } else {
                    act_max.add(a, ub);
                }
            } else {
                if (std::isinf(ub)) {
                    has_inf_min = true;
                } else {
                    act_min.add(a, ub);
                }
                if (std::isinf(lb)) {
                    has_inf_max = true;
                } else {
                    act_max.add(a, lb);
                }
            }
        }

        // Each gap is an activity less a finite side, within its err_ of the
        // exact difference. With either infinite the gap is never read.
        const bool min_finite = !has_inf_min;
        const bool max_finite = !has_inf_max;
        const bool up_finite = !std::isinf(lp.row_upper[i]);
        const bool lo_finite = !std::isinf(lp.row_lower[i]);
        Real min_up_err = 0.0;
        Real min_lo_err = 0.0;
        Real max_lo_err = 0.0;
        Real max_up_err = 0.0;
        const Real min_up =
            min_finite && up_finite ? gapTo(act_min, lp.row_upper[i], min_up_err) : 0.0;
        const Real min_lo =
            min_finite && lo_finite ? gapTo(act_min, lp.row_lower[i], min_lo_err) : 0.0;
        const Real max_lo =
            max_finite && lo_finite ? gapTo(act_max, lp.row_lower[i], max_lo_err) : 0.0;
        const Real max_up =
            max_finite && up_finite ? gapTo(act_max, lp.row_upper[i], max_up_err) : 0.0;

        // Infeasible only past kTol relative to the row's magnitude, as in
        // DomainPropagator: with terms near 1e9 the activity sums round by
        // more than an absolute kTol, and a model whose only point lies
        // exactly on the row read as infeasible (#236).
        const Real row_tol = kTol * scale;
        if (min_finite && up_finite && min_up - min_up_err > row_tol) {
            rowInfeasible(min_up);
            return changes;
        }
        if (max_finite && lo_finite && max_lo + max_lo_err < -row_tol) {
            rowInfeasible(-max_lo);
            return changes;
        }

        // A row is forcing when one of its extreme activities meets the opposite
        // row bound: every variable is then pinned at the bound that attains
        // that activity. near_* is that test at the plain primal tolerance --
        // the shape the code had before issue #210 -- on the exact gap: a
        // plain sum at 1e10 rounds a gap of 2e-6 to 0 (#669, seed 32031).
        const bool near_force_to_min = min_finite && up_finite &&
                                       std::abs(min_up) + min_up_err <= kTol &&
                                       (!lo_finite || min_lo - min_lo_err >= -kTol);
        const bool near_force_to_max = max_finite && lo_finite &&
                                       std::abs(max_lo) + max_lo_err <= kTol &&
                                       (!up_finite || max_up + max_up_err <= kTol);

        if (!near_force_to_min && !near_force_to_max) {
            continue;
        }

        // That test compares in *activity* units, but what it licenses is a
        // fixing in *variable* units, and the two are related by 1/|a_ij|. With
        // a gap g between the extreme activity and the row bound, variable j can
        // still move d_j = g/|a_ij| off the bound that attains that activity and
        // keep the row satisfied. Pinning it there perturbs the model twice
        // over: by d_j in j's own value, and by |a_kj| * d_j in the right-hand
        // side of every other row k that contains j, since the fixing loop below
        // shifts those bounds by a_kj * fix_value. Both perturbations have to
        // stay inside the primal tolerance, which bounds the gap at
        //
        //     g <= kTol * |a_ij| / max(1, max_k |a_kj|)   for every j.
        //
        // Testing g against a bare kTol was the defect behind Netlib bore3d
        // (issue #210): activity bound tightening had shrunk a column's upper
        // bound to 1.7e-8 without reaching its true value of 0, leaving an
        // equality row with rhs 0 at min activity -9.8e-11 -- inside kTol, so
        // "forcing". Fixing that column at 1.7e-8 instead of 0 shifted a second
        // equality row's rhs to -1.7e-8, over kTol, and presolve reported the
        // instance infeasible. The gap was within tolerance; the displacement it
        // authorized, amplified by a coefficient of 5.7e-3, was not.
        //
        // The ratio is clamped at 1 so forcing_tol <= kTol: this only ever
        // rejects rows the plain kTol test accepted, never the reverse. It is
        // computed here rather than with the activities because it needs a
        // column scan, and only rows that already look forcing reach this point.
        //
        // The bound covers the columns the fixing loop below actually pins,
        // i.e. those with |a_ij| > kTol. A column whose coefficient in this row
        // is at or below kTol is not pinned, as its displacement g/|a_ij| is
        // not small, and removing the row would then lose the constraint it
        // places on that column (#244: x0 >= 37500 through a coefficient of
        // -5e-9, every term of the row that small). Such a row stays.
        bool unpinned_column = false;
        for (const auto [j, a] : rv) {
            if (!col_removed[j] && a != 0.0 && std::abs(a) <= kTol &&
                lp.col_lower[j] != lp.col_upper[j]) {
                unpinned_column = true;
                break;
            }
        }
        if (unpinned_column) {
            continue;
        }
        Real forcing_tol = kTol;
        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }
            if (std::abs(a) <= kTol) {
                continue;
            }
            // Largest coefficient this column carries in any other live row --
            // the factor by which its displacement reaches that row's bounds.
            Real amplification = 1.0;
            for (const auto [other_row, other_a] : work_->col(j)) {
                if (other_row == i || row_removed[other_row]) {
                    continue;
                }
                amplification = std::max(amplification, std::abs(other_a));
            }
            forcing_tol = std::min(forcing_tol, kTol * std::abs(a) / amplification);
        }

        bool force_to_min = near_force_to_min && std::abs(min_up) + min_up_err <= forcing_tol;
        bool force_to_max = near_force_to_max && std::abs(max_lo) + max_lo_err <= forcing_tol;

        if (near_force_to_min && near_force_to_max) {
            bool consistent = true;
            for (const auto [j, a] : rv) {
                if (col_removed[j]) {
                    continue;
                }
                if (std::abs(a) <= kTol) {
                    continue;
                }
                const Real min_fix = (a > 0.0) ? lp.col_lower[j] : lp.col_upper[j];
                const Real max_fix = (a > 0.0) ? lp.col_upper[j] : lp.col_lower[j];
                if (std::isinf(min_fix) || std::isinf(max_fix) ||
                    std::abs(min_fix - max_fix) > kTol) {
                    consistent = false;
                    break;
                }
            }
            if (!consistent) {
                continue;
            }
            // The row looks forcing from both sides, so the two directions
            // disagree about which bound each variable is pinned at. `consistent`
            // only bounds that disagreement by kTol, which is exactly the
            // displacement the tolerance above exists to rule out -- so resolve
            // it the way this code always has, to the min side, and take the
            // reduction only when the min side passes on its own. Silently
            // falling through to the max side would fix every variable at the
            // opposite bound, up to kTol away from what was chosen before.
            if (!force_to_min) {
                continue;
            }
            force_to_max = false;
        }

        if (!force_to_min && !force_to_max) {
            continue;
        }

        // The row's own sides may be off too, by what it has been charged.
        const Real gap =
            (force_to_min ? std::abs(min_up) + min_up_err : std::abs(max_lo) + max_lo_err) +
            row_displacement_[i];
        std::vector<std::pair<Index, Real>> fixings;
        fixings.reserve(static_cast<size_t>(row_active_nnz[i]));
        // Not kept between rows: clear() costs the largest size it has had.
        std::unordered_map<Index, RowMove> row_moves;
        bool can_fix_all = true;
        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }
            if (std::abs(a) <= kTol) {
                continue;
            }

            const Real fix_value = force_to_min ? ((a > 0.0) ? lp.col_lower[j] : lp.col_upper[j])
                                                : ((a > 0.0) ? lp.col_upper[j] : lp.col_lower[j]);
            if (std::isinf(fix_value) || isSosMember(j)) {
                can_fix_all = false;
                break;
            }
            // How far from fix_value the model may hold x_j: the gap over its
            // coefficient, within its bounds. An integer column is held there,
            // as the gap is less than its unit.
            const Real width =
                lp.col_type[j] == VarType::Continuous ? lp.col_upper[j] - lp.col_lower[j] : 0.0;
            if (width != 0.0) {
                for (const auto [other_row, other_a] : work_->col(j)) {
                    if (other_row == i || row_removed[other_row]) {
                        continue;
                    }
                    RowMove& move = row_moves[other_row];
                    move.sum += std::abs(other_a) * std::min(gap / std::abs(a), width);
                    move.max_ratio = std::max(move.max_ratio, std::abs(other_a / a));
                }
            }
            fixings.emplace_back(j, fix_value);
        }
        // The columns share the gap, so together they move a row by no more than
        // the gap times the largest ratio.
        const auto movedBy = [gap](const RowMove& move) {
            return std::min(move.sum, gap * move.max_ratio);
        };
        if (mip_ && can_fix_all) {
            can_fix_all = std::ranges::none_of(row_moves, [&](const auto& entry) {
                const auto& [row, move] = entry;
                // The row may hold explicit zeros, whose columns are not
                // fixed here.
                return move.sum > 0.0 &&
                       movesRowTooFar(*work_, lp, col_removed, row,
                                      row_displacement_[row] + movedBy(move),
                                      [&](Index l) { return std::abs(work_->coeff(i, l)) > kTol; });
            });
        }
        if (!can_fix_all) {
            continue;
        }

        PostsolveForcingRow postsolve_op;
        postsolve_op.orig_row = i;

        auto* proof = work_->proof;
        if (proof) {
            proof->tightenAllFromRow(i);
        }
        for (const auto& [row, move] : row_moves) {
            chargeFixing(row, movedBy(move));
        }
        for (const auto& [j, fix_value] : fixings) {
            removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                               next_dirty_rows, next_dirty_cols);
            ++stats_.vars_removed;
            lp.obj_offset += lp.obj[j] * fix_value;
            noteOffset(lp.obj_offset);

            for (const auto [other_row, a] : work_->col(j)) {
                if (row_removed[other_row] || other_row == i) {
                    continue;
                }
                if (proof) {
                    proof->fold(other_row, j);
                }
                shiftRowSides(lp, other_row, a * fix_value);
                next_dirty_rows[other_row] = 1;
            }

            postsolve_op.fixed_vars.push_back({j, fix_value});
            postsolve_stack_.push(PostsolveFixVariable{j, fix_value});
        }

        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);
        ++stats_.rows_removed;
        ++changes;
        postsolve_stack_.push(std::move(postsolve_op));
    }

    return changes;
}

namespace {
template <typename Row, typename Skip>
bool gapSmallInColumns(const Row& row, Skip skip, const LpProblem& lp, Real gap, bool least);

/// Whether a row's least (`least`) or greatest activity, `activity`, holds
/// its side for a row to go as redundant: meets it, or misses it by at most
/// `tol` where that miss is small in every active column's own units too
/// (#689). In 1e-7 x0 + 0.01 x1 >= 5.501e-8 over x0 in [0.5, 0.5001], x1 in
/// [-9e-9, 0] the whole activity range lies below the side, the least
/// activity 5.1e-9 short (within kTol) and the greatest 5e-9, and dropping
/// the row loses the LP's only infeasibility; in 1e-4 x2 + 1e-4 x3 >= 0.0105
/// over x2 in [99.9999, 100.000001], x3 in [5, 5.0000000099] a miss of 1e-8
/// moves x2 by 1e-4 and is x3's whole width.
template <typename Row, typename Skip>
bool sideHoldsForRedundancy(const Row& row, Skip skip, const LpProblem& lp, Real activity,
                            Real side, bool least, Real tol) {
    const Real miss = least ? side - activity : activity - side;
    return miss <= 0.0 || (miss <= tol && gapSmallInColumns(row, skip, lp, miss, least));
}
}  // namespace

Index Presolver::removeDominatedRows(LpProblem& lp, std::vector<bool>& col_removed,
                                     std::vector<bool>& row_removed,
                                     std::vector<Index>& row_active_nnz,
                                     std::vector<Index>& col_active_nnz,
                                     const std::vector<Index>& dirty_rows,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;

        const auto rv = work_->row(i);

        // Compute activity bounds.
        Real act_min = 0.0;
        Real act_max = 0.0;
        bool has_inf_min = false;
        bool has_inf_max = false;

        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }

            Real lb = lp.col_lower[j];
            Real ub = lp.col_upper[j];

            if (a > 0) {
                if (std::isinf(lb)) {
                    has_inf_min = true;
                } else {
                    act_min += a * lb;
                }
                if (std::isinf(ub)) {
                    has_inf_max = true;
                } else {
                    act_max += a * ub;
                }
            } else {
                if (std::isinf(ub)) {
                    has_inf_min = true;
                } else {
                    act_min += a * ub;
                }
                if (std::isinf(lb)) {
                    has_inf_max = true;
                } else {
                    act_max += a * lb;
                }
            }
        }

        // Row is redundant if activity bounds are within row bounds, within
        // kTol only where that is small in the columns too (#689).
        const auto removed = [&](Index j) { return static_cast<bool>(col_removed[j]); };
        const auto within = [&](Real activity, Real side, bool least) {
            return sideHoldsForRedundancy(rv, removed, lp, activity, side, least, kTol);
        };
        bool lb_redundant =
            std::isinf(lp.row_lower[i]) || (!has_inf_min && within(act_min, lp.row_lower[i], true));
        bool ub_redundant = std::isinf(lp.row_upper[i]) ||
                            (!has_inf_max && within(act_max, lp.row_upper[i], false));

        if (lb_redundant && ub_redundant) {
            redundant_row_room_[i] = {
                std::isinf(lp.row_lower[i]) ? kInf : act_min - lp.row_lower[i],
                std::isinf(lp.row_upper[i]) ? kInf : lp.row_upper[i] - act_max};
            for (const auto [j, a] : rv) {
                if (col_removed[j] || a == 0.0) {
                    continue;
                }
                if (!std::isinf(a > 0.0 ? lp.row_lower[i] : lp.row_upper[i])) {
                    relied_lower_[j] = std::max(relied_lower_[j], lp.col_lower[j]);
                }
                if (!std::isinf(a > 0.0 ? lp.row_upper[i] : lp.row_lower[i])) {
                    relied_upper_[j] = std::min(relied_upper_[j], lp.col_upper[j]);
                }
            }
            removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                            next_dirty_rows, next_dirty_cols);
            ++changes;
            ++stats_.rows_removed;
            postsolve_stack_.push(PostsolveDominatedRow{i});
        }
    }

    return changes;
}

// Dependent equations (#393), found as HiGHS finds them
// (dependent_equations.h), go as redundant rows: nothing to restore in
// postsolve, and the op keeps the row for a later dual pass.
Index Presolver::removeDependentEquations(LpProblem& lp, std::vector<bool>& col_removed,
                                          std::vector<bool>& row_removed,
                                          std::vector<Index>& row_active_nnz,
                                          std::vector<Index>& col_active_nnz,
                                          std::vector<uint8_t>& next_dirty_rows,
                                          std::vector<uint8_t>& next_dirty_cols) {
    const DependentEquations found = findDependentEquations(
        lp, *work_, col_removed, row_removed, options_.dependent_equations_time_limit);
    stats_.dependent_equation_fictitious += found.fictitious;
    if (found.timed_out) {
        ++stats_.dependent_equation_timeouts;
    }
    Index changes = 0;
    for (const Index i : found.rows) {
        removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.rows_removed;
        postsolve_stack_.push(PostsolveDominatedRow{i});
    }
    return changes;
}

namespace {

/// Whether the least (`least`) or greatest activity of a row is proven at or
/// beyond `side`, so that no point within the column bounds leaves the row
/// slack on it. The entries are the row's active ones.
///
/// Every product and sum is split into its rounded value and its error (fma,
/// TwoSum), exact unless a product is near underflow. The sum of those
/// errors, `lo`, is itself rounded, and `err` bounds what that loses, and
/// what underflow does: each addition's own error, taken twice so that
/// rounding `err` is covered, and one denormal per near-underflow product.
template <typename Row, typename Skip>
bool activityProvenAt(const Row& row, Skip skip, const LpProblem& lp, Real side, bool least) {
    // Below this a product's error may underflow, by at most one denormal.
    constexpr Real kExactProduct = 0x1p-960;
    const Real sign = least ? 1.0 : -1.0;  // the greatest activity of a is -(least of -a)
    Real hi = 0.0;
    Real lo = 0.0;
    Real err = 0.0;
    // The rounded sum of x and y, and its exact error.
    const auto twoSum = [](Real x, Real y) {
        const Real s = x + y;
        const Real bb = s - x;
        return std::pair{s, (x - (s - bb)) + (y - bb)};
    };
    const auto add = [&](Real x) {
        const auto [s, e] = twoSum(hi, x);
        const auto [t, lost] = twoSum(lo, e);
        hi = s;
        lo = t;
        err += 2.0 * std::abs(lost);
    };
    for (const auto [j, a] : row) {
        if (skip(j) || a == 0.0) {
            continue;
        }
        const Real c = sign * a;
        const Real v = c > 0.0 ? lp.col_lower[j] : lp.col_upper[j];
        if (!std::isfinite(v)) {
            return false;
        }
        if (v == 0.0) {
            continue;
        }
        const Real product = c * v;
        add(product);
        add(std::fma(c, v, -product));
        if (std::abs(product) < kExactProduct) {
            err += std::numeric_limits<Real>::denorm_min();
        }
    }
    add(-sign * side);
    const Real low =
        err == 0.0 ? lo : std::nextafter(lo - err, -std::numeric_limits<Real>::infinity());
    // hi + low rounds to a value of the sign of the exact sum. NaN, from an
    // overflow, refuses.
    return hi + low >= 0.0;
}

/// Whether the gap between a row's side and its least (`least`) or greatest
/// activity is small in every active column's own units (#658). Column j
/// with coefficient a sits at bound b in that activity; the row lets it move
/// off b by up to gap / |a|, or its width if less, and the equation can push
/// it as far. That move must be within kColumnGapTol, relative to |b| beyond
/// 1. A gap of 7e-9 is small in a row's units but moves x by 7e-3 in
/// 1e-6 x <= 1.007e-6 over x >= 1 (#621's B).
template <typename Row, typename Skip>
bool gapSmallInColumns(const Row& row, Skip skip, const LpProblem& lp, Real gap, bool least) {
    constexpr Real kColumnGapTol = 1e-9;
    for (const auto [j, a] : row) {
        if (skip(j) || a == 0.0) {
            continue;
        }
        const Real lb = lp.col_lower[j];
        const Real ub = lp.col_upper[j];
        const Real b = (a > 0.0) == least ? lb : ub;
        const Real move = std::min(gap / std::abs(a), ub - lb);
        if (!(move <= kColumnGapTol * std::max(1.0, std::abs(b)))) {
            return false;
        }
    }
    return true;
}

}  // namespace

Index Presolver::detectImpliedEquations(LpProblem& lp, std::vector<bool>& col_removed,
                                        std::vector<bool>& row_removed,
                                        const std::vector<Index>& dirty_rows,
                                        std::vector<uint8_t>& next_dirty_rows,
                                        std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    MoveScan scan;

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;
        if (std::abs(lp.row_upper[i] - lp.row_lower[i]) <= kTol) {
            continue;
        }

        const auto rv = work_->row(i);
        Real act_min = 0.0;
        Real act_max = 0.0;
        bool has_inf_min = false;
        bool has_inf_max = false;

        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }

            Real lb = lp.col_lower[j];
            Real ub = lp.col_upper[j];
            if (a > 0) {
                if (std::isinf(lb)) {
                    has_inf_min = true;
                } else {
                    act_min += a * lb;
                }
                if (std::isinf(ub)) {
                    has_inf_max = true;
                } else {
                    act_max += a * ub;
                }
            } else {
                if (std::isinf(ub)) {
                    has_inf_min = true;
                } else {
                    act_min += a * ub;
                }
                if (std::isinf(lb)) {
                    has_inf_max = true;
                } else {
                    act_max += a * lb;
                }
            }
        }

        const auto removed = [&](Index j) { return static_cast<bool>(col_removed[j]); };
        const auto holds = [&](Real side, Real activity, bool least) {
            return (!options_.enable_proven_implied_equations ||
                    activityProvenAt(rv, removed, lp, side, least)) &&
                   (!options_.enable_column_gap_implied_equations ||
                    gapSmallInColumns(rv, removed, lp, std::abs(side - activity), least));
        };
        // The equation takes from the row the slack its activity allows, and a
        // substitution then scales that into another row: a slack of 3.7e-9,
        // through 1024 / 10 beside a coefficient of 1e-5, made a binary 1
        // (#1082). A side the activity does not reach has none.
        const auto takeSlack = [&](Real slack) {
            if (!mip_ || slack <= 0.0) {
                return true;
            }
            const bool taken = !moveCarriesTooFar(lp, col_removed, row_removed, i, slack, -1, scan);
            settleCarries(scan, taken);
            if (taken) {
                chargeFixing(i, slack);
            }
            return taken;
        };
        if (!std::isinf(lp.row_upper[i]) && !has_inf_min &&
            std::abs(act_min - lp.row_upper[i]) <= kTol && holds(lp.row_upper[i], act_min, true) &&
            takeSlack(lp.row_upper[i] - act_min)) {
            lp.row_lower[i] = lp.row_upper[i];
            ++changes;
            next_dirty_rows[i] = 1;
            markColsInRow(*work_, i, col_removed, next_dirty_cols);
        } else if (!std::isinf(lp.row_lower[i]) && !has_inf_max &&
                   std::abs(act_max - lp.row_lower[i]) <= kTol &&
                   holds(lp.row_lower[i], act_max, false) && takeSlack(act_max - lp.row_lower[i])) {
            lp.row_upper[i] = lp.row_lower[i];
            ++changes;
            next_dirty_rows[i] = 1;
            markColsInRow(*work_, i, col_removed, next_dirty_cols);
        }
    }

    return changes;
}

// Dual implied equations (#594; after HiGHS 1.16.0 HPresolve::rowPresolve's
// isImpliedEquationAtLower/Upper conversion, for rows of two entries). A row
// whose dual is strictly signed at every optimum is tight there, and becomes
// an equation on the side it is held to.
//
// HiGHS reads the sign from its implied row-dual bounds. In a row of two
// entries it comes down to one column x, read off the matrix here, so a row
// that cannot convert costs no bound derivation. Row i converts at its lower
// side (its upper one alike) if moving x so as to lower row i's activity
//   - lowers the cost, by more than the dual tolerance per unit of activity,
//   - makes none of x's other rows tighter: none has a side in that
//     direction,
//   - meets no bound of x before row i is tight, wherever the other column
//     stands within its bounds,
// and the row's two coefficients are within kMaxRatio of each other.
// So any feasible point can be moved along x until row i is tight, at no more
// cost, and the conversion keeps feasibility, unboundedness and the optimum.
// The sides are read as they stand, so a row converted earlier is an equation
// and holds back the rows whose column x is in it: two rows that each rest on
// the other's sign would otherwise both convert and could give an unbounded
// LP an optimum.
//
// The last condition is checked on the row's terms with their rounding
// errors kept, and no tolerance: the bound divided out in doubles hides a slack of up to the
// rounding of the side, which the equation would cut off.
//
// That check is exact only on bounds the LP came with (#845): it reads a
// column bound only while it is the one presolve was given. A bound another
// reduction wrote, as activity bound tightening's, is implied within the
// tolerance only, and the equation turns that slack into a point off the LP,
// which a later substitution can scale up. Random seed 181828 converted on
// such a bound and ended 1.0e-6 off the optimum. A relaxed bound (implied
// bounds relaxed to infinity) is not read either.
//
// A row both of whose sides can be reached that way has no optimum to be
// tight at and is left to the solver.
Index Presolver::convertDualImpliedEquations(
    LpProblem& lp, const std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
    const std::vector<Index>& row_active_nnz, const std::vector<Real>& input_col_lower,
    const std::vector<Real>& input_col_upper, std::vector<uint8_t>& converted,
    std::vector<uint8_t>& next_dirty_rows, std::vector<uint8_t>& next_dirty_cols) {
    if (infeasible_) {
        return 0;
    }
    constexpr Real kDualTol = DualBounds::kDualFeasTol;
    // HiGHS drops an implied dual bound this large.
    constexpr Real kMaxDual = DualBounds::kDualFeasTol / 1e-14;
    // An equation carries the error the solver leaves in one column to the
    // other, times the ratio of its coefficients: at 1e9, as in 0.001 x +
    // 1e6 y = 0, the 1e-9 allowed on y's bound moves x by as much as 1, and
    // the objective with it. Rows past this ratio stay inequalities. Not
    // HiGHS's.
    constexpr Real kMaxRatio = 1e3;
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;

    // Whether row `row` has a side in the direction its activity takes when
    // a column it enters with `coeff` falls (rises).
    auto meetsSide = [&](Index row, Real coeff, bool falls) {
        const Real side = falls == (coeff > 0.0) ? lp.row_lower[row] : lp.row_upper[row];
        return std::abs(side) < kHugeBound;
    };
    // Number of active rows x would tighten by falling [0] or rising [1], and
    // -1 until asked for: a dense column in many rows is scanned once.
    std::vector<std::array<Index, 2>> sides_met(static_cast<size_t>(lp.num_cols), {-1, -1});
    auto sidesMet = [&](Index x, bool falls) {
        Index& count = sides_met[x][falls ? 0 : 1];
        if (count < 0) {
            count = 0;
            for (const auto [row, coeff] : work_->col(x)) {
                if (!row_removed[row] && coeff != 0.0 && meetsSide(row, coeff, falls)) {
                    ++count;
                }
            }
        }
        return count;
    };

    // Whether moving x makes row i tight at its lower (upper) side at a gain,
    // a being x's coefficient in row i and b that of the row's other column y.
    auto tightensAt = [&](Index i, bool at_lower, Index x, Real a, Index y, Real b) {
        const Real side = at_lower ? lp.row_lower[i] : lp.row_upper[i];
        if (std::abs(side) >= kHugeBound) {
            return false;
        }
        // x falls if that lowers the activity (at_lower) or raises it.
        const bool falls = at_lower == (a > 0.0);
        // The dual bound: the cost saved per unit of activity.
        const Real dual = (at_lower ? 1.0 : -1.0) * sense * lp.obj[x] / a;
        if (dual <= kDualTol || dual > kMaxDual) {
            return false;
        }
        const Real bound = falls ? lp.col_lower[x] : lp.col_upper[x];
        if (bound != (falls ? input_col_lower[x] : input_col_upper[x])) {
            return false;
        }
        if (std::abs(bound) < kHugeBound) {
            // y where it lets x move the least: a * bound + b * other must
            // not be beyond the side (below it for at_upper).
            const bool y_upper = (b > 0.0) == at_lower;
            const Real other = y_upper ? lp.col_upper[y] : lp.col_lower[y];
            if (other != (y_upper ? input_col_upper[y] : input_col_lower[y]) ||
                std::abs(other) >= kHugeBound) {
                return false;
            }
            CompensatedSum excess;
            for (const auto& [c, v] : {std::pair{a, bound}, std::pair{b, other}}) {
                const Real product = c * v;
                excess.add(product);
                excess.add(std::fma(c, v, -product));
            }
            excess.add(-side);
            // Written so that NaN, from a product that overflows, refuses.
            if (!(at_lower ? excess.value() <= 0.0 : excess.value() >= 0.0)) {
                return false;
            }
        }
        // None of x's rows but i has a side in x's way.
        return sidesMet(x, falls) == (meetsSide(i, a, falls) ? 1 : 0);
    };

    Index changes = 0;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (row_removed[i] || row_active_nnz[i] != 2 || lp.row_upper[i] - lp.row_lower[i] <= kTol) {
            continue;
        }
        Index cols[2] = {-1, -1};
        Real coeffs[2] = {0.0, 0.0};
        int k = 0;
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j] || a == 0.0) {
                continue;
            }
            if (k == 2) {
                k = 3;
                break;
            }
            cols[k] = j;
            coeffs[k] = a;
            ++k;
        }
        if (k != 2) {
            continue;
        }
        const Real abs0 = std::abs(coeffs[0]);
        const Real abs1 = std::abs(coeffs[1]);
        if (std::max(abs0, abs1) > kMaxRatio * std::min(abs0, abs1)) {
            continue;
        }
        auto tight = [&](bool at_lower) {
            return tightensAt(i, at_lower, cols[0], coeffs[0], cols[1], coeffs[1]) ||
                   tightensAt(i, at_lower, cols[1], coeffs[1], cols[0], coeffs[0]);
        };
        const bool at_lower = tight(true);
        const bool at_upper = tight(false);
        if (at_lower == at_upper) {
            continue;
        }
        // The row's new side is in the way of its columns' later moves.
        const std::array<Real, 2> before{lp.row_lower[i], lp.row_upper[i]};
        if (at_lower) {
            lp.row_upper[i] = lp.row_lower[i];
        } else {
            lp.row_lower[i] = lp.row_upper[i];
        }
        for (int c = 0; c < 2; ++c) {
            for (const bool falls : {true, false}) {
                Index& count = sides_met[cols[c]][falls ? 0 : 1];
                const Real old_side = before[falls == (coeffs[c] > 0.0) ? 0 : 1];
                if (count >= 0 && std::abs(old_side) >= kHugeBound) {
                    ++count;
                }
            }
        }
        converted[i] = 1;
        ++changes;
        next_dirty_rows[i] = 1;
        markColsInRow(*work_, i, col_removed, next_dirty_cols);
    }
    return changes;
}

Index Presolver::activityBoundTightening(LpProblem& lp, std::vector<bool>& col_removed,
                                         std::vector<bool>& row_removed,
                                         const std::vector<Index>& dirty_rows,
                                         std::vector<uint8_t>& next_dirty_rows,
                                         std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    std::vector<Index> crossed_cols;

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        ++stats_.rows_examined;

        const auto rv = work_->row(i);
        // In double-double with every product's error (ProductSum), so a
        // term much larger than the rest of the row (a bound of 1e17, say)
        // is taken back out exactly below, and the bound derived from the
        // rest is rounded outward past what the sums miss (#669).
        ProductSum act_min;
        ProductSum act_max;
        bool row_tightened = false;
        Index inf_min_count = 0;
        Index inf_max_count = 0;
        Index inf_min_col = -1;
        Index inf_max_col = -1;
        // The bound of x_j that gives the row its min (at_min) or max
        // activity; its term counts as infinite when that bound is huge
        // (kHugeBound), so the residual activities below never subtract a
        // 1e30 term back out.
        auto boundAt = [&](Real a, Index j, bool at_min) {
            return (a > 0) == at_min ? lp.col_lower[j] : lp.col_upper[j];
        };

        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }
            if (a == 0.0) {
                continue;  // 0 * 1e30 would otherwise count as infinite.
            }

            const Real b_min = boundAt(a, j, true);
            const Real b_max = boundAt(a, j, false);

            if (std::abs(b_min) >= kHugeBound) {
                ++inf_min_count;
                inf_min_col = j;
            } else {
                act_min.add(a, b_min);
            }
            if (std::abs(b_max) >= kHugeBound) {
                ++inf_max_count;
                inf_max_col = j;
            } else {
                act_max.add(a, b_max);
            }
        }

        for (const auto [j, a] : rv) {
            if (col_removed[j]) {
                continue;
            }
            if (a == 0.0) {
                continue;
            }

            // Finite when every other term of the row is; in_sum says
            // whether x_j's own term is in the sum, to be taken back out.
            const bool res_min_finite =
                inf_min_count == 0 || (inf_min_count == 1 && inf_min_col == j);
            const bool res_max_finite =
                inf_max_count == 0 || (inf_max_count == 1 && inf_max_col == j);
            const bool min_in_sum = inf_min_count == 0;
            const bool max_in_sum = inf_max_count == 0;

            // Huge sides count as infinite too, and a huge derived bound is
            // dropped: either would only put a 1e30-sized finite bound where
            // an infinite one was. Dropping a bound is always valid.
            const bool has_row_lower = std::abs(lp.row_lower[i]) < kHugeBound;
            const bool has_row_upper = std::abs(lp.row_upper[i]) < kHugeBound;
            Real new_ub = kInf;
            if (a > 0 && has_row_upper && res_min_finite) {
                new_ub = outwardResidualQuotient(lp.row_upper[i], act_min, a, boundAt(a, j, true),
                                                 min_in_sum, true);
            } else if (a < 0 && has_row_lower && res_max_finite) {
                new_ub = outwardResidualQuotient(lp.row_lower[i], act_max, a, boundAt(a, j, false),
                                                 max_in_sum, true);
            }
            Real new_lb = -kInf;
            if (a > 0 && has_row_lower && res_max_finite) {
                new_lb = outwardResidualQuotient(lp.row_lower[i], act_max, a, boundAt(a, j, false),
                                                 max_in_sum, false);
            } else if (a < 0 && has_row_upper && res_min_finite) {
                new_lb = outwardResidualQuotient(lp.row_upper[i], act_min, a, boundAt(a, j, true),
                                                 min_in_sum, false);
            }
            if (std::isnan(new_ub)) {
                new_ub = kInf;
            }
            if (std::isnan(new_lb)) {
                new_lb = -kInf;
            }
            if (std::abs(new_ub) >= kHugeBound) {
                new_ub = kInf;
            }
            if (std::abs(new_lb) >= kHugeBound) {
                new_lb = -kInf;
            }
            // The quotient is rounded outward, so a continuous bound past the
            // opposite one by no more, in the row's activity, than the
            // rounding of the row's sides and the displacement of the columns
            // fixed in it (crossingAllowance, #846) crosses by those only, as
            // a singleton row's may: it is taken as that bound (#669 review).
            if (lp.col_type[j] == VarType::Continuous) {
                const Real allowance = crossingAllowance(i);
                loosenBySideError(i, a, new_lb, new_ub);
                const Real lb = lp.col_lower[j];
                const Real ub = lp.col_upper[j];
                if (new_lb > ub && std::abs(a) * (new_lb - ub) <= allowance) {
                    new_lb = ub;
                }
                if (new_ub < lb && std::abs(a) * (lb - new_ub) <= allowance) {
                    new_ub = lb;
                }
            }
            if (lp.col_type[j] != VarType::Continuous) {
                // Plus what the row's earlier changes may have moved it by, as far
                // as crossingAllowance goes (#993).
                const Real round_tol =
                    integerRoundTol(a, false) + crossingAllowance(i) / std::abs(a);
                roundBounds(new_lb, new_ub, round_tol, lp.col_lower[j], lp.col_upper[j]);
            }

            bool tightened = false;
            if (new_ub < lp.col_upper[j] - kTol) {
                lp.col_upper[j] = new_ub;
                tightened = true;
            }
            if (new_lb > lp.col_lower[j] + kTol) {
                lp.col_lower[j] = new_lb;
                tightened = true;
            }

            if (tightened && lp.col_type[j] != VarType::Continuous) {
                roundBounds(lp.col_lower[j], lp.col_upper[j], kTol, lp.col_lower[j],
                            lp.col_upper[j]);
            }

            if (boundsCross(lp.col_lower[j], lp.col_upper[j])) {
                columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
                return changes;
            }

            if (tightened) {
                row_tightened = true;
                if (lp.col_lower[j] > lp.col_upper[j]) {
                    crossed_cols.push_back(j);
                }
                ++changes;
                ++stats_.bounds_tightened;
                markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
                next_dirty_cols[j] = 1;
            }
        }
        if (auto* proof = work_->proof; proof && row_tightened) {
            proof->tightenAllFromRow(i);
        }
        // Once the replay has read the row.
        for (const Index j : crossed_cols) {
            absorbCrossing(lp, j);
        }
        if (infeasible_) {
            return changes;
        }
        crossed_cols.clear();
    }

    return changes;
}

// Reads `objective <= cutoff` (>= for a maximization) as a row over the columns
// that are left and moves their bounds to what it implies (#896). The row is
// never added to the problem, so no reduction can substitute a column out of it.
// What comes out is the same problem with tighter column bounds, which is an
// ordinary problem to every reduction after it.
Index Presolver::tightenFromObjectiveCutoff(LpProblem& lp, const std::vector<bool>& col_removed,
                                            const std::vector<bool>& row_removed,
                                            std::vector<uint8_t>& next_dirty_rows,
                                            std::vector<uint8_t>& next_dirty_cols) {
    if (!std::isfinite(*objective_cutoff_) || !std::isfinite(lp.obj_offset)) {
        return 0;
    }
    const Real sign = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    const auto at_min = [&](Index j) {
        return sign * lp.obj[j] > 0.0 ? lp.col_lower[j] : lp.col_upper[j];
    };

    ProductSum least;
    Index infinite = 0;
    Index infinite_col = -1;
    Real size = std::max({1.0, std::abs(*objective_cutoff_), offset_terms_});
    // What fixing continuous columns at one end of a width up to kTol can have
    // added to the offset. A substituted column has no cost left here.
    Real displaced = 0.0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (col_removed[j] && lp.col_type[j] == VarType::Continuous) {
            const Real width = std::abs(lp.col_upper[j] - lp.col_lower[j]);
            displaced += std::abs(lp.obj[j]) * std::min(width, kTol);
        }
        if (col_removed[j] || lp.obj[j] == 0.0) {
            continue;
        }
        const Real bound = at_min(j);
        if (std::abs(bound) >= kHugeBound) {
            ++infinite;
            infinite_col = j;
        } else {
            least.add(sign * lp.obj[j], bound);
            size += std::abs(lp.obj[j] * bound);
        }
    }
    if (infinite > 1 || !std::isfinite(size)) {
        return 0;
    }
    // The offset and the costs carry the rounding of earlier substitutions, and
    // the offset that of columns fixed up to kTol off, so leave room for both,
    // and for the costs that forcing columns took along.
    const Real side = sign * (*objective_cutoff_ - lp.obj_offset) + 1e-9 * size +
                      kTol * largest_cost_ + displaced + dropped_costs_;
    if (!std::isfinite(side)) {
        return 0;
    }
    if (infinite == 0) {
        Real err = 0.0;
        if (gapTo(least, side, err) > err) {
            infeasible_ = true;
            cutoff_tightened_ = true;
            return 0;
        }
    }

    Index changes = 0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        const Real cost = sign * lp.obj[j];
        if (col_removed[j] || cost == 0.0 || (infinite == 1 && infinite_col != j)) {
            continue;
        }
        const bool upper = cost > 0.0;
        Real bound = outwardResidualQuotient(side, least, cost, at_min(j), infinite == 0, upper);
        if (!(std::abs(bound) < kHugeBound)) {
            continue;  // NaN too.
        }
        const bool integral = lp.col_type[j] != VarType::Continuous;
        Real& current = upper ? lp.col_upper[j] : lp.col_lower[j];
        // Moving a continuous bound by a hair gains nothing and can repeat
        // through every round.
        Real least_move = kTol;
        if (integral) {
            const Real round_tol = integerRoundTol(cost, false);
            bound = upper ? std::floor(bound + round_tol) : std::ceil(bound - round_tol);
        } else if (const Real range = lp.col_upper[j] - lp.col_lower[j]; range < kHugeBound) {
            least_move = std::max(kTol, 1e-3 * range);
        }
        if (upper ? bound < current - least_move : bound > current + least_move) {
            current = bound;
            absorbCrossing(lp, j);
            if (infeasible_) {
                return changes;
            }
            ++changes;
            ++stats_.bounds_tightened;
            markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
            next_dirty_cols[j] = 1;
        }
    }
    cutoff_tightened_ = cutoff_tightened_ || changes > 0;
    return changes;
}

Index Presolver::dualFixing(LpProblem& lp, std::vector<bool>& col_removed,
                            std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                            std::vector<Index>& col_active_nnz,
                            const std::vector<Index>& dirty_cols,
                            std::vector<uint8_t>& next_dirty_rows,
                            std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    // Each row's activity over its active columns, huge bounds infinite,
    // summed on first use and updated as fixes take columns out of the row,
    // allocated on first use; the extended case reads it. No other bound
    // changes in this pass.
    struct Activity {
        CompensatedSum min;
        CompensatedSum max;
        Index min_inf = 0;
        Index max_inf = 0;
        bool valid = false;
    };
    std::vector<Activity> activity;
    auto rowActivity = [&](Index r) -> const Activity& {
        if (activity.empty()) {
            activity.resize(static_cast<size_t>(lp.num_rows));
        }
        Activity& act = activity[r];
        if (!act.valid) {
            act = Activity{};
            for (const auto [col, a] : work_->row(r)) {
                if (col_removed[col] || a == 0.0) {
                    continue;
                }
                const Real at_min = a > 0.0 ? lp.col_lower[col] : lp.col_upper[col];
                const Real at_max = a > 0.0 ? lp.col_upper[col] : lp.col_lower[col];
                if (std::abs(at_min) >= kHugeBound) {
                    ++act.min_inf;
                } else {
                    act.min.add(a * at_min);
                }
                if (std::abs(at_max) >= kHugeBound) {
                    ++act.max_inf;
                } else {
                    act.max.add(a * at_max);
                }
            }
            act.valid = true;
        }
        return act;
    };
    // Whether every row that locks x_j against moving down (upward: up)
    // holds at x_j = value for any values of its other columns within their
    // bounds: HiGHS's worst-case bound (computeWorstCaseLowerBound) at or
    // past that bound.
    auto holdsForAnyRest = [&](Index j, Real value, bool upward) -> bool {
        const Real lj = lp.col_lower[j];
        const Real uj = lp.col_upper[j];
        for (const auto [r, a] : work_->col(j)) {
            if (row_removed[r] || a == 0.0) {
                continue;
            }
            const bool lower_locks = !std::isinf(lp.row_lower[r]) && ((a > 0.0) != upward);
            const bool upper_locks = !std::isinf(lp.row_upper[r]) && ((a < 0.0) != upward);
            if (!lower_locks && !upper_locks) {
                continue;
            }
            const Activity& act = rowActivity(r);
            if (lower_locks) {
                // The row's least activity over its other columns.
                const Real j_at_min = a > 0.0 ? lj : uj;
                Index inf = act.min_inf;
                Real rest = 0.0;
                if (std::abs(j_at_min) >= kHugeBound) {
                    --inf;
                    rest = act.min.value();
                } else {
                    rest = act.min.without(a * j_at_min);
                }
                if (inf > 0 || rest + a * value < lp.row_lower[r]) {
                    return false;
                }
            }
            if (upper_locks) {
                const Real j_at_max = a > 0.0 ? uj : lj;
                Index inf = act.max_inf;
                Real rest = 0.0;
                if (std::abs(j_at_max) >= kHugeBound) {
                    --inf;
                    rest = act.max.value();
                } else {
                    rest = act.max.without(a * j_at_max);
                }
                if (inf > 0 || rest + a * value > lp.row_upper[r]) {
                    return false;
                }
            }
        }
        return true;
    };

    // Equations the single-equation case has checked (#367), allocated on
    // first use; a fix clears the flag of each row it touches.
    std::vector<uint8_t> equation_checked;
    // Each row's isRedundantRow verdict (0: not yet taken, 1: redundant,
    // 2: not), allocated on first use; a fix clears it for each row it
    // touches, as the row's sides move.
    std::vector<uint8_t> row_redundant;
    // Fixes x_k at value, its term moved into its rows' sides.
    auto fixColumn = [&](Index k, Real value) {
        removeActiveColumn(*work_, k, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.vars_removed;
        lp.obj_offset += lp.obj[k] * value;
        noteOffset(lp.obj_offset);
        postsolve_stack_.push(PostsolveFixVariable{k, value});

        for (const auto [row, a] : work_->col(k)) {
            if (row_removed[row]) {
                continue;
            }
            shiftRowSides(lp, row, a * value);
            next_dirty_rows[row] = 1;
            if (!equation_checked.empty()) {
                // The row lost a column: HiGHS checks it again (markChangedRow).
                equation_checked[row] = 0;
            }
            if (!row_redundant.empty()) {
                row_redundant[row] = 0;
            }
            if (!activity.empty() && activity[row].valid && a != 0.0) {
                // x_k's term leaves the row's activity, its value the sides
                // (shiftRowSides): updated in place, as a dense row re-summed
                // after each of its columns is fixed costs O(n^2).
                Activity& act = activity[row];
                const Real at_min = a > 0.0 ? lp.col_lower[k] : lp.col_upper[k];
                const Real at_max = a > 0.0 ? lp.col_upper[k] : lp.col_lower[k];
                if (std::abs(at_min) >= kHugeBound) {
                    --act.min_inf;
                } else {
                    act.min.add(-a * at_min);
                }
                if (std::abs(at_max) >= kHugeBound) {
                    --act.max_inf;
                } else {
                    act.max.add(-a * at_max);
                }
            }
        }
    };

    // Dual fixing's single-equation extension (#367), HiGHS 1.16.0's
    // checkColumn and handleSingleEquation (HPresolveDualFixing.cpp;
    // Achterberg et al., "Presolve Reductions in Mixed Integer Programming",
    // INFORMS JoC 32(2), section 6.1). As in HiGHS, an equation's flag is set
    // after its check, so the fixes that check makes (which clear their rows'
    // flags in fixColumn, as HiGHS's markChangedRow) leave it checked, and a
    // fix from another equation's check clears it. The flags last one call,
    // where HiGHS's last until a change, so an equation can be checked again
    // in a later call with no change between; each fix is valid whenever it
    // is found, so that can only change how many columns are fixed.
    // Whether row r holds for any values of its columns within their bounds:
    // HiGHS's isRedundant, but by the columns' bounds only, where HiGHS's
    // implied row bounds also take implied column bounds, so fewer rows count
    // as redundant here. The activities are summed as ProductSums and must
    // meet the sides exactly, where HiGHS allows primal_feastol; both
    // differences can only leave a column unfixed. Within kTol, a row whose
    // least activity fell 4.35e-9 short of its side counted as redundant,
    // so it did not lock a column it does lock, and fixing that column made
    // the LP infeasible (#598, seed 138512). "Exactly" is against the
    // current sides, which earlier fixes moved by a rounded a * value. The
    // verdict is kept per row until a fix touches the row: checkColumn asks
    // it of every row of every column of each equation checked.
    auto isRedundantRowExact = [&](Index r) {
        const bool has_lower = !std::isinf(lp.row_lower[r]);
        const bool has_upper = !std::isinf(lp.row_upper[r]);
        ProductSum act_min;
        ProductSum act_max;
        for (const auto [k, a] : work_->row(r)) {
            if (col_removed[k] || a == 0.0) {
                continue;
            }
            const Real min_bound = a > 0.0 ? lp.col_lower[k] : lp.col_upper[k];
            const Real max_bound = a > 0.0 ? lp.col_upper[k] : lp.col_lower[k];
            if ((has_lower && std::abs(min_bound) >= kHugeBound) ||
                (has_upper && std::abs(max_bound) >= kHugeBound)) {
                return false;
            }
            act_min.add(a, min_bound);
            act_max.add(a, max_bound);
        }
        // Both tests are written to fail on a NaN gap (a product past
        // DBL_MAX): such a row is not redundant.
        Real err = 0.0;
        if (has_lower && !(gapTo(act_min, lp.row_lower[r], err) >= err)) {
            return false;
        }
        return !has_upper || gapTo(act_max, lp.row_upper[r], err) <= -err;
    };
    auto isRedundantRow = [&](Index r) {
        if (row_redundant.empty()) {
            row_redundant.resize(static_cast<size_t>(lp.num_rows), 0);
        }
        if (row_redundant[r] == 0) {
            row_redundant[r] = isRedundantRowExact(r) ? 1 : 2;
        }
        return row_redundant[r] == 1;
    };
    // Whether x_k, its coefficient in the equation's sign flipped by
    // direction, is pushed down by its cost and only locked upward by its
    // other rows: then it would lower the equation's activity (direction =
    // sign of its coefficient there; S+) or raise it (the other sign; S-) if
    // the equation let it.
    auto checkColumn = [&](Index k, int direction, Index equation) {
        const Real cost = lp.sense == Sense::Minimize ? lp.obj[k] : -lp.obj[k];
        if (direction * cost < 0.0) {
            return false;
        }
        for (const auto [r, a] : work_->col(k)) {
            if (r == equation || row_removed[r] || a == 0.0 || isRedundantRow(r)) {
                continue;
            }
            // Another ranged row (or equation) locks x_k both ways.
            if (!std::isinf(lp.row_lower[r]) && !std::isinf(lp.row_upper[r])) {
                return false;
            }
            const int row_direction =
                std::isinf(lp.row_lower[r]) && !std::isinf(lp.row_upper[r]) ? 1 : -1;
            if (static_cast<Real>(direction * row_direction) * a < 0.0) {
                return false;
            }
        }
        return true;
    };
    struct EquationEntry {
        Index col;
        Real val;
        int mark;  // 1: S+, -1: S-, 0: neither.
    };
    std::vector<EquationEntry> equation_entries;
    auto handleSingleEquation = [&](Index equation) {
        equation_entries.clear();
        Index num_plus = 0;
        Index num_minus = 0;
        for (const auto [k, a] : work_->row(equation)) {
            if (col_removed[k] || a == 0.0) {
                continue;
            }
            const int col_direction = a > 0.0 ? 1 : -1;
            int mark = 0;
            if (checkColumn(k, col_direction, equation)) {
                ++num_plus;
                mark = 1;
            } else if (checkColumn(k, -col_direction, equation)) {
                ++num_minus;
                mark = -1;
            }
            equation_entries.push_back({k, a, mark});
        }
        if (num_plus == 0 && num_minus == 0) {
            return;
        }
        // T+: the equation's supremum over the columns outside S+ (and
        // integral ones), S^C+: its infimum over the continuous S+; T- and
        // S^C- the other way round.
        // T+ + S^C+ and T- + S^C- are summed as ProductSums (exact products,
        // a bound on the sum's error), and the tests below hold only if the
        // exact sums meet them, with no tolerance: within kTol, T- +
        // S^C- of 6.9999999989 passed for a side of 7 and fixed a column at
        // a bound the equation's other column could not meet (#598, seed
        // 12255).
        ProductSum plus;
        ProductSum minus;
        bool t_plus_finite = true;
        bool t_minus_finite = true;
        bool sc_plus_finite = true;
        bool sc_minus_finite = true;
        const auto addActivity = [&](const EquationEntry& e, ProductSum& sum, bool& finite,
                                     int direction) {
            const Real bound = direction * e.val > 0.0 ? lp.col_upper[e.col] : lp.col_lower[e.col];
            finite = finite && std::abs(bound) < kHugeBound;
            if (finite) {
                sum.add(e.val, bound);
            }
        };
        for (const EquationEntry& e : equation_entries) {
            const bool integral = lp.col_type[e.col] != VarType::Continuous;
            if (e.mark <= 0 || integral) {
                addActivity(e, plus, t_plus_finite, 1);
            } else {
                addActivity(e, plus, sc_plus_finite, -1);
            }
            if (e.mark >= 0 || integral) {
                addActivity(e, minus, t_minus_finite, -1);
            } else {
                addActivity(e, minus, sc_minus_finite, 1);
            }
            if ((num_minus == 0 || !t_plus_finite || !sc_plus_finite) &&
                (num_plus == 0 || !t_minus_finite || !sc_minus_finite)) {
                break;
            }
        }
        // Fix all of S- at the bound that raises the equation's activity, or
        // all of S+ at the one that lowers it (HiGHS's fixCols).
        int direction = 0;
        const Real rhs = lp.row_lower[equation];
        const auto atMost = [](const ProductSum& sum, Real side) {
            Real err = 0.0;
            const Real gap = gapTo(sum, side, err);
            return gap <= -err;
        };
        const auto atLeast = [](const ProductSum& sum, Real side) {
            Real err = 0.0;
            const Real gap = gapTo(sum, side, err);
            return gap >= err;
        };
        if (num_minus > 0 && t_plus_finite && sc_plus_finite && atMost(plus, rhs)) {
            direction = 1;
        } else if (num_plus > 0 && t_minus_finite && sc_minus_finite && atLeast(minus, rhs)) {
            direction = -1;
        }
        if (direction == 0) {
            return;
        }
        for (const EquationEntry& e : equation_entries) {
            if (direction * e.mark >= 0) {
                continue;
            }
            // Same guard as the column loop: report a crossed bound rather
            // than bury it in the postsolve stack.
            if (lp.col_lower[e.col] > lp.col_upper[e.col] + kTol) {
                columnInfeasible(lp.col_lower[e.col], lp.col_upper[e.col]);
                return;
            }
            // As the extended case's fixes, these can leave a tight row's
            // dual giving x_k a reduced cost of the wrong sign: a dual
            // postsolve (#323) must recompute it.
            fixColumn(e.col, direction * e.val > 0.0 ? lp.col_upper[e.col] : lp.col_lower[e.col]);
            ++stats_.single_equation_dual_fixing_changes;
        }
    };

    // Dual fixing's substitution (#727), HiGHS 1.16.1's substituteCol in
    // dualFixing (Achterberg et al. 2020, section 4.4). Row r is x_j's one
    // lock downward (direction 1) or upward (-1), and x_j's cost does not
    // lock it that way. Take the first binary z of r such that z = 0 leaves r
    // redundant and z = 1 forces x_j to u_j (l_j upward) through r. With
    // z = 0 nothing keeps x_j from l_j (u_j), where its cost is no worse;
    // with z = 1 it is at u_j (l_j). So x_j = l_j + (u_j - l_j) z (x_j = u_j
    // + (l_j - u_j) z) loses no optimum, and x_j is substituted out.
    //
    // The complement (#873) is the same with 1 - z for z: z = 1 leaves r
    // redundant and z = 0 forces x_j, as y does in sum_j x_j <= n y, where x_j
    // = y. HiGHS's substituteCol has no such case; its probing with dual
    // fixing finds those substitutions, one binary at a time.
    //
    // HiGHS takes the bound z = 1 implies from every row holding x_j and z
    // that gives x_j a lower (upper) bound: those lock it downward (upward),
    // so r is the only one. The redundancy test and a continuous x_j's forcing
    // test are exact (ProductSum, #598) where HiGHS allows primal_feastol,
    // which can only substitute less. An integer x_j is forced when r leaves
    // it more than u_j - 1 (less than l_j + 1) by a margin, as HiGHS rounds
    // the implied bound of an integer column with its tolerance (#984).
    auto substituteFromLockRow = [&](Index j, Index r, int direction) -> bool {
        // HiGHS's guards: r holds an integer column (z), at most 1000.
        constexpr Index kMaxSubstRowSize = 1000;
        if (row_active_nnz[r] > kMaxSubstRowSize) {
            return false;
        }
        const Real lj = lp.col_lower[j];
        const Real uj = lp.col_upper[j];
        const Real aj = work_->coeff(r, j);
        const bool has_lower = !std::isinf(lp.row_lower[r]);
        const bool has_upper = !std::isinf(lp.row_upper[r]);
        // x_j's range alone spans more than a ranged row's: r cannot be
        // redundant whatever z is. A quick refusal; the exact test below
        // decides the rest.
        if (has_lower && has_upper &&
            std::abs(aj) * (uj - lj) > lp.row_upper[r] - lp.row_lower[r]) {
            return false;
        }
        // r's least and greatest activity over its columns' bounds.
        ProductSum act_min;
        ProductSum act_max;
        Index min_inf = 0;
        Index max_inf = 0;
        for (const auto [k, a] : work_->row(r)) {
            if (col_removed[k] || a == 0.0) {
                continue;
            }
            const Real at_min = a > 0.0 ? lp.col_lower[k] : lp.col_upper[k];
            const Real at_max = a > 0.0 ? lp.col_upper[k] : lp.col_lower[k];
            if (std::abs(at_min) >= kHugeBound) {
                ++min_inf;
            } else {
                act_min.add(a, at_min);
            }
            if (std::abs(at_max) >= kHugeBound) {
                ++max_inf;
            } else {
                act_max.add(a, at_max);
            }
        }
        // A binary z cannot take an infinite term out: r is never redundant.
        if ((has_lower && min_inf > 0) || (has_upper && max_inf > 0)) {
            return false;
        }
        // The side through which r bounds x_j that way: its upper side when
        // direction a_j < 0, else its lower side.
        const bool upper_side = static_cast<Real>(direction) * aj < 0.0;
        // The forcing test below reads r's least activity through its upper
        // side, its greatest through its lower one: an infinite term there
        // forces nothing (HiGHS's implied bound is then infinite). On a
        // one-sided row the test above did not look at that count.
        if (upper_side ? min_inf > 0 : max_inf > 0) {
            return false;
        }
        const Real target = direction > 0 ? uj : lj;
        const bool integral =
            lp.col_type[j] != VarType::Continuous && std::floor(lj) == lj && std::floor(uj) == uj;
        // The value x_j must be pushed past (integral), or to, when z forces it.
        const Real test_value = integral ? target - static_cast<Real>(direction) : target;
        const Real aj_min = aj > 0.0 ? lj : uj;
        const Real aj_max = aj > 0.0 ? uj : lj;
        // How far past r's side x_j at test_value must put the row, to rule
        // that value out: the rounding an integer bound implied by r gets,
        // plus what r's earlier changes may have moved it by. The sums are
        // exact but r's entries are rounded: on a row tight at test_value,
        // 1e-16 in them read as ruled out and cut off the optimum (#984).
        // A continuous x_j is off by r's folded rounding over |a_j|, and needs
        // a margin only where that is over 1e-9, whatever u_j is: x_j's other
        // rows take it times their coefficient. A row tight at x_j = u_j z is
        // the usual case, and exact as loaded.
        constexpr Real kNegligible = 1e-9;
        Real margin = 0.0;
        if (integral) {
            margin = std::abs(aj) * integerRoundTol(aj, false) + crossingAllowance(r);
        } else if (foldedRounding(r) > kNegligible * std::abs(aj)) {
            margin = foldedRounding(r);
        }
        // Whether z = 1 - forcing leaves r redundant and z = forcing forces
        // x_j to target.
        const auto decides = [&](Real az, Real forcing) -> bool {
            // z at 1 - forcing: r's activity bounds with z's term there. Each
            // gap is taken before err is read: gapTo sets err, and an operand
            // of the comparison would be unsequenced with that write.
            const Real min_z = az > 0.0 ? 0.0 : 1.0;  // z at r's least activity
            const Real max_z = 1.0 - min_z;
            const auto moveZ = [az](ProductSum& sum, Real from, Real to) {
                if (from != to) {
                    sum.add(az, to - from);
                }
            };
            Real err = 0.0;
            if (has_lower) {
                ProductSum rest = act_min;
                moveZ(rest, min_z, 1.0 - forcing);
                const Real gap = gapTo(rest, lp.row_lower[r], err);
                if (!(gap >= err)) {
                    return false;
                }
            }
            if (has_upper) {
                ProductSum rest = act_max;
                moveZ(rest, max_z, 1.0 - forcing);
                const Real gap = gapTo(rest, lp.row_upper[r], err);
                if (!(gap <= -err)) {
                    return false;
                }
            }
            // z at forcing: r's least (greatest) activity with x_j at
            // test_value. Written to fail on a NaN gap.
            ProductSum forced = upper_side ? act_min : act_max;
            moveZ(forced, upper_side ? min_z : max_z, forcing);
            forced.add(-aj, upper_side ? aj_min : aj_max);
            forced.add(aj, test_value);
            const Real gap = gapTo(forced, upper_side ? lp.row_upper[r] : lp.row_lower[r], err);
            const Real past = upper_side ? gap : -gap;
            return integral ? past > err + margin : past >= err + margin;
        };
        const Real other = direction > 0 ? lj : uj;
        for (const auto [z, az] : work_->row(r)) {
            if (z == j || col_removed[z] || az == 0.0 || lp.col_type[z] == VarType::Continuous ||
                lp.col_lower[z] != 0.0 || lp.col_upper[z] != 1.0) {
                continue;
            }
            const bool direct = options_.enable_dual_fixing_substitution && decides(az, 1.0);
            if (!direct && !(options_.enable_dual_fixing_complement && decides(az, 0.0))) {
                continue;
            }
            // x_j is at target when z forces it, at its other bound when not.
            const Real offset = direct ? other : target;
            const Real scale = direct ? target - other : other - target;
            if (!substituteByBinary(lp, j, z, offset, scale, col_removed, row_removed,
                                    row_active_nnz, col_active_nnz, next_dirty_rows,
                                    next_dirty_cols)) {
                return false;
            }
            // x_j's rows lost its term, took z's merged one and moved their
            // sides: what this pass keeps of them is stale.
            for (const auto [row, a] : work_->col(j)) {
                if (row_removed[row]) {
                    continue;
                }
                if (!activity.empty()) {
                    activity[row].valid = false;
                }
                if (!row_redundant.empty()) {
                    row_redundant[row] = 0;
                }
                if (!equation_checked.empty()) {
                    equation_checked[row] = 0;
                }
            }
            ++changes;
            ++stats_.vars_removed;
            if (direct) {
                ++stats_.dual_fixing_substitution_changes;
            } else {
                ++stats_.dual_fixing_complement_changes;
            }
            return true;
        }
        return false;
    };
    // HiGHS substitutes only in a MIP's presolve; skipped with a proof log,
    // as the enumeration's substitutions are.
    const bool substitution_on =
        (options_.enable_dual_fixing_substitution || options_.enable_dual_fixing_complement) &&
        lp.hasIntegers() && work_->proof == nullptr;

    for (Index j : dirty_cols) {
        if (col_removed[j]) {
            continue;
        }
        ++stats_.cols_examined;

        // Same guard as removeSingletonCols: a lock-based fix would bury a
        // crossed bound in the postsolve stack instead of reporting it.
        if (boundsCross(lp.col_lower[j], lp.col_upper[j])) {
            columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
            return changes;
        }

        Index up_locks = 0;
        Index down_locks = 0;
        // The last row locking x_j each way, for the single-equation case.
        Index up_lock_row = -1;
        Index down_lock_row = -1;
        Index active_nnz = col_active_nnz[j];
        if (active_nnz == 0) {
            continue;  // Handle empty columns in removeEmptyColumns().
        }
        const auto cv = work_->col(j);
        for (const auto [row, a] : cv) {
            if (row_removed[row]) {
                continue;
            }
            bool has_upper = !std::isinf(lp.row_upper[row]);
            bool has_lower = !std::isinf(lp.row_lower[row]);

            if (has_upper) {
                if (a > 0) {
                    ++up_locks;
                    up_lock_row = row;
                }
                if (a < 0) {
                    ++down_locks;
                    down_lock_row = row;
                }
            }
            if (has_lower) {
                if (a < 0) {
                    ++up_locks;
                    up_lock_row = row;
                }
                if (a > 0) {
                    ++down_locks;
                    down_lock_row = row;
                }
            }
        }

        bool prefer_down;
        if (lp.sense == Sense::Minimize) {
            prefer_down = (lp.obj[j] >= 0.0);
        } else {
            prefer_down = (lp.obj[j] <= 0.0);
        }

        bool fixed = false;
        Real fix_value = 0.0;
        if (prefer_down && down_locks == 0 && !std::isinf(lp.col_lower[j])) {
            fixed = true;
            fix_value = lp.col_lower[j];
        } else if (!prefer_down && up_locks == 0 && !std::isinf(lp.col_upper[j])) {
            fixed = true;
            fix_value = lp.col_upper[j];
        }
        // HiGHS's dualFixing skips a column fixed by its bounds.
        if (!fixed && (options_.enable_single_equation_dual_fixing || substitution_on) &&
            lp.col_lower[j] != lp.col_upper[j]) {
            // HiGHS's trigger: its locks count the cost as one, from no row,
            // so a single down (up) lock is one row's with the cost not
            // locking that way too, and a column with no lock either way is
            // the cases above. The fixes may take x_j itself.
            const Real cost = lp.sense == Sense::Minimize ? lp.obj[j] : -lp.obj[j];
            const Index highs_down = down_locks + (cost < 0.0 ? 1 : 0);
            const Index highs_up = up_locks + (cost > 0.0 ? 1 : 0);
            const bool single_down = highs_down == 1 && down_locks == 1;
            const bool single_up = highs_up == 1 && up_locks == 1;
            if (highs_down > 0 && highs_up > 0 && (single_down || single_up)) {
                const auto isEquation = [&](Index r) {
                    return r >= 0 && lp.row_lower[r] == lp.row_upper[r];
                };
                Index equation = -1;
                if (options_.enable_single_equation_dual_fixing) {
                    if (single_down && isEquation(down_lock_row)) {
                        equation = down_lock_row;
                    } else if (single_up && isEquation(up_lock_row)) {
                        equation = up_lock_row;
                    }
                    if (equation >= 0) {
                        if (equation_checked.empty()) {
                            equation_checked.resize(static_cast<size_t>(lp.num_rows), 0);
                        }
                        if (equation_checked[equation] != 0) {
                            equation = -1;
                        }
                    }
                }
                if (equation >= 0) {
                    handleSingleEquation(equation);
                    if (infeasible_) {
                        return changes;
                    }
                    equation_checked[equation] = 1;
                    if (col_removed[j]) {
                        continue;
                    }
                } else if (substitution_on && lp.col_lower[j] > -kHugeBound &&
                           lp.col_upper[j] < kHugeBound) {
                    // HiGHS tries the substitution where the single-equation
                    // case does not run: no unchecked equation locks x_j.
                    if (single_down && substituteFromLockRow(j, down_lock_row, 1)) {
                        continue;
                    }
                    if (single_up && substituteFromLockRow(j, up_lock_row, -1)) {
                        continue;
                    }
                }
            }
        }
        if (!fixed && options_.enable_zero_cost_dual_fixing && lp.obj[j] == 0.0 && up_locks == 0 &&
            lp.col_upper[j] < kHugeBound) {
            // prefer_down picked the lower side for a column without cost. With
            // no up lock its upper bound is as good: moving x_j up keeps every
            // row and leaves the objective as it is (#1177).
            fixed = true;
            fix_value = lp.col_upper[j];
            ++stats_.zero_cost_dual_fixing_changes;
        }
        if (!fixed && options_.enable_extended_dual_fixing) {
            // HiGHS's dualFixing (#366), its bound strengthening applied as a
            // fix: a column whose cost does not push it up (cost >= 0 when
            // minimizing) and whose every down-locking row holds at x_j = l_j
            // whatever values its other columns take is optimal at l_j.
            // Moving it down there keeps those rows by that test, the others
            // because they do not lock it downward, and does not raise the
            // objective. The same upward. The zero-cost case above is the one
            // with no row to test.
            //
            // With x_j at that bound the test is the row's whole least (most)
            // activity, so each locking side is redundant. A tested side can
            // still be tight at the reduced optimum, though: its dual may then
            // leave x_j a reduced cost of the wrong sign at the bound (the old
            // rule's cannot). A dual postsolve (#323) must recompute d_j for
            // these fixes, as HiGHS's FixedCol::undo does.
            const Real cost = lp.sense == Sense::Minimize ? lp.obj[j] : -lp.obj[j];
            if (cost >= 0.0 && lp.col_lower[j] > -kHugeBound &&
                holdsForAnyRest(j, lp.col_lower[j], false)) {
                fixed = true;
                fix_value = lp.col_lower[j];
            } else if (cost <= 0.0 && lp.col_upper[j] < kHugeBound &&
                       holdsForAnyRest(j, lp.col_upper[j], true)) {
                fixed = true;
                fix_value = lp.col_upper[j];
            }
            if (fixed) {
                ++stats_.extended_dual_fixing_changes;
            }
        }
        if (fixed) {
            fixColumn(j, fix_value);
        }
    }

    return changes;
}

// Dominated columns, HiGHS 1.16.0's detectDominatedCol (HPresolve.cpp; #376,
// part 2 of #361), on an LP. With the row duals' implied bounds (#375), the
// reduced cost d_j = c_j - sum_i a_ij y_i of x_j lies in
// [c_j - sumUpper_j, c_j - sumLower_j] in every optimal dual. A lower bound
// above the dual feasibility tolerance puts x_j at its lower bound in every
// optimum (strongly dominated); one at or above minus a smaller tolerance,
// scaled by x_j's width (#674, in the loop), leaves an optimum there (weakly
// dominated). The same upward. Either way x_j is fixed at that bound when it
// is finite. HiGHS calls it as it presolves each column,
// before dual fixing, and here it is one pass before dual fixing.
//
// The bounds are derived once per pass (DualBounds recomputes; HiGHS keeps
// them by events). Fixing x_k drops its dual constraint, and so every
// implied row-dual bound x_k was the source of, which HiGHS resets
// (resetRowDualImpliedBoundsDerivedFromCol): a column with such a bound in
// one of its rows waits for the next pass, which derives them again, so no
// two columns are each fixed through a bound from the other. Every other
// bound still holds: a fix keeps the optimal primal set or shrinks it, so
// what the other columns' bounds rest on holds there too.
//
// The wait matters within tolerance. Say x_k is fixed at its lower bound,
// so c_k - max(sum_i a_ik y_i) >= -tol, the max over the bounds its sums
// read (the side, in a row whose bound k sourced). A bound k sourced on y_r
// comes from one side of its dual constraint with its other rows at their
// extremes over the sides: sum_i a_ik y_i <= c_k (x_k unbounded above), or
// >= c_k (x_k's lower bound strictly implied). Beside a strong fix the
// first is no tighter than r's side and the second crosses bounds (a dual
// infeasible LP). A weak fix leaves room within tol: y_r can then be
// tighter than its side by up to about tol/|a_kr|, enough for another
// column's fix to rest on. Only the effective bound, the tighter of the
// implied one and the side, lies within the sides, so the guard compares
// the implied bound against the side.
//
// A strongly dominated column at an infinite bound makes the LP dual
// infeasible, which presolve has no status for; it is left to the solver.
// As for #366's fixes, a dual postsolve (#323) must recompute d_j for these
// fixes: the reduced LP's duals need not give d_j its sign at the bound.
//
// The column bounds are the presolved model's, including those activity
// bound tightening wrote in from the rows. So a column that was half-free
// can be weakly fixed at an implied bound where HiGHS, which keeps implied
// bounds apart, sees an infinite one and tries a forcing column. Both are
// valid (the tightened LP has the same optima), but the counts differ from
// HiGHS's.
//
// A forcing column (#383) is weakly dominated toward an infinite bound
// with d_j = 0 by the row sides alone: every row of x_j is one-sided, and
// x_j moving toward that bound meets each side. x_j and its rows go, and
// postsolve moves x_j just far enough. The LP left is the original's
// projection, with the same optima, so the bounds read for later columns
// still hold and none of them waits for it. One exception within tol: a
// cost on the dual-infeasible side (c_j < 0 going up) sources row-dual
// bounds that cross the sides, and a later column in those rows can read
// them, though the rows are gone (HiGHS re-sums on row removal). The LP is
// then unbounded in exact arithmetic, as the comment on removeForcing
// below says.
Index Presolver::removeDominatedColumns(LpProblem& lp, std::vector<bool>& col_removed,
                                        std::vector<bool>& row_removed,
                                        std::vector<Index>& row_active_nnz,
                                        std::vector<Index>& col_active_nnz,
                                        std::vector<uint8_t>& next_dirty_rows,
                                        std::vector<uint8_t>& next_dirty_cols) {
    if (infeasible_) {
        return 0;
    }
    DualBounds bounds;
    bounds.compute(lp, *work_, col_removed, row_removed);
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    constexpr Real tol = DualBounds::kDualFeasTol;

    Index changes = 0;
    // Columns this pass fixed, allocated on the first fix.
    std::vector<uint8_t> fixed_here;
    auto sourcedByFixed = [&](Index j) {
        for (const auto [row, a] : work_->col(j)) {
            if (row_removed[row] || a == 0.0) {
                continue;
            }
            // Only a bound tighter than the row's side counts: the sums read
            // the side otherwise, so dropping the bound changes nothing.
            const Index lo = bounds.rowDualLowerSource(row);
            const Index up = bounds.rowDualUpperSource(row);
            if (lo >= 0 && fixed_here[lo] != 0 &&
                bounds.implRowDualLower(row) > bounds.rowDualLower(row)) {
                return true;
            }
            if (up >= 0 && fixed_here[up] != 0 &&
                bounds.implRowDualUpper(row) < bounds.rowDualUpper(row)) {
                return true;
            }
        }
        return false;
    };

    // HiGHS's forcing-column test: x_j's bound in `direction` is infinite,
    // so dual feasibility bounds d_j on the other side by 0, and by the
    // row sides alone (the ...Orig sums) d_j is bounded by 0 on this side
    // too, within tol over the column's dynamism.
    auto isForcing = [&](Index j, Real cost, Real direction) {
        Real min_abs = kInf;
        Real max_abs = 0.0;
        for (const auto [row, a] : work_->col(j)) {
            if (!row_removed[row] && a != 0.0) {
                min_abs = std::min(min_abs, std::abs(a));
                max_abs = std::max(max_abs, std::abs(a));
            }
        }
        const Real dynamism = max_abs / min_abs;
        const Real bound =
            direction > 0.0 ? -bounds.sumUpperOrig(j, -cost) : -bounds.sumLowerOrig(j, -cost);
        return std::abs(bound) <= std::max(tol / dynamism, std::numeric_limits<Real>::epsilon());
    };
    // Removes x_j with every row it is in. Each row records the side that
    // x_j meets by moving toward its infinite bound (the upper where
    // direction * a > 0, direction > 0 for an infinite lower bound), and its
    // other terms, for postsolve. The rows' other sides are infinite, or
    // the row duals would be free and the ...Orig sums infinite. x_j's cost
    // is within the test's tolerance of 0, and is dropped, as in HiGHS:
    // c_j x_j is not carried into the offset, so the postsolved objective
    // may differ from the reduced one by it, and an LP unbounded only
    // through such a cost presolves to a bounded one.
    auto removeForcing = [&](Index j, Real direction) {
        // The cutoff pass allows for the most the dropped cost can take off the
        // objective. Without a bound on that, it has no side left to use.
        if (const Real cost = sense * lp.obj[j]; cost != 0.0) {
            const Real bound = cost > 0.0 ? lp.col_lower[j] : lp.col_upper[j];
            dropped_costs_ += std::abs(bound) >= kHugeBound ? kInf : std::max(0.0, -cost * bound);
        }
        PostsolveForcingCol op{
            j, direction > 0.0 ? lp.col_upper[j] : lp.col_lower[j], direction < 0.0, {}};
        for (const auto [row, a] : work_->col(j)) {
            if (row_removed[row] || a == 0.0) {
                continue;
            }
            PostsolveForcingCol::Row r{
                row, a, direction * a > 0.0 ? lp.row_upper[row] : lp.row_lower[row], {}, {}};
            for (const auto [col, b] : work_->row(row)) {
                if (col != j && !col_removed[col] && b != 0.0) {
                    r.cols.push_back(col);
                    r.coeffs.push_back(b);
                }
            }
            op.rows.push_back(std::move(r));
        }
        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        for (const auto& r : op.rows) {
            removeActiveRow(*work_, r.orig_row, col_removed, row_removed, row_active_nnz,
                            col_active_nnz, next_dirty_rows, next_dirty_cols);
        }
        ++stats_.vars_removed;
        stats_.rows_removed += static_cast<Index>(op.rows.size());
        ++stats_.weakly_dominated_col_changes;
        ++stats_.forcing_col_changes;
        postsolve_stack_.push(std::move(op));
    };

    for (Index j = 0; j < lp.num_cols; ++j) {
        if (col_removed[j] || col_active_nnz[j] == 0 || lp.col_lower[j] == lp.col_upper[j]) {
            continue;
        }
        if (!fixed_here.empty() && sourcedByFixed(j)) {
            continue;
        }
        const Real cost = sense * lp.obj[j];
        const Real dual_lower = -bounds.sumUpper(j, -cost);
        const Real dual_upper = -bounds.sumLower(j, -cost);
        const Real lower = lp.col_lower[j];
        const Real upper = lp.col_upper[j];
        const bool lower_finite = lower > -kHugeBound;
        const bool upper_finite = upper < kHugeBound;

        // HiGHS's order: strong downward, strong upward, weak downward, weak
        // upward; the first that applies with a finite bound fixes x_j. A
        // weak one at an infinite bound may make x_j a forcing column.
        //
        // A weak fix at a bound is exact when d_j's bound has the sign that
        // bound needs (dual_lower >= 0 at the lower). A wrong-side slack s up
        // to tol, as HiGHS allows, can cost up to s * (upper - lower) of
        // objective: one under the dual tolerance is not one that cannot
        // matter. Seed 17246 (#674) loses 1e-6 that way: a cost of 1e-9 left
        // by doubleton aggregation, on a column 1000 wide. So a weak fix at a
        // finite bound allows tol / max(width, 1), at most tol of objective
        // per fix (the order of error the solve's own dual tolerance
        // allows), and only machine epsilon, for roundoff, when the far
        // bound is infinite. A refused fix costs a reduction, never
        // correctness. Deliberately stricter than HiGHS 1.16.0, whose weak
        // test reads tol alone. The test for a forcing column, at an
        // infinite near bound, keeps HiGHS's tol; it has its own.
        const Real weak_tol = lower_finite && upper_finite ? tol / std::max(upper - lower, 1.0)
                                                           : std::numeric_limits<Real>::epsilon();
        const Real down_tol = lower_finite ? weak_tol : tol;
        const Real up_tol = upper_finite ? weak_tol : tol;
        Real value = 0.0;
        bool fix = false;
        bool weak = false;
        Real forcing = 0.0;  // The forcing column's direction, 0 for none.
        if (dual_lower > tol) {
            fix = lower_finite;
            value = lower;
        } else if (dual_upper < -tol) {
            fix = upper_finite;
            value = upper;
        } else {
            if (dual_lower >= -down_tol) {
                if (lower_finite) {
                    fix = weak = true;
                    value = lower;
                } else if (isForcing(j, cost, 1.0)) {
                    forcing = 1.0;
                }
            }
            if (!fix && forcing == 0.0 && dual_upper <= up_tol) {
                if (upper_finite) {
                    fix = weak = true;
                    value = upper;
                } else if (isForcing(j, cost, -1.0)) {
                    forcing = -1.0;
                }
            }
        }
        if (forcing != 0.0) {
            removeForcing(j, forcing);
            ++changes;
            continue;
        }
        if (!fix) {
            continue;
        }

        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.vars_removed;
        if (weak) {
            ++stats_.weakly_dominated_col_changes;
        }
        lp.obj_offset += lp.obj[j] * value;
        noteOffset(lp.obj_offset);
        postsolve_stack_.push(PostsolveFixVariable{j, value});
        for (const auto [row, a] : work_->col(j)) {
            if (!row_removed[row]) {
                shiftRowSides(lp, row, a * value);
            }
        }
        if (fixed_here.empty()) {
            fixed_here.resize(static_cast<size_t>(lp.num_cols), 0);
        }
        fixed_here[j] = 1;
    }
    return changes;
}

Index Presolver::removeEmptyColumns(LpProblem& lp, std::vector<bool>& col_removed,
                                    std::vector<bool>& row_removed,
                                    std::vector<Index>& row_active_nnz,
                                    std::vector<Index>& col_active_nnz,
                                    const std::vector<Index>& dirty_cols,
                                    std::vector<uint8_t>& next_dirty_rows,
                                    std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index j : dirty_cols) {
        if (col_removed[j] || isSosMember(j)) {
            continue;
        }
        ++stats_.cols_examined;
        if (boundsCross(lp.col_lower[j], lp.col_upper[j])) {
            columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
            return changes;
        }

        if (col_active_nnz[j] != 0) {
            continue;
        }

        bool lb_finite = !std::isinf(lp.col_lower[j]);
        bool ub_finite = !std::isinf(lp.col_upper[j]);
        Real fix_value = 0.0;
        if (lp.sense == Sense::Minimize) {
            if (lp.obj[j] > kTol) {
                if (!lb_finite) {
                    continue;  // Keep variable; objective can be unbounded below.
                }
                fix_value = lp.col_lower[j];
            } else if (lp.obj[j] < -kTol) {
                if (!ub_finite) {
                    continue;  // Keep variable; objective can be unbounded below.
                }
                fix_value = lp.col_upper[j];
            } else {
                if (!lb_finite && !ub_finite) {
                    fix_value = 0.0;
                } else {
                    fix_value = lb_finite ? lp.col_lower[j] : lp.col_upper[j];
                }
            }
        } else {
            if (lp.obj[j] > kTol) {
                if (!ub_finite) {
                    continue;  // Keep variable; objective can be unbounded above.
                }
                fix_value = lp.col_upper[j];
            } else if (lp.obj[j] < -kTol) {
                if (!lb_finite) {
                    continue;  // Keep variable; objective can be unbounded above.
                }
                fix_value = lp.col_lower[j];
            } else {
                if (!lb_finite && !ub_finite) {
                    fix_value = 0.0;
                } else {
                    fix_value = lb_finite ? lp.col_lower[j] : lp.col_upper[j];
                }
            }
        }

        removeActiveColumn(*work_, j, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        ++changes;
        ++stats_.vars_removed;
        lp.obj_offset += lp.obj[j] * fix_value;
        noteOffset(lp.obj_offset);
        postsolve_stack_.push(PostsolveFixVariable{j, fix_value});
    }

    return changes;
}

Index Presolver::removeDuplicateRows(LpProblem& lp, std::vector<bool>& col_removed,
                                     std::vector<bool>& row_removed,
                                     std::vector<Index>& row_active_nnz,
                                     std::vector<Index>& col_active_nnz,
                                     const std::vector<Index>& dirty_rows,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    const std::vector<HashedRow> hashed = sortedRowHashes(
        dirty_rows, row_removed, [&](Index i) { return rowPatternHash(*work_, i, col_removed); });
    stats_.rows_examined += static_cast<Index>(hashed.size());

    for (size_t begin = 0; begin < hashed.size();) {
        const std::span<const HashedRow> rows = equalHashRun(hashed, begin);
        begin += rows.size();
        if (rows.size() < 2) {
            continue;
        }

        for (size_t a = 0; a < rows.size(); ++a) {
            Index i = rows[a].row;
            if (row_removed[i]) {
                continue;
            }
            for (size_t b = a + 1; b < rows.size(); ++b) {
                Index j = rows[b].row;
                if (row_removed[j]) {
                    continue;
                }
                if (!rowsHaveSamePattern(*work_, i, j, col_removed, kTol)) {
                    continue;
                }

                bool i_subsumes_j = rowIntervalSubsumes(lp.row_lower[i], lp.row_upper[i],
                                                        lp.row_lower[j], lp.row_upper[j], kTol);
                bool j_subsumes_i = rowIntervalSubsumes(lp.row_lower[j], lp.row_upper[j],
                                                        lp.row_lower[i], lp.row_upper[i], kTol);

                if (i_subsumes_j && !j_subsumes_i) {
                    removeActiveRow(*work_, j, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{j});
                } else if (j_subsumes_i && !i_subsumes_j) {
                    removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{i});
                    break;
                } else if (i_subsumes_j && j_subsumes_i) {
                    // Exact duplicate row intervals: drop the later one.
                    removeActiveRow(*work_, j, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{j});
                }
            }
        }
    }

    return changes;
}

Index Presolver::removeParallelRows(LpProblem& lp, std::vector<bool>& col_removed,
                                    std::vector<bool>& row_removed,
                                    std::vector<Index>& row_active_nnz,
                                    std::vector<Index>& col_active_nnz,
                                    const std::vector<Index>& dirty_rows,
                                    std::vector<uint8_t>& next_dirty_rows,
                                    std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;
    const std::vector<HashedRow> hashed = sortedRowHashes(
        dirty_rows, row_removed, [&](Index i) { return rowSupportHash(*work_, i, col_removed); });
    stats_.rows_examined += static_cast<Index>(hashed.size());

    auto scaleInterval = [](Real lower, Real upper, Real scale) -> std::pair<Real, Real> {
        if (scale > 0.0) {
            return {lower * scale, upper * scale};
        }
        return {upper * scale, lower * scale};
    };

    for (size_t begin = 0; begin < hashed.size();) {
        const std::span<const HashedRow> rows = equalHashRun(hashed, begin);
        begin += rows.size();
        if (rows.size() < 2) {
            continue;
        }
        for (size_t a = 0; a < rows.size(); ++a) {
            const Index i = rows[a].row;
            if (row_removed[i]) {
                continue;
            }
            for (size_t b = a + 1; b < rows.size(); ++b) {
                const Index j = rows[b].row;
                if (row_removed[j]) {
                    continue;
                }

                Real scale = 0.0;
                if (!rowsHaveScaledPattern(*work_, i, j, col_removed, kTol, scale)) {
                    continue;
                }
                // In row j's units, and in row i's: either may be the one
                // that goes.
                const Real error = parallelRowError(lp, *work_, i, j, col_removed, kTol, scale);
                if (std::abs(scale) <= kTol || !std::isfinite(scale) ||
                    !(std::max(error, error / std::abs(scale)) <= kTol)) {
                    continue;
                }

                const auto [i_to_j_lb, i_to_j_ub] =
                    scaleInterval(lp.row_lower[i], lp.row_upper[i], scale);
                const auto [j_to_i_lb, j_to_i_ub] =
                    scaleInterval(lp.row_lower[j], lp.row_upper[j], 1.0 / scale);

                const bool i_subsumes_j = rowIntervalSubsumes(i_to_j_lb, i_to_j_ub, lp.row_lower[j],
                                                              lp.row_upper[j], kTol);
                const bool j_subsumes_i = rowIntervalSubsumes(j_to_i_lb, j_to_i_ub, lp.row_lower[i],
                                                              lp.row_upper[i], kTol);

                if (i_subsumes_j && !j_subsumes_i) {
                    removeActiveRow(*work_, j, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{j});
                } else if (j_subsumes_i && !i_subsumes_j) {
                    removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{i});
                    break;
                } else if (i_subsumes_j && j_subsumes_i) {
                    removeActiveRow(*work_, j, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    postsolve_stack_.push(PostsolveDominatedRow{j});
                } else if (options_.enable_parallel_row_intersection && work_->proof == nullptr) {
                    // Not with the proof log: keep's new sides come from
                    // rem scaled, and a clamp relaxes rem by up to the
                    // row's tolerance, neither of which the log derives.
                    // keep's new side is rem's to within the error (#990).
                    row_rounding_[i] += error / std::abs(scale);
                    if (!intersectParallelRow(lp, i, j, scale, j_to_i_lb, j_to_i_ub, col_removed)) {
                        return changes;
                    }
                    removeActiveRow(*work_, j, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols);
                    next_dirty_rows[i] = 1;
                    markColsInRow(*work_, i, col_removed, next_dirty_cols);
                    ++changes;
                    ++stats_.rows_removed;
                    ++stats_.parallel_row_intersections;
                    postsolve_stack_.push(PostsolveDominatedRow{j});
                }
            }
        }
    }

    return changes;
}

bool Presolver::intersectParallelRow(LpProblem& lp, Index keep, Index rem, Real scale, Real lb,
                                     Real ub, const std::vector<bool>& col_removed) {
    // HiGHS's detectParallelRowsAndCols: A_rem = scale * A_keep, and
    // [lb, ub] is rem's sides in keep's terms. keep's sides become the
    // intersection, so rem holds wherever keep does. A side crossing the
    // other one by no more than the row's tolerance is clamped to it, as
    // HiGHS clamps by its primal feasibility tolerance.
    const Real inv = 1.0 / std::abs(scale);
    row_scale_[keep] = std::max(row_scale_[keep], row_scale_[rem] * inv);
    row_rounding_[keep] = std::max(row_rounding_[keep], row_rounding_[rem] * inv);
    row_coef_rounding_[keep] = std::max(row_coef_rounding_[keep], row_coef_rounding_[rem] * inv);
    row_displacement_[keep] = std::max(row_displacement_[keep], row_displacement_[rem] * inv);
    row_carried_[keep] = std::max(row_carried_[keep], row_carried_[rem] * inv);
    // A side divided by scale rounds once more; by +-1 it is exact.
    if (std::abs(scale) != 1.0) {
        addSideRounding(keep, 0.0, lb, ub);
    }
    // rem's coefficients were matched to scale * keep's within a tolerance,
    // and its per-entry errors are not tracked under keep: keep stays
    // tracked only when rem is exactly -keep or keep and carries no error.
    Real exact_scale = 0.0;
    const bool exact = std::abs(scale) == 1.0 &&
                       rowsHaveScaledPattern(*work_, keep, rem, col_removed, 0.0, exact_scale) &&
                       exact_scale == scale;
    if (!exact || row_coef_rel_[rem] != 0.0 || row_coef_rel_abs_[rem] != 0.0) {
        row_coef_rel_[keep] = std::numeric_limits<Real>::infinity();
    }
    const Real tol = rowTol(keep);
    if (ub < lp.row_upper[keep]) {
        if (ub < lp.row_lower[keep] - tol) {
            rowInfeasible(lp.row_lower[keep] - ub);
            return false;
        }
        lp.row_upper[keep] = std::max(ub, lp.row_lower[keep]);
    }
    if (lb > lp.row_lower[keep]) {
        if (lb > lp.row_upper[keep] + tol) {
            rowInfeasible(lb - lp.row_upper[keep]);
            return false;
        }
        lp.row_lower[keep] = std::min(lb, lp.row_upper[keep]);
    }
    return true;
}

// a x <= b and -a x <= -b intersect at a x = b. The same columns and
// values satisfy all original sides, so primal postsolve has no value to
// reconstruct for this pair.
Index Presolver::mergeMipOpposingRows(LpProblem& lp, const std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols) {
    std::unordered_multimap<uint64_t, Index> candidates;
    Index changes = 0;
    for (Index row = 0; row < lp.num_rows; ++row) {
        const Real rhs = lp.row_upper[row];
        if (row_removed[row] || lp.row_lower[row] != -kInf || !std::isfinite(rhs)) {
            continue;
        }

        // Include the active support, signed coefficients and side in the
        // lookup. Both representations of a zero side must hash alike.
        uint64_t key = coeffBits(rhs == 0.0 ? 0.0 : rhs);
        uint64_t opposite = coeffBits(rhs == 0.0 ? 0.0 : -rhs);
        bool valid = true;
        bool nonempty = false;
        for (const auto [col, a] : work_->row(row)) {
            if (col_removed[col] || a == 0.0) {
                continue;
            }
            if (!std::isfinite(a)) {
                valid = false;
                break;
            }
            key = mixHash(mixHash(key, static_cast<uint64_t>(col)), coeffBits(a));
            opposite = mixHash(mixHash(opposite, static_cast<uint64_t>(col)), coeffBits(-a));
            nonempty = true;
        }
        if (!valid || !nonempty) {
            continue;
        }

        const auto [first, last] = candidates.equal_range(opposite);
        auto it = first;
        for (; it != last; ++it) {
            const Index keep = it->second;
            if (lp.row_upper[keep] != -rhs ||
                !rowsHaveOppositePattern(*work_, keep, row, col_removed)) {
                continue;
            }
            lp.row_lower[keep] = lp.row_upper[keep];
            // The new lower side is the removed row's upper one, negated: it
            // carries that row's magnitude and rounding (#680).
            row_scale_[keep] = std::max(row_scale_[keep], row_scale_[row]);
            row_rounding_[keep] = std::max(row_rounding_[keep], row_rounding_[row]);
            row_coef_rounding_[keep] = std::max(row_coef_rounding_[keep], row_coef_rounding_[row]);
            row_displacement_[keep] = std::max(row_displacement_[keep], row_displacement_[row]);
            row_carried_[keep] = std::max(row_carried_[keep], row_carried_[row]);
            // The per-entry errors are keep's alone; the removed row's are
            // not tracked under keep, so a rounded one leaves keep untracked.
            if (row_coef_rel_[row] != 0.0 || row_coef_rel_abs_[row] != 0.0) {
                row_coef_rel_[keep] = std::numeric_limits<Real>::infinity();
            }
            next_dirty_rows[keep] = 1;
            markColsInRow(*work_, keep, col_removed, next_dirty_cols);
            removeActiveRow(*work_, row, col_removed, row_removed, row_active_nnz, col_active_nnz,
                            next_dirty_rows, next_dirty_cols);
            postsolve_stack_.push(PostsolveDominatedRow{row});
            ++stats_.rows_removed;
            ++changes;
            break;
        }
        if (it == last) {
            candidates.emplace(key, row);
        } else {
            candidates.erase(it);
        }
    }
    return changes;
}

namespace {

/// Hash of a column's active rows and of its coefficients divided by the
/// first active one, so parallel columns share a bucket and columns that
/// only share a support (all of a single row's, say) mostly do not. The
/// quotients are hashed to their top 30 mantissa bits: a pair whose
/// rounding straddles a step is missed, never merged wrongly, as every
/// pair is checked again.
/// `first_out` receives the first active coefficient.
uint64_t colPatternHash(const PresolveMatrix& m, Index col, const std::vector<bool>& row_removed,
                        Real& first_out) {
    uint64_t h = 1469598103934665603ULL;
    Index active = 0;
    first_out = 0.0;
    for (const auto [row, a] : m.col(col)) {
        if (row_removed[row]) {
            continue;
        }
        if (active == 0) {
            first_out = a;
        }
        h = mixHash(h, static_cast<uint64_t>(row));
        if (first_out != 0.0) {
            // Sign, exponent and the top 30 of the 52 mantissa bits.
            constexpr uint64_t kKeep = ~((uint64_t{1} << 22) - 1);
            h = mixHash(h, std::bit_cast<uint64_t>(a / first_out) & kKeep);
        }
        ++active;
    }
    return mixHash(h, static_cast<uint64_t>(active));
}

/// Whether A_c2 = scale * A_c1 over the active rows, to a relative 1e-12: a
/// shift between the two columns then moves no row activity by more than
/// rounding.
bool colsHaveScaledPattern(const PresolveMatrix& m, Index c1, Index c2,
                           const std::vector<bool>& row_removed, Real& scale_out) {
    constexpr Real kRelTol = 1e-12;
    const auto a = m.col(c1);
    const auto b = m.col(c2);
    auto p = a.begin();
    auto q = b.begin();
    bool have_scale = false;
    Real scale = 0.0;
    while (true) {
        skipRemoved(p, a.end(), row_removed);
        skipRemoved(q, b.end(), row_removed);
        const bool done_a = p == a.end();
        const bool done_b = q == b.end();
        if (done_a || done_b) {
            if (done_a && done_b && have_scale) {
                scale_out = scale;
                return true;
            }
            return false;
        }
        const auto [row, va] = *p;
        const auto [row_b, vb] = *q;
        if (row != row_b) {
            return false;
        }
        if (va == 0.0 || vb == 0.0) {
            return false;
        }
        if (!have_scale) {
            scale = vb / va;
            if (!std::isfinite(scale) || scale == 0.0) {
                return false;
            }
            have_scale = true;
        } else if (std::abs(scale * va - vb) >
                   kRelTol * std::max(std::abs(scale * va), std::abs(vb))) {
            return false;
        }
        ++p;
        ++q;
    }
}

/// The largest |A_c2 - scale * A_c1| over the active rows, of two columns
/// that colsHaveScaledPattern takes.
Real scaledPatternError(const PresolveMatrix& m, Index c1, Index c2,
                        const std::vector<bool>& row_removed, Real scale) {
    const auto a = m.col(c1);
    const auto b = m.col(c2);
    auto p = a.begin();
    auto q = b.begin();
    Real error = 0.0;
    while (true) {
        skipRemoved(p, a.end(), row_removed);
        skipRemoved(q, b.end(), row_removed);
        if (p == a.end() || q == b.end()) {
            return error;
        }
        error = std::max(error, std::abs((*q).value - scale * (*p).value));
        ++p;
        ++q;
    }
}

}  // namespace

Index Presolver::removeParallelCols(LpProblem& lp, std::vector<bool>& col_removed,
                                    const std::vector<bool>& row_removed,
                                    std::vector<Index>& row_active_nnz,
                                    std::vector<Index>& col_active_nnz,
                                    const std::vector<Index>& dirty_cols,
                                    std::vector<uint8_t>& next_dirty_rows,
                                    std::vector<uint8_t>& next_dirty_cols) {
    // Parallel columns j share a pattern u: A_j = a_j * u, with a_j the first
    // active coefficient. In terms of z_j = a_j * x_j each adds z_j to the
    // same activity u * sum(z) at a cost of r_j = c_j / a_j per unit
    // (minimisation), so moving d units of z from `rem` to `keep` keeps every
    // row and changes the cost by d * (r_keep - r_rem). Hence:
    //  - when some column's z is unbounded above, the cheapest such one
    //    (least r) can take over any column of r at least its own: that
    //    column's z goes to its lower end, a fixing; the mirror holds for z
    //    unbounded below, the dearest one, and the upper end;
    //  - columns of equal r merge into y = x_keep + s * x_rem
    //    (s = a_rem / a_keep), whose bounds are the sum of theirs.
    // One absorber per direction and a sort for the merges keep a bucket
    // linear (plus the sort) in its size. HiGHS's parallel-columns rule
    // (detectParallelRowsAndCols) does both reductions. Continuous columns
    // only: an integer one could neither absorb a fractional move nor be
    // split back.
    Index changes = 0;
    const Real sense = lp.sense == Sense::Maximize ? -1.0 : 1.0;
    // A finite bound this large (an MPS file's 1e30 for "none") is not fixed
    // at: shifting the rows by it would swamp their other terms.
    // Every candidate is hashed, but a bucket is looked at only when one of
    // its columns is dirty: a clean column's partner may be dirty, e.g. a
    // bound of the dirty one turned finite since the pair was last seen.
    std::vector<uint8_t> dirty(static_cast<size_t>(lp.num_cols), 0);
    for (Index j : dirty_cols) {
        dirty[j] = 1;
    }
    struct Member {
        uint64_t hash;
        Index col;
        Real a;  ///< First active coefficient.
        Real r;  ///< Cost per unit of a * x.
    };
    bool any_dirty = false;
    // Sorted by hash into buckets: cheaper than a map of vectors when most
    // buckets hold one column.
    std::vector<Member> all;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (col_removed[j] || isSosMember(j) || col_active_nnz[j] == 0 ||
            lp.col_type[j] != VarType::Continuous || lp.col_lower[j] > lp.col_upper[j]) {
            continue;
        }
        Real a = 0.0;
        const uint64_t h = colPatternHash(*work_, j, row_removed, a);
        if (a == 0.0) {
            continue;
        }
        if (dirty[j] != 0) {
            ++stats_.cols_examined;
            any_dirty = true;
        }
        all.push_back({h, j, a, sense * lp.obj[j] / a});
    }
    if (!any_dirty) {
        return 0;
    }
    std::sort(all.begin(), all.end(), [](const Member& p, const Member& q) {
        return p.hash != q.hash ? p.hash < q.hash : p.col < q.col;
    });

    auto fixAt = [&](Index col, Real value) {
        removeActiveColumn(*work_, col, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        lp.obj_offset += lp.obj[col] * value;
        noteOffset(lp.obj_offset);
        postsolve_stack_.push(PostsolveFixVariable{col, value});
        for (const auto [row, a] : work_->col(col)) {
            if (!row_removed[row]) {
                shiftRowSides(lp, row, a * value);
            }
        }
        ++changes;
        ++stats_.vars_removed;
    };
    // c_rem - s * c_keep for A_rem = s * A_keep, the cost of moving x_rem up
    // by one with x_keep making up for it, and the tolerance it is read to.
    // False when the two are not parallel after all (a hash collision).
    auto pairDiff = [&](Index keep, Index rem, Real& s, Real& diff, Real& tol) -> bool {
        if (!colsHaveScaledPattern(*work_, keep, rem, row_removed, s)) {
            return false;
        }
        const Real c_keep = sense * lp.obj[keep];
        const Real c_rem = sense * lp.obj[rem];
        diff = c_rem - s * c_keep;
        tol = 1e-12 * std::max({1.0, std::abs(c_rem), std::abs(s * c_keep)});
        return true;
    };
    // The x bound at which a * x is at its low (high) end.
    auto zLowBound = [&](const Member& m) {
        return m.a > 0.0 ? lp.col_lower[m.col] : lp.col_upper[m.col];
    };
    auto zHighBound = [&](const Member& m) {
        return m.a > 0.0 ? lp.col_upper[m.col] : lp.col_lower[m.col];
    };
    auto fixable = [](Real v) { return std::isfinite(v) && std::abs(v) < kHugeBound; };

    for (size_t begin = 0, end = 0; begin < all.size(); begin = end) {
        end = begin + 1;
        while (end < all.size() && all[end].hash == all[begin].hash) {
            ++end;
        }
        const std::span<const Member> members(all.data() + begin, end - begin);
        if (members.size() < 2 ||
            std::none_of(members.begin(), members.end(),
                         [&](const Member& m) { return dirty[m.col] != 0; })) {
            continue;
        }
        // z unbounded above: the least r takes over every column of r at
        // least its own, which goes to its low end. `up` is false for the
        // mirror: z unbounded below, the greatest r, the high end.
        for (const bool up : {true, false}) {
            const Member* absorber = nullptr;
            for (const auto& m : members) {
                // a * x unbounded in this pass's direction: x in the same
                // one for a > 0, in the other for a < 0.
                const bool x_up = (m.a > 0.0) == up;
                const bool unbounded =
                    x_up ? std::isinf(lp.col_upper[m.col]) && lp.col_upper[m.col] > 0.0
                         : std::isinf(lp.col_lower[m.col]) && lp.col_lower[m.col] < 0.0;
                if (!col_removed[m.col] && unbounded &&
                    (absorber == nullptr || (up ? m.r < absorber->r : m.r > absorber->r))) {
                    absorber = &m;
                }
            }
            if (absorber == nullptr) {
                continue;
            }
            for (const auto& m : members) {
                const Real z_end = up ? zLowBound(m) : zHighBound(m);
                Real s = 0.0;
                Real diff = 0.0;
                Real tol = 0.0;
                if (m.col == absorber->col || col_removed[m.col] || !fixable(z_end) ||
                    !pairDiff(absorber->col, m.col, s, diff, tol)) {
                    continue;
                }
                // r_m - r_absorber = diff / a_m: at least zero to go low,
                // at most zero to go high.
                const bool cheaper_to_move = (m.a > 0.0) == up ? diff >= -tol : diff <= tol;
                if (cheaper_to_move) {
                    fixAt(m.col, z_end);
                }
            }
        }
        // Equal r: merge into the first of each run, in order of r.
        std::vector<Member> left;
        for (const auto& m : members) {
            if (!col_removed[m.col]) {
                left.push_back(m);
            }
        }
        std::sort(left.begin(), left.end(), [](const Member& p, const Member& q) {
            return p.r != q.r ? p.r < q.r : p.col < q.col;
        });
        size_t head = 0;
        for (size_t i = 1; i < left.size(); ++i) {
            const Index keep = left[head].col;
            const Index rem = left[i].col;
            Real s = 0.0;
            Real diff = 0.0;
            Real tol = 0.0;
            if (!pairDiff(keep, rem, s, diff, tol)) {
                continue;
            }
            if (std::abs(diff) > tol) {
                head = i;
                continue;
            }
            mergeColumns(lp, keep, rem, s, /*integral=*/false, col_removed, row_removed,
                         row_active_nnz, col_active_nnz, next_dirty_rows, next_dirty_cols);
            ++changes;
        }
    }
    return changes;
}

void Presolver::mergeColumns(LpProblem& lp, Index keep, Index rem, Real scale, bool integral,
                             std::vector<bool>& col_removed, const std::vector<bool>& row_removed,
                             std::vector<Index>& row_active_nnz, std::vector<Index>& col_active_nnz,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols) {
    const Real kl = lp.col_lower[keep];
    const Real ku = lp.col_upper[keep];
    const Real rl = lp.col_lower[rem];
    const Real ru = lp.col_upper[rem];
    postsolve_stack_.push(PostsolveParallelCol{keep, rem, scale, kl, ku, rl, ru, integral});
    const Real add_lower = scale > 0.0 ? scale * rl : scale * ru;
    const Real add_upper = scale > 0.0 ? scale * ru : scale * rl;
    lp.col_lower[keep] = kl + add_lower;
    lp.col_upper[keep] = ku + add_upper;
    // Postsolve clamps x_rem to its bounds, so a y outside its own
    // leaves the excess on x_keep and the rows dropped into it: their
    // bounds move with the column's (#863).
    for (Index k = last_dropped_row_[keep]; k >= 0; k = dropped_rows_[k].previous) {
        dropped_rows_[k].lower += add_lower;
        dropped_rows_[k].upper += add_upper;
    }
    relied_lower_[keep] += add_lower;
    relied_upper_[keep] += add_upper;
    // So a later crossing adds to x_keep's own, and x_rem's is not
    // carried over: times a large s it would pass kTol alone (#1025).
    removeActiveColumn(*work_, rem, col_removed, row_removed, row_active_nnz, col_active_nnz,
                       next_dirty_rows, next_dirty_cols);
    next_dirty_cols[keep] = 1;
    ++stats_.vars_removed;
}

Index Presolver::mergeParallelIntegerCols(LpProblem& lp, std::vector<bool>& col_removed,
                                          const std::vector<bool>& row_removed,
                                          std::vector<Index>& row_active_nnz,
                                          std::vector<Index>& col_active_nnz,
                                          std::vector<uint8_t>& next_dirty_rows,
                                          std::vector<uint8_t>& next_dirty_cols) {
    // Integer columns with A_rem = s A_keep and c_rem = s c_keep for a whole
    // s enter every row and the cost through y = x_keep + s x_rem alone. For
    // a whole y within the summed bounds, the x_rem that leave x_keep within
    // its own are those in an interval of length range(x_keep) / |s|, cut to
    // x_rem's bounds. Over the whole x_rem in their bounds, the y they reach
    // are runs of range(x_keep) + 1 whole numbers, |s| apart, so no y between
    // them is missed exactly when range(x_keep) >= |s| - 1.

    // Merged bounds and factors stay below this, so postsolve's division by
    // s tells the multiples of 1 / |s| apart.
    constexpr Real kMaxMergedBound = 1e6;
    // What the merges into one column may move a row or the cost by together,
    // where an entry is not the exact multiple: each the error times the
    // largest |x_rem|. An unbounded x_rem takes exact multiples only.
    constexpr Real kMaxMove = 1e-9;
    // Ratios looked at in one call. Only many columns of one pattern and cost
    // ratio, none a small multiple of another, take more than a few each.
    constexpr std::int64_t kMaxRatios = 10'000'000;
    struct Member {
        uint64_t hash;
        Index col;
        Real a;  ///< First active coefficient.
        Real r;  ///< Cost per unit of a * x.
    };
    // A finite bound is whole and small, or the column is left alone.
    const auto usable = [](Real bound) {
        return std::isinf(bound) ||
               (std::abs(bound) <= kMaxMergedBound && bound == std::round(bound));
    };
    std::vector<Member> all;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (col_removed[j] || isSosMember(j) || col_active_nnz[j] == 0 ||
            (lp.col_type[j] != VarType::Integer && lp.col_type[j] != VarType::Binary) ||
            lp.col_lower[j] > lp.col_upper[j] || !usable(lp.col_lower[j]) ||
            !usable(lp.col_upper[j])) {
            continue;
        }
        Real a = 0.0;
        const uint64_t h = colPatternHash(*work_, j, row_removed, a);
        if (a != 0.0) {
            all.push_back({h, j, a, lp.obj[j] / a});
        }
    }
    // Buckets of one pattern, in order of the cost ratio.
    std::ranges::sort(all, [](const Member& p, const Member& q) {
        return std::tie(p.hash, p.r, p.col) < std::tie(q.hash, q.r, q.col);
    });
    // A hair wider than the cost test below, which decides.
    const auto same_group = [](const Member& p, const Member& q) {
        return p.hash == q.hash &&
               std::abs(p.r - q.r) <= 1e-11 * std::max({1.0, std::abs(p.r), std::abs(q.r)});
    };

    Index changes = 0;
    std::int64_t ratios = 0;
    std::vector<std::uint8_t> merged(static_cast<std::size_t>(lp.num_cols), 0);
    for (std::size_t begin = 0, end = 0; begin < all.size(); begin = end) {
        end = begin + 1;
        while (end < all.size() && same_group(all[end - 1], all[end])) {
            ++end;
        }
        // The least |a| first: each column not merged yet takes in the
        // multiples of it that follow.
        const std::span<Member> group(all.data() + begin, end - begin);
        std::ranges::sort(group, [](const Member& p, const Member& q) {
            return std::pair(std::abs(p.a), p.col) < std::pair(std::abs(q.a), q.col);
        });
        for (std::size_t i = 0; i + 1 < group.size() && ratios < kMaxRatios; ++i) {
            const Index keep = group[i].col;
            if (col_removed[keep]) {
                continue;
            }
            for (std::size_t k = i + 1; k < group.size() && ratios < kMaxRatios; ++k) {
                const Index rem = group[k].col;
                if (col_removed[rem]) {
                    continue;
                }
                ++ratios;
                const Real ratio = group[k].a / group[i].a;
                const Real s = std::round(ratio);
                // The factors only grow from here on.
                if (std::abs(s) > kMaxMergedBound ||
                    lp.col_upper[keep] - lp.col_lower[keep] < std::abs(s) - 1.0) {
                    break;
                }
                Real scale = 0.0;
                if (std::abs(ratio - s) > 1e-12 * std::abs(s) ||
                    !colsHaveScaledPattern(*work_, keep, rem, row_removed, scale)) {
                    continue;
                }
                const Real error = std::max(scaledPatternError(*work_, keep, rem, row_removed, s),
                                            std::abs(lp.obj[rem] - s * lp.obj[keep]));
                const Real reach =
                    std::max(std::abs(lp.col_lower[rem]), std::abs(lp.col_upper[rem]));
                const Real move =
                    merge_move_[keep] + merge_move_[rem] + (error > 0.0 ? error * reach : 0.0);
                if (move > kMaxMove) {
                    continue;
                }
                const Real low = s > 0.0 ? lp.col_lower[rem] : lp.col_upper[rem];
                const Real high = s > 0.0 ? lp.col_upper[rem] : lp.col_lower[rem];
                if (!usable(lp.col_lower[keep] + s * low) ||
                    !usable(lp.col_upper[keep] + s * high)) {
                    continue;
                }
                mergeColumns(lp, keep, rem, s, /*integral=*/true, col_removed, row_removed,
                             row_active_nnz, col_active_nnz, next_dirty_rows, next_dirty_cols);
                merge_move_[keep] = move;
                merged[static_cast<std::size_t>(keep)] = 1;
                ++changes;
            }
            if (merged[static_cast<std::size_t>(keep)] != 0) {
                lp.col_type[keep] = VarType::Integer;  // No longer Binary.
            }
        }
    }
    if (changes > 0 && work_->clique_table) {
        // A clique of x_keep says nothing of y. The table drops a column that
        // is no longer binary at its next use, but y's bounds may be [0, 1]
        // again by then.
        std::vector<std::uint8_t> keep(static_cast<std::size_t>(lp.num_cols), 0);
        for (Index j = 0; j < lp.num_cols; ++j) {
            keep[static_cast<std::size_t>(j)] = !col_removed[j] &&
                                                merged[static_cast<std::size_t>(j)] == 0 &&
                                                lp.col_type[j] != VarType::Continuous &&
                                                lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0;
        }
        work_->clique_table->rebuild(keep);
    }
    return changes;
}

// =============================================================================
// Presolver — root probing
// =============================================================================

LpProblem Presolver::propagationView(const LpProblem& lp, const std::vector<bool>& col_removed,
                                     const std::vector<bool>& row_removed) const {
    // The current reduced problem, in the same row/column indexing as `lp`:
    // removed rows are made vacuous, removed columns are detached (their
    // contribution has already been folded into the row bounds) and
    // coefficient overrides are materialized. This is exactly what
    // buildReducedProblem() produces, minus the reindexing.
    LpProblem view;
    view.sense = lp.sense;
    view.num_cols = lp.num_cols;
    view.num_rows = lp.num_rows;
    view.obj.assign(static_cast<std::size_t>(lp.num_cols), 0.0);
    view.col_lower = lp.col_lower;
    view.col_upper = lp.col_upper;
    view.col_type = lp.col_type;
    view.row_lower = lp.row_lower;
    view.row_upper = lp.row_upper;

    for (Index j = 0; j < lp.num_cols; ++j) {
        if (!col_removed[j]) {
            continue;
        }
        view.col_lower[j] = 0.0;
        view.col_upper[j] = 0.0;
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (!row_removed[i]) {
            continue;
        }
        view.row_lower[i] = -kInf;
        view.row_upper[i] = kInf;
    }

    std::vector<Triplet> triplets;
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (row_removed[i]) {
            continue;
        }
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j]) {
                continue;
            }
            triplets.push_back({i, j, a});
        }
    }
    view.matrix = SparseMatrix(lp.num_rows, lp.num_cols, std::move(triplets));
    return view;
}

Index Presolver::normaliseCliqueRows(LpProblem& lp, std::vector<bool>& col_removed,
                                     const std::vector<bool>& row_removed,
                                     std::vector<Index>& row_active_nnz,
                                     std::vector<Index>& col_active_nnz,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    // HiGHS's normaliseCliqueRows (HPresolveProbingUtil.cpp), its options at
    // their defaults: the primal feasibility tolerance, the small matrix
    // value, and its limits on the row's dynamism and scale.
    constexpr Real kPrimalFeasTol = 1e-7;
    constexpr Real kSmallMatrixValue = 1e-9;
    constexpr Real kMaxDynamism = 1e5;
    constexpr Real kMaxIntScale = 1e3;

    struct NonZero {
        Index index;
        Real value;
        int complementation;
    };
    auto isBinary = [&](Index j) {
        return lp.col_type[j] != VarType::Continuous && lp.col_lower[j] == 0.0 &&
               lp.col_upper[j] == 1.0;
    };
    Index changes = 0;
    // A trivial fixing: the column's term, at `value`, moves to the sides
    // of its rows.
    auto fixAt = [&](Index col, Real value) {
        removeActiveColumn(*work_, col, col_removed, row_removed, row_active_nnz, col_active_nnz,
                           next_dirty_rows, next_dirty_cols);
        lp.obj_offset += lp.obj[col] * value;
        noteOffset(lp.obj_offset);
        postsolve_stack_.push(PostsolveFixVariable{col, value});
        for (const auto [r, a] : work_->col(col)) {
            if (!row_removed[r]) {
                shiftRowSides(lp, r, a * value);
            }
        }
        ++changes;
        ++stats_.vars_removed;
        ++stats_.enumeration_normalise_fixings;
    };

    std::vector<Index> cols;
    std::vector<Real> coefs;
    std::vector<NonZero> nzs;
    std::vector<Index> perm;
    for (Index row = 0; row < lp.num_rows; ++row) {
        if (row_removed[row] || row_active_nnz[row] <= 1) {
            continue;
        }
        // The row's active entries; skip rows with a non-integer column,
        // with an SOS member (which must stay in place, fixed or not), or
        // that are not all binary.
        cols.clear();
        coefs.clear();
        bool all_binary = true;
        bool is_set_ppc = true;
        Index n_comp = 0;
        for (const auto [j, a] : work_->row(row)) {
            if (col_removed[j] || a == 0.0) {
                continue;
            }
            if (!isBinary(j) || isSosMember(j)) {
                all_binary = false;
                break;
            }
            cols.push_back(j);
            coefs.push_back(a);
            is_set_ppc = is_set_ppc && std::abs(a) == 1.0;
            n_comp += a < 0.0 ? 1 : 0;
        }
        if (!all_binary || cols.size() <= 1) {
            continue;
        }

        // The row's activity range over the binaries; skip redundant rows.
        Real sum_lower = 0.0;
        Real sum_upper = 0.0;
        for (const Real a : coefs) {
            (a < 0.0 ? sum_lower : sum_upper) += a;
        }
        if (sum_lower >= lp.row_lower[row] - kPrimalFeasTol &&
            sum_upper <= lp.row_upper[row] + kPrimalFeasTol) {
            continue;
        }

        // skip row if it is already setppc
        if (is_set_ppc && lp.row_upper[row] == 1.0 - static_cast<Real>(n_comp)) {
            continue;
        }

        // skip row if dynamism is too large
        Real min_abs = kInf;
        Real max_abs = 0.0;
        for (const Real a : coefs) {
            min_abs = std::min(min_abs, std::abs(a));
            max_abs = std::max(max_abs, std::abs(a));
        }
        if (max_abs / min_abs > kMaxDynamism) {
            continue;
        }

        // compute scaling factor that makes all coefficients integral
        Real int_scale =
            integral_scale_detail::integralScale(coefs, kSmallMatrixValue, kSmallMatrixValue);
        if (int_scale == 0.0 || int_scale > kMaxIntScale) {
            continue;
        }

        // the sides that are not redundant
        Real lhs = -kInf;
        Real rhs = kInf;
        if (sum_lower < lp.row_lower[row] - kPrimalFeasTol) {
            lhs = lp.row_lower[row];
        }
        if (sum_upper > lp.row_upper[row] + kPrimalFeasTol) {
            rhs = lp.row_upper[row];
        }

        // transform the row to sum(value y) <= rhs (and >= lhs), with y the
        // column or, for a negative scaled coefficient, its complement
        const Real direction = rhs < kInf ? 1.0 : -1.0;
        const Real scale = direction * int_scale;
        const Real unit = 1.0 / int_scale;
        nzs.clear();
        Real update = 0.0;
        for (std::size_t k = 0; k < cols.size(); ++k) {
            const Real val = scale * coefs[k];
            if (val < 0.0) {
                nzs.push_back({cols[k], -val, -1});
                update += val;  // times the upper bound, 1
            } else {
                nzs.push_back({cols[k], val, 1});
            }
        }
        lhs *= scale;
        rhs *= scale;
        if (direction < 0.0) {
            std::swap(lhs, rhs);
        }
        // `update` is an integer but for its rounding, which for a large unit
        // can be more than the tolerance. So the sides are rounded before it
        // is taken off.
        update = std::round(update);
        const Real slack = foldedRounding(row) * int_scale;
        if (lhs > -kInf) {
            lhs = std::ceil(lhs - slack - multipleTol(lhs * unit, unit)) - update;
        }
        if (rhs < kInf) {
            rhs = std::floor(rhs + slack + multipleTol(rhs * unit, unit)) - update;
        }

        // after rounding, a ranged row may have become an equation; skip if
        // still ranged and not an equation
        const bool equation = rhs == lhs;
        if (lhs > -kInf && rhs < kInf && !equation) {
            continue;
        }

        // sort by descending coefficient value
        const auto num_bin = static_cast<Index>(nzs.size());
        perm.resize(nzs.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(),
                  [&](Index a, Index b) { return nzs[a].value > nzs[b].value; });

        // trivial fixings: variables with coefficient > rhs must be zero in
        // the complemented space
        Index start = 0;
        for (Index j = 0; j < num_bin; ++j) {
            const NonZero& nz = nzs[perm[j]];
            if (nz.value <= rhs + kPrimalFeasTol) {
                break;
            }
            fixAt(nz.index, nz.complementation == -1 ? 1.0 : 0.0);
            ++start;
        }

        // skip row if there are less than two remaining variables or the two
        // smallest remaining coefficients do not form a clique
        if (num_bin - start < 2 ||
            nzs[perm[num_bin - 2]].value + nzs[perm[num_bin - 1]].value <= rhs + kPrimalFeasTol) {
            continue;
        }

        // for equations, normalisation to x1 + ... + xn = 1 is only valid
        // for set partitioning rows where all coefficients equal rhs
        if (equation && (nzs[perm[start]].value != nzs[perm[num_bin - 1]].value ||
                         nzs[perm[start]].value != rhs)) {
            continue;
        }

        // HiGHS's scaleStoredRow(row, scale, true): scale the sides (the
        // fixings above have shifted them), swap them for a negative scale
        // and round them to integers. The side kept below is the other one,
        // which was redundant to kPrimalFeasTol in the row. With a unit of 1
        // or more it stays so: over the binaries, scaled and rounded it is at
        // most the least scaled activity of the columns left, which is at
        // most -numComp, the least activity of the rewritten row. Its tolerance is
        // not multipleTol, as a smaller one could round it up past that. With
        // a smaller unit it may cut off points that miss it by less than
        // kPrimalFeasTol.
        Real new_lower = lp.row_lower[row] * scale;
        Real new_upper = lp.row_upper[row] * scale;
        if (scale < 0.0) {
            std::swap(new_lower, new_upper);
        }
        if (new_upper != kInf) {
            new_upper = std::floor(new_upper + kPrimalFeasTol);
        }
        if (new_lower != -kInf) {
            new_lower = std::ceil(new_lower - kPrimalFeasTol);
        }

        // normalize remaining coefficients to +-1
        Index num_comp = 0;
        for (Index j = start; j < num_bin; ++j) {
            const NonZero& nz = nzs[perm[j]];
            work_->set(row, nz.index, static_cast<Real>(nz.complementation));
            num_comp += nz.complementation == -1 ? 1 : 0;
            markRowsTouchingCol(*work_, nz.index, row_removed, next_dirty_rows);
        }

        // update row bounds
        new_upper = 1.0 - static_cast<Real>(num_comp);
        if (equation) {
            new_lower = new_upper;
        }
        lp.row_lower[row] = new_lower;
        lp.row_upper[row] = new_upper;
        // The rewritten row is exact (unit coefficients, integer sides); it
        // is no fold the relative error tracks (#729).
        row_scale_[row] = std::max(row_scale_[row], std::abs(new_upper));
        if (std::isfinite(new_lower)) {
            row_scale_[row] = std::max(row_scale_[row], std::abs(new_lower));
        }
        row_coef_rel_[row] = std::numeric_limits<Real>::infinity();
        next_dirty_rows[row] = 1;
        markColsInRow(*work_, row, col_removed, next_dirty_cols);
        ++changes;
        ++stats_.enumeration_rows_normalised;
    }
    return changes;
}

Index Presolver::fixParities(LpProblem& lp, const std::vector<bool>& col_removed,
                             const std::vector<bool>& row_removed,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols) {
    // A Real holds every integer up to this size, and the next one, exactly.
    constexpr Real kMaxExact = 0x1p52;
    // The elimination's limits. The whole rule then took at most 0.19 s on
    // 249 MIPLIB models (square47, 8.5M nonzeros; a loaded Apple M-series
    // core), and the stored rows 64 MB.
    constexpr std::uint64_t kMaxWordOps = 100'000'000;
    constexpr std::uint64_t kMaxWords = 8'000'000;
    const auto exactInteger = [](Real v) { return std::abs(v) <= kMaxExact && v == std::trunc(v); };

    ParitySystem system;
    std::vector<std::pair<Index, std::int64_t>> terms;
    std::vector<Index> odd_cols;
    bool displaced = false;
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Real side = lp.row_lower[i];
        if (row_removed[i] || side != lp.row_upper[i] || !exactInteger(side)) {
            continue;
        }
        terms.clear();
        std::int64_t divisor = 0;
        bool integral = true;
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j] || a == 0.0) {
                continue;
            }
            if (lp.col_type[j] == VarType::Continuous || !exactInteger(a)) {
                integral = false;
                break;
            }
            terms.emplace_back(j, static_cast<std::int64_t>(a));
            divisor = std::gcd(divisor, terms.back().second);
        }
        const auto rhs = static_cast<std::int64_t>(side);
        if (!integral || terms.empty() || rhs % divisor != 0) {
            continue;
        }
        odd_cols.clear();
        for (const auto [j, a] : terms) {
            if (a / divisor % 2 != 0) {
                odd_cols.push_back(j);
            }
        }
        system.addRow(odd_cols, rhs / divisor % 2 != 0);
        displaced = displaced || rowDisplaced(i);
    }
    if (system.numRows() == 0) {
        return 0;
    }

    const ParitySystem::Result found = system.solve(kMaxWordOps, kMaxWords);
    stats_.parity_rows_skipped += found.rows_skipped;
    stats_.parity_back_stops += found.back_stopped ? 1 : 0;
    if (found.infeasible) {
        integerInfeasible(displaced);
        return 0;
    }
    // A parity taken from a displaced row may be the wrong one.
    rounded_by_a_hair_ = rounded_by_a_hair_ || (displaced && !found.fixed.empty());
    Index changes = 0;
    for (const auto [j, odd] : found.fixed) {
        // The bounds rounded to whole numbers, then each moved to the parity.
        const auto wrongParity = [odd](Real v) {
            return std::abs(v) < kMaxExact && (std::fmod(v, 2.0) != 0.0) != odd;
        };
        Real lo = lp.col_lower[j];
        Real up = lp.col_upper[j];
        roundBounds(lo, up, kTol, lo, up);
        const bool raise = wrongParity(lo);
        const bool lower = wrongParity(up);
        if (!raise && !lower) {
            continue;
        }
        lo += raise ? 1.0 : 0.0;
        up -= lower ? 1.0 : 0.0;
        if (lo > up) {
            integerInfeasible(displaced);
            return changes;
        }
        lp.col_lower[j] = lo;
        lp.col_upper[j] = up;
        next_dirty_cols[j] = 1;
        markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
        changes += (raise ? 1 : 0) + (lower ? 1 : 0);
    }
    return changes;
}

bool Presolver::pairwiseDominationApplies(const LpProblem& lp, const std::vector<bool>& col_removed,
                                          const std::vector<bool>& row_removed) {
    if (options_.enable_pairwise_dominated_columns) {
        return true;
    }
    if (!options_.enable_covering_dominated_columns) {
        return false;
    }
    if (!covering_model_) {
        const SetRowCounts counts = countSetRows(propagationView(lp, col_removed, row_removed));
        covering_model_ =
            counts.rows > 0 && 2 * (counts.covering + counts.partitioning) >= counts.rows;
    }
    return *covering_model_;
}

Index Presolver::fixDominatedColumns(LpProblem& lp, const std::vector<bool>& col_removed,
                                     const std::vector<bool>& row_removed,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    const LpProblem view = propagationView(lp, col_removed, row_removed);
    std::vector<Real> cost = lp.obj;
    if (lp.sense == Sense::Maximize) {
        for (Real& c : cost) {
            c = -c;
        }
    }
    // HiGHS's work limit, for all of the presolve's calls together.
    constexpr std::int64_t kMinWork = 10'000'000;
    const std::int64_t limit =
        std::max(10 * static_cast<std::int64_t>(view.matrix.numNonzeros()), kMinWork) +
        kDominatedColumnBonus * stats_.pairwise_dominated_col_changes -
        stats_.pairwise_dominated_col_work;
    const DominatedColumns found =
        findDominatedColumns(view, cost, limit, deadline_.limitBy(pass_deadline_));
    ++stats_.pairwise_dominated_col_calls;
    stats_.pairwise_dominated_col_work += found.work;
    stats_.pairwise_dominated_col_stops += found.stopped ? 1 : 0;
    // A bound taken as implied by a displaced row may not be.
    rounded_by_a_hair_ = rounded_by_a_hair_ || (row_displaced_ && !found.fixed.empty());
    for (const auto& [j, value] : found.fixed) {
        lp.col_lower[j] = value;
        lp.col_upper[j] = value;
        next_dirty_cols[j] = 1;  // Ordinary fixed-column elimination and postsolve.
        markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
    }
    return static_cast<Index>(found.fixed.size());
}

Index Presolver::enumerationPass(LpProblem& lp, std::vector<bool>& col_removed,
                                 std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                                 std::vector<Index>& col_active_nnz,
                                 std::vector<uint8_t>& next_dirty_rows,
                                 std::vector<uint8_t>& next_dirty_cols) {
    // The budget is for all of the pass's calls: stats_ holds the earlier
    // calls' time.
    const Deadline deadline =
        deadline_.limitBy(pass_deadline_)
            .limitBy(Deadline::after(
                std::max(0.0, options_.enumeration_time_limit - stats_.enumeration_seconds)));

    // HiGHS's prepareProbing (prepareCliqueTablePass): on the first call,
    // normalise the clique rows and read every row's cliques into the table;
    // later calls read the set packing rows only, after the enumeration (in
    // finaliseProbing). A
    // rewritten row is no combination of the rows the proof log tracks, so
    // with the log on no row is rewritten; that only forgoes the rewrite.
    // The pass's time and work limits cover the rewrite too: past either,
    // nothing runs.
    if (deadline.passed() || stats_.enumeration_row_visits >= work_->enumeration_row_visit_budget) {
        return 0;
    }
    Index changes = 0;
    const bool first_call =
        prepareCliqueTablePass(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                               next_dirty_rows, next_dirty_cols, changes);
    const LpProblem view = propagationView(lp, col_removed, row_removed);
    auto& table = work_->clique_table;
    table->setMaxEntries(view.matrix.numNonzeros());

    // The pass's work limit (#736), in row visits: a multiple of the first
    // call's nonzeros, with HiGHS's probing floor of 100,000.
    const double work_factor = options_.enumeration_work_limit;
    if (first_call && std::isfinite(work_factor)) {
        constexpr double kMinRowVisits = 100000.0;
        const double limit =
            std::max(kMinRowVisits, work_factor * static_cast<double>(view.matrix.numNonzeros()));
        if (limit < static_cast<double>(work_->enumeration_row_visit_budget)) {
            work_->enumeration_row_visit_budget = static_cast<std::uint64_t>(limit);
        }
    }
    const RowEnumeration found = enumerateRowSolutions(
        view, deadline, table.get(),
        first_call ? CliqueExtraction::kAllRows : CliqueExtraction::kSetPacking,
        options_.enumeration_clique_merging && work_->proof == nullptr,
        work_->enumeration_row_visit_budget - stats_.enumeration_row_visits);
    stats_.enumeration_row_visits += found.row_visits;
    stats_.enumeration_rows += found.rows_enumerated;
    stats_.enumeration_cliques += found.cliques_found;
    if (found.infeasible) {
        integerInfeasible(row_displaced_);
        return changes;
    }
    TableCounts counts;
    changes += applyTableReductions(lp, found, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols, counts);
    stats_.enumeration_fixings += counts.fixings;
    stats_.enumeration_substitutions += counts.substitutions;
    stats_.enumeration_rows_deleted += counts.rows_deleted;
    stats_.enumeration_lifted_nonzeros += counts.lifted;
    return changes;
}

bool Presolver::prepareCliqueTablePass(LpProblem& lp, std::vector<bool>& col_removed,
                                       std::vector<bool>& row_removed,
                                       std::vector<Index>& row_active_nnz,
                                       std::vector<Index>& col_active_nnz,
                                       std::vector<uint8_t>& next_dirty_rows,
                                       std::vector<uint8_t>& next_dirty_cols, Index& changes) {
    const bool first_call = !work_->cliques_extracted;
    work_->cliques_extracted = true;
    if (first_call && work_->proof == nullptr) {
        changes += normaliseCliqueRows(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       next_dirty_rows, next_dirty_cols);
    }
    // The clique table lives for the presolve call. Columns removed since
    // the last call, or no longer binary, leave it here (HiGHS eliminates
    // them as presolve removes them; the cliques left are the same).
    auto& table = work_->clique_table;
    if (!table) {
        table = std::make_unique<PresolveCliqueTable>(lp.num_cols);
    }
    std::vector<std::uint8_t> keep(static_cast<std::size_t>(lp.num_cols), 0);
    for (Index j = 0; j < lp.num_cols; ++j) {
        keep[static_cast<std::size_t>(j)] = !col_removed[j] &&
                                            lp.col_type[j] != VarType::Continuous &&
                                            lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0;
    }
    table->rebuild(keep);
    return first_call;
}

Index Presolver::applyTableReductions(LpProblem& lp, const TableReductions& found,
                                      std::vector<bool>& col_removed,
                                      std::vector<bool>& row_removed,
                                      std::vector<Index>& row_active_nnz,
                                      std::vector<Index>& col_active_nnz,
                                      std::vector<uint8_t>& next_dirty_rows,
                                      std::vector<uint8_t>& next_dirty_cols, TableCounts& counts) {
    Index changes = 0;
    // What the tables took from displaced rows, bounds and substitutions, may
    // be a whole unit off.
    rounded_by_a_hair_ = rounded_by_a_hair_ || row_displaced_;
    // The integer columns take the bounds, and the continuous ones only
    // found.continuous_hulls (probing's hulls, on the sides they set): a
    // continuous column's propagated bound is implied by the rows, and
    // keeping it out keeps the pass's effect to the integer domains (HiGHS
    // applies those its domain's 30% filter accepted). The integer bounds
    // are whole numbers already (DomainPropagator rounds them).
    auto hull = found.continuous_hulls.begin();
    for (Index j = 0; j < lp.num_cols; ++j) {
        Real lo = found.lower[static_cast<std::size_t>(j)];
        Real up = found.upper[static_cast<std::size_t>(j)];
        if (lp.col_type[j] == VarType::Continuous) {
            while (hull != found.continuous_hulls.end() && hull->col < j) {
                ++hull;
            }
            if (hull == found.continuous_hulls.end() || hull->col != j) {
                continue;
            }
            lo = hull->lower;
            up = hull->upper;
        }
        if (col_removed[j]) {
            continue;
        }
        const bool raise = lo > lp.col_lower[j] + kTol;
        const bool lower_ub = up < lp.col_upper[j] - kTol;
        if (!raise && !lower_ub) {
            continue;
        }
        const Real new_lo = raise ? lo : lp.col_lower[j];
        const Real new_up = lower_ub ? up : lp.col_upper[j];
        if (boundsCross(new_lo, new_up)) {
            columnInfeasible(new_lo, new_up);
            return changes;
        }
        const bool was_fixed = lp.col_upper[j] - lp.col_lower[j] <= kTol;
        lp.col_lower[j] = new_lo;
        lp.col_upper[j] = new_up;
        absorbCrossing(lp, j);
        if (infeasible_) {
            return changes;
        }
        next_dirty_cols[j] = 1;
        markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
        changes += (raise ? 1 : 0) + (lower_ub ? 1 : 0);
        if (lp.col_upper[j] - lp.col_lower[j] <= kTol) {
            counts.fixings += was_fixed ? 0 : 1;
        } else {
            counts.bounds += (raise ? 1 : 0) + (lower_ub ? 1 : 0);
        }
    }

    // HiGHS's applyConflictGraphSubstitutions, after the bounds. A
    // substitution has no source row for the proof log to derive it from,
    // so with the log on none is made; skipping one only forgoes it.
    if (work_->proof != nullptr) {
        return changes;
    }

    // HiGHS's finaliseProbing, after its clique merging (#741): the lifted
    // nonzeros are added, the substitutions made, and the dominated set
    // packing rows deleted. HiGHS deletes the rows first; here they go last,
    // as a substitution may be skipped (not a free binary, an SOS member, a
    // coefficient that cancels), and some of the deleted rows are redundant
    // only under the table's substitutions: from a skip on, no row is
    // deleted. A lifted row, sum(clique literals) + literal <= 1, is implied
    // by the rows the table read, and implies the row it replaces, so every
    // point of the reduced problem meets the original rows. A deleted row is
    // otherwise implied by a clique of a row that stays, given the fixings
    // above, so it needs no postsolve beyond PostsolveDominatedRow (nothing
    // to restore).
    for (const TableReductions::Lifted& lift : found.lifted) {
        // A literal fixed since, or already in the row, is left out: the
        // table's literals are unfixed binaries of the view, absent from
        // their origin row, so neither is expected.
        if (row_removed[lift.row] || col_removed[lift.col] || work_->contains(lift.row, lift.col)) {
            continue;
        }
        if (lift.complement) {
            // 1 - x_col: the 1 moves to the sides.
            shiftRowSides(lp, lift.row, 1.0);
        }
        work_->set(lift.row, lift.col, lift.complement ? -1.0 : 1.0);
        ++row_active_nnz[lift.row];
        ++col_active_nnz[lift.col];
        // An exact unit entry: no fold the relative error tracks (#729).
        row_coef_rel_[lift.row] = std::numeric_limits<Real>::infinity();
        next_dirty_rows[lift.row] = 1;
        markColsInRow(*work_, lift.row, col_removed, next_dirty_cols);
        markRowsTouchingCol(*work_, lift.col, row_removed, next_dirty_rows);
        ++counts.lifted;
        ++changes;
    }

    auto isFreeBinary = [&](Index j) {
        return !col_removed[j] && lp.col_type[j] != VarType::Continuous && lp.col_lower[j] == 0.0 &&
               lp.col_upper[j] == 1.0;
    };
    // Probing's implication substitutions, before the table's
    // (applyConflictGraphSubstitutions). No deleted row relies on one, so a
    // skip only forgoes it. A fixed substituted column keeps its fixing.
    // x_s's bounds go with it, as in HiGHS: both values it takes lie in the
    // probes' domain, within the bounds the view had, and every row stays,
    // so a point of the reduced problem meets those bounds and with them the
    // tighter ones they imply.
    for (const TableReductions::ImpliedSubstitution& sub : found.implied_substitutions) {
        const Index s = sub.substcol;
        if (col_removed[s] || lp.col_upper[s] - lp.col_lower[s] <= kTol ||
            !isFreeBinary(sub.staycol) || s == sub.staycol || isSosMember(s)) {
            continue;
        }
        if (substituteByBinary(lp, s, sub.staycol, sub.offset, sub.scale, col_removed, row_removed,
                               row_active_nnz, col_active_nnz, next_dirty_rows, next_dirty_cols)) {
            ++counts.implied_substitutions;
            ++stats_.vars_removed;
            ++changes;
        }
    }

    for (const TableReductions::Substitution& sub : found.substitutions) {
        if (!isFreeBinary(sub.substcol) || !isFreeBinary(sub.replace) ||
            sub.substcol == sub.replace || isSosMember(sub.substcol)) {
            work_->substitution_skipped = true;
            continue;
        }
        if (substituteByBinary(lp, sub.substcol, sub.replace, sub.complement ? 1.0 : 0.0,
                               sub.complement ? -1.0 : 1.0, col_removed, row_removed,
                               row_active_nnz, col_active_nnz, next_dirty_rows, next_dirty_cols)) {
            ++counts.substitutions;
            ++stats_.vars_removed;
            ++changes;
        } else {
            work_->substitution_skipped = true;
        }
    }

    for (const Index row : found.deleted_rows) {
        if (work_->substitution_skipped || row_removed[row]) {
            continue;
        }
        removeActiveRow(*work_, row, col_removed, row_removed, row_active_nnz, col_active_nnz,
                        next_dirty_rows, next_dirty_cols);
        postsolve_stack_.push(PostsolveDominatedRow{row});
        ++stats_.rows_removed;
        ++counts.rows_deleted;
        ++changes;
    }
    return changes;
}

Index Presolver::probingPass(LpProblem& lp, std::vector<bool>& col_removed,
                             std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
                             std::vector<Index>& col_active_nnz,
                             std::vector<uint8_t>& next_dirty_rows,
                             std::vector<uint8_t>& next_dirty_cols, bool late, bool& early_abort) {
    // The late rounds' calls together (#985): passes over the nonzeros their
    // probes may take, and the share of the nonzeros their clique merging may
    // lift, both of the model the first of them sees.
    constexpr std::int64_t kLateProbingPasses = 4000;
    constexpr std::int64_t kLateLiftDivisor = 4;
    early_abort = false;
    // probing_time_limit is for all of the pass's calls.
    const Deadline deadline = deadline_.limitBy(pass_deadline_)
                                  .limitBy(Deadline::after(std::max(
                                      0.0, options_.probing_time_limit - stats_.probing_seconds)));
    ProbingState& state = work_->probing_state;
    state.work_limit = options_.probing_work_limit;
    if (late && state.late_work_end >= 0) {
        state.work_limit = std::min(state.work_limit, static_cast<double>(state.late_work_end));
    }
    if (deadline.passed() || static_cast<double>(state.work) >= state.work_limit) {
        return 0;
    }
    Index changes = 0;
    const bool first_call =
        prepareCliqueTablePass(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                               next_dirty_rows, next_dirty_cols, changes);
    const LpProblem view = propagationView(lp, col_removed, row_removed);
    const std::int64_t nonzeros = view.matrix.numNonzeros();
    if (late && state.late_work_end < 0) {
        state.late_work_end = state.work + kLateProbingPasses * nonzeros;
        state.late_lifts_left = nonzeros / kLateLiftDivisor;
        state.work_limit = std::min(state.work_limit, static_cast<double>(state.late_work_end));
    }
    PresolveCliqueTable& table = *work_->clique_table;
    table.setMaxEntries(view.matrix.numNonzeros());
    const BinaryProbing found =
        probeBinaries(view, deadline, table,
                      first_call ? CliqueExtraction::kAllRows : CliqueExtraction::kSetPacking,
                      options_.enumeration_clique_merging && work_->proof == nullptr, state,
                      late ? state.late_lifts_left : std::numeric_limits<std::int64_t>::max());
    if (late) {
        state.late_lifts_left =
            std::max<std::int64_t>(0, state.late_lifts_left - std::ssize(found.lifted));
    }
    stats_.probing_work = state.work;
    stats_.probing_probed += found.probed;
    stats_.probing_failed += found.failed_literals;
    stats_.probing_cliques += found.cliques_added;
    early_abort = found.early_abort;
    if (found.infeasible) {
        integerInfeasible(row_displaced_);
        return changes;
    }
    TableCounts counts;
    changes += applyTableReductions(lp, found, col_removed, row_removed, row_active_nnz,
                                    col_active_nnz, next_dirty_rows, next_dirty_cols, counts);
    // HiGHS's probingNumDelCol += numVarsSubstituted.
    state.num_del_col += counts.substitutions + counts.implied_substitutions;
    stats_.probing_implied_substitutions += counts.implied_substitutions;
    stats_.probing_fixings += counts.fixings;
    stats_.probing_bounds += counts.bounds;
    stats_.probing_substitutions += counts.substitutions;
    stats_.probing_rows_deleted += counts.rows_deleted;
    stats_.probing_lifted_nonzeros += counts.lifted;
    return changes;
}

bool Presolver::substituteByBinary(
    LpProblem& lp, Index s, Index r, Real offset, Real scale, std::vector<bool>& col_removed,
    const std::vector<bool>& row_removed, std::vector<Index>& row_active_nnz,
    std::vector<Index>& col_active_nnz, std::vector<uint8_t>& next_dirty_rows,
    std::vector<uint8_t>& next_dirty_cols, std::vector<Index>* changed_rows) {
    // x_s = offset + scale x_r: row i's a_s x_s becomes a_s scale x_r with
    // a_s offset moved to its sides. For the clique table's scale +-1 and
    // offset 0 or 1 both are exact and only the merged coefficient
    // a_r + a_s scale rounds; probing's arbitrary ones round in the product
    // too, and shiftRowSides charges the side's rounding.
    struct RowUpdate {
        Index row = -1;
        Real a_s = 0.0;
        Real shift = 0.0;
        Real new_r = 0.0;
        bool insert = false;  // x_r is not yet an entry of the row
        bool erase = false;   // x_r cancels out of the row exactly
        bool write = true;    // false: x_s's entry is an explicit zero, x_r absent
    };
    std::vector<RowUpdate> updates;
    for (const auto [row, a_s] : work_->col(s)) {
        if (row_removed[row]) {
            continue;
        }
        const bool has_r = work_->contains(row, r);
        const Real a_r = has_r ? work_->coeff(row, r) : 0.0;
        const Real new_r = a_r + a_s * scale;
        // A sum that nearly cancels leaves a coefficient made of rounding,
        // as the doubleton substitution refuses one (#343).
        if (binarySubstitutionRefused(new_r, a_s, offset)) {
            return false;
        }
        updates.push_back({row, a_s, a_s * offset, new_r, !has_r && new_r != 0.0,
                           has_r && a_r != 0.0 && new_r == 0.0, has_r || a_s != 0.0});
    }

    lp.obj_offset += lp.obj[s] * offset;
    noteOffset(lp.obj_offset);
    lp.obj[r] = substitutedCost(lp.obj[r], lp.obj[s], -scale, 1.0);
    largest_cost_ = std::max(largest_cost_, std::abs(lp.obj[r]));
    lp.obj[s] = 0.0;
    next_dirty_cols[r] = 1;

    constexpr Real kEps = std::numeric_limits<Real>::epsilon();
    for (const RowUpdate& update : updates) {
        if (update.shift != 0.0) {
            shiftRowSides(lp, update.row, update.shift);
        }
        // The product's and the merged coefficient's own rounding, times
        // |x_r| <= 1, as the doubleton substitution charges its folds.
        if (options_.enable_aggregator) {
            row_coef_rounding_[update.row] +=
                kEps * (std::abs(update.a_s * scale) + std::abs(update.new_r));
        }
        // This fold keeps no per-entry errors (#729).
        row_coef_rel_[update.row] = std::numeric_limits<Real>::infinity();
        if (update.erase) {
            if (work_->erase(update.row, r)) {
                --row_active_nnz[update.row];
                --col_active_nnz[r];
            }
        } else if (update.write) {
            work_->set(update.row, r, update.new_r);
            if (update.insert) {
                ++row_active_nnz[update.row];
                ++col_active_nnz[r];
            }
        }
        next_dirty_rows[update.row] = 1;
        if (changed_rows != nullptr) {
            changed_rows->push_back(update.row);
        } else {
            markColsInRow(*work_, update.row, col_removed, next_dirty_cols);
        }
    }

    removeActiveColumn(*work_, s, col_removed, row_removed, row_active_nnz, col_active_nnz,
                       next_dirty_rows, next_dirty_cols);
    postsolve_stack_.push(
        PostsolveDoubletonEquality{s, r, 1.0, -scale, offset, lp.col_lower[s], lp.col_upper[s]});
    return true;
}

Index Presolver::tightenCoefficients(LpProblem& lp, std::vector<bool>& col_removed,
                                     std::vector<bool>& row_removed,
                                     const std::vector<Index>& dirty_rows,
                                     std::vector<uint8_t>& next_dirty_rows,
                                     std::vector<uint8_t>& next_dirty_cols) {
    Index changes = 0;

    for (Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }

        auto tightenOneSided = [&](bool use_upper_side) {
            Real rhs = 0.0;
            // One-sided rows only: the reduction rewrites a coefficient, which
            // would also move the other side of a ranged or equality row.
            if (use_upper_side) {
                if (std::isinf(lp.row_upper[i]) || !std::isinf(lp.row_lower[i])) {
                    return;
                }
                rhs = lp.row_upper[i];
            } else {
                if (!std::isinf(lp.row_upper[i])) {
                    return;
                }
                if (std::isinf(lp.row_lower[i])) {
                    return;
                }
                rhs = -lp.row_lower[i];
            }
            // A side at or past kHugeBound is none to the other passes: a
            // reduction would make it a finite one, e.g. 2e30 x - 3e21 w <=
            // 1e30 with w in [1, 2] (the rest cancels the margin) into a side
            // near 0 (#680 review). The free-row pass drops such a row first
            // today; this keeps the rule here too.
            if (!(std::abs(rhs) < kHugeBound)) {
                return;
            }

            // Savelsbergh's coefficient tightening, in transformed <= form
            // a_j x_j + rest <= b. Split an integer column at its upper bound:
            // if the row is slack by d > 0 whenever x_j <= u_j - 1, the row
            // (a_j - d) x_j + rest <= b - d u_j cuts off the same integer points
            // at x_j = u_j and stays redundant below it. A negative coefficient
            // is the mirror image at the lower bound. Same arithmetic and
            // margin as strengthenCut in the cut code.
            constexpr Real kMarginRel = 1e-9;
            constexpr Real kMarginAbs = 1e-9;
            constexpr Real kMinReductionRel = 1e-6;
            constexpr Real kIntBoundTol = 1e-6;
            constexpr Real kRedundantTol = 1e-6;
            // The split needs integral bounds; an integer column's integer
            // points lie within its rounded-in bounds anyway.
            auto lowerOf = [&](Index j) {
                const Real lb = lp.col_lower[j];
                return lp.col_type[j] == VarType::Continuous ? lb : std::ceil(lb - kIntBoundTol);
            };
            auto upperOf = [&](Index j) {
                const Real ub = lp.col_upper[j];
                return lp.col_type[j] == VarType::Continuous ? ub : std::floor(ub + kIntBoundTol);
            };

            Real total_max = 0.0;
            Real magnitude = std::abs(rhs);
            for (const auto [j, a_orig] : work_->row(i)) {
                if (col_removed[j]) {
                    continue;
                }

                const Real a = use_upper_side ? a_orig : -a_orig;
                const Real contrib = (a > 0.0) ? a * upperOf(j) : a * lowerOf(j);
                if (!std::isfinite(contrib)) {
                    return;
                }
                total_max += contrib;
                magnitude += std::abs(contrib);
            }
            // A row the bounds already satisfy is redundant, and every
            // reduction would shrink its coefficients towards zero. Otherwise
            // b < total_max, so each d below stays short of its coefficient.
            // A row redundant only within the feasibility tolerance is left
            // alone too: tightening it would scale that violation up to a
            // full one on coefficients near zero.
            if (total_max <= rhs + kRedundantTol) {
                return;
            }
            const Real margin = kMarginRel * magnitude + kMarginAbs;

            // Each reduction lowers total_max and the rhs by the same amount,
            // so the slack the later columns see is unchanged.
            // Changing a value while walking the row is fine; nothing here
            // inserts into it.
            for (const auto [j, a_orig] : work_->row(i)) {
                if (col_removed[j]) {
                    continue;
                }
                if (lp.col_type[j] == VarType::Continuous) {
                    continue;
                }
                const Real lb = lowerOf(j);
                const Real ub = upperOf(j);
                if (ub - lb < 0.5) {
                    continue;  // Fixed: no x_j strictly inside the bounds.
                }

                const Real a = use_upper_side ? a_orig : -a_orig;

                Real new_a = a;
                Real new_rhs = rhs;
                Real d_used = 0.0;
                if (a > 0.0) {
                    // Largest activity with x_j <= ub - 1, against the rhs.
                    const Real rest = total_max - a * ub;
                    const Real d = rhs - a * (ub - 1.0) - rest - margin;
                    if (d <= kMinReductionRel * a) {
                        continue;
                    }
                    new_a = a - d;
                    new_rhs = rhs - d * ub;
                    d_used = d;
                } else if (a < 0.0) {
                    // Largest activity with x_j >= lb + 1, against the rhs.
                    const Real rest = total_max - a * lb;
                    const Real d = rhs - a * (lb + 1.0) - rest - margin;
                    if (d <= kMinReductionRel * -a) {
                        continue;
                    }
                    new_a = a + d;
                    new_rhs = rhs + d * lb;
                    d_used = d;
                } else {
                    continue;
                }

                const Real new_a_orig = use_upper_side ? new_a : -new_a;
                // A side grown to kHugeBound or past would read as none in
                // the later passes, a real constraint dropped (#680 review).
                if (!(std::abs(new_rhs) < kHugeBound) || !std::isfinite(new_a_orig)) {
                    continue;
                }
                const Real old_rhs_bound = use_upper_side ? lp.row_upper[i] : lp.row_lower[i];
                const Real new_rhs_bound = use_upper_side ? new_rhs : -new_rhs;

                postsolve_stack_.push(PostsolveCoeffTightening{i, j, a_orig, new_a_orig,
                                                               old_rhs_bound, new_rhs_bound});

                total_max += new_rhs - rhs;
                rhs = new_rhs;
                if (use_upper_side) {
                    lp.row_upper[i] = new_rhs;
                } else {
                    lp.row_lower[i] = -new_rhs;
                }
                // At x_j's split bound the rewritten row is the old one, but
                // for the rounding of d times the bound, of the new side and
                // of the new coefficient times the bound: the margin covers
                // only the points off that bound (#680).
                const Real split = a > 0.0 ? ub : lb;
                row_scale_[i] =
                    std::max({row_scale_[i], std::abs(new_rhs), std::abs(d_used * split)});
                addSideRounding(i, std::abs(d_used * split) + std::abs(new_a * split),
                                lp.row_lower[i], lp.row_upper[i]);

                work_->set(i, j, new_a_orig);
                // Not a fold the relative error tracks (#729).
                row_coef_rel_[i] = std::numeric_limits<Real>::infinity();
                // Coefficient changes must be visible to later passes.
                markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
                markColsInRow(*work_, i, col_removed, next_dirty_cols);
                ++changes;
                ++stats_.coeffs_tightened;
            }
        };

        tightenOneSided(true);
        tightenOneSided(false);
    }

    return changes;
}

// HiGHS 1.16.1's integer-row strengthening in HPresolve::rowPresolve (#748),
// in its order: the Chvátal–Gomory strengthening of an all-integer
// inequality, then strengthenCoefs on each one-sided row. Translated in
// HiGHS's compensated arithmetic (cdouble.h) and tolerances. Deviations,
// all but the last six outside the reductions' arithmetic:
// - The activity bounds are of the column bounds. HiGHS's also take the
//   implied bounds it keeps apart from them; mipx's activity bound
//   tightening writes those into the column bounds.
// - A redundant row is skipped. HiGHS removes it before the CG step and
//   checks again before strengthenCoefs, which needs the row not redundant.
// - HiGHS's other all-integer branch, scaling a row that a small scale
//   makes integral and rounding its sides, is not ported: where it applies
//   (the integral scale is not 0), the CG step does not run, as in HiGHS.
// - A side at or past kHugeBound is none, as everywhere in mipx's presolve,
//   and a reduction that would move a side there is not made.
// - A CG rounding that gives the row back is not made (#989).
// - A changed coefficient is written as its new value, where HiGHS adds a
//   double delta to the old one (addToMatrix). With |a| far above the new
//   value that sum cancels to 0 and drops the entry, cutting off feasible
//   points (#768: 1e20 against 7). HiGHS refuses such a matrix at input
//   (large_matrix_value 1e15); mipx reads it.
// - A CG rounding writes every coefficient it moves. HiGHS leaves one that
//   moves by at most 1e-9 as it was under the rounded row's side, which cuts
//   off feasible points where its column is far from 0 (#989).
// - A CG rounding's coefficients may be weaker than the row's only by what
//   the feasibility tolerance covers over the columns' ranges (#989).
// - strengthenCoefs's d is of the compensated activity bound, which HiGHS
//   rounds to a double first. Where every coefficient becomes d, the new
//   side is a multiple of d, and it missed that multiple by the rounding: in
//   a row of size 14000 with d = 5e-5, by 4e-8 of d. The CG step, which
//   scales the row to small integers, then rounded the side down a whole
//   unit and cut off the optimum (#994).
// - strengthenCoefs leaves a row whose d is within the feasibility tolerance
//   and the row's recorded rounding. Every point of the columns' bounds meets
//   such a row, and it would be left with coefficients that small (#994).
// - A CG rounding allows for a miss of 1e-8 in the row as it is, as the
//   bounds a row implies do (integerRoundTol), and for its recorded rounding,
//   where that is more than HiGHS's 1e-7 of a unit. A substitution that leaves
//   7000 - 7000.000005 of a column leaves 1e-13 of rounding, and 1000 times an
//   equation met to 1e-14 leaves 1e-11. Scaled by 1e6 both are past 1e-7, and
//   the side went up a whole unit (#1000).
Index Presolver::strengthenIntegerRows(LpProblem& lp, const std::vector<bool>& col_removed,
                                       const std::vector<bool>& row_removed,
                                       std::vector<Index>& row_active_nnz,
                                       std::vector<Index>& col_active_nnz,
                                       const std::vector<Index>& dirty_rows,
                                       std::vector<uint8_t>& next_dirty_rows,
                                       std::vector<uint8_t>& next_dirty_cols) {
    using cdouble_detail::CDouble;
    // HiGHS's primal_feasibility_tolerance and small_matrix_value defaults,
    // and its kHighsTiny.
    constexpr Real kPrimalFeasTol = 1e-7;
    constexpr Real kSmallMatrixValue = 1e-9;
    constexpr Real kHighsTiny = 1e-14;
    constexpr Real kInfinity = std::numeric_limits<Real>::infinity();

    const auto finite = [](Real v) { return std::abs(v) < kHugeBound; };
    const auto isIntegerCol = [&](Index j) {
        return lp.col_type[j] == VarType::Integer || lp.col_type[j] == VarType::Binary;
    };
    // An integer column's bounds rounded in, as HiGHS keeps them
    // (HPresolve::changeColLower/Upper round with its MIP feasibility
    // tolerance). mipx rounds them at presolve entry, but not every later
    // tightening does, and the shift, the complement and strengthenCoefs's
    // x <= u - 1 all need an integral bound.
    constexpr Real kIntBoundTol = 1e-6;
    const auto colLower = [&](Index j) {
        const Real lb = lp.col_lower[j];
        return isIntegerCol(j) ? std::ceil(lb - kIntBoundTol) : lb;
    };
    const auto colUpper = [&](Index j) {
        const Real ub = lp.col_upper[j];
        return isIntegerCol(j) ? std::floor(ub + kIntBoundTol) : ub;
    };

    Index changes = 0;
    std::vector<Index> row_index;
    std::vector<Real> row_coefs;
    std::vector<Real> rounded_coefs;

    // The row's activity bounds over the column bounds, summed as HiGHS's
    // HighsLinearSumBounds sums them; infinite when a term is.
    const auto activityBounds = [&](CDouble& sum_lower, CDouble& sum_upper) {
        CDouble lower = 0.0;
        CDouble upper = 0.0;
        bool lower_inf = false;
        bool upper_inf = false;
        for (std::size_t k = 0; k < row_index.size(); ++k) {
            const Index j = row_index[k];
            const Real a = row_coefs[k];
            const Real lb = colLower(j);
            const Real ub = colUpper(j);
            const Real for_lower = a > 0.0 ? lb : ub;
            const Real for_upper = a > 0.0 ? ub : lb;
            if (finite(for_lower)) {
                lower += a * CDouble(for_lower);
            } else {
                lower_inf = true;
            }
            if (finite(for_upper)) {
                upper += a * CDouble(for_upper);
            } else {
                upper_inf = true;
            }
        }
        sum_lower = lower_inf ? CDouble(-kInfinity) : lower;
        sum_upper = upper_inf ? CDouble(kInfinity) : upper;
    };

    // The row's sides as HiGHS's model holds them: a side at or past
    // kHugeBound is none.
    const auto sides = [&](Index i, Real& lo, Real& up) {
        lo = finite(lp.row_lower[i]) ? lp.row_lower[i] : -kInfinity;
        up = finite(lp.row_upper[i]) ? lp.row_upper[i] : kInfinity;
    };
    // HiGHS's isRedundant.
    const auto redundant = [&](Index i) {
        Real lo = 0.0;
        Real up = 0.0;
        sides(i, lo, up);
        CDouble sum_lower = 0.0;
        CDouble sum_upper = 0.0;
        activityBounds(sum_lower, sum_upper);
        return sum_lower >= lo - kPrimalFeasTol && sum_upper <= up + kPrimalFeasTol;
    };

    // Write a_ij's new value, with its postsolve record (no primal work: the
    // row keeps every integer point) and the bookkeeping of a coefficient
    // change. A value HiGHS's addToMatrix would drop is erased.
    const auto writeCoef = [&](Index i, std::size_t k, Real new_a, Real old_side, Real new_side) {
        const Index j = row_index[k];
        postsolve_stack_.push(
            PostsolveCoeffTightening{i, j, row_coefs[k], new_a, old_side, new_side});
        if (std::abs(new_a) <= kSmallMatrixValue) {
            if (work_->erase(i, j)) {
                --row_active_nnz[i];
                --col_active_nnz[j];
            }
            next_dirty_cols[j] = 1;
            new_a = 0.0;
        } else {
            work_->set(i, j, new_a);
        }
        row_coefs[k] = new_a;
        markRowsTouchingCol(*work_, j, row_removed, next_dirty_rows);
        ++stats_.coeffs_tightened;
    };
    // The bookkeeping of a row whose coefficients and side moved: `shift`
    // is the largest term moved into the side.
    const auto rowChanged = [&](Index i, Real shift) {
        // Not a fold the relative error tracks (#729).
        row_coef_rel_[i] = std::numeric_limits<Real>::infinity();
        for (const Real s : {lp.row_lower[i], lp.row_upper[i]}) {
            if (finite(s)) {
                row_scale_[i] = std::max(row_scale_[i], std::abs(s));
            }
        }
        row_scale_[i] = std::max(row_scale_[i], shift);
        addSideRounding(i, shift, lp.row_lower[i], lp.row_upper[i]);
        next_dirty_rows[i] = 1;
        markColsInRow(*work_, i, col_removed, next_dirty_cols);
        ++changes;
        ++stats_.integer_row_strengthening_changes;
    };

    for (const Index i : dirty_rows) {
        if (row_removed[i]) {
            continue;
        }
        Real row_lo = 0.0;
        Real row_up = 0.0;
        sides(i, row_lo, row_up);
        const bool lower_finite = row_lo != -kInfinity;
        const bool upper_finite = row_up != kInfinity;
        // An equation is HiGHS's other branch, a free row its free-row rule.
        if ((!lower_finite && !upper_finite) || row_lo == row_up) {
            continue;
        }

        row_index.clear();
        row_coefs.clear();
        bool any_integer = false;
        bool all_integer = true;
        for (const auto [j, a] : work_->row(i)) {
            if (col_removed[j] || a == 0.0) {
                continue;
            }
            row_index.push_back(j);
            row_coefs.push_back(a);
            if (isIntegerCol(j)) {
                any_integer = true;
            } else {
                all_integer = false;
            }
        }
        if (!any_integer || redundant(i)) {
            continue;
        }

        // ---- Chvátal–Gomory strengthening --------------------------------
        // See section 3.4 "Chvatal-Gomory strengthening of inequalities",
        // Achterberg et al., Presolve Reductions in Mixed Integer
        // Programming, INFORMS Journal on Computing 32(2):473-506.
        const bool ranged = lower_finite && upper_finite;
        if (all_integer && !ranged &&
            integral_scale_detail::integralScale(
                row_coefs, !lower_finite ? kPrimalFeasTol : kSmallMatrixValue,
                !upper_finite ? kPrimalFeasTol : kSmallMatrixValue) == 0.0) {
            constexpr Real kMaxDynamism = 1e5;
            rounded_coefs.assign(row_coefs.size(), 0.0);
            std::set<Real> scalars = {1.0};

            // direction -1: a <= row, made a >= row; direction 1: a >= row.
            const Real direction = upper_finite ? -1.0 : 1.0;
            CDouble rhs = direction < 0.0 ? -row_up : row_lo;

            // Reformulate the row to columns with lower bound 0: complement
            // where the coefficient is negative, shift where positive.
            Real min_abs = kInfinity;
            Real max_abs = 0.0;
            bool bounded = true;
            for (std::size_t k = 0; k < row_coefs.size() && bounded; ++k) {
                const Index j = row_index[k];
                const Real val = direction * row_coefs[k];
                const Real absval = std::abs(val);
                min_abs = std::min(min_abs, absval);
                max_abs = std::max(max_abs, absval);
                if (val < 0.0 && finite(colUpper(j))) {
                    rhs -= val * CDouble(colUpper(j));
                } else if (val > 0.0 && finite(colLower(j))) {
                    rhs -= val * CDouble(colLower(j));
                } else {
                    bounded = false;  // Cannot shift or complement.
                }
            }

            // Round the row with scalar s: accept when no coefficient,
            // relative to the side, is weaker and at least one is stronger.
            // HiGHS lets each be weaker by 1e-9, which over a column of a
            // million values takes points the row does not (#989): what the
            // weaker ones give away together is held to the tolerance. Every
            // term is >= 0 here, so in a point short of the row no column
            // goes past rhs / |a|.
            CDouble rounded_rhs = 0.0;
            const Real rounding = foldedRounding(i);
            const auto roundRow = [&](Real s) {
                bool accept = false;
                const CDouble scalar = s;
                // One unit of the rounded row is 1 / s of this one.
                const Real tol =
                    std::max(kPrimalFeasTol, integerRoundTol(1.0 / s, true) + rounding * s);
                rounded_rhs = ceil(rhs * scalar - tol);
                if (rounded_rhs <= kPrimalFeasTol) {
                    return false;
                }
                const CDouble rhs_ratio = rhs / rounded_rhs;
                Real given_away = 0.0;
                for (std::size_t k = 0; k < row_coefs.size(); ++k) {
                    // The sign of a complemented column's coefficient is not
                    // flipped yet; take its absolute value.
                    const Real abs_coef = std::abs(row_coefs[k]);
                    rounded_coefs[k] = static_cast<Real>(ceil(abs_coef * scalar - kHighsTiny));
                    const Real threshold = static_cast<Real>(rounded_coefs[k] * rhs_ratio);
                    if (abs_coef < threshold - kSmallMatrixValue) {
                        return false;
                    }
                    accept = accept || abs_coef > threshold + kSmallMatrixValue;
                    if (threshold > abs_coef) {
                        const Index j = row_index[k];
                        const Real reach =
                            std::min(colUpper(j) - colLower(j), static_cast<Real>(rhs) / abs_coef);
                        given_away += (threshold - abs_coef) * reach;
                    }
                }
                return accept && given_away <= kPrimalFeasTol;
            };

            if (bounded) {
                // The scalars Achterberg et al. suggest.
                if (max_abs / min_abs <= kMaxDynamism) {
                    for (int t = 1; t <= 5; ++t) {
                        scalars.emplace(t / max_abs);
                        scalars.emplace(t / min_abs);
                        scalars.emplace((2 * t - 1) / (2 * min_abs));
                    }
                }
                bool tightened = false;
                for (const Real s : scalars) {
                    if (roundRow(s)) {
                        tightened = true;
                        break;
                    }
                }
                if (tightened) {
                    // Undo the shifting and complementing.
                    Real shift = 0.0;
                    for (std::size_t k = 0; k < row_coefs.size(); ++k) {
                        const Index j = row_index[k];
                        const Real val = direction * row_coefs[k];
                        if (val < 0.0 && finite(colUpper(j))) {
                            const Real ub = colUpper(j);
                            rounded_coefs[k] = -rounded_coefs[k];
                            rounded_rhs += rounded_coefs[k] * CDouble(ub);
                            shift = std::max(shift, std::abs(rounded_coefs[k] * ub));
                        } else if (val > 0.0 && finite(colLower(j))) {
                            const Real lb = colLower(j);
                            rounded_rhs += rounded_coefs[k] * CDouble(lb);
                            shift = std::max(shift, std::abs(rounded_coefs[k] * lb));
                        }
                        rounded_coefs[k] *= direction;
                    }
                    rounded_rhs = rounded_rhs * direction;

                    const Real new_side = static_cast<Real>(rounded_rhs);
                    Real& side = direction < 0.0 ? lp.row_upper[i] : lp.row_lower[i];
                    // A rounding that moves no coefficient and does not
                    // tighten the side gives the row back. roundRow accepts
                    // one on coefficients 1e-9 off an integer, which are not
                    // written: 1.999999999 x0 - 3 x1 + 1.999999999 x2 - x3
                    // <= 1 over binaries. It is no change (#989), or the row
                    // is dirty in every round and no round is the last.
                    // HiGHS's row goes back on its queue only for a
                    // coefficient it wrote.
                    bool moves = direction * (new_side - side) > kSmallMatrixValue;
                    for (std::size_t k = 0; k < row_coefs.size() && !moves; ++k) {
                        const Real delta =
                            static_cast<Real>(CDouble(rounded_coefs[k]) - row_coefs[k]);
                        moves = std::abs(delta) > kSmallMatrixValue;
                    }
                    if (moves && finite(new_side)) {
                        const Real old_side = side;
                        side = new_side;
                        for (std::size_t k = 0; k < row_coefs.size(); ++k) {
                            // The rounded coefficient itself, not a + delta,
                            // which cancels when |a| dwarfs it (#768), and
                            // also where it moved by 1e-9 or less: the new
                            // side is the rounded row's, and 1e-9 times a
                            // bound of 1000 is past its tolerance (#989).
                            if (rounded_coefs[k] != row_coefs[k]) {
                                writeCoef(i, k, rounded_coefs[k], old_side, new_side);
                            }
                        }
                        rowChanged(i, shift);
                        ++stats_.integer_row_cg_strengthenings;
                        // Drop the erased entries from the row's copy.
                        for (std::size_t k = row_coefs.size(); k-- > 0;) {
                            if (row_coefs[k] == 0.0) {
                                row_coefs.erase(row_coefs.begin() + static_cast<std::ptrdiff_t>(k));
                                row_index.erase(row_index.begin() + static_cast<std::ptrdiff_t>(k));
                            }
                        }
                    }
                }
            }
        }

        // HiGHS checks for redundancy again here.
        if (redundant(i)) {
            continue;
        }

        // ---- Coefficient strengthening (HiGHS's strengthenCoefs) ----------
        // On a <= row (direction 1) with d = (largest activity) - (side) > 0,
        // an integer coefficient a > d becomes d and the side drops by
        // (a - d) u; one below -d becomes -d and the side moves by its lower
        // bound. Each change keeps d, and the >= row (direction -1) is the
        // mirror image.
        // The changes are found first and made only if the side stays one.
        struct CoefChange {
            std::size_t k;
            Real new_a;
        };
        std::vector<CoefChange> coef_changes;
        const auto strengthenCoefs = [&](Real direction, CDouble max_abs_coef_value) {
            if (max_abs_coef_value <= heuristic_detail::kFeasTol + foldedRounding(i)) {
                return;
            }
            Real& side = direction > 0.0 ? lp.row_upper[i] : lp.row_lower[i];
            CDouble rhs = side;
            Real shift = 0.0;
            coef_changes.clear();
            for (std::size_t k = 0; k < row_coefs.size(); ++k) {
                const Index j = row_index[k];
                if (!isIntegerCol(j)) {
                    continue;
                }
                const Real val = direction * row_coefs[k];
                const Real col_lower = colLower(j);
                const Real col_upper = colUpper(j);
                // The new coefficient is a + delta in compensated arithmetic,
                // d itself up to sign: summed in double, a + double(delta)
                // cancels to 0 when |a| dwarfs d (1e20 against 7 on
                // bley_xs2, #768) and erases the entry.
                if (val > static_cast<Real>(max_abs_coef_value) + kPrimalFeasTol) {
                    // The activity bound is finite, so is the bound it took.
                    const CDouble delta = direction * (max_abs_coef_value - val);
                    coef_changes.push_back({k, static_cast<Real>(row_coefs[k] + delta)});
                    rhs += delta * col_upper;
                    shift = std::max(shift, std::abs(static_cast<Real>(delta) * col_upper));
                } else if (val < -static_cast<Real>(max_abs_coef_value) - kPrimalFeasTol) {
                    const CDouble delta = -direction * (max_abs_coef_value + val);
                    coef_changes.push_back({k, static_cast<Real>(row_coefs[k] + delta)});
                    rhs += delta * col_lower;
                    shift = std::max(shift, std::abs(static_cast<Real>(delta) * col_lower));
                }
            }
            const Real new_side = static_cast<Real>(rhs);
            if (coef_changes.empty() || !finite(new_side)) {
                return;
            }
            const Real old_side = side;
            side = new_side;
            for (const CoefChange& c : coef_changes) {
                writeCoef(i, c.k, c.new_a, old_side, new_side);
            }
            rowChanged(i, shift);
        };

        // The CG step may have moved a side.
        sides(i, row_lo, row_up);
        CDouble sum_lower = 0.0;
        CDouble sum_upper = 0.0;
        activityBounds(sum_lower, sum_upper);
        if (!lower_finite && upper_finite && sum_upper < kInfinity) {
            strengthenCoefs(1.0, sum_upper - row_up);
        }
        if (!upper_finite && lower_finite && sum_lower > -kInfinity) {
            strengthenCoefs(-1.0, row_lo - sum_lower);
        }
    }

    return changes;
}

// =============================================================================
// Presolver — main entry point
// =============================================================================

LpProblem Presolver::presolve(const LpProblem& problem) {
    return presolveImpl(problem, nullptr);
}

LpProblem Presolver::presolveImpl(const LpProblem& problem, presolve_detail::PresolveProof* proof) {
    // The reductions read every column as an interval and every constraint as
    // a row, so a semi column's {0} and SOS or indicator constraints would be
    // dropped silently (#231). MipSolver linearizes these before presolve.
    if (hasAdvancedModelFeatures(problem)) {
        throw std::invalid_argument(
            "Presolver: model has semi columns, SOS or indicator constraints; "
            "linearize it with linearizeModelFeatures first");
    }
    if (!no_substitution_.empty() &&
        no_substitution_.size() != static_cast<std::size_t>(problem.num_cols)) {
        throw std::invalid_argument("Presolver: setNoSubstitution needs one entry per column");
    }
    auto t0 = SolveClock::now();

    // Reset state so one Presolver instance can be reused safely.
    postsolve_stack_.clear();
    cliques_.clear();
    col_mapping_.clear();
    row_mapping_.clear();
    orig_num_cols_ = 0;
    stats_ = PresolveStats{};
    infeasible_ = false;
    cutoff_tightened_ = false;
    offset_terms_ = std::abs(problem.obj_offset);
    noted_offset_ = problem.obj_offset;
    largest_cost_ = 0.0;
    for (const Real c : problem.obj) {
        largest_cost_ = std::max(largest_cost_, std::abs(c));
    }
    dropped_costs_ = 0.0;
    emptied_row_in_band_ = false;
    doubtful_verdict_ = false;
    rounded_by_a_hair_ = false;
    row_displaced_ = false;
    sparsify_pending_ = true;
    enumeration_productive_ = true;
    parity_productive_ = true;
    merge_move_.assign(options_.enable_parallel_integer_cols ? problem.num_cols : 0, 0.0);
    pairwise_domination_productive_ = true;
    covering_model_.reset();
    try_probing_ = true;

    // Work on a copy.
    LpProblem lp = problem;
    orig_num_cols_ = lp.num_cols;
    const bool native_sos = lp.hasNativeSos();
    sos_member_.assign(native_sos ? lp.num_cols : 0, false);
    for (const auto* sets : {&lp.native_sos2, &lp.native_sos1}) {
        for (const auto& members : *sets) {
            for (Index j : members) {
                sos_member_[j] = true;
            }
        }
    }
    // lp.matrix stays the input's; the working matrix carries every change.
    WorkingState work(lp.matrix, proof);
    struct WorkScope {
        WorkingState*& slot;
        ~WorkScope() { slot = nullptr; }
    } work_scope{work_};
    work_ = &work;

    // Round integer bounds in before any reduction reasons from them, so a
    // column fixed at a bound is fixed at an integer.
    infeasible_ = !roundIntegerBounds(lp);

    row_scale_.assign(lp.num_rows, 1.0);
    row_rounding_.assign(lp.num_rows, 0.0);
    row_coef_rounding_.assign(lp.num_rows, 0.0);
    row_displacement_.assign(lp.num_rows, 0.0);
    row_carried_.assign(lp.num_rows, 0.0);
    objective_displacement_ = 0.0;
    mip_ = lp.hasIntegers();
    row_coef_rel_.assign(lp.num_rows, 0.0);
    row_coef_rel_abs_.assign(lp.num_rows, 0.0);
    dropped_rows_.clear();
    last_dropped_row_.assign(lp.num_cols, -1);
    crossing_absorbed_.assign(lp.num_cols, 0.0);
    redundant_row_room_.assign(lp.num_rows, {});
    relied_lower_.assign(lp.num_cols, -kInf);
    relied_upper_.assign(lp.num_cols, kInf);
    for (Index j = 0; j < lp.num_cols; ++j) {
        absorbCrossing(lp, j);
    }
    entry_coef_rel_.clear();
    // A side at or past kHugeBound is none, as the reductions read it: 1e30
    // in the scale would make the row's tolerance 1e22 (#680).
    for (Index i = 0; i < lp.num_rows; ++i) {
        for (const Real side : {lp.row_lower[i], lp.row_upper[i]}) {
            if (std::abs(side) < kHugeBound) {
                row_scale_[i] = std::max(row_scale_[i], std::abs(side));
            }
        }
    }

    std::vector<bool> col_removed(lp.num_cols, false);
    std::vector<bool> row_removed(lp.num_rows, false);
    std::vector<Index> row_active_nnz(lp.num_rows, 0);
    std::vector<Index> col_active_nnz(lp.num_cols, 0);
    for (Index i = 0; i < lp.num_rows; ++i) {
        row_active_nnz[i] = work.rowSize(i);
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        col_active_nnz[j] = work.colSize(j);
    }
    std::vector<uint8_t> dirty_rows(lp.num_rows, 1);
    std::vector<uint8_t> dirty_cols(lp.num_cols, 1);

    // Run one reduction, adding its wall time to `seconds`.
    const auto timed = [this](Real& seconds, auto&& reduce) {
        if (deadline_.passed()) {
            return Index{0};
        }
        const auto start = SolveClock::now();
        const Index changes = reduce();
        seconds += std::chrono::duration<Real>(SolveClock::now() - start).count();
        return changes;
    };

    const bool lp_only = !native_sos && !lp.hasIntegers();
    // Dominated columns read LP duals, so they run on an LP only (#376).
    const bool dominated_columns = options_.enable_dominated_columns && lp_only;
    const bool dual_implied_equations = options_.enable_dual_implied_equations && lp_only;
    std::vector<uint8_t> dual_converted(dual_implied_equations ? lp.num_rows : 0, 0);
    // The column bounds presolve was given, the only ones that rule reads.
    const std::vector<Real> input_col_lower =
        dual_implied_equations ? lp.col_lower : std::vector<Real>{};
    const std::vector<Real> input_col_upper =
        dual_implied_equations ? lp.col_upper : std::vector<Real>{};
    // HiGHS runs dependent equations on an LP only, too.
    bool dependent_equations_done = false;

    // HiGHS's problemSizeReduction: the percentage of the rows or of the
    // columns a stage removed, whichever is larger; a column fixed counts as
    // removed, as HiGHS's fast loop removes it.
    const auto active_cols = [&] {
        Index n = 0;
        for (Index j = 0; j < lp.num_cols; ++j) {
            n += !col_removed[j] && lp.col_upper[j] - lp.col_lower[j] > kTol ? 1 : 0;
        }
        return n;
    };
    const auto active_rows = [&] {
        return static_cast<Index>(std::count(row_removed.begin(), row_removed.end(), false));
    };
    const auto reduction = [](Index before, Index after) {
        return before > 0 ? 100.0 * static_cast<Real>(before - after) / static_cast<Real>(before)
                          : 0.0;
    };

    // Late rounds (#982) run past max_rounds_ on a work limit: so many passes
    // over the model, a pass being its rows, columns and nonzeros.
    constexpr std::int64_t kLatePasses = 100;
    // What the aggregator costs, in passes over the active nonzeros.
    constexpr std::int64_t kAggregatorPasses = 10;
    const bool late_rounds = options_.enable_late_rounds && !lp_only;
    std::int64_t late_work = kLatePasses * (static_cast<std::int64_t>(lp.num_rows) + lp.num_cols +
                                            lp.matrix.numNonzeros());

    // Iterative reduction loop.
    for (Index round = 0;
         (round < max_rounds_ || late_rounds) && !infeasible_ && !deadline_.passed(); ++round) {
        Index total_changes = 0;
        const bool late = round >= max_rounds_;
        const Index late_rows_before = late ? active_rows() : 0;
        const Index late_cols_before = late ? active_cols() : 0;
        // How much this late round has shrunk the problem so far, in percent.
        const auto late_reduction = [&] {
            return std::max(reduction(late_rows_before, active_rows()),
                            reduction(late_cols_before, active_cols()));
        };
        std::vector<Index> dirty_row_list;
        std::vector<Index> dirty_col_list;
        dirty_row_list.reserve(lp.num_rows);
        dirty_col_list.reserve(lp.num_cols);
        for (Index i = 0; i < lp.num_rows; ++i) {
            if (dirty_rows[i]) {
                dirty_row_list.push_back(i);
            }
        }
        for (Index j = 0; j < lp.num_cols; ++j) {
            if (dirty_cols[j]) {
                dirty_col_list.push_back(j);
            }
        }
        if (dirty_row_list.empty() && dirty_col_list.empty()) {
            break;
        }

        std::vector<uint8_t> next_dirty_rows(lp.num_rows, 0);
        std::vector<uint8_t> next_dirty_cols(lp.num_cols, 0);

        // Empty rows, as in removeSingletonRows: a row emptied after that
        // pass never reaches it, and kept, the LP would misread it (#659).
        // Sets infeasible_ on one past its row slack.
        const auto remove_emptied_rows = [&] {
            for (Index i = 0; i < lp.num_rows; ++i) {
                if (row_removed[i] || row_active_nnz[i] != 0) {
                    continue;
                }
                if (!acceptEmptiedRow(lp, i)) {
                    break;
                }
                removeActiveRow(*work_, i, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                next_dirty_rows, next_dirty_cols);
                ++stats_.rows_removed;
                postsolve_stack_.push(PostsolveDominatedRow{i});
            }
        };

        // Any column left with lb > ub.
        const auto check_crossed_bounds = [&] {
            for (Index j = 0; j < lp.num_cols; ++j) {
                if (!col_removed[j] && boundsCross(lp.col_lower[j], lp.col_upper[j])) {
                    columnInfeasible(lp.col_lower[j], lp.col_upper[j]);
                    break;
                }
            }
        };

        Index ch = timed(stats_.fixed_var_seconds, [&] {
            return removeFixedVariables(lp, col_removed, row_removed, row_active_nnz,
                                        col_active_nnz, dirty_col_list, next_dirty_rows,
                                        next_dirty_cols);
        });
        stats_.fixed_var_changes += ch;
        total_changes += ch;

        ch = timed(stats_.singleton_row_seconds, [&] {
            return removeSingletonRows(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       dirty_row_list, next_dirty_rows, next_dirty_cols);
        });
        stats_.singleton_row_changes += ch;
        total_changes += ch;

        ch = timed(stats_.singleton_col_seconds, [&] {
            return removeSingletonCols(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       dirty_col_list, next_dirty_rows, next_dirty_cols);
        });
        stats_.singleton_col_changes += ch;
        total_changes += ch;

        if (options_.enable_free_col_substitution) {
            ch = timed(stats_.free_col_substitution_seconds, [&] {
                return substituteFreeColSingletons(lp, col_removed, row_removed, row_active_nnz,
                                                   col_active_nnz, dirty_col_list, next_dirty_rows,
                                                   next_dirty_cols);
            });
            stats_.free_col_substitution_changes += ch;
            total_changes += ch;
        }

        // After free column substitution, as in HiGHS's singletonCol: an
        // implied-free slack takes its row with it there.
        if (options_.enable_zero_cost_singletons) {
            ch = timed(stats_.zero_cost_singleton_seconds, [&] {
                return removeZeroCostSingletons(lp, col_removed, row_removed, row_active_nnz,
                                                col_active_nnz, dirty_col_list, next_dirty_rows,
                                                next_dirty_cols);
            });
            stats_.zero_cost_singleton_changes += ch;
            total_changes += ch;
        }

        if (options_.enable_doubleton_aggregation) {
            ch = timed(stats_.doubleton_eq_seconds, [&] {
                return aggregateDoubletonEqualities(lp, col_removed, row_removed, row_active_nnz,
                                                    col_active_nnz, dirty_row_list, next_dirty_rows,
                                                    next_dirty_cols);
            });
            stats_.doubleton_eq_changes += ch;
            total_changes += ch;
        }

        // Where HiGHS's rowPresolve runs it, after doubleton equations. On a
        // MIP, as there an x_k exists; its substitutions, as the others',
        // not with the proof log.
        if ((options_.enable_equation_probing || options_.enable_continuous_equation_probing) &&
            !lp_only && !native_sos && work_->proof == nullptr) {
            ch = timed(stats_.equation_probing_seconds, [&] {
                return probeSingleEquations(lp, col_removed, row_removed, row_active_nnz,
                                            col_active_nnz, dirty_row_list, next_dirty_rows,
                                            next_dirty_cols);
            });
            stats_.equation_probing_changes += ch;
            total_changes += ch;
        }

        if (options_.enable_forcing_rows) {
            ch = timed(stats_.forcing_row_seconds, [&] {
                return removeForcingRows(lp, col_removed, row_removed, row_active_nnz,
                                         col_active_nnz, dirty_row_list, next_dirty_rows,
                                         next_dirty_cols);
            });
            stats_.forcing_row_changes += ch;
            total_changes += ch;
        }

        ch = timed(stats_.dominated_row_seconds, [&] {
            return removeDominatedRows(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       dirty_row_list, next_dirty_rows, next_dirty_cols);
        });
        stats_.dominated_row_changes += ch;
        total_changes += ch;

        ch = timed(stats_.duplicate_row_seconds, [&] {
            return removeDuplicateRows(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       dirty_row_list, next_dirty_rows, next_dirty_cols);
        });
        stats_.duplicate_row_changes += ch;
        total_changes += ch;

        if (options_.enable_parallel_rows) {
            ch = timed(stats_.parallel_row_seconds, [&] {
                return removeParallelRows(lp, col_removed, row_removed, row_active_nnz,
                                          col_active_nnz, dirty_row_list, next_dirty_rows,
                                          next_dirty_cols);
            });
            stats_.parallel_row_changes += ch;
            total_changes += ch;
        }

        if (options_.enable_parallel_cols) {
            ch = timed(stats_.parallel_col_seconds, [&] {
                return removeParallelCols(lp, col_removed, row_removed, row_active_nnz,
                                          col_active_nnz, dirty_col_list, next_dirty_rows,
                                          next_dirty_cols);
            });
            stats_.parallel_col_changes += ch;
            total_changes += ch;
        }

        if (options_.enable_implied_equations) {
            ch = timed(stats_.implied_equation_seconds, [&] {
                return detectImpliedEquations(lp, col_removed, row_removed, dirty_row_list,
                                              next_dirty_rows, next_dirty_cols);
            });
            stats_.implied_equation_changes += ch;
            total_changes += ch;
        }

        // Before this round's activity bound tightening, whose bounds are
        // implied within the tolerance only: the rule reads no bound a
        // reduction wrote, so they would hide the given ones this round.
        if (dual_implied_equations) {
            ch = timed(stats_.dual_implied_equation_seconds, [&] {
                return convertDualImpliedEquations(lp, col_removed, row_removed, row_active_nnz,
                                                   input_col_lower, input_col_upper, dual_converted,
                                                   next_dirty_rows, next_dirty_cols);
            });
            stats_.dual_implied_equation_changes += ch;
            total_changes += ch;
        }

        if (options_.enable_activity_bound_tightening) {
            ch = timed(stats_.activity_bound_tightening_seconds, [&] {
                return activityBoundTightening(lp, col_removed, row_removed, dirty_row_list,
                                               next_dirty_rows, next_dirty_cols);
            });
            stats_.activity_bound_tightening_changes += ch;
            if (!options_.skip_bound_only_rounds || !lp_only) {
                total_changes += ch;
            }
        }

        if (objective_cutoff_ && !infeasible_) {
            ch = timed(stats_.objective_cutoff_seconds, [&] {
                return tightenFromObjectiveCutoff(lp, col_removed, row_removed, next_dirty_rows,
                                                  next_dirty_cols);
            });
            stats_.objective_cutoff_changes += ch;
            if (!options_.skip_bound_only_rounds || !lp_only) {
                total_changes += ch;
            }
            if (infeasible_) {
                ++stats_.rounds;
                if (total_changes > 0) {
                    ++stats_.rounds_with_changes;
                }
                break;
            }
        }

        if (dominated_columns) {
            ch = timed(stats_.dominated_col_seconds, [&] {
                return removeDominatedColumns(lp, col_removed, row_removed, row_active_nnz,
                                              col_active_nnz, next_dirty_rows, next_dirty_cols);
            });
            stats_.dominated_col_changes += ch;
            total_changes += ch;
        }

        // These reductions can trade a change in one column for changes in native SOS
        // columns, even when the column they fix is outside every set.
        if (options_.enable_dual_fixing && !native_sos) {
            ch = timed(stats_.dual_fixing_seconds, [&] {
                return dualFixing(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                  dirty_col_list, next_dirty_rows, next_dirty_cols);
            });
            stats_.dual_fixing_changes += ch;
            total_changes += ch;
        }

        ch = timed(stats_.empty_col_seconds, [&] {
            return removeEmptyColumns(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                      dirty_col_list, next_dirty_rows, next_dirty_cols);
        });
        stats_.empty_col_changes += ch;
        total_changes += ch;

        // Valid for the integer points only, so not with the proof log,
        // whose rows hold at every feasible point.
        if (options_.enable_integer_row_strengthening && !lp_only && work_->proof == nullptr) {
            ch = timed(stats_.integer_row_strengthening_seconds, [&] {
                return strengthenIntegerRows(lp, col_removed, row_removed, row_active_nnz,
                                             col_active_nnz, dirty_row_list, next_dirty_rows,
                                             next_dirty_cols);
            });
            total_changes += ch;
        }

        if (options_.enable_coefficient_tightening) {
            ch = timed(stats_.coeff_tightening_seconds, [&] {
                return tightenCoefficients(lp, col_removed, row_removed, dirty_row_list,
                                           next_dirty_rows, next_dirty_cols);
            });
            stats_.coeff_tightening_changes += ch;
            total_changes += ch;
        }

        // The changes that hold the stages below back to a later round. Any
        // change sends the loop on (total_changes), but for the bounds that
        // skip_bound_only_rounds leaves out of both (#844). With the size gate
        // (#747), the aggregator's hold the stages below back only when it
        // shrinks the problem by more than HiGHS's 0.05%, and sparsify's
        // never: HiGHS's presolve loops back after the aggregator only then,
        // and never after sparsify, so their small tails do not keep the
        // enumeration and probing waiting until the rounds run out.
        Index held_changes = total_changes;

        // In a late round, changes that shrink the problem by at most 0.01%,
        // HiGHS's threshold for its fast loop, hold back none of the
        // aggregator, sparsify, the enumeration and probing. These then see
        // the state a round's end leaves: no crossed bounds, no emptied rows.
        // The reductions between them still wait for a true fixpoint.
        bool creeping = false;
        if (late && held_changes > 0 && !infeasible_ && late_reduction() <= 0.01) {
            check_crossed_bounds();
            if (!infeasible_) {
                remove_emptied_rows();
            }
            if (!infeasible_) {
                creeping = true;
                held_changes = 0;
            }
        }

        // The aggregator runs where HiGHS runs it, once the other reductions
        // have reached their fixpoint, and the loop goes on if it changes
        // anything; and in the last round, so it runs where the rounds run
        // out first.
        const bool aggregate =
            options_.enable_aggregator && (held_changes == 0 || round + 1 == max_rounds_);
        if (aggregate) {
            const Index cols_before = active_cols();
            const Index rows_before = active_rows();
            ch = timed(stats_.aggregator_seconds, [&] {
                return aggregateImpliedFreeColumns(lp, col_removed, row_removed, row_active_nnz,
                                                   col_active_nnz, next_dirty_rows,
                                                   next_dirty_cols);
            });
            stats_.aggregator_changes += ch;
            total_changes += ch;
            if (!options_.enable_size_gate ||
                std::max(reduction(rows_before, active_rows()),
                         reduction(cols_before, active_cols())) > 0.05) {
                held_changes += ch;
            }
        }

        // Sparsify runs where HiGHS runs it, after the aggregator at a
        // fixpoint (HiGHS: once the aggregator shrinks the problem by at
        // most 0.05%), once, and again after probing.
        if (options_.enable_sparsify && sparsify_pending_ && !infeasible_ &&
            (held_changes == 0 || round + 1 == max_rounds_)) {
            sparsify_pending_ = false;
            ch = timed(stats_.sparsify_seconds, [&] {
                return sparsify(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                next_dirty_rows, next_dirty_cols);
            });
            stats_.sparsify_changes += ch;
            total_changes += ch;
            if (!options_.enable_size_gate) {
                held_changes += ch;
            }
        }

        // With the size gate the stages below can run in the round of an
        // aggregator or sparsify change, before the round's end has dropped
        // the rows it emptied. Drop them first: the enumeration and probing
        // propagate every row, and would read an emptied row whose sides
        // miss zero within its slack (#659) as infeasible.
        if (held_changes == 0 && total_changes > 0 && !infeasible_) {
            remove_emptied_rows();
        }

        // Scan once the other reductions have stalled. Columns that appeared
        // in an eliminated equation and another row can become singletons.
        if (options_.enable_mip_singleton_stuffing && options_.enable_dual_fixing && !native_sos &&
            !lp_only && held_changes == 0 && !creeping && !infeasible_) {
            ch = timed(stats_.mip_singleton_stuffing_seconds, [&] {
                return stuffMipSingletonColumns(lp, col_removed, row_removed, row_active_nnz,
                                                col_active_nnz, next_dirty_cols);
            });
            stats_.mip_singleton_stuffing_changes += ch;
            stats_.bounds_tightened += ch;
            total_changes += ch;
            held_changes += ch;
        }

        if (options_.enable_mip_singleton_exchange && !native_sos && !lp_only &&
            held_changes == 0 && !creeping && !infeasible_) {
            ch = timed(stats_.mip_singleton_exchange_seconds, [&] {
                return fixMipSingletonExchanges(lp, col_removed, row_removed, col_active_nnz,
                                                next_dirty_cols);
            });
            stats_.mip_singleton_exchange_changes += ch;
            stats_.bounds_tightened += ch;
            total_changes += ch;
            held_changes += ch;
        }

        if (options_.enable_mip_opposing_rows && !lp_only && held_changes == 0 && !creeping &&
            !infeasible_) {
            ch = timed(stats_.mip_opposing_row_seconds, [&] {
                return mergeMipOpposingRows(lp, col_removed, row_removed, row_active_nnz,
                                            col_active_nnz, next_dirty_rows, next_dirty_cols);
            });
            stats_.mip_opposing_row_changes += ch;
            total_changes += ch;
            held_changes += ch;
        }

        // Parity fixing (#871) holds at the integer points only, so not with
        // the proof log, whose rows hold at every feasible point.
        if (options_.enable_parity_fixing && !lp_only && parity_productive_ && held_changes == 0 &&
            !creeping && !infeasible_ && work_->proof == nullptr) {
            ch = timed(stats_.parity_fixing_seconds, [&] {
                return fixParities(lp, col_removed, row_removed, next_dirty_rows, next_dirty_cols);
            });
            parity_productive_ = ch > 0;
            stats_.parity_fixing_changes += ch;
            stats_.bounds_tightened += ch;
            total_changes += ch;
            held_changes += ch;
        }

        // Enumeration runs at each fixpoint of the cheap reductions, before
        // probing, while its last call tightened a bound; its tightenings
        // re-trigger the loop. In a late round it runs again only if it
        // shrank the problem by more than 1%, as probing does.
        if (options_.enable_enumeration && !lp_only && enumeration_productive_ &&
            held_changes == 0 && !infeasible_) {
            const Index cols_before = late ? active_cols() : 0;
            const Index rows_before = late ? active_rows() : 0;
            const auto non_bound_changes = [&] {
                return stats_.enumeration_substitutions + stats_.enumeration_rows_normalised +
                       stats_.enumeration_normalise_fixings;
            };
            const Index non_bound_before = non_bound_changes();
            ch = timed(stats_.enumeration_seconds, [&] {
                return enumerationPass(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                       next_dirty_rows, next_dirty_cols);
            });
            enumeration_productive_ =
                ch > 0 && (!late || std::max(reduction(rows_before, active_rows()),
                                             reduction(cols_before, active_cols())) > 1.0);
            stats_.enumeration_changes += ch;
            stats_.bounds_tightened += ch - (non_bound_changes() - non_bound_before);
            total_changes += ch;
            held_changes += ch;
            if (infeasible_) {
                ++stats_.rounds;
                if (total_changes > 0) {
                    ++stats_.rounds_with_changes;
                }
                break;
            }
        }

        // HiGHS's probing over the clique table (#726) runs after the
        // enumeration at a fixpoint of the cheap reductions, as HiGHS's
        // tryProbing schedules it (#751): first once, then again while its
        // probe budget lasts and its last call ended in its early abort or
        // removed more than 1% of the rows or of the columns
        // (problemSizeReduction; a column fixed counts as removed, as
        // HiGHS's finaliseProbing removes it). Its changes re-trigger the
        // loop.
        if (options_.enable_probing && !lp_only && try_probing_ && held_changes == 0 &&
            !infeasible_) {
            sparsify_pending_ = true;  // HiGHS's trySparsify after probing.
            const auto non_bound_changes = [&] {
                return stats_.probing_substitutions + stats_.probing_implied_substitutions +
                       stats_.probing_rows_deleted + stats_.probing_lifted_nonzeros +
                       stats_.enumeration_rows_normalised + stats_.enumeration_normalise_fixings;
            };
            const Index cols_before = active_cols();
            const Index rows_before = active_rows();
            const Index non_bound_before = non_bound_changes();
            bool early_abort = false;
            ch = timed(stats_.probing_seconds, [&] {
                return probingPass(lp, col_removed, row_removed, row_active_nnz, col_active_nnz,
                                   next_dirty_rows, next_dirty_cols, late, early_abort);
            });
            const ProbingState& state = work_->probing_state;
            const Real size_reduction = std::max(reduction(rows_before, active_rows()),
                                                 reduction(cols_before, active_cols()));
            try_probing_ = state.probing_contingent > state.num_probed &&
                           (size_reduction > 1.0 || early_abort);
            ++stats_.probing_calls;
            stats_.probing_changes += ch;
            stats_.bounds_tightened += ch - (non_bound_changes() - non_bound_before);
            total_changes += ch;
            held_changes += ch;
            if (infeasible_) {
                ++stats_.rounds;
                if (total_changes > 0) {
                    ++stats_.rounds_with_changes;
                }
                break;
            }
        }

        // Pairwise dominated columns (#966) run last, where HiGHS runs them
        // before its probing: each call that fixes a column starts another
        // round, and before the enumeration and probing those rounds can reach
        // max_rounds_, a cap HiGHS does not have (nor do the late rounds),
        // before either has run.
        if (!native_sos && !lp_only && pairwise_domination_productive_ && held_changes == 0 &&
            !creeping && !infeasible_ && pairwiseDominationApplies(lp, col_removed, row_removed)) {
            ch = timed(stats_.pairwise_dominated_col_seconds, [&] {
                return fixDominatedColumns(lp, col_removed, row_removed, next_dirty_rows,
                                           next_dirty_cols);
            });
            pairwise_domination_productive_ = ch > 0;
            stats_.pairwise_dominated_col_changes += ch;
            total_changes += ch;
            held_changes += ch;
        }

        // Parallel integer columns (#1203) run where the loop would end: a
        // merged column is no binary to the other rules. That is at a
        // fixpoint, in the last round, or in a late round whose changes are too
        // small to go on for.
        const bool last_round = !late_rounds && round + 1 == max_rounds_;
        if (options_.enable_parallel_integer_cols && !native_sos && !lp_only &&
            work_->proof == nullptr && !infeasible_ &&
            (total_changes == 0 || last_round || (late && held_changes == 0))) {
            ch = timed(stats_.parallel_integer_col_seconds, [&] {
                return mergeParallelIntegerCols(lp, col_removed, row_removed, row_active_nnz,
                                                col_active_nnz, next_dirty_rows, next_dirty_cols);
            });
            stats_.parallel_integer_col_changes += ch;
            total_changes += ch;
            held_changes += ch;
        }

        // Dependent equations run where HiGHS runs them, on an LP, once the
        // loop's other reductions, the aggregator and probing included, have
        // stalled (or the rounds run out), and once. The loop goes on only
        // if they shrink the problem by more than HiGHS's 0.05%
        // (problemSizeReduction, a percentage of the rows here, as only rows
        // go).
        if (options_.enable_dependent_equations && lp_only && !dependent_equations_done &&
            (held_changes == 0 || round + 1 == max_rounds_)) {
            dependent_equations_done = true;
            const Index rows_before = active_rows();
            ch = timed(stats_.dependent_equation_seconds, [&] {
                return removeDependentEquations(lp, col_removed, row_removed, row_active_nnz,
                                                col_active_nnz, next_dirty_rows, next_dirty_cols);
            });
            stats_.dependent_equation_changes += ch;
            if (100.0 * static_cast<Real>(ch) > 0.05 * static_cast<Real>(rows_before)) {
                total_changes += ch;
            }
        }

        ++stats_.rounds;
        if (total_changes > 0) {
            ++stats_.rounds_with_changes;
        }

        check_crossed_bounds();
        if (infeasible_) {
            break;
        }

        remove_emptied_rows();
        if (infeasible_) {
            break;
        }

        if (total_changes == 0) {
            break;
        }
        if (late) {
            // The rows and columns the round read, and for the aggregator
            // every active row.
            late_work -= static_cast<std::int64_t>(lp.num_rows) + lp.num_cols;
            for (const Index i : dirty_row_list) {
                late_work -= row_removed[i] ? 0 : row_active_nnz[i];
            }
            for (const Index j : dirty_col_list) {
                late_work -= col_removed[j] ? 0 : col_active_nnz[j];
            }
            for (Index i = 0; aggregate && i < lp.num_rows; ++i) {
                late_work -= row_removed[i] ? 0 : kAggregatorPasses * row_active_nnz[i];
            }
            if (late_work < 0 || (held_changes == 0 && late_reduction() <= 0.05)) {
                break;
            }
        }

        dirty_rows.swap(next_dirty_rows);
        dirty_cols.swap(next_dirty_cols);

        // Keep progress even when only removals happened.
        bool has_dirty = false;
        for (uint8_t f : dirty_rows) {
            if (f) {
                has_dirty = true;
                break;
            }
        }
        if (!has_dirty) {
            for (uint8_t f : dirty_cols) {
                if (f) {
                    has_dirty = true;
                    break;
                }
            }
        }
        if (!has_dirty) {
            break;
        }
    }

    // The replay stops here. Only the original run can request it or build
    // the reduced model.
    if (proof) {
        return {};
    }

    // The replay knows no cutoff, so it cannot judge bounds that came from one:
    // presolve gives up below instead (#896).
    if (emptied_row_in_band_ && !infeasible_ && !cutoff_tightened_) {
        // Carry the presolve bound tolerance through the certificate so
        // reductions cannot amplify a small bound displacement into a miss.
        const auto replay = presolve_detail::PresolveProof::replay(
            problem, options_, max_rounds_, deadline_.limitBy(pass_deadline_), kTol, false,
            no_substitution_);
        infeasible_ = replay.excess > heuristic_detail::kFeasTol;
    }
    // A doubtful verdict may come from presolve's own displacements: a column
    // fixed 1e-8 off moves its rows, two of them add up, and a small
    // coefficient turns 1e-8 of activity into 1e-5 of a column (#942). It
    // stands only if the replay proves it; otherwise give up below.
    if (infeasible_ && doubtful_verdict_) {
        const bool proven = !cutoff_tightened_ &&
                            presolve_detail::PresolveProof::replay(
                                problem, options_, max_rounds_, deadline_.limitBy(pass_deadline_),
                                kCertificateTol, true, no_substitution_)
                                .infeasible;
        if (!proven) {
            infeasible_ = false;
            emptied_row_in_band_ = true;
        }
    }

    for (Index i = 0; i < static_cast<Index>(dual_converted.size()); ++i) {
        stats_.dual_implied_equations_eliminated +=
            dual_converted[i] != 0 && row_removed[i] ? 1 : 0;
    }

    // A give-up discards LP postprocessing and its statistics.
    if (!infeasible_ && !emptied_row_in_band_ && lp_only) {
        if (options_.enable_dominated_columns) {
            stats_.implied_row_dual_bounds = timed(stats_.dual_bounds_seconds, [&] {
                DualBounds bounds;
                bounds.compute(lp, *work_, col_removed, row_removed);
                return bounds.numImpliedRowDualBounds();
            });
        }
        stats_.implied_bounds_relaxed = timed(stats_.implied_bounds_relaxed_seconds, [&] {
            return relaxImpliedBounds(lp, problem, col_removed, row_removed);
        });
    }

    stats_.time_seconds = std::chrono::duration<Real>(SolveClock::now() - t0).count();

    if (deadline_.passed()) {
        return giveUp(problem);
    }
    if (emptied_row_in_band_ && !infeasible_) {
        LpProblem unreduced = giveUp(problem);
        stats_.gave_up_emptied_row = true;
        return unreduced;
    }
    // Fixings whose cost overflows leave an offset no objective can be read
    // from, so the model goes on as loaded (#862).
    if (!infeasible_ && !std::isfinite(lp.obj_offset) && std::isfinite(problem.obj_offset)) {
        return giveUp(problem);
    }
    LpProblem reduced = buildReducedProblem(lp, col_removed, row_removed);
    if (options_.keep_cliques && !infeasible_ && work.clique_table) {
        collectCliques(lp, col_removed);
    }
    return reduced;
}

void Presolver::collectCliques(const LpProblem& lp, const std::vector<bool>& col_removed) {
    // As prepareCliqueTablePass before each use of the table: only the
    // columns still in the model and still binary.
    std::vector<std::uint8_t> keep(static_cast<std::size_t>(lp.num_cols), 0);
    for (Index j = 0; j < lp.num_cols; ++j) {
        keep[static_cast<std::size_t>(j)] = !col_removed[j] && isBinaryColumn(lp, j) &&
                                            lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0;
    }
    auto& table = *work_->clique_table;
    table.rebuild(keep);
    std::vector<Index> reduced(static_cast<std::size_t>(lp.num_cols), -1);
    for (Index k = 0; std::cmp_less(k, col_mapping_.size()); ++k) {
        reduced[static_cast<std::size_t>(col_mapping_[k])] = k;
    }
    for (Index slot = 0; slot < table.numCliqueSlots(); ++slot) {
        const auto& from = table.clique(slot);
        if (from.start == -1) {
            continue;
        }
        Clique clique;
        clique.is_equality = from.equality;
        for (Index pos = from.start; pos < from.end; ++pos) {
            const auto literal = table.entry(pos);
            clique.literals.push_back(
                {reduced[static_cast<std::size_t>(literal.col)], literal.val == 0});
        }
        cliques_.push_back(std::move(clique));
    }
}

bool Presolver::acceptEmptiedRow(const LpProblem& lp, Index row) {
    // Infeasible past the row slack. Within it, the excess may be the
    // rounding of the terms folded into the row, which at a scale of 3e9 or
    // a rescaled 2e17 is 1e-2 or 32 on an exactly feasible LP (#659). Kept,
    // the row has no entries for the LP to scale, so the LP would read any
    // excess past its own absolute tolerance as infeasible; so it is dropped.
    // But past kFeasTol the drop can also hide a real miss: a doubleton
    // rescales the row so its slack, in original units, exceeds the original
    // row's, and the postsolved point misses an exactly infeasible model by
    // up to 980 (#679). Replay the reductions with outward enclosures to
    // certify a miss in this band (#709). If the replay cannot certify one,
    // give up and hand on the model as loaded (#681).
    const Real excess = std::max(lp.row_lower[row], -lp.row_upper[row]);
    if (excess > rowTol(row)) {
        rowInfeasible(excess);
        return false;
    }
    if (excess > heuristic_detail::kFeasTol) {
        if (auto* proof = work_->proof) {
            proof->observeEmptiedRow(row, lp.row_lower[row], lp.row_upper[row],
                                     heuristic_detail::kFeasTol);
        }
        emptied_row_in_band_ = true;
    }
    return true;
}

void Presolver::roundBounds(Real& lower, Real& upper, Real tol, Real col_lower, Real col_upper) {
    const Real up = std::ceil(lower - tol);
    const Real down = std::floor(upper + tol);
    rounded_by_a_hair_ =
        rounded_by_a_hair_ ||
        (up > col_lower + kTol && up > std::ceil(lower - tol - kDoubtfulMiss)) ||
        (down < col_upper - kTol && down < std::floor(upper + tol + kDoubtfulMiss));
    lower = up;
    upper = down;
}

void Presolver::rowInfeasible(Real miss) {
    // The round goes on over half-made reductions, so only the first verdict's
    // miss means anything.
    if (!infeasible_) {
        infeasible_ = true;
        doubtful_verdict_ = rounded_by_a_hair_ || miss <= kDoubtfulMiss;
    }
}

void Presolver::integerInfeasible(bool displaced) {
    if (!infeasible_) {
        infeasible_ = true;
        doubtful_verdict_ = rounded_by_a_hair_ || displaced;
    }
}

void Presolver::columnInfeasible(Real lower, Real upper) {
    const Real miss = lower - upper;
    if (!infeasible_ && !std::isfinite(miss)) {
        // Bounds pushed to infinity (#862): no displacement does that.
        infeasible_ = true;
        doubtful_verdict_ = false;
        return;
    }
    rowInfeasible(miss);
}

void Presolver::absorbCrossing(LpProblem& lp, Index col) {
    const Real lower = lp.col_lower[col];
    const Real upper = lp.col_upper[col];
    if (!(lower > upper) || boundsCross(lower, upper)) {
        return;
    }
    // Swapped before, the bounds that crossed first are further apart than
    // these, by what they crossed then. Past kTol in all is infeasible, or the
    // column would creep.
    Real& absorbed = crossing_absorbed_[col];
    if (absorbed > 0.0 && absorbed + (lower - upper) > kTol) {
        columnInfeasible(lower, upper);
        return;
    }
    markDroppedRowMiss(col, lower, upper);
    // A row dropped as redundant relied on the column's bounds, and may not
    // hold past them: 1000 x - z >= 999 goes with x >= 1, and x at 1 - 9e-9
    // misses it by 9e-6. So the column stays within them.
    if (!redundantRowsHold(col, upper, lower)) {
        const Real held_lower = std::max(upper, relied_lower_[col]);
        const Real held_upper = std::min(lower, relied_upper_[col]);
        if (held_lower <= held_upper) {
            lp.col_lower[col] = held_lower;
            lp.col_upper[col] = held_upper;
            return;
        }
        emptied_row_in_band_ = true;
    }
    absorbed += lower - upper;
    lp.col_lower[col] = upper;
    lp.col_upper[col] = lower;
}

bool Presolver::redundantRowsHold(Index col, Real lower, Real upper) {
    const Real below = std::max(relied_lower_[col] - lower, 0.0);
    const Real above = std::max(upper - relied_upper_[col], 0.0);
    if (below == 0.0 && above == 0.0) {
        return true;
    }
    // What the row's least and greatest activity move outward by.
    const auto moved = [&](Real a) {
        return a > 0.0 ? RowRoom{a * below, a * above} : RowRoom{-a * above, -a * below};
    };
    const auto entries = work_->col(col);
    for (const auto [row, a] : entries) {
        const RowRoom move = moved(a);
        const RowRoom& room = redundant_row_room_[row];
        if (move.below - room.below > heuristic_detail::kFeasTol ||
            move.above - room.above > heuristic_detail::kFeasTol) {
            return false;
        }
    }
    // Summed over the columns that leave their bounds.
    for (const auto [row, a] : entries) {
        const RowRoom move = moved(a);
        redundant_row_room_[row].below -= move.below;
        redundant_row_room_[row].above -= move.above;
    }
    relied_lower_[col] -= below;
    relied_upper_[col] += above;
    return true;
}

void Presolver::markDroppedRowMiss(Index col, Real lower, Real upper) {
    // Bounds crossed within kTol fix the column at one of them, and a row
    // that gave the other misses by the crossing times its coefficient: 1e-9
    // through 1e4 is 1e-5, on an infeasible LP (#863, seed 177586). That row
    // is gone, so no emptied row shows the miss. It is acceptEmptiedRow's
    // band, and goes the same way: certified by the replay, or given up.
    Real miss = 0.0;
    Real scale = 0.0;
    for (Index k = last_dropped_row_[col]; k >= 0; k = dropped_rows_[k].previous) {
        const DroppedRow& row = dropped_rows_[k];
        const Real row_miss = row.scale * std::max(lower - row.upper, row.lower - upper);
        if (row_miss > miss) {
            miss = row_miss;
            scale = row.scale;
        }
    }
    if (!(miss > heuristic_detail::kFeasTol)) {
        return;
    }
    if (auto* proof = work_->proof) {
        proof->observeCrossedBounds(col, miss, scale);
    }
    emptied_row_in_band_ = true;
}

std::vector<Presolver::SubstitutedCol> Presolver::substitutedCols() const {
    std::vector<SubstitutedCol> pairs;
    for (const PostsolveOp& op : postsolve_stack_.ops()) {
        if (const auto* free = std::get_if<PostsolveFreeColSubstitution>(&op)) {
            pairs.push_back({free->orig_col, free->orig_row});
        } else if (const auto* doubleton = std::get_if<PostsolveDoubletonEquality>(&op);
                   doubleton != nullptr && doubleton->orig_row >= 0) {
            pairs.push_back({doubleton->eliminated_col, doubleton->orig_row});
        }
    }
    return pairs;
}

LpProblem Presolver::giveUp(const LpProblem& problem) {
    postsolve_stack_.clear();
    col_mapping_.resize(problem.num_cols);
    std::iota(col_mapping_.begin(), col_mapping_.end(), 0);
    row_mapping_.resize(problem.num_rows);
    std::iota(row_mapping_.begin(), row_mapping_.end(), 0);
    stats_ = {};
    infeasible_ = false;
    cutoff_tightened_ = false;
    return problem;
}

// Activity bound tightening and singleton rows write the bounds they derive
// into the LP and can box one-sided columns. With explicit upper bounds the
// barrier gives each boxed column a row of its own, so on ship08l activity
// tightening took its standard form from 680 rows to 3197 and its dense solve
// from 0.6 s to 150 s (#279). This pass can only relax bounds implied by the
// remaining rows. The CLI skips activity tightening for barrier LPs because
// the bounds that survived this pass also hurt crossover on d2q06c (#444).
//
// A tightened bound that a remaining row implies, given the other columns'
// current bounds, cuts nothing off the reduced LP, so putting the original
// bound back leaves its feasible set, and so postsolve, as they were (up to
// the check's 1e-9 relative tolerance, far inside the solvers'). Each
// column is put back against the bounds as they stand after the earlier
// ones, never against bounds this pass has already loosened: two columns
// whose tightened bounds each follow from the other's would otherwise both
// lose theirs. Integer columns keep their bounds, and the caller runs this
// only on an LP: a MIP's search and cuts reason from the tightened bounds.
Index Presolver::relaxImpliedBounds(LpProblem& lp, const LpProblem& original,
                                    const std::vector<bool>& col_removed,
                                    const std::vector<bool>& row_removed) {
    // One of a row's two activities over its active columns, the minimum or
    // the maximum: the count of infinite terms and the finite terms' running
    // sum, with what bounds the sum's rounding. `added` counts the products
    // added and `magnitude` sums their absolute values, removals included:
    // a running sum of n rounded products, whatever their signs and order,
    // is off by at most gamma_n * magnitude, gamma_n = n*u/(1-n*u) with unit
    // roundoff u = eps/2 (the inner-product bound, Higham, Accuracy and Stability of Numerical
    // Algorithms, 2nd ed., section 3.1). #311: a column's check then costs
    // O(1) per row; the full rescan runs only when that bound leaves the
    // check undecided.
    struct Activity {
        Real finite = 0.0;
        Real magnitude = 0.0;
        Index added = 0;
        Index inf = 0;
    };
    struct RowActivity {
        Activity min;
        Activity max;
    };
    std::vector<RowActivity> act(lp.num_rows);
    // A finite bound this large (an MPS file's 1e30 for "none") counts as
    // infinite: as a finite term it would swamp the row's other terms, and
    // the rounding could imply a bound the row does not. Counting it as
    // infinite only keeps more bounds.
    auto addProduct = [](Activity& s, Real a, Real b, int sign) {
        if (std::abs(b) >= kHugeBound) {
            s.inf += sign;
            return;
        }
        const Real p = sign * a * b;
        s.finite += p;
        s.magnitude += std::abs(p);
        ++s.added;
    };
    // Adds (sign +1) or removes (sign -1) the term a*x of a row's activities
    // for x in [lb, ub].
    auto addTerm = [&](RowActivity& r, Real a, Real lb, Real ub, int sign) {
        if (a == 0.0) {
            return;
        }
        addProduct(r.min, a, a > 0.0 ? lb : ub, sign);
        addProduct(r.max, a, a > 0.0 ? ub : lb, sign);
    };
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (row_removed[i]) {
            continue;
        }
        for (const auto [j, a] : work_->row(i)) {
            if (!col_removed[j]) {
                addTerm(act[i], a, lp.col_lower[j], lp.col_upper[j], 1);
            }
        }
    }

    // Whether a remaining row bounds column j by `bound` or tighter from
    // above (upper) or below, the column's own term taken out, from a fresh
    // scan of the row without column j, with the scan's rounding error
    // counted against it. The running activities settle nearly every check;
    // this decides the ones they leave within their error bound. Their bound
    // counts the column's own term, the rescan's does not: taking a large
    // term out of a running sum rounds away the small ones beside it (x <=
    // 1e12 in a row leaves its other terms good to about 1e-4).
    constexpr Real kEps = std::numeric_limits<Real>::epsilon();
    auto rowImplies = [&](Index i, Index j, Real a, bool use_upper_side, bool upper, Real bound,
                          Real tol) {
        const Real side = use_upper_side ? lp.row_upper[i] : lp.row_lower[i];
        Real rest = 0.0;
        Real magnitude = std::abs(side);
        Index terms = 0;
        for (const auto [jj, aa] : work_->row(i)) {
            if (jj == j || col_removed[jj]) {
                continue;
            }
            if (aa == 0.0) {
                continue;
            }
            // The end of column jj that gives the row's minimum activity
            // (upper side) or maximum (lower side).
            const Real b = (aa > 0.0) == use_upper_side ? lp.col_lower[jj] : lp.col_upper[jj];
            if (std::abs(b) >= kHugeBound) {
                return false;
            }
            rest += aa * b;
            magnitude += std::abs(aa * b);
            ++terms;
        }
        const Real value = (side - rest) / a;
        const Real err = (static_cast<Real>(terms) + 2.0) * kEps * magnitude / std::abs(a) +
                         2.0 * kEps * std::abs(value);
        return upper ? value + err <= bound + tol : value - err >= bound - tol;
    };

    // The relative bound misses a product that underflows; this much per
    // product covers it.
    constexpr Real kTiny = std::numeric_limits<Real>::min();
    auto implied = [&](Index j, bool upper, Real bound) {
        const Real tol = 1e-9 * std::max<Real>(1.0, std::abs(bound));
        for (const auto [i, a] : work_->col(j)) {
            if (row_removed[i]) {
                continue;
            }
            if (a == 0.0) {
                continue;
            }
            // a*x <= row_upper - rest_min and a*x >= row_lower - rest_max;
            // dividing by a < 0 swaps which side bounds x from above.
            const bool use_upper_side = upper == (a > 0.0);
            const Real side = use_upper_side ? lp.row_upper[i] : lp.row_lower[i];
            if (std::abs(side) >= kHugeBound) {
                continue;
            }
            // Column j's own term in that activity, taken back out.
            Activity rest = use_upper_side ? act[i].min : act[i].max;
            const Real own = (a > 0.0) == use_upper_side ? lp.col_lower[j] : lp.col_upper[j];
            addProduct(rest, a, own, -1);
            if (rest.inf > 0) {
                continue;
            }
            // The side is one more term, side - rest one more addition. err
            // bounds the sum's rounding over |a| and the division's; 2*n*eps
            // is 4*n*u, room for gamma_n over n*u and the rounding of
            // magnitude itself.
            const Real n = static_cast<Real>(rest.added + 1);
            const Real magnitude = rest.magnitude + std::abs(side);
            const Real value = (side - rest.finite) / a;
            const Real err = 2.0 * kEps * std::abs(value) +
                             2.0 * n * kEps * magnitude / std::abs(a) + n * kTiny / std::abs(a);
            if (upper ? value + err <= bound + tol : value - err >= bound - tol) {
                return true;
            }
            // Within err of the test: the rescan decides, so no bound it
            // would put back is kept.
            if ((upper ? value - err <= bound + tol : value + err >= bound - tol) &&
                rowImplies(i, j, a, use_upper_side, upper, bound, tol)) {
                return true;
            }
        }
        return false;
    };

    Index relaxed = 0;
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (col_removed[j]) {
            continue;
        }
        if (options_.keep_zero_cost_implied_bounds && lp.obj[j] == 0.0) {
            continue;
        }
        for (const bool upper : {true, false}) {
            const Real current = upper ? lp.col_upper[j] : lp.col_lower[j];
            const Real orig = upper ? original.col_upper[j] : original.col_lower[j];
            const bool tightened = upper ? current < orig : current > orig;
            if (!tightened || !implied(j, upper, current)) {
                continue;
            }
            (upper ? lp.col_upper[j] : lp.col_lower[j]) = orig;
            for (const auto [i, a] : work_->col(j)) {
                if (row_removed[i] || a == 0.0) {
                    continue;
                }
                // Only the activity that reads the changed bound moves: the
                // maximum for an upper bound with a > 0 or a lower with a < 0.
                Activity& s = upper == (a > 0.0) ? act[i].max : act[i].min;
                addProduct(s, a, current, -1);
                addProduct(s, a, orig, 1);
            }
            ++relaxed;
        }
    }
    return relaxed;
}

LpProblem Presolver::buildReducedProblem(const LpProblem& lp, const std::vector<bool>& col_removed,
                                         const std::vector<bool>& row_removed) {
    // Build column mapping: new index -> original index.
    col_mapping_.clear();
    std::vector<Index> orig_to_new(lp.num_cols, -1);

    for (Index j = 0; j < lp.num_cols; ++j) {
        if (!col_removed[j]) {
            orig_to_new[j] = static_cast<Index>(col_mapping_.size());
            col_mapping_.push_back(j);
        }
    }

    // Build row mapping.
    row_mapping_.clear();  // new -> orig
    std::vector<Index> orig_row_to_new(lp.num_rows, -1);
    for (Index i = 0; i < lp.num_rows; ++i) {
        if (!row_removed[i]) {
            orig_row_to_new[i] = static_cast<Index>(row_mapping_.size());
            row_mapping_.push_back(i);
        }
    }

    Index new_cols = static_cast<Index>(col_mapping_.size());
    Index new_rows = static_cast<Index>(row_mapping_.size());

    LpProblem result;
    result.name = lp.name;
    result.sense = lp.sense;
    result.obj_offset = lp.obj_offset;
    result.num_cols = new_cols;
    result.num_rows = new_rows;
    const auto remap = [&](auto sets) {
        for (auto& members : sets) {
            for (Index& j : members) {
                j = orig_to_new[j];
            }
        }
        return sets;
    };
    result.native_sos2 = remap(lp.native_sos2);
    result.native_sos1 = remap(lp.native_sos1);

    // Copy column data.
    result.obj.resize(new_cols);
    result.col_lower.resize(new_cols);
    result.col_upper.resize(new_cols);
    result.col_type.resize(new_cols);
    result.col_names.resize(new_cols);

    for (Index jj = 0; jj < new_cols; ++jj) {
        Index j = col_mapping_[jj];
        result.obj[jj] = lp.obj[j];
        result.col_lower[jj] = lp.col_lower[j];
        result.col_upper[jj] = lp.col_upper[j];
        result.col_type[jj] = lp.col_type[j];
        if (j < static_cast<Index>(lp.col_names.size())) {
            result.col_names[jj] = lp.col_names[j];
        }
    }

    // Copy row data.
    result.row_lower.resize(new_rows);
    result.row_upper.resize(new_rows);
    result.row_names.resize(new_rows);

    for (Index ii = 0; ii < new_rows; ++ii) {
        Index i = row_mapping_[ii];
        result.row_lower[ii] = lp.row_lower[i];
        result.row_upper[ii] = lp.row_upper[i];
        if (i < static_cast<Index>(lp.row_names.size())) {
            result.row_names[ii] = lp.row_names[i];
        }
    }

    // Build new matrix.
    std::vector<Triplet> triplets;
    for (Index ii = 0; ii < new_rows; ++ii) {
        Index orig_row = row_mapping_[ii];
        for (const auto [orig_col, value] : work_->row(orig_row)) {
            if (col_removed[orig_col]) {
                continue;
            }
            triplets.push_back({ii, orig_to_new[orig_col], value});
        }
    }

    result.matrix = SparseMatrix(new_rows, new_cols, std::move(triplets));

    return result;
}

std::vector<Real> Presolver::postsolve(const std::vector<Real>& presolved_solution) const {
    return postsolve_stack_.postsolve(presolved_solution, col_mapping_, orig_num_cols_);
}

std::vector<Real> PostsolveStack::mapForward(std::span<const Real> x,
                                             std::span<const Index> col_mapping) const {
    std::vector<Real> full(x.begin(), x.end());
    // Only a merge gives a kept column another meaning. Every other reduction
    // removes columns and leaves the values of the rest as they were.
    for (const PostsolveOp& op : ops_) {
        if (const auto* merge = std::get_if<PostsolveParallelCol>(&op)) {
            full[merge->kept_col] += merge->scale * full[merge->removed_col];
        }
    }
    std::vector<Real> reduced;
    reduced.reserve(col_mapping.size());
    for (const Index j : col_mapping) {
        reduced.push_back(full[j]);
    }
    return reduced;
}

std::vector<SparseRow> PostsolveStack::mapRowsForward(std::span<const SparseRow> rows,
                                                      std::span<const Index> col_mapping,
                                                      Index orig_num_cols, const LpProblem& reduced,
                                                      std::uint64_t& work,
                                                      const Deadline& deadline) const {
    // CutPool takes no row whose coefficients span more than 1e8.
    constexpr Real kSmallestRatio = 1e-8;
    std::vector<Index> reduced_col(static_cast<std::size_t>(orig_num_cols), -1);
    for (Index j = 0; j < static_cast<Index>(col_mapping.size()); ++j) {
        reduced_col[col_mapping[j]] = j;
    }
    std::vector<Real> coeff(static_cast<std::size_t>(orig_num_cols), 0.0);
    std::vector<bool> seen(static_cast<std::size_t>(orig_num_cols), false);
    std::vector<Index> touched;
    Real lower = -kInf;
    Real upper = kInf;
    // The largest term the row ever had. What is tiny next to it may be the
    // rounding of terms that cancelled, even where nothing larger is left.
    Real largest = 0.0;

    const auto add = [&](Index j, Real value) {
        if (!seen[j]) {
            seen[j] = true;
            touched.push_back(j);
        }
        coeff[j] += value;
        largest = std::max({largest, std::abs(value), std::abs(coeff[j])});
    };
    // The row's term in column j, taken out of it.
    const auto take = [&](Index j) { return std::exchange(coeff[j], 0.0); };
    const auto moveConstant = [&](Real value) {
        lower -= value;
        upper -= value;
    };
    // Drop the term a * x for any x in [lo, hi].
    const auto relax = [&](Real a, Real lo, Real hi) {
        if (a == 0.0) {
            return;
        }
        const Real at_min = a > 0.0 ? lo : hi;
        const Real at_max = a > 0.0 ? hi : lo;
        upper = std::abs(at_min) < kHugeBound ? upper - a * at_min : kInf;
        lower = std::abs(at_max) < kHugeBound ? lower - a * at_max : -kInf;
    };

    std::vector<SparseRow> mapped;
    for (const SparseRow& row : rows) {
        // A row visits every operation, so one clock read a row is little.
        if (deadline.passed()) {
            break;
        }
        lower = row.lower;
        upper = row.upper;
        largest = 0.0;
        for (std::size_t k = 0; k < row.indices.size(); ++k) {
            add(row.indices[k], row.values[k]);
        }
        for (const PostsolveOp& any : ops_) {
            std::visit(
                [&](const auto& op) {
                    using T = std::decay_t<decltype(op)>;
                    if constexpr (std::is_same_v<T, PostsolveFixVariable>) {
                        moveConstant(take(op.orig_col) * op.value);
                    } else if constexpr (std::is_same_v<T, PostsolveForcingRow>) {
                        for (const auto& fixed : op.fixed_vars) {
                            moveConstant(take(fixed.orig_col) * fixed.value);
                        }
                    } else if constexpr (std::is_same_v<T, PostsolveDoubletonEquality>) {
                        const Real ratio = take(op.eliminated_col) / op.a_eliminated;
                        if (ratio != 0.0) {
                            moveConstant(ratio * op.rhs);
                            add(op.kept_col, -ratio * op.a_kept);
                            relax(-ratio, 0.0, op.width);
                        }
                    } else if constexpr (std::is_same_v<T, PostsolveFreeColSubstitution>) {
                        const Real ratio = take(op.orig_col) / op.coeff;
                        if (ratio != 0.0) {
                            moveConstant(ratio * op.rhs);
                            for (std::size_t k = 0; k < op.row_cols.size(); ++k) {
                                add(op.row_cols[k], -ratio * op.row_coeffs[k]);
                            }
                            work += op.row_cols.size();
                        }
                    } else if constexpr (std::is_same_v<T, PostsolveParallelCol>) {
                        // a x_kept + b x_removed = a y + (b - scale a) x_removed.
                        const Real b = take(op.removed_col);
                        relax(b - op.scale * coeff[op.kept_col], op.removed_lower,
                              op.removed_upper);
                    } else if constexpr (std::is_same_v<T, PostsolveZeroCostSingleton>) {
                        relax(take(op.orig_col), op.col_lower, op.col_upper);
                    } else if constexpr (std::is_same_v<T, PostsolveForcingCol>) {
                        const bool up = op.at_infinite_upper;
                        relax(take(op.orig_col), up ? op.other_bound : -kInf,
                              up ? kInf : op.other_bound);
                    }
                    // The others move no column: PostsolveSingletonCol's value
                    // is that of the PostsolveFixVariable pushed after it.
                },
                any);
        }
        work += static_cast<std::uint64_t>(ops_.size()) + row.indices.size();

        bool usable = true;
        for (const Index j : touched) {
            usable = usable && (coeff[j] == 0.0 || reduced_col[j] >= 0);
        }
        std::ranges::sort(touched);
        SparseRow result;
        for (const Index j : touched) {
            const Real a = coeff[j];
            const Index to = reduced_col[j];
            if (usable && std::abs(a) > kSmallestRatio * largest) {
                result.indices.push_back(to);
                result.values.push_back(a);
            } else if (usable && a != 0.0) {
                // What a substitution left of a term that cancelled.
                relax(a, reduced.col_lower[to], reduced.col_upper[to]);
            }
            coeff[j] = 0.0;
            seen[j] = false;
        }
        work += touched.size();
        touched.clear();
        if (usable && !result.indices.empty() &&
            (std::abs(lower) < kHugeBound || std::abs(upper) < kHugeBound)) {
            result.lower = std::abs(lower) < kHugeBound ? lower : -kInf;
            result.upper = std::abs(upper) < kHugeBound ? upper : kInf;
            mapped.push_back(std::move(result));
        }
    }
    return mapped;
}

std::vector<SparseRow> Presolver::mapRowsForward(std::span<const SparseRow> rows,
                                                 const LpProblem& reduced,
                                                 std::uint64_t& work) const {
    return postsolve_stack_.mapRowsForward(rows, col_mapping_, orig_num_cols_, reduced, work,
                                           deadline_.limitBy(pass_deadline_));
}

std::vector<Real> Presolver::mapForward(std::span<const Real> x) const {
    if (x.size() != static_cast<std::size_t>(orig_num_cols_)) {
        throw std::invalid_argument(
            "Presolver::mapForward: the point needs one value per loaded column");
    }
    return postsolve_stack_.mapForward(x, col_mapping_);
}

bool pointHoldsModel(const LpProblem& model, std::span<const Real> x) {
    return static_cast<Index>(x.size()) == model.num_cols &&
           heuristic_detail::isFeasiblePoint(model, x);
}

Real pointViolation(const LpProblem& model, std::span<const Real> x) {
    if (static_cast<Index>(x.size()) != model.num_cols) {
        return kInf;
    }
    Real worst = 0.0;
    for (Index j = 0; j < model.num_cols; ++j) {
        if (!std::isfinite(x[j])) {
            return kInf;
        }
        worst = std::max({worst, model.col_lower[j] - x[j], x[j] - model.col_upper[j]});
    }
    for (Index i = 0; i < model.num_rows; ++i) {
        const auto row = model.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        worst = std::max({worst, model.row_lower[i] - activity, activity - model.row_upper[i]});
    }
    return worst;
}

}  // namespace mipx
