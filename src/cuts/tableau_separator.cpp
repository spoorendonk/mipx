// Cuts from rows aggregated by the basis inverse, translated from HiGHS
// 1.16.1's highs/mip/HighsTableauSeparator.cpp (#882). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// The row of the basis inverse of a fractional basic integer column, or of the
// basic slack of an integral row, weighs the LP rows so that every other basic
// variable cancels. The sum goes through the cut generation in both signs,
// rows with the shortest weights first. Unlike a Gomory cut of the same
// tableau row, the generation may measure a column from either bound or from
// a variable bound, tries a lifted cover first, and scales.
//
// Deviations from HiGHS, none a correctness matter:
// - Where there are more candidates than tries, HiGHS ranks them by the dual
//   steepest edge weights if the LP has them. This always takes its other
//   ranking, by fractionality, and breaks its ties by splitmix64.
// - aggregate() relaxes every coefficient up to 1e-9 into a finite bound. HiGHS
//   drops one only where its bound makes it negligible. Both keep a residue on
//   a column without the bound, which fails the size test in isTractable().
// - The LP iterations add to the total number of tries at tree nodes only
//   (#953), and there only the tree's own, as the calls and tries count from
//   zero there too.
// - A sum that needs a row valid only in a subtree is skipped: HiGHS's LP
//   rows are all global.
// - A family may offer far fewer cuts here than HiGHS puts in its pool. The
//   violated cuts of all rows are collected, and the most efficacious ones
//   that the pool takes fill the family's budget.
// - HiGHS skips the separation while its cut pool holds more than 10000 cuts
//   (mip_pool_soft_limit). There is no such limit here.
// - The separation stops at the deadline.

#include "cut_candidates.h"
#include "cut_generation.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "path_mixing.h"
#include "transformed_lp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

using cut_generation::BaseInequality;
using cut_generation::CmirScales;
using cut_generation::kFeasTol;

namespace {

constexpr std::size_t kMaxCuts = 1000;

/// HiGHS's FractionalInteger: a basic integer column or slack off an integer.
struct FractionalBasic {
    Index basis_pos = -1;
    Real fractionality = 0.0;
    Real score = -1.0;
    std::vector<TransformedLp::RowWeight> weights;
};

std::vector<FractionalBasic> fractionalBasics(const DualSimplexSolver& lp,
                                              const TransformedLp& trans_lp,
                                              std::span<const Real> primals) {
    std::vector<FractionalBasic> basics;
    const Index num_cols = trans_lp.numCols();
    for (Index k = 0; k < num_cols + trans_lp.numRows(); ++k) {
        const Index pos = lp.basisPosition(k);
        if (pos < 0 || !trans_lp.isIntegral(k)) {
            continue;
        }
        const Real value = k < num_cols ? primals[k] : trans_lp.rowActivity(k - num_cols);
        const Real fractionality = std::abs(value - std::round(value));
        if (fractionality >= 1000.0 * kFeasTol) {
            basics.push_back({.basis_pos = pos, .fractionality = fractionality, .weights = {}});
        }
    }
    return basics;
}

/// Keep the `count` most fractional, ties broken by a hash seeded by `seed`.
void keepMostFractional(std::vector<FractionalBasic>& basics, std::size_t count,
                        std::uint64_t seed) {
    if (basics.size() <= count) {
        return;
    }
    std::ranges::sort(basics, [&](const FractionalBasic& a, const FractionalBasic& b) {
        const auto key = [&](const FractionalBasic& f) {
            return std::pair(f.fractionality,
                             splitMixHash(seed + static_cast<std::uint64_t>(f.basis_pos)));
        };
        return key(a) > key(b);
    });
    basics.resize(count);
}

/// Set the weights and the score of `basic` from its row of the basis inverse.
/// The score stays -1 when the row gives no sum to try.
void scoreBasic(FractionalBasic& basic, std::span<const Index> rows, std::span<const Real> values,
                const TransformedLp& trans_lp, std::span<const Real> max_abs_row) {
    // A single row is the CMIR and path separators' to try.
    if (rows.size() <= 1) {
        return;
    }
    Real norm_sq = 0.0;
    Real min_weight = kInf;
    Real max_weight = 0.0;
    for (std::size_t p = 0; p < rows.size(); ++p) {
        const Real scaled = max_abs_row[rows[p]] * std::abs(values[p]);
        if (scaled <= kFeasTol) {
            continue;
        }
        if (!trans_lp.usable(rows[p])) {
            return;
        }
        min_weight = std::min(min_weight, scaled);
        max_weight = std::max(max_weight, scaled);
        norm_sq += scaled * scaled;
        basic.weights.push_back({rows[p], values[p]});
    }
    if (basic.weights.size() > 1 && max_weight / min_weight <= 1e4) {
        basic.score = basic.fractionality * (1.0 - basic.fractionality) / norm_sq;
    }
}

/// The sum is short enough and its structural coefficients close enough in
/// size to make a cut of.
bool isTractable(const PathRow& row, std::size_t num_weights, Index num_cols) {
    const std::size_t len = row.inds.size();
    if (len <= num_weights) {
        return true;
    }
    if (10 * (len - num_weights) > 10000 + static_cast<std::size_t>(num_cols)) {
        return false;
    }
    Real max_abs = 0.0;
    Real min_abs = kInf;
    for (std::size_t p = 0; p < len; ++p) {
        if (row.inds[p] < num_cols) {
            max_abs = std::max(max_abs, std::abs(row.vals[p]));
            min_abs = std::min(min_abs, std::abs(row.vals[p]));
        }
    }
    return max_abs / min_abs <= 1e6;
}

}  // namespace

Int SeparatorManager::separateTableau(DualSimplexSolver& lp, const LpProblem& problem,
                                      std::span<const Real> primals, CutPool& pool,
                                      CutFamilyStats& stats) {
    if (static_cast<Index>(primals.size()) < problem.num_cols) {
        return 0;
    }
    ++tableau_calls_;
    const std::function<bool()> past_deadline = [this] { return pastDeadline(); };
    TransformedLp trans_lp(
        lp, problem, primals, vb_store_,
        tableau_detail::makeRowProvenance(lp, problem, global_row_count_, local_rows_));

    std::vector<FractionalBasic> basics = fractionalBasics(lp, trans_lp, primals);
    const std::int64_t tries_left =
        5000 + 50 * tableau_calls_ + tableau_lp_iterations_ / 10 - tableau_tries_;
    if (basics.empty() || tries_left <= 0) {
        work_ += trans_lp.work();
        return 0;
    }
    const auto num_integral = static_cast<std::int64_t>(std::ranges::count_if(
        problem.col_type, [](VarType t) { return tableau_detail::isIntegerValued(t); }));
    const std::int64_t round_tries =
        200 + std::min<std::int64_t>(trans_lp.numRows(), num_integral) / 10;
    keepMostFractional(basics, static_cast<std::size_t>(std::min(tries_left, round_tries)),
                       static_cast<std::uint64_t>(tableau_tries_));
    tableau_tries_ += static_cast<std::int64_t>(basics.size());

    std::vector<Real> max_abs_row(static_cast<std::size_t>(trans_lp.numRows()), 0.0);
    for (Index i = 0; i < trans_lp.numRows(); ++i) {
        for (const Real v : trans_lp.row(i).values) {
            max_abs_row[i] = std::max(max_abs_row[i], std::abs(v));
        }
    }

    std::vector<Index> inverse_rows;
    std::vector<Real> inverse_values;
    for (FractionalBasic& basic : basics) {
        if (pastDeadline()) {
            break;
        }
        work_ += lp.getBasisInverseRow(basic.basis_pos, inverse_rows, inverse_values);
        scoreBasic(basic, inverse_rows, inverse_values, trans_lp, max_abs_row);
    }
    std::erase_if(basics, [](const FractionalBasic& f) { return f.score <= kFeasTol; });
    std::ranges::stable_sort(basics, [](const FractionalBasic& a, const FractionalBasic& b) {
        return a.score > b.score;
    });

    CutCandidates candidates(pool, primals, CutFamily::Tableau);
    BaseInequality scratch;
    PathRow row;
    Real best_score = -1.0;
    for (const FractionalBasic& basic : basics) {
        if (candidates.size() >= kMaxCuts || pastDeadline() ||
            basic.score < (candidates.size() >= 50 ? 0.01 : 0.0025) * best_score) {
            break;
        }
        for (const bool negate : {false, true}) {
            trans_lp.aggregate(basic.weights, negate, row.inds, row.vals, row.rhs);
            if (!negate && !isTractable(row, basic.weights.size(), problem.num_cols)) {
                break;
            }
            ++stats.attempted;
            // HiGHS always tries the lifted cover, so this does too, whatever
            // config_.cut_generation_covers says for the other separators.
            if (cut_generation::generateCut(
                    trans_lp, row.inds, row.vals, row.rhs, scratch, CmirScales::All, true,
                    static_cast<std::uint64_t>(stats.attempted), past_deadline)) {
                candidates.add(row);
            }
        }
        if (best_score < 0.0 && candidates.size() > 0) {
            best_score = basic.score;
        }
    }

    work_ += trans_lp.work() + scratch.work + candidates.work();

    Int accepted = 0;
    for (Cut& cut : candidates.take()) {
        if (accepted >= max_cuts_per_family_) {
            break;
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

}  // namespace mipx
