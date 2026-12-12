// Mod-k cuts from aggregated LP rows, translated from HiGHS 1.16.1 (#755):
// highs/mip/HighsModkSeparator.cpp, with the aggregation's cut generation from
// highs/mip/HighsCutGeneration.cpp (generateCut). HiGHS's licence is in
// src/presolve/presolve_clique_table.h.
//
// Each LP row tight at the point gives a column of a system over GF(k), whose
// rows are the integer columns off their bounds and the right-hand side. A
// solution with right-hand side 1 weighs the rows so that, divided by k, every
// such column's coefficient is integral and the right-hand side is not: the
// rounding then loses nothing on the columns and gains 1/k on the side.
//
// Deviations from HiGHS, none a correctness matter:
// - The lifted cover HiGHS tries first on the aggregation is opt-in (#757).
// - HiGHS does not postprocess a cover it knows to be integral; here every cut
//   is, which divides such a cover by a common factor and rounds. Coefficients
//   below 1e-4 of the largest are relaxed away, which only weakens the cut.
// - Cuts stop at the family's budget per round, and at the deadline.
// - HiGHS strengthens every cut's coefficients; here SeparatorManager does, if
//   told to (setStrengthenCuts).
// - A row with integer coefficients on integer columns only is the integral row
//   that needs no scaling; HiGHS also finds the scale of others beforehand.

#include "../presolve/integral_scale.h"
#include "cut_generation.h"
#include "gfk_solve.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "transformed_lp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace mipx {

using cut_generation::BaseInequality;
using cut_generation::CmirScales;
using cut_generation::kEpsilon;
using cut_generation::kFeasTol;

namespace {

constexpr Real kMaxIntegralScale = 1e6;
// Entries past this are not exact integers in double precision.
constexpr Real kMaxIntegralValue = 0x1p52;

/// The tight rows, scaled to integers, as the columns of a system whose rows
/// are the structural columns and, last, the right-hand side.
struct IntegralSystem {
    std::vector<std::int64_t> values;
    std::vector<Index> indices;
    std::vector<Index> starts{0};
    std::vector<TransformedLp::RowWeight> rows;  // LP row and scale per column
    bool has_nonzero_rhs = false;

    /// Append sum vals * z[inds] = rhs times `scale`, rounded to integers,
    /// keeping the listed `support` positions. False, adding nothing, when an
    /// entry is too large.
    bool append(Index row, Real scale, const std::vector<std::size_t>& support,
                const std::vector<Index>& inds, const std::vector<Real>& vals, Real rhs,
                Index rhs_index) {
        const std::size_t old_size = values.size();
        auto push = [&](Index index, Real value) {
            const Real scaled = std::floor(scale * value + 0.5);
            if (!(std::abs(scaled) <= kMaxIntegralValue)) {
                return false;
            }
            indices.push_back(index);
            values.push_back(static_cast<std::int64_t>(scaled));
            return true;
        };
        bool ok = true;
        for (std::size_t i : support) {
            ok = ok && push(inds[i], vals[i]);
        }
        ok = ok && push(rhs_index, rhs);
        if (!ok) {
            values.resize(old_size);
            indices.resize(old_size);
            return false;
        }
        has_nonzero_rhs = has_nonzero_rhs || values.back() != 0;
        starts.push_back(static_cast<Index>(values.size()));
        rows.push_back({row, scale});
        return true;
    }
};

IntegralSystem buildIntegralSystem(TransformedLp& trans_lp,
                                   const std::function<bool()>& past_deadline) {
    const Index num_cols = trans_lp.numCols();
    const std::size_t max_int_row_len = 1000 + static_cast<std::size_t>(0.1 * num_cols);

    IntegralSystem system;
    std::vector<Index> inds;
    std::vector<Real> vals;
    std::vector<Real> upper;
    std::vector<Real> solval;
    std::vector<Real> scale_vals;
    std::vector<std::size_t> support;

    for (Index i = 0; i < trans_lp.numRows() && !past_deadline(); ++i) {
        if (!trans_lp.usable(i)) {
            continue;
        }
        const Index slack = num_cols + i;
        const Real activity = trans_lp.rowActivity(i);
        Real side = 1.0;
        Real rhs = 0.0;
        if (trans_lp.hasUpperSide(i) && trans_lp.upper()[slack] - activity <= kFeasTol) {
            rhs = trans_lp.upper()[slack];
        } else if (trans_lp.hasLowerSide(i) && activity - trans_lp.lower()[slack] <= kFeasTol) {
            side = -1.0;
            rhs = -trans_lp.lower()[slack];
        } else {
            continue;
        }

        // A continuous column off its bounds would stay in the aggregation.
        const TransformedLp::Row row = trans_lp.row(i);
        if (std::ranges::any_of(row.indices, [&](Index j) {
                return !trans_lp.isIntegral(j) && trans_lp.boundDistance(j) != 0.0;
            })) {
            continue;
        }

        inds.assign(row.indices.begin(), row.indices.end());
        vals.assign(row.values.begin(), row.values.end());
        if (side < 0.0) {
            std::ranges::transform(vals, vals.begin(), [](Real v) { return -v; });
        }
        bool ints_positive = false;
        if (!trans_lp.transform(inds, vals, rhs, upper, solval, ints_positive, true)) {
            continue;
        }

        support.clear();
        for (std::size_t p = 0; p < inds.size(); ++p) {
            if (trans_lp.isIntegral(inds[p]) && solval[p] > kFeasTol) {
                support.push_back(p);
            }
        }
        if (inds.size() > max_int_row_len &&
            (support.size() > max_int_row_len || (support.empty() && std::abs(rhs) <= kEpsilon))) {
            continue;
        }

        Real scale = 1.0;
        if (!trans_lp.isIntegral(slack)) {
            scale_vals.clear();
            for (std::size_t p : support) {
                scale_vals.push_back(vals[p]);
            }
            if (std::abs(rhs) > kEpsilon) {
                scale_vals.push_back(-rhs);
            }
            if (scale_vals.empty()) {
                continue;
            }
            scale = integral_scale_detail::integralScale(scale_vals, kFeasTol, kEpsilon);
            if (scale == 0.0 || scale > kMaxIntegralScale) {
                continue;
            }
        }
        system.append(i, scale, support, inds, vals, rhs, num_cols);
    }
    return system;
}

/// HighsCutGeneration::generateCut with onlyInitialCMIRScale: the CMIR cut, or
/// the lifted cover, of the base inequality sum vals * z[inds] <= rhs, which is
/// replaced by it.
bool generateCut(TransformedLp& trans_lp, std::vector<Index>& inds, std::vector<Real>& vals,
                 Real& rhs, BaseInequality& base, bool lifted_covers, std::uint64_t tie_seed,
                 const std::function<bool()>& past_deadline) {
    base.clear();
    bool ints_positive = true;
    if (!trans_lp.transform(inds, vals, rhs, base.upper, base.solval, ints_positive, false)) {
        return false;
    }
    base.cols = inds;
    base.vals = vals;
    base.rhs = rhs;
    base.sign.assign(inds.size(), 1.0);
    base.offset.assign(inds.size(), 0.0);
    for (Index j : inds) {
        base.integral.push_back(trans_lp.isIntegral(j) ? 1 : 0);
    }

    Real initial_scale = 1.0;
    if (!cut_generation::preprocessBase(base, trans_lp.numCols(), initial_scale)) {
        return false;
    }
    if (!ints_positive) {
        cut_generation::complementToPositive(base);
    }
    if (!cut_generation::tryGenerateCut(base, initial_scale, CmirScales::InitialOnly, lifted_covers,
                                        tie_seed, past_deadline)) {
        return false;
    }

    // Undo the complementations: x'' = sign * x' + offset.
    inds.clear();
    vals.clear();
    rhs = base.rhs;
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (base.vals[i] != 0.0) {
            rhs -= base.vals[i] * base.offset[i];
            inds.push_back(base.cols[i]);
            vals.push_back(base.vals[i] * base.sign[i]);
        }
    }
    return trans_lp.untransform(inds, vals, rhs) &&
           cut_generation::postprocessCut(inds, vals, rhs, trans_lp.lower(), trans_lp.upper(),
                                          trans_lp.integral());
}

}  // namespace

Int SeparatorManager::separateModKAggregation(DualSimplexSolver& lp, const LpProblem& problem,
                                              std::span<const Real> primals, CutPool& pool,
                                              CutFamilyStats& stats) {
    if (static_cast<Index>(primals.size()) < problem.num_cols) {
        return 0;
    }
    const std::function<bool()> past_deadline = [this] { return pastDeadline(); };
    TransformedLp trans_lp(
        lp, problem, primals, vb_store_,
        tableau_detail::makeRowProvenance(lp, problem, global_row_count_, local_rows_));
    const IntegralSystem system = buildIntegralSystem(trans_lp, past_deadline);
    if (system.rows.empty() || !system.has_nonzero_rhs) {
        return 0;
    }

    Int accepted = 0;
    BaseInequality base;
    std::vector<TransformedLp::RowWeight> weights;
    std::vector<Index> inds;
    std::vector<Real> vals;

    auto tryAggregation = [&](bool negate) {
        if (accepted >= max_cuts_per_family_ || pastDeadline()) {
            return;
        }
        ++stats.attempted;
        Real rhs = 0.0;
        trans_lp.aggregate(weights, negate, inds, vals, rhs);
        if (!generateCut(trans_lp, inds, vals, rhs, base, config_.cut_generation_covers,
                         static_cast<std::uint64_t>(stats.attempted), past_deadline)) {
            return;
        }
        // Sorted by column, as the pool's other cuts.
        std::vector<std::pair<Index, Real>> terms;
        terms.reserve(inds.size());
        for (std::size_t i = 0; i < inds.size(); ++i) {
            terms.emplace_back(inds[i], vals[i]);
        }
        std::ranges::sort(terms);
        Cut cut;
        cut.family = CutFamily::ModK;
        cut.lower = -kInf;
        cut.upper = rhs;
        for (const auto& [col, val] : terms) {
            cut.indices.push_back(col);
            cut.values.push_back(val);
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    };

    // Whether a k added a cut: the smaller ones have the stronger rounding.
    auto separateFor = [&]<unsigned k>() {
        using Entry = GFkSolver::SolutionEntry;
        std::set<std::vector<std::pair<Index, unsigned>>> used;
        GFkSolver solver;
        solver.fromCSC<k>(system.values, system.indices, system.starts, problem.num_cols + 1);
        solver.setRhs<k>(problem.num_cols, 1);
        solver.solve<k>([&](std::vector<Entry>& solution) {
            if (solution.empty() || accepted >= max_cuts_per_family_ || pastDeadline()) {
                return;
            }
            std::vector<std::pair<Index, unsigned>> key;
            key.reserve(solution.size());
            for (const Entry& e : solution) {
                key.emplace_back(e.index, e.weight);
            }
            std::ranges::sort(key);
            const auto [it, inserted] = used.insert(std::move(key));
            if (!inserted) {
                return;
            }
            // `factor` times the solution's weights, reduced mod k, over k.
            auto setWeights = [&](unsigned factor) {
                weights.clear();
                for (const auto& [index, weight] : *it) {
                    const auto& [row, scale] = system.rows[index];
                    const unsigned reduced = weight * factor % k;
                    weights.push_back({row, scale * (static_cast<Real>(reduced) / k)});
                }
            };
            setWeights(k - 1);
            tryAggregation(false);
            setWeights(1);
            tryAggregation(true);
        });
        return accepted > 0;
    };
    if (!separateFor.template operator()<2>() && !separateFor.template operator()<3>() &&
        !separateFor.template operator()<5>()) {
        separateFor.template operator()<7>();
    }
    return accepted;
}

}  // namespace mipx
