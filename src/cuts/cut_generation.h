#pragma once

// Cut generation shared by the CMIR (#739), the aggregating mod-k (#755) and
// the path (#761) separators, translated from HiGHS 1.16.1's highs/mip/HighsCutGeneration.cpp.
// HiGHS's licence is in src/presolve/presolve_clique_table.h.

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace mipx {
class TransformedLp;
}

namespace mipx::cut_generation {

// HiGHS's constants, at its default mip_feasibility_tolerance and
// small_matrix_value.
inline constexpr Real kFeasTol = 1e-6;
inline constexpr Real kEpsilon = 1e-9;
inline constexpr Real kHighsTiny = 1e-14;
// HiGHS tries its cuts with a minimum efficacy of 10 * feastol.
inline constexpr Real kMinEfficacy = 10.0 * kFeasTol;

/// The most entries HiGHS lets a base inequality have (maxLen in
/// preprocessBaseInequality).
inline std::size_t maxCutLength(Index num_cols) {
    return static_cast<std::size_t>(100 + 0.15 * num_cols);
}

/// One base inequality sum_i vals[i] * x'_i <= rhs over transformed columns
/// x'_i = sign[i] * x_{cols[i]} + offset[i], each in [0, upper[i]], with the
/// point's value solval[i]. Complementing x'_i (flip) keeps that form.
struct BaseInequality {
    std::vector<Index> cols;
    std::vector<Real> vals;
    std::vector<Real> upper;
    std::vector<Real> solval;
    std::vector<Real> sign;
    std::vector<Real> offset;
    std::vector<char> integral;
    Real rhs = 0.0;
    /// Ticks (work_units.h) of the cuts generated in it; clear() keeps them.
    std::uint64_t work = 0;

    [[nodiscard]] std::size_t size() const { return cols.size(); }

    void clear() {
        cols.clear();
        vals.clear();
        upper.clear();
        solval.clear();
        sign.clear();
        offset.clear();
        integral.clear();
        rhs = 0.0;
    }

    /// HighsCutGeneration::flipComplementation: x'' = upper - x'.
    void flip(std::size_t i) {
        solval[i] = upper[i] - solval[i];
        rhs -= upper[i] * vals[i];
        vals[i] = -vals[i];
        sign[i] = -sign[i];
        offset[i] = upper[i] - offset[i];
    }

    /// Drop the zero coefficients, keeping the order of the rest.
    void removeZeros() {
        std::size_t out = 0;
        for (std::size_t i = 0; i < size(); ++i) {
            if (vals[i] == 0.0) {
                continue;
            }
            cols[out] = cols[i];
            vals[out] = vals[i];
            upper[out] = upper[i];
            solval[out] = solval[i];
            sign[out] = sign[i];
            offset[out] = offset[i];
            integral[out] = integral[i];
            ++out;
        }
        cols.resize(out);
        vals.resize(out);
        upper.resize(out);
        solval.resize(out);
        sign.resize(out);
        offset.resize(out);
        integral.resize(out);
    }

    /// HighsCutGeneration::updateViolationAndNorm.
    void updateViolationAndNorm(std::size_t i, Real aj, Real& violation, Real& norm) const {
        violation += aj * solval[i];
        if (aj > 0 && solval[i] <= kFeasTol) {
            return;
        }
        if (aj < 0 && solval[i] >= upper[i] - kFeasTol) {
            return;
        }
        norm += aj * aj;
    }
};

/// HighsCutGeneration::preprocessBaseInequality. `base.integral` holds each
/// column's integrality on entry; a column with a small coefficient loses it.
/// `num_cols` is the model's column count, which bounds the length. Returns
/// false when the inequality is redundant or unusable. `initial_scale` is the
/// factor the inequality was scaled by.
bool preprocessBase(BaseInequality& base, Index num_cols, Real& initial_scale);

/// Which divisors cmirHeuristic tries: all of HiGHS's, or the initial scale
/// alone (HiGHS's onlyInitialCMIRScale, for a base whose weights already
/// carry the divisor).
enum class CmirScales { All, InitialOnly };

/// Complement the integer columns with a negative coefficient, as HiGHS's
/// covers need them. False, changing nothing, when an integer column has no
/// finite upper bound, or one past HiGHS's integer range.
bool complementToPositive(BaseInequality& base);

/// HighsCutGeneration::cmirCutGenerationHeuristic. On success `base` holds the
/// cut, of an efficacy above `min_efficacy`. The complementation flips are quadratic in the row, so
/// they stop, keeping the flips made so far, once `past_deadline` says so (#336).
bool cmirHeuristic(BaseInequality& base, Real initial_scale, CmirScales scales, Real min_efficacy,
                   const std::function<bool()>& past_deadline);

/// HighsCutGeneration::tryGenerateCut, with `lifted_covers` on: a lifted cover
/// (cover_lifting.h, #757), and the CMIR cut in its place where that adds its
/// own minimum efficacy to the cover's. Off, the CMIR cut alone. On success
/// `base` holds the cut. `scale` is the base's initial scale on entry and the
/// cut's on return: 1 for a cover whose coefficients are integral.
/// `tie_seed` varies the covers between calls.
bool tryGenerateCut(BaseInequality& base, Real& scale, CmirScales scales, bool lifted_covers,
                    std::uint64_t tie_seed, const std::function<bool()>& past_deadline);

/// HighsCutGeneration::postprocessCut, for the cut sum vals * x[inds] <= rhs
/// over columns with the given global bounds: relax the small coefficients
/// away, then make an all-integer cut's coefficients integral and round its
/// right-hand side down, or scale any other cut. False when that needs an
/// infinite bound or leaves no coefficient.
bool postprocessCut(std::vector<Index>& inds, std::vector<Real>& vals, Real& rhs,
                    std::span<const Real> lower, std::span<const Real> upper,
                    std::span<const char> integral);

/// HighsCutGeneration::generateCut: the cut, over structural columns, of the
/// base inequality sum vals * z[inds] <= rhs over columns and slacks, which is
/// replaced by it. `base` is scratch space.
bool generateCut(TransformedLp& trans_lp, std::vector<Index>& inds, std::vector<Real>& vals,
                 Real& rhs, BaseInequality& base, CmirScales scales, bool lifted_covers,
                 std::uint64_t tie_seed, const std::function<bool()>& past_deadline);

}  // namespace mipx::cut_generation
