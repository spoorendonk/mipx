// Translated from HiGHS 1.16.1's highs/mip/HighsPathSeparator.cpp (#761), whose
// licence is in src/presolve/presolve_clique_table.h. One deviation: HiGHS
// drops the cut's coefficients up to 1e-9, which can tighten it; here only zero
// ones go, and untransform() and postprocessCut() relax the small ones away.

#include "path_mixing.h"

#include "cut_generation.h"
#include "transformed_lp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <unordered_map>

namespace mipx {

using cut_generation::kFeasTol;
using cut_generation::kHighsTiny;

namespace {

/// A column of the cut: its value at the point and its coefficient so far.
struct MixedColumn {
    Index index = -1;
    Real solval = 0.0;
    bool integral = false;
    Real coef = 0.0;
    Real max_frac = 0.0;
    long double down_sum = 0.0;
    long double f_sum = 0.0;
};

}  // namespace

bool pathMixingCut(TransformedLp& trans_lp, std::span<PathRow> path, PathRow& cut) {
    std::vector<MixedColumn> columns;
    std::unordered_map<Index, std::size_t> position;
    std::vector<Real> upper;
    std::vector<Real> solval;

    // The leading rows with strictly decreasing right-hand sides from 0.
    Real delta = 1.0;
    std::size_t length = 0;
    trans_lp.resetBounds();
    for (PathRow& row : path) {
        bool ints_positive = false;
        if (!trans_lp.transform(row.inds, row.vals, row.rhs, upper, solval, ints_positive, false,
                                true)) {
            break;
        }
        if (length == 0) {
            if (row.rhs > kHighsTiny) {
                break;
            }
            if (row.rhs >= -kFeasTol) {
                row.rhs = 0.0;
            }
        } else if (row.rhs >= path[length - 1].rhs - kFeasTol) {
            break;
        }
        delta = std::max(delta, std::abs(row.rhs));
        for (std::size_t p = 0; p < row.inds.size(); ++p) {
            const Index j = row.inds[p];
            const bool integral = trans_lp.isIntegral(j);
            if (position.try_emplace(j, columns.size()).second) {
                columns.push_back({.index = j, .solval = solval[p], .integral = integral});
            }
            if (integral) {
                delta = std::max(delta, std::abs(row.vals[p]));
            }
        }
        ++length;
    }
    if (length < 2 || !std::isfinite(delta)) {
        return false;
    }
    delta = std::exp2(std::ceil(std::log2(delta + 1.0)));

    const Real scale = -1.0 / delta;
    long double cut_rhs = 0.0;
    Real f_last = 0.0;
    for (std::size_t k = 0; k < length; ++k) {
        const PathRow& row = path[k];
        const Real f = row.rhs * scale;
        const long double f_diff = static_cast<long double>(f) - f_last;
        f_last = f;
        cut_rhs += f_diff;
        for (std::size_t p = 0; p < row.inds.size(); ++p) {
            MixedColumn& col = columns[position.at(row.inds[p])];
            const Real g = row.vals[p] * scale;
            if (!col.integral) {
                col.coef = std::max(col.coef, g);
                continue;
            }
            const Real g_down = std::floor(g);
            col.max_frac = std::max(col.max_frac, g - g_down);
            col.down_sum += f_diff * g_down;
            col.f_sum += f_diff;
            col.coef = static_cast<Real>(
                col.down_sum + std::min(col.f_sum, static_cast<long double>(col.max_frac)));
        }
        if (k == 0) {
            continue;
        }

        long double violation = cut_rhs;
        for (const MixedColumn& col : columns) {
            violation -= static_cast<long double>(col.solval) * col.coef;
        }
        if (!(violation * delta > 10.0 * kFeasTol)) {
            continue;
        }
        cut.inds.clear();
        cut.vals.clear();
        cut.rhs = static_cast<Real>(-cut_rhs * delta);
        for (const MixedColumn& col : columns) {
            if (col.coef != 0.0) {
                cut.inds.push_back(col.index);
                cut.vals.push_back(-col.coef * delta);
            }
        }
        return trans_lp.untransform(cut.inds, cut.vals, cut.rhs) &&
               cut_generation::postprocessCut(cut.inds, cut.vals, cut.rhs, trans_lp.lower(),
                                              trans_lp.upper(), trans_lp.integral());
    }
    return false;
}

}  // namespace mipx
