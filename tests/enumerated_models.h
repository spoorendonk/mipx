#pragma once

// Random models small enough to enumerate, for checking a solver's optimum.

#include "mipx/lp_problem.h"

#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

namespace mipx {

inline constexpr Index kBinaries = 12;
// The costs are integers, and the incumbent gate lets a point be 1e-6 off.
inline constexpr Real kObjTol = 1e-3;

/// Covering and packing rows over binaries, with one integer column in
/// [0, 3] and one that a singleton row fixes, so that the first presolve
/// removes a column too and both postsolves have work to do.
inline LpProblem randomModel(std::mt19937& rng, Index rows) {
    std::uniform_int_distribution<int> cost(1, 40);
    std::uniform_int_distribution<int> coefficient(1, 9);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    const Index n = kBinaries + 2;
    LpProblem lp;
    lp.num_cols = n;
    lp.num_rows = rows + 1;
    lp.obj_offset = 7.0;
    for (Index j = 0; j < n; ++j) {
        lp.obj.push_back((unit(rng) < 0.2 ? -1.0 : 1.0) * cost(rng));
    }
    lp.col_lower.assign(n, 0.0);
    lp.col_upper.assign(n, 1.0);
    lp.col_type.assign(n, VarType::Binary);
    lp.col_type[kBinaries] = VarType::Integer;
    lp.col_upper[kBinaries] = 3.0;
    std::vector<Triplet> entries;
    for (Index i = 0; i < rows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < n; ++j) {
            if (unit(rng) < 0.5) {
                const Real a = coefficient(rng);
                entries.push_back({i, j, a});
                sum += a;
            }
        }
        const bool cover = unit(rng) < 0.7;
        lp.row_lower.push_back(cover ? std::floor(0.5 * sum) : -kInf);
        lp.row_upper.push_back(cover ? kInf : std::ceil(0.6 * sum));
    }
    entries.push_back({rows, n - 1, 1.0});
    lp.row_lower.push_back(1.0);
    lp.row_upper.push_back(1.0);
    lp.matrix = SparseMatrix(lp.num_rows, n, std::move(entries));
    return lp;
}

/// Covering rows over 40 binaries, which presolve leaves as they are, so that
/// one fixed column is well below an early restart's 10%.
inline LpProblem wideModel(std::mt19937& rng) {
    constexpr Index kCols = 40;
    constexpr Index kRows = 12;
    std::uniform_int_distribution<int> cost(5, 40);
    std::uniform_int_distribution<int> coefficient(2, 9);
    std::uniform_real_distribution<Real> unit(0.0, 1.0);
    LpProblem lp;
    lp.num_cols = kCols;
    lp.num_rows = kRows;
    for (Index j = 0; j < kCols; ++j) {
        lp.obj.push_back(cost(rng));
    }
    lp.col_lower.assign(kCols, 0.0);
    lp.col_upper.assign(kCols, 1.0);
    lp.col_type.assign(kCols, VarType::Binary);
    std::vector<Triplet> entries;
    for (Index i = 0; i < kRows; ++i) {
        Real sum = 0.0;
        for (Index j = 0; j < kCols; ++j) {
            if (unit(rng) < 0.4) {
                const Real a = coefficient(rng);
                entries.push_back({i, j, a});
                sum += a;
            }
        }
        lp.row_lower.push_back(std::floor(0.4 * sum));
        lp.row_upper.push_back(kInf);
    }
    lp.matrix = SparseMatrix(kRows, kCols, std::move(entries));
    return lp;
}

inline Real objectiveOf(const LpProblem& lp, const std::vector<Real>& x) {
    return std::inner_product(x.begin(), x.end(), lp.obj.begin(), lp.obj_offset);
}

inline bool holds(const LpProblem& lp, const std::vector<Real>& x, Real tol) {
    if (static_cast<Index>(x.size()) != lp.num_cols) {
        return false;
    }
    for (Index j = 0; j < lp.num_cols; ++j) {
        if (x[j] < lp.col_lower[j] - tol || x[j] > lp.col_upper[j] + tol ||
            std::abs(x[j] - std::round(x[j])) > tol) {
            return false;
        }
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        const auto row = lp.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        if (activity < lp.row_lower[i] - tol || activity > lp.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

/// The optimum of a randomModel() by enumeration, in its own sense.
inline std::optional<Real> enumerateOptimum(const LpProblem& lp) {
    std::optional<Real> best;
    std::vector<Real> x(lp.num_cols);
    for (unsigned code = 0; code < (4U << kBinaries); ++code) {
        for (Index j = 0; j < kBinaries; ++j) {
            x[j] = (code >> j) & 1U;
        }
        x[kBinaries] = code >> kBinaries;
        x[kBinaries + 1] = 1.0;
        if (!holds(lp, x, 0.0)) {
            continue;
        }
        const Real objective = objectiveOf(lp, x);
        if (!best || (lp.sense == Sense::Minimize ? objective < *best : objective > *best)) {
            best = objective;
        }
    }
    return best;
}

}  // namespace mipx
