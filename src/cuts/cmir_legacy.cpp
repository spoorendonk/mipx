// The row-based CMIR separator as it was before #739: one row's upper side,
// no division by a delta, and a greedy complementation search. It stays the
// default until the delta search (cmir.cpp, CutFamilyConfig::
// cmir_delta_search) shows a better #705 panel smoke (#739).

#include "mipx/lp_problem.h"
#include "mipx/separators.h"
#include "mir_rounding.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mipx {

namespace {

constexpr Real kIntTol = 1e-6;
constexpr Real kCoeffTol = 1e-10;

/// Apply MIR rounding to a single-row relaxation with complementation choices.
/// Given: sum_j a_j x_j <= b  (all integer vars have 0/1 complementation flag)
/// Complementing variable j means substituting x_j' = u_j - x_j.
/// The MIR inequality is:
///   sum_{j: f_j <= f0} f_j x_j + sum_{j: f_j > f0} (1-f_j)/(1-f0) * a_j_int x_j
///   + sum_{continuous} max(a_j, 0)/f0 x_j + ... <= floor(b)
/// where f0 = b - floor(b), f_j = a_j - floor(a_j).
struct CmirResult {
    std::vector<Index> indices;
    std::vector<Real> values;
    Real rhs = 0.0;
    Real violation = 0.0;
    bool valid = false;
};

CmirResult applyCmir(const std::vector<Index>& row_indices, const std::vector<Real>& row_values,
                     Real row_rhs, const LpProblem& problem, std::span<const Real> primals,
                     const std::vector<bool>& complement) {
    CmirResult result;

    // Build the modified row after complementation.
    // For complemented integer var j: x_j' = u_j - x_j, so a_j x_j = a_j(u_j - x_j') = -a_j x_j' +
    // a_j u_j New coefficient: -a_j, rhs adjusted by -a_j * u_j
    Real mod_rhs = row_rhs;
    std::vector<Index> mod_indices;
    std::vector<Real> mod_values;
    mod_indices.reserve(row_indices.size());
    mod_values.reserve(row_indices.size());

    for (std::size_t k = 0; k < row_indices.size(); ++k) {
        const Index j = row_indices[k];
        Real a = row_values[k];

        if (complement[k] && problem.col_type[j] != VarType::Continuous) {
            const Real ub = problem.col_upper[j];
            if (!std::isfinite(ub)) {
                result.valid = false;
                return result;
            }
            // x_j' = u_j - x_j is nonnegative for x_j <= u_j.
            mod_rhs -= a * ub;
            a = -a;
        } else if (problem.col_lower[j] < -kCoeffTol) {
            // MIR is derived over nonnegative variables; a variable that can go
            // negative invalidates both the integer rounding and the slack
            // argument for the continuous terms.
            result.valid = false;
            return result;
        }

        mod_indices.push_back(j);
        mod_values.push_back(a);
    }

    // Apply MIR rounding.
    const Real f0 = mod_rhs - std::floor(mod_rhs);
    if (f0 < kIntTol || f0 > 1.0 - kIntTol) {
        result.valid = false;
        return result;
    }

    Real cut_rhs = std::floor(mod_rhs);
    std::vector<Real> cut_values(mod_indices.size(), 0.0);

    for (std::size_t k = 0; k < mod_indices.size(); ++k) {
        const Index j = mod_indices[k];
        const Real a = mod_values[k];

        cut_values[k] = mirCoefficient(a, f0, problem.col_type[j] == VarType::Continuous);
    }

    // Undo complementation in the cut coefficients.
    for (std::size_t k = 0; k < mod_indices.size(); ++k) {
        if (complement[k] && problem.col_type[mod_indices[k]] != VarType::Continuous) {
            const Real ub = problem.col_upper[mod_indices[k]];
            cut_rhs -= cut_values[k] * ub;
            cut_values[k] = -cut_values[k];
        }
    }

    // Build sparse cut (drop near-zeros).
    for (std::size_t k = 0; k < mod_indices.size(); ++k) {
        if (std::abs(cut_values[k]) > kCoeffTol) {
            result.indices.push_back(mod_indices[k]);
            result.values.push_back(cut_values[k]);
        }
    }

    if (result.indices.empty()) {
        result.valid = false;
        return result;
    }

    result.rhs = cut_rhs;

    // Compute violation: sum a_j x_j should be <= rhs; violation = lhs - rhs.
    Real lhs = 0.0;
    for (std::size_t k = 0; k < result.indices.size(); ++k) {
        const Index j = result.indices[k];
        if (j >= 0 && j < static_cast<Index>(primals.size())) {
            lhs += result.values[k] * primals[j];
        }
    }
    result.violation = lhs - result.rhs;
    result.valid = true;
    return result;
}

}  // namespace

Int SeparatorManager::separateCmirLegacy(const LpProblem& problem, std::span<const Real> primals,
                                         CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    // The longest integer row a row-based separator takes, as HiGHS's mod-k
    // separator bounds it (maxIntRowLen, HighsModkSeparator.cpp). The greedy
    // complementation below re-derives the row per flip, so it is quadratic in
    // the row: an aggregated knapsack row of 190k binaries (turia, #738) took
    // the whole time limit.
    const Index max_int_row_len = 1000 + static_cast<Index>(0.1 * problem.num_cols);

    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf)
            continue;
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs))
            continue;

        auto row = problem.matrix.row(i);
        if (row.size() < 2)
            continue;

        // Check row has at least one integer variable, and not too many.
        Index num_integer = 0;
        std::vector<Index> row_indices;
        std::vector<Real> row_values;
        row_indices.reserve(static_cast<std::size_t>(row.size()));
        row_values.reserve(static_cast<std::size_t>(row.size()));

        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (std::abs(a) < kCoeffTol)
                continue;
            if (problem.col_type[j] != VarType::Continuous)
                ++num_integer;
            row_indices.push_back(j);
            row_values.push_back(a);
        }
        if (num_integer == 0 || num_integer > max_int_row_len)
            continue;
        ++stats.attempted;

        // Try different complementation patterns.
        // Optimal complementation: complement variable j if x_j > (l_j + u_j)/2.
        // Also try no complementation as a baseline.
        Real best_violation = min_violation_;
        CmirResult best_result;

        auto tryComplementation = [&](const std::vector<bool>& comp) {
            auto res = applyCmir(row_indices, row_values, rhs, problem, primals, comp);
            if (res.valid && res.violation > best_violation) {
                best_violation = res.violation;
                best_result = std::move(res);
            }
        };

        // No complementation.
        std::vector<bool> no_comp(row_indices.size(), false);
        tryComplementation(no_comp);

        // Optimal single-variable complementation: complement vars closer to upper bound.
        std::vector<bool> opt_comp(row_indices.size(), false);
        for (std::size_t k = 0; k < row_indices.size(); ++k) {
            const Index j = row_indices[k];
            if (problem.col_type[j] == VarType::Continuous)
                continue;
            const Real lb = problem.col_lower[j];
            const Real ub = problem.col_upper[j];
            if (!std::isfinite(ub))
                continue;
            const Real mid = 0.5 * (lb + ub);
            if (j < static_cast<Index>(primals.size()) && primals[j] > mid) {
                opt_comp[k] = true;
            }
        }
        tryComplementation(opt_comp);

        // Greedy complementation: for each integer variable, try flipping.
        std::vector<bool> greedy_comp = opt_comp;
        for (std::size_t k = 0; k < row_indices.size() && accepted < max_cuts_per_family_; ++k) {
            const Index j = row_indices[k];
            if (problem.col_type[j] == VarType::Continuous)
                continue;
            if (!std::isfinite(problem.col_upper[j]))
                continue;
            // Each flip re-derives the whole row, so a long row is quadratic:
            // check the deadline per flip too (#336).
            if (pastDeadline())
                break;
            greedy_comp[k] = !greedy_comp[k];
            auto res = applyCmir(row_indices, row_values, rhs, problem, primals, greedy_comp);
            if (res.valid && res.violation > best_violation) {
                best_violation = res.violation;
                best_result = std::move(res);
            } else {
                greedy_comp[k] = !greedy_comp[k];  // Revert.
            }
        }

        if (!best_result.valid)
            continue;

        // Sort indices for the cut.
        std::vector<std::pair<Index, Real>> sorted_cut;
        sorted_cut.reserve(best_result.indices.size());
        for (std::size_t k = 0; k < best_result.indices.size(); ++k) {
            sorted_cut.emplace_back(best_result.indices[k], best_result.values[k]);
        }
        std::sort(sorted_cut.begin(), sorted_cut.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        Cut cut;
        cut.family = CutFamily::Cmir;
        cut.lower = -kInf;
        cut.upper = best_result.rhs;
        for (const auto& [idx, val] : sorted_cut) {
            cut.indices.push_back(idx);
            cut.values.push_back(val);
        }

        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }

    return accepted;
}

}  // namespace mipx
