#include "lp_crossover.h"

#include "mipx/dual_simplex.h"
#include "rank_revealing_lu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mipx {

namespace {

bool isFinite(Real v) {
    return std::isfinite(v);
}

struct PushStep {
    Index blocker = -1;
    Real distance;
};

// Dual then primal pushes follow HiGHS's IPX crossover (highs/ipm/ipx/crossover.cc,
// ERGO-Code/HiGHS, MIT). Here the push starts by clipping the original IPM point
// and costs to complementary boxes. A relative pivot floor accounts for
// tableau scale on the original model, in place of IPX's absolute floor.
// Both pushes limit a move by a box. First allow a small bound violation,
// then prefer the strongest pivot within that interval (Harris ratio test).
// Only `candidates` can block: the others have no entry in the tableau row or
// column. The blocker returned is one of them.
std::optional<PushStep> crossoverPushStep(std::span<const Index> candidates, Real target,
                                          Real pivot_scale, const auto& marginAndPivot) {
    constexpr Real kTolerance = 1e-9;
    const Real min_pivot = 1e-8 * std::max(1.0, pivot_scale);
    Real limit = target;
    for (const Index i : candidates) {
        const auto [margin, pivot] = marginAndPivot(i);
        // A weak coefficient can still restrict motion. Only apply the
        // stability threshold when choosing a pivot.
        if (pivot > 0.0) {
            limit = std::min(limit, (margin + kTolerance) / pivot);
        }
    }
    if (limit >= target) {
        return PushStep{-1, target};
    }
    std::optional<PushStep> step;
    Real strongest = min_pivot;
    for (const Index i : candidates) {
        const auto [margin, pivot] = marginAndPivot(i);
        if (pivot > strongest && margin / pivot <= limit) {
            strongest = pivot;
            step = PushStep{i, margin / pivot};
        }
    }
    return step;
}

}  // namespace

CrossoverBound nearestCrossoverBound(Real value, Real lower, Real upper) {
    if (lower == upper) {
        return {BasisStatus::Fixed, 0.0};
    }
    if (!std::isfinite(lower) && !std::isfinite(upper)) {
        return {BasisStatus::Free, kInf};
    }
    const Real from_lower = value - lower;
    const Real from_upper = upper - value;
    if (from_lower <= from_upper) {
        return {BasisStatus::AtLower, from_lower / std::max(1.0, std::abs(lower))};
    }
    return {BasisStatus::AtUpper, from_upper / std::max(1.0, std::abs(upper))};
}

std::optional<std::vector<BasisStatus>> crossoverBasis(const LpProblem& lp,
                                                       std::span<const Real> primal,
                                                       std::span<const Real> reduced_costs,
                                                       const Deadline& deadline) {
    constexpr Real kBoundTol = 1e-6;
    constexpr Real kDualBoundTol = 1e-3;
    constexpr Real kReducedCostTol = 1e-6;
    const Index n = lp.num_cols;
    const Index m = lp.num_rows;
    std::vector<BasisStatus> basis(static_cast<size_t>(n + m));
    std::vector<Real> activity(static_cast<size_t>(m));
    lp.matrix.multiply(primal, activity);

    // Candidate columns in CSC, with a map back to [A | -I]. Use +1 for
    // logicals here: the pivot rows and column rank are invariant to sign.
    std::vector<Index> starts{0}, rows, vars;
    std::vector<Real> values;
    const auto finishColumn = [&](Index var) {
        vars.push_back(var);
        starts.push_back(static_cast<Index>(rows.size()));
    };
    for (Index i = 0; i < m; ++i) {
        if (i % 256 == 0 && deadline.passed()) {
            return std::nullopt;
        }
        const auto bound = nearestCrossoverBound(activity[i], lp.row_lower[i], lp.row_upper[i]);
        basis[n + i] = bound.status;
        // Slack on an inactive row should stay basic. Unit pivots reserve
        // those rows before elimination of the structural columns.
        if (bound.distance > kBoundTol) {
            rows.push_back(i);
            values.push_back(1.0);
            finishColumn(n + i);
        }
    }
    for (Index j = 0; j < n; ++j) {
        if (deadline.passed()) {
            return std::nullopt;
        }
        const auto bound = nearestCrossoverBound(primal[j], lp.col_lower[j], lp.col_upper[j]);
        basis[j] = bound.status;
        // A positive IPM gap can leave bound-active columns slightly in the
        // interior. For a one-sided column, the reduced cost is its bound
        // multiplier (up to sign). Measure it against the column's cost
        // so a small relative dual residual does not drive this screen.
        const bool one_sided = std::isfinite(lp.col_lower[j]) != std::isfinite(lp.col_upper[j]);
        const bool dual_at_bound =
            one_sided && bound.distance <= kDualBoundTol &&
            std::abs(reduced_costs[j]) > kReducedCostTol * std::max(1.0, std::abs(lp.obj[j]));
        if (bound.distance <= kBoundTol || dual_at_bound) {
            continue;
        }
        const auto col = lp.matrix.col(j);
        // Raw CSR can contain repeated entries or zeros. The CSC view
        // groups each row's entries, so sum them as the simplex does.
        for (Index k = 0; k < col.size();) {
            const Index row = col.indices[k];
            Real value = 0.0;
            do {
                value += col.values[k++];
            } while (k < col.size() && col.indices[k] == row);
            if (value != 0.0) {
                rows.push_back(row);
                values.push_back(value);
            }
        }
        finishColumn(j);
    }

    if (deadline.passed()) {
        return std::nullopt;
    }
    RankRevealingLU rank;
    rank.setup(m, starts, rows, values);
    if (rank.build(deadline) == RankRevealingLU::kBuildKernelReturnTimeout) {
        return std::nullopt;
    }
    const auto rejected = rank.colWithNoPivot();
    auto next_rejected = rejected.begin();
    for (Index j = 0; j < static_cast<Index>(vars.size()); ++j) {
        if (next_rejected != rejected.end() && *next_rejected == j) {
            ++next_rejected;
        } else {
            basis[vars[j]] = BasisStatus::Basic;
        }
    }
    // The pivoted columns are independent on the pivot rows. The logical
    // of each unmatched real row completes that submatrix to a square basis.
    for (Index i : rank.rowWithNoPivot()) {
        if (i < m) {
            basis[n + i] = BasisStatus::Basic;
        }
    }
    return basis;
}

std::optional<std::vector<BasisStatus>> pushCrossoverBasis(
    const LpProblem& lp, const SparseMatrix& matrix, std::span<const Real> primal,
    std::span<const Real> row_prices, std::vector<BasisStatus> basis, const Deadline& deadline,
    CrossoverPushStats& stats) {
    const Index m = lp.num_rows;
    const Index n = lp.num_cols;
    const Index total = n + m;
    if (m == 0 || std::ssize(row_prices) != m || deadline.passed()) {
        return std::nullopt;
    }
    std::vector<Real> lower = lp.col_lower;
    std::vector<Real> upper = lp.col_upper;
    lower.insert(lower.end(), lp.row_lower.begin(), lp.row_lower.end());
    upper.insert(upper.end(), lp.row_upper.begin(), lp.row_upper.end());
    std::vector<Real> values(static_cast<size_t>(total));
    std::ranges::copy(primal, values.begin());
    lp.matrix.multiply(primal, std::span<Real>(values).subspan(n));

    // On [A | -I], the logical's reduced cost is its row price. Work in
    // minimization signs for both kinds of column.
    const Real sense = lp.sense == Sense::Minimize ? 1.0 : -1.0;
    std::vector<Real> reduced(static_cast<size_t>(total));
    matrix.multiplyTranspose(row_prices, reduced);
    std::vector<Real> dual_lower(static_cast<size_t>(total));
    std::vector<Real> dual_upper(static_cast<size_t>(total));
    std::vector<Index> basic;
    basic.reserve(m);
    std::vector<std::pair<Real, Index>> dual_pushes;
    constexpr Real kSnapTolerance = 1e-8;
    for (Index j = 0; j < total; ++j) {
        if (lower[j] > upper[j] || !isFinite(values[j]) || !isFinite(reduced[j])) {
            return std::nullopt;
        }
        values[j] = std::clamp(values[j], lower[j], upper[j]);
        const auto bound = nearestCrossoverBound(values[j], lower[j], upper[j]);
        if (bound.distance <= kSnapTolerance) {
            values[j] = bound.status == BasisStatus::AtUpper ? upper[j] : lower[j];
        }
        dual_lower[j] = values[j] == upper[j] ? -kInf : 0.0;
        dual_upper[j] = values[j] == lower[j] ? kInf : 0.0;
        const Real cost = j < n ? lp.obj[j] : 0.0;
        // Clipping an approximate IPM point to the complementary box can
        // change the implied objective. Cleanup will use the original one.
        reduced[j] = std::clamp(sense * (cost - reduced[j]), dual_lower[j], dual_upper[j]);
        if (basis[j] == BasisStatus::Basic) {
            if (reduced[j] != 0.0) {
                dual_pushes.emplace_back(-std::abs(reduced[j]), static_cast<Index>(basic.size()));
            }
            basic.push_back(j);
        }
    }
    std::ranges::sort(dual_pushes);
    // The tableau row and column of a push, and the solves behind them, go by
    // nonzero pattern: each vector is zero off its pattern, so a push costs the
    // entries it touches rather than the rows and columns of the LP (#1029).
    std::vector<Real> work(static_cast<size_t>(m));
    std::vector<Index> work_pattern;
    const auto clear = [](std::vector<Real>& dense, std::vector<Index>& pattern) {
        for (const Index i : pattern) {
            dense[i] = 0.0;
        }
        pattern.clear();
    };
    const auto largest = [](const std::vector<Real>& dense, std::span<const Index> pattern) {
        Real norm = 0.0;
        for (const Index i : pattern) {
            norm = std::max(norm, std::abs(dense[i]));
        }
        return norm;
    };
    const auto equationsHold = [&] {
        for (Index i = 0; i < m; ++i) {
            const auto row = lp.matrix.row(i);
            Real activity = 0.0;
            Real magnitude = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                const Real term = row.values[k] * values[row.indices[k]];
                activity += term;
                magnitude += std::abs(term);
            }
            const Real residual = activity - values[n + i];
            if (!isFinite(residual) || std::abs(residual) > 1e-6 * std::max(1.0, magnitude)) {
                return false;
            }
        }
        return true;
    };
    if (!equationsHold()) {
        return std::nullopt;
    }
    SparseLU lu;
    lu.setLowFillPivotSearch(true);
    lu.setMaxUpdates(300);
    // The product form's etas hold the whole column of each pivot, and over
    // the many pivots of a large LP they fill the solves (#1029).
    lu.setForrestTomlin(true);
    const auto factor = [&] {
        if (!lu.factorizeUntil(matrix, basic, deadline)) {
            return false;
        }
        ++stats.lu_factors;
        return true;
    };
    // Retry selection on fresh factors before changing the point or basis.
    const auto stableMove = [&](const auto& choose) -> std::optional<PushStep> {
        if (auto move = choose()) {
            return move;
        }
        return lu.numUpdates() > 0 && factor() ? choose() : std::nullopt;
    };
    const auto pivotsAgree = [](Real ftran, Real btran) {
        return isFinite(btran) && std::abs(ftran - btran) <= 1e-6 * std::abs(btran) + 1e-12;
    };
    std::vector<Real> tableau(static_cast<size_t>(total));
    std::vector<Index> tableau_pattern;
    std::vector<std::uint8_t> in_tableau(static_cast<size_t>(total));
    // The tableau row of the basis position that `work` holds the BTRAN of.
    const auto tableauRow = [&] {
        for (const Index j : tableau_pattern) {
            in_tableau[j] = 0;
        }
        clear(tableau, tableau_pattern);
        for (const Index i : work_pattern) {
            const Real price = work[i];
            if (price == 0.0) {
                continue;
            }
            const auto row = matrix.row(i);
            for (Index k = 0; k < row.size(); ++k) {
                const Index j = row.indices[k];
                if (in_tableau[j] == 0) {
                    in_tableau[j] = 1;
                    tableau_pattern.push_back(j);
                }
                tableau[j] += row.values[k] * price;
            }
        }
    };
    const auto transform = [&](Index j) {
        clear(work, work_pattern);
        const auto col = matrix.col(j);
        for (Index k = 0; k < col.size(); ++k) {
            work[col.indices[k]] += col.values[k];
            work_pattern.push_back(col.indices[k]);
        }
        lu.ftranSparse(work, work_pattern, SparseLU::Spike::Keep);
    };
    const auto exchange = [&](Index pos, Index entering) {
        if (!isFinite(work[pos]) || work[pos] == 0.0 || deadline.passed()) {
            return false;
        }
        lu.updateFromFtranColumn(pos, work, work_pattern, SparseLU::Spike::Keep);
        basis[basic[pos]] = BasisStatus::Free;
        basis[entering] = BasisStatus::Basic;
        basic[pos] = entering;
        return !lu.needsRefactorization() || factor();
    };

    std::vector<std::pair<Real, Index>> primal_pushes;
    try {
        if (std::ssize(basic) != m || !factor()) {
            return std::nullopt;
        }
        // A dual push zeros a basic reduced cost or exchanges that basic
        // column for the nonbasic column whose complementary bound blocks it.
        for (const auto& [weight, pos] : dual_pushes) {
            if (deadline.passed()) {
                return std::nullopt;
            }
            const Index leaving = basic[pos];
            const Real target = reduced[leaving];
            if (target == 0.0) {
                continue;
            }
            ++stats.dual_pushes;
            const Real direction = std::copysign(1.0, target);
            const auto move = stableMove([&]() -> std::optional<PushStep> {
                clear(work, work_pattern);
                work[pos] = 1.0;
                work_pattern.push_back(pos);
                lu.btranSparse(work, work_pattern);
                tableauRow();
                const auto choice = crossoverPushStep(
                    tableau_pattern, std::abs(target), largest(tableau, tableau_pattern),
                    [&](Index j) {
                        const Real slope = -direction * tableau[j];
                        const Real margin =
                            slope < 0.0 ? reduced[j] - dual_lower[j] : dual_upper[j] - reduced[j];
                        const Real pivot = basis[j] == BasisStatus::Basic ? 0.0 : std::abs(slope);
                        return std::pair{margin, pivot};
                    });
                if (choice && choice->blocker >= 0) {
                    transform(choice->blocker);
                    if (!pivotsAgree(work[pos], tableau[choice->blocker])) {
                        return std::nullopt;
                    }
                }
                return choice;
            });
            if (!move) {
                return std::nullopt;
            }
            const Real step = direction * move->distance;
            for (const Index j : tableau_pattern) {
                if (basis[j] != BasisStatus::Basic) {
                    reduced[j] =
                        std::clamp(reduced[j] - step * tableau[j], dual_lower[j], dual_upper[j]);
                }
            }
            reduced[leaving] -= step;
            if (move->blocker >= 0) {
                reduced[move->blocker] = 0.0;
                if (!exchange(pos, move->blocker)) {
                    return std::nullopt;
                }
                ++stats.dual_push_pivots;
            }
        }

        // Basic reduced costs are now zero. Move each interior nonbasic
        // value to a bound (or zero for a free column), pivoting if blocked.
        for (Index j = 0; j < total; ++j) {
            if (basis[j] != BasisStatus::Basic && values[j] != lower[j] && values[j] != upper[j]) {
                const auto bound = nearestCrossoverBound(values[j], lower[j], upper[j]);
                primal_pushes.emplace_back(-bound.distance, j);
            }
        }
        std::ranges::sort(primal_pushes);
        std::vector<Real> btran_work(static_cast<size_t>(m));
        std::vector<Index> btran_pattern;
        for (const auto& [weight, entering] : primal_pushes) {
            if (deadline.passed()) {
                return std::nullopt;
            }
            const auto bound =
                nearestCrossoverBound(values[entering], lower[entering], upper[entering]);
            Real goal = 0.0;
            if (bound.status == BasisStatus::AtLower) {
                goal = lower[entering];
            } else if (bound.status == BasisStatus::AtUpper) {
                goal = upper[entering];
            }
            const Real target = goal - values[entering];
            if (target == 0.0) {
                continue;
            }
            ++stats.primal_pushes;
            const Real direction = std::copysign(1.0, target);
            const auto move = stableMove([&]() -> std::optional<PushStep> {
                transform(entering);
                const auto choice = crossoverPushStep(
                    work_pattern, std::abs(target), largest(work, work_pattern), [&](Index pos) {
                        const Index j = basic[pos];
                        const Real slope = -direction * work[pos];
                        const Real margin =
                            slope < 0.0 ? values[j] - lower[j] : upper[j] - values[j];
                        return std::pair{margin, std::abs(slope)};
                    });
                if (choice && choice->blocker >= 0) {
                    clear(btran_work, btran_pattern);
                    btran_work[choice->blocker] = 1.0;
                    btran_pattern.push_back(choice->blocker);
                    lu.btranSparse(btran_work, btran_pattern);
                    const auto col = matrix.col(entering);
                    Real pivot = 0.0;
                    for (Index k = 0; k < col.size(); ++k) {
                        pivot += col.values[k] * btran_work[col.indices[k]];
                    }
                    if (!pivotsAgree(work[choice->blocker], pivot)) {
                        return std::nullopt;
                    }
                }
                return choice;
            });
            if (!move) {
                return std::nullopt;
            }
            const Real step = direction * move->distance;
            for (const Index pos : work_pattern) {
                const Index j = basic[pos];
                values[j] = std::clamp(values[j] - step * work[pos], lower[j], upper[j]);
            }
            if (move->blocker < 0) {
                values[entering] = goal;
                continue;
            }
            const Index leaving = basic[move->blocker];
            values[leaving] =
                direction * work[move->blocker] > 0.0 ? lower[leaving] : upper[leaving];
            values[entering] =
                std::clamp(values[entering] + step, lower[entering], upper[entering]);
            if (!exchange(move->blocker, entering)) {
                return std::nullopt;
            }
            ++stats.primal_push_pivots;
        }
    } catch (const std::runtime_error&) {
        // Let simplex handle the original rank-screened basis if a push
        // factor becomes singular.
        return std::nullopt;
    }
    if (!equationsHold()) {
        return std::nullopt;
    }
    for (Index j = 0; j < total; ++j) {
        if (basis[j] != BasisStatus::Basic) {
            basis[j] = nearestCrossoverBound(values[j], lower[j], upper[j]).status;
        }
    }
    return basis;
}

DualSimplexOptions crossoverCleanupOptions(bool mip) {
    DualSimplexOptions options = mip ? DualSimplexOptions::mip() : DualSimplexOptions{};
    if (mip) {
        options.final_dual_tolerance = 0.0;  // as MipSolver's own LPs
    }
    // The warm box pass, on by default since #774, was measured on LP
    // sequences, not on a crossover basis: the clean-up keeps its warm path.
    // Likewise power-of-two Ruiz scaling, the default since #786, measured on
    // dual simplex solves only: the clean-up keeps Auto, unrounded. And the
    // final primal tolerance (#695): an Infeasible of it on a presolved LP is
    // for the caller to check, which a barrier's caller is not told of. The
    // refactor window is the 300 updates without the work trigger: the longer
    // one of #839 pivots a different path from a crossover basis, which cost
    // 11% over a Netlib panel (d6cube 3329 -> 9479 iterations).
    options.warm_box_phase1 = false;
    options.scaling_strategy = ScalingStrategy::Auto;
    options.scaling_round_pow2 = false;
    options.final_primal_tolerance = 0.0;
    options.lu_work_refactor_ratio = 0.0;
    return options;
}

LpResult solveCrossoverBasis(DualSimplexSolver& simplex, std::span<const BasisStatus> basis) {
    simplex.setBasis(basis);
    return simplex.solve();
}

}  // namespace mipx
