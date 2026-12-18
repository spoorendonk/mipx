// Implied-bound cuts from probing, as HiGHS's separateImpliedBounds
// (HighsImplications.cpp, HiGHS 1.16.1; #754). Each fractional binary not
// probed before is fixed to 1, then to 0, and propagated; every bound this
// forces on a non-binary column is kept as an implication (b = v => lb <= x <=
// ub). Each call then turns the implications of the point's fractional
// binaries into two-column cuts, every violated one, with no per-family cap.
//
// Deviations from HiGHS, all on the side of fewer implications:
// - Propagation runs over the model rows of the LpProblem passed in, from a
//   domain propagated once to a fixpoint (HiGHS's global domain also carries
//   the cut pools, the clique table and the objective).
// - A probe that propagates to infeasibility stores nothing for that value
//   (nor probes 0 after an infeasible 1) and marks the column probed; HiGHS
//   fixes the column globally, which a separator cannot.
// - runProbing's side effects (substitutions, global bound tightening,
//   cliques and variable bounds) are not reproduced.
// - A cut that would need an infinite global bound is skipped.
// With the clique search on (#903) the probing is HiGHS's runProbing instead,
// clique table and all (probeWithCliques), and only the last deviation is left.

#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "mipx/separators.h"

#include <cmath>
#include <vector>

namespace mipx {

namespace {

// HiGHS's mipdata feastol: the fractionality of a candidate, the margin an
// implication must beat a global bound by, and the violation a cut must have.
constexpr Real kFeasTol = 1e-6;

bool isIntegerColumn(const LpProblem& problem, Index j) {
    return problem.col_type[j] != VarType::Continuous;
}

}  // namespace

Int SeparatorManager::separateImpliedBoundProbing(const LpProblem& problem,
                                                  std::span<const Real> primals, CutPool& pool,
                                                  CutFamilyStats& stats) {
    const Index n = problem.num_cols;
    if (static_cast<Index>(probed_.size()) != n) {
        probed_.assign(n, 0);
        probing_implications_.assign(2 * static_cast<std::size_t>(n), {});
    }

    // The global domain: the problem's bounds propagated to a fixpoint.
    DomainPropagator domain;
    std::vector<Real> lower;
    std::vector<Real> upper;
    if (config_.clique_search) {
        if (!probeWithCliques(problem, primals)) {
            return 0;
        }
        copyCliqueSearchBounds(lower, upper);
    } else {
        domain.load(problem);
        if (!domain.propagate()) {
            return 0;
        }
        lower.resize(n);
        upper.resize(n);
        for (Index j = 0; j < n; ++j) {
            lower[j] = domain.getLower(j);
            upper[j] = domain.getUpper(j);
        }
    }
    auto isBinary = [&](Index j) {
        return isIntegerColumn(problem, j) && lower[j] == 0.0 && upper[j] == 1.0;
    };

    std::vector<Index> candidates;
    for (Index j = 0; j < n && j < static_cast<Index>(primals.size()); ++j) {
        if (isIntegerColumn(problem, j) &&
            std::abs(primals[j] - std::round(primals[j])) > kFeasTol) {
            candidates.push_back(j);
        }
    }

    // Probe the candidates not probed before: 1 first, then 0, as runProbing.
    std::vector<Index> tightened;
    for (const Index col : candidates) {
        if (config_.clique_search || !isBinary(col) || probed_[col] != 0) {
            continue;
        }
        if (pastDeadline()) {
            break;
        }
        probed_[col] = 1;
        for (const int value : {1, 0}) {
            domain.pushCheckpoint();
            const Real bound = value;
            domain.setBound(col, bound, bound);
            const bool feasible = domain.propagate();
            if (feasible) {
                domain.collectTightenedColumns(tightened);
                auto& implications =
                    probing_implications_[2 * static_cast<std::size_t>(col) + value];
                for (const Index j : tightened) {
                    if (j == col || isBinary(j)) {
                        continue;
                    }
                    const Real lb = domain.getLower(j);
                    const Real ub = domain.getUpper(j);
                    if (lb > lower[j] || ub < upper[j]) {
                        implications.push_back(
                            {j, lb > lower[j] ? lb : -kInf, ub < upper[j] ? ub : kInf});
                    }
                }
            }
            domain.popCheckpoint();
            if (!feasible) {
                break;
            }
        }
    }

    // HiGHS's cut loop: per fractional binary, per value, per implication.
    Int accepted = 0;
    auto tryAddCut = [&](Index impl_col, Real impl_coef, Index bin_col, Real bin_coef, Real rhs) {
        ++stats.attempted;
        if (!std::isfinite(bin_coef) || !std::isfinite(rhs)) {
            return;
        }
        const Real violation = impl_coef * primals[impl_col] + bin_coef * primals[bin_col] - rhs;
        if (violation <= kFeasTol) {
            return;
        }
        Cut cut;
        cut.family = CutFamily::ImpliedBound;
        cut.lower = -kInf;
        cut.upper = rhs;
        if (impl_col < bin_col) {
            cut.indices = {impl_col, bin_col};
            cut.values = {impl_coef, bin_coef};
        } else {
            cut.indices = {bin_col, impl_col};
            cut.values = {bin_coef, impl_coef};
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    };
    for (const Index col : candidates) {
        if (!isBinary(col)) {
            continue;
        }
        if (pastDeadline()) {
            break;
        }
        for (const int value : {0, 1}) {
            for (const ProbingImplication& implic :
                 probing_implications_[2 * static_cast<std::size_t>(col) + value]) {
                const Index j = implic.col;
                if (j >= static_cast<Index>(primals.size())) {
                    continue;
                }
                if (value == 1) {
                    // b = 1 => x <= u':  x + (U - u') b <= U.
                    if (implic.upper + kFeasTol < upper[j]) {
                        tryAddCut(j, 1.0, col, upper[j] - implic.upper, upper[j]);
                    }
                    // b = 1 => x >= l':  -x + (l' - L) b <= -L.
                    if (implic.lower - kFeasTol > lower[j]) {
                        tryAddCut(j, -1.0, col, implic.lower - lower[j], -lower[j]);
                    }
                } else {
                    // b = 0 => x <= u':  x + (u' - U) b <= u'.
                    if (implic.upper + kFeasTol < upper[j]) {
                        tryAddCut(j, 1.0, col, implic.upper - upper[j], implic.upper);
                    }
                    // b = 0 => x >= l':  -x + (L - l') b <= -l'.
                    if (implic.lower - kFeasTol > lower[j]) {
                        tryAddCut(j, -1.0, col, lower[j] - implic.lower, -implic.lower);
                    }
                }
            }
        }
    }
    return accepted;
}

}  // namespace mipx
