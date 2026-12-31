#include "mipx/separators.h"

#include "../mip/implied_integers.h"
#include "mipx/clique_table.h"
#include "mipx/cut_strengthening.h"
#include "mipx/solve_clock.h"
#include "mipx/variable_bounds.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

namespace mipx {

namespace {

Real computeEfficacy(const Cut& cut, std::span<const Real> primals) {
    Real norm_sq = 0.0;
    for (Real v : cut.values) {
        norm_sq += v * v;
    }
    return cutViolation(cut, primals) / std::sqrt(norm_sq);
}

// Column j's value at the point, 0 past its end, as cutLhs reads it.
Real primalAt(std::span<const Real> primals, Index j) {
    return j >= 0 && j < static_cast<Index>(primals.size()) ? primals[j] : 0.0;
}

}  // namespace

SeparatorManager::Strengthening SeparatorManager::maybeStrengthen(
    Cut& cut, std::span<const Real> primals) const {
    if (!strengthen_cuts_ || problem_ == nullptr) {
        return {};
    }
    Cut strengthened = cut;
    const Int changed = strengthenCut(strengthened, *problem_);
    // A coefficient driven near zero can fail the dynamic-range screen; the
    // unstrengthened cut is still valid, so keep it rather than lose the cut.
    if (changed == 0 || !isNumericallySafeCut(strengthened)) {
        return {};
    }
    const Real gain = computeEfficacy(strengthened, primals) - computeEfficacy(cut, primals);
    cut = std::move(strengthened);
    return {changed, gain};
}

void SeparatorManager::Strengthening::record(CutFamilyStats& stats) const {
    if (coefs > 0) {
        ++stats.strengthened;
        stats.strengthened_coefs += coefs;
        stats.strengthen_efficacy_gain += efficacy_gain;
    }
}

bool SeparatorManager::addViolatedCut(Cut cut, std::span<const Real> primals, CutPool& pool,
                                      CutFamilyStats& stats) const {
    addSaturated(stats.generated, 1);
    if (!isNumericallySafeCut(cut)) {
        return false;
    }
    // Before the violation threshold: strengthening only raises violation.
    const Strengthening strengthening = maybeStrengthen(cut, primals);

    const Real violation = cutViolation(cut, primals);
    if (violation < min_violation_) {
        return false;
    }

    Real norm_sq = 0.0;
    for (Real v : cut.values) {
        norm_sq += v * v;
    }
    cut.efficacy = violation / std::sqrt(norm_sq);
    if (!std::isfinite(cut.efficacy) || cut.efficacy <= 0.0) {
        return false;
    }

    const Real efficacy = cut.efficacy;
    if (!pool.addCut(std::move(cut))) {
        return false;
    }
    ++stats.accepted;
    stats.efficacy_sum += efficacy;
    strengthening.record(stats);
    return true;
}

bool SeparatorManager::isEnabled(CutFamily family) const {
    switch (family) {
        case CutFamily::Gomory:
            return config_.gomory;
        case CutFamily::Mir:
            return config_.mir;
        case CutFamily::Cover:
            return config_.cover;
        case CutFamily::ImpliedBound:
            return config_.implied_bound;
        case CutFamily::Clique:
            return config_.clique;
        case CutFamily::ZeroHalf:
            return config_.zero_half;
        case CutFamily::Mixing:
            return config_.mixing;
        case CutFamily::Cmir:
            return config_.cmir;
        case CutFamily::StrongCg:
            return config_.strong_cg;
        case CutFamily::LiftedCover:
            return config_.lifted_cover;
        case CutFamily::ModK:
            return config_.mod_k;
        case CutFamily::IntersectionCut:
            return config_.intersection_cut;
        case CutFamily::MultiRow:
            return config_.multi_row;
        case CutFamily::FlowCover:
            return config_.flow_cover;
        case CutFamily::Aggregate:
            return config_.aggregate;
        case CutFamily::Path:
            return config_.path;
        case CutFamily::Tableau:
            return config_.tableau;
        case CutFamily::Unknown:
        case CutFamily::Count:
        default:
            return false;
    }
}

Int SeparatorManager::separate(DualSimplexSolver& lp, const LpProblem& model,
                               std::span<const Real> primals, CutPool& pool,
                               CutSeparationStats& stats, std::span<const Real> guide) {
    // A copy on each call, as the bounds can have changed since the last one.
    std::optional<LpProblem> typed;
    if (!implied_integers_.empty()) {
        typed = withIntegerColumns(model, implied_integers_);
    }
    const LpProblem& problem = typed ? *typed : model;
    problem_ = &problem;
    cliques_probed_ = false;
    Int total_added = 0;
    const auto model_point = guide.empty() ? primals : guide;

    auto runFamily = [&](CutFamily family, auto&& fn) {
        if (!isEnabled(family) || pastDeadline()) {
            return;
        }
        auto t0 = SolveClock::now();
        const std::uint64_t work_before = work_ + pool.scanWork();
        total_added += fn(stats.at(family));
        // Every family reads the model's rows about once.
        stats.at(family).work += work_ + pool.scanWork() - work_before +
                                 static_cast<std::uint64_t>(problem.matrix.numNonzeros());
        stats.at(family).time_seconds +=
            std::chrono::duration<double>(SolveClock::now() - t0).count();
    };

    runFamily(CutFamily::Gomory,
              [&](CutFamilyStats& s) { return separateGomory(lp, problem, primals, pool, s); });
    runFamily(CutFamily::Mir,
              [&](CutFamilyStats& s) { return separateMir(problem, model_point, pool, s); });
    runFamily(CutFamily::Cover,
              [&](CutFamilyStats& s) { return separateCover(problem, model_point, pool, s); });
    runFamily(CutFamily::ImpliedBound, [&](CutFamilyStats& s) {
        return config_.implied_bound_probing
                   ? separateImpliedBoundProbing(problem, model_point, pool, s)
                   : separateImpliedBound(problem, model_point, pool, s);
    });
    runFamily(CutFamily::Clique, [&](CutFamilyStats& s) {
        return config_.clique_search ? separateCliqueSearch(problem, model_point, pool, s)
                                     : separateClique(problem, model_point, pool, s);
    });
    runFamily(CutFamily::ZeroHalf,
              [&](CutFamilyStats& s) { return separateZeroHalf(problem, model_point, pool, s); });
    runFamily(CutFamily::Mixing,
              [&](CutFamilyStats& s) { return separateMixing(problem, model_point, pool, s); });
    runFamily(CutFamily::Cmir,
              [&](CutFamilyStats& s) { return separateCmir(lp, problem, primals, pool, s); });
    runFamily(CutFamily::StrongCg,
              [&](CutFamilyStats& s) { return separateStrongCg(lp, problem, primals, pool, s); });
    runFamily(CutFamily::LiftedCover, [&](CutFamilyStats& s) {
        return separateLiftedCover(problem, model_point, pool, s);
    });
    runFamily(CutFamily::ModK, [&](CutFamilyStats& s) {
        return config_.mod_k_aggregation ? separateModKAggregation(lp, problem, primals, pool, s)
                                         : separateModK(problem, model_point, pool, s);
    });
    runFamily(CutFamily::IntersectionCut, [&](CutFamilyStats& s) {
        return separateIntersectionCut(lp, problem, primals, pool, s);
    });
    runFamily(CutFamily::MultiRow,
              [&](CutFamilyStats& s) { return separateMultiRow(lp, problem, primals, pool, s); });
    runFamily(CutFamily::FlowCover,
              [&](CutFamilyStats& s) { return separateFlowCover(problem, model_point, pool, s); });
    runFamily(CutFamily::Aggregate,
              [&](CutFamilyStats& s) { return separateAggregates(problem, primals, pool, s); });
    runFamily(CutFamily::Path,
              [&](CutFamilyStats& s) { return separatePath(lp, problem, primals, pool, s); });
    runFamily(CutFamily::Tableau,
              [&](CutFamilyStats& s) { return separateTableau(lp, problem, primals, pool, s); });

    problem_ = nullptr;
    return total_added;
}

Int SeparatorManager::separateGomory(DualSimplexSolver& lp, const LpProblem& problem,
                                     std::span<const Real> primals, CutPool& pool,
                                     CutFamilyStats& stats) {
    gomory_.setMaxCuts(max_cuts_per_family_);
    gomory_.setMinViolation(min_violation_);
    gomory_.setGlobalRowCount(global_row_count_);
    // Same meaning as the families that go through addViolatedCut: attempted
    // counts the rows tried, generated the cuts built and offered onward, and
    // generated - accepted the ones the screen, the violation threshold or the
    // pool turned away.
    const GomoryStats& gs = gomory_.stats();
    if (!strengthen_cuts_) {
        const Int accepted = gomory_.separate(lp, problem, primals, pool);
        work_ += gs.work;
        stats.attempted += gs.candidate_rows;
        addSaturated(stats.generated, gs.cuts_built);
        stats.accepted += gs.accepted;
        stats.efficacy_sum += gs.efficacy_sum;
        return accepted;
    }

    // GomorySeparator pools its own cuts, so to strengthen them it separates
    // into a scratch pool whose cuts are strengthened and re-offered here.
    // The scratch pool starts empty, so Gomory fills its budget there with
    // cuts the real pool may still reject as parallel to earlier rounds'; on,
    // fewer Gomory cuts can land than off, and GomoryStats describe the
    // scratch pool.
    CutPool scratch;
    gomory_.separate(lp, problem, primals, scratch);
    work_ += gs.work + scratch.scanWork();
    stats.attempted += gs.candidate_rows;
    addSaturated(stats.generated, gs.cuts_built);
    Int accepted = 0;
    for (Index k = 0; k < scratch.size(); ++k) {
        Cut cut = scratch[k];
        const Strengthening strengthening = maybeStrengthen(cut, primals);
        cut.efficacy = computeEfficacy(cut, primals);
        const Real efficacy = cut.efficacy;
        if (pool.addCut(std::move(cut))) {
            ++accepted;
            ++stats.accepted;
            stats.efficacy_sum += efficacy;
            strengthening.record(stats);
        }
    }
    return accepted;
}

Int SeparatorManager::separateMir(const LpProblem& problem, std::span<const Real> primals,
                                  CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs)) {
            continue;
        }
        ++stats.attempted;

        auto row = problem.matrix.row(i);
        Cut cut;
        cut.family = CutFamily::Mir;
        cut.lower = -kInf;
        cut.upper = std::floor(rhs + 1e-9);
        bool changed = (cut.upper + 1e-9 < rhs);
        bool valid = true;
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (a < 0.0 || problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
            if (problem.col_type[j] == VarType::Continuous) {
                continue;
            }
            // Plain floor, with no snapping tolerance. Chvatal-Gomory
            // rounding is a relaxation only while floor(t*a_j) <= t*a_j: the
            // rounded term must not exceed the original, or the left-hand side
            // is strengthened and flooring the right-hand side is no longer
            // justified. Adding a tolerance before the floor rounds a
            // coefficient just below an integer *up*, which strengthens that
            // term by up to the tolerance times the column's upper bound and
            // can cut off integer-feasible points.
            const Real rounded = std::floor(a);
            if (rounded <= 0.0) {
                continue;
            }
            if (rounded + 1e-9 < a) {
                changed = true;
            }
            cut.indices.push_back(j);
            cut.values.push_back(rounded);
        }
        if (!valid || !changed || cut.indices.empty()) {
            continue;
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

Int SeparatorManager::separateCover(const LpProblem& problem, std::span<const Real> primals,
                                    CutPool& pool, CutFamilyStats& stats) {
    struct Item {
        Index var;
        Real coeff;
    };

    Int accepted = 0;
    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs)) {
            continue;
        }
        ++stats.attempted;

        auto row = problem.matrix.row(i);
        std::vector<Item> items;
        items.reserve(static_cast<std::size_t>(row.size()));
        bool valid = true;
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (a < 0.0 || problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
            if (isBinaryColumn(problem, j) && a > 1e-9) {
                items.push_back({j, a});
            }
        }
        if (!valid || items.size() < 2) {
            continue;
        }

        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.coeff != b.coeff) {
                return a.coeff > b.coeff;
            }
            return a.var < b.var;
        });

        std::vector<Item> cover;
        cover.reserve(items.size());
        Real sum = 0.0;
        for (const auto& item : items) {
            cover.push_back(item);
            sum += item.coeff;
            if (sum > rhs + 1e-9) {
                break;
            }
        }
        if (sum <= rhs + 1e-9) {
            continue;
        }

        while (cover.size() > 1) {
            auto min_it =
                std::min_element(cover.begin(), cover.end(),
                                 [](const Item& a, const Item& b) { return a.coeff < b.coeff; });
            if (sum - min_it->coeff > rhs + 1e-9) {
                sum -= min_it->coeff;
                cover.erase(min_it);
            } else {
                break;
            }
        }

        Cut cut;
        cut.family = CutFamily::Cover;
        cut.lower = -kInf;
        cut.upper = static_cast<Real>(cover.size()) - 1.0;
        for (const auto& item : cover) {
            cut.indices.push_back(item.var);
            cut.values.push_back(1.0);
        }
        std::sort(cut.indices.begin(), cut.indices.end());
        std::vector<Real> sorted_vals;
        sorted_vals.reserve(cut.values.size());
        for (Index idx : cut.indices) {
            for (const auto& item : cover) {
                if (item.var == idx) {
                    sorted_vals.push_back(1.0);
                    break;
                }
            }
        }
        cut.values = std::move(sorted_vals);
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

Int SeparatorManager::separateImpliedBound(const LpProblem& problem, std::span<const Real> primals,
                                           CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs) || rhs <= 0.0) {
            continue;
        }

        auto row = problem.matrix.row(i);
        bool nonnegative = true;
        Real minimum = 0.0;
        for (Index p = 0; p < row.size(); ++p) {
            const Real lb = problem.col_lower[row.indices[p]];
            if (row.values[p] < 0.0 || lb < (implied_bound_domain_feedback_ ? 0.0 : -1e-12)) {
                nonnegative = false;
                break;
            }
            if (implied_bound_domain_feedback_) {
                minimum += row.values[p] * lb;
            }
        }
        if (!nonnegative || !std::isfinite(minimum)) {
            continue;
        }
        // Account for rounding in the activity sum and in removing the two
        // columns. Keep a conservative upper side when the residual is small.
        const Real slack = std::numeric_limits<Real>::epsilon() * (4.0 * row.size() + 8.0) *
                           std::max(rhs, minimum);

        for (Index px = 0; px < row.size() && accepted < max_cuts_per_family_; ++px) {
            const Index x = row.indices[px];
            const Real ax = row.values[px];
            if (ax <= 1e-9 || isBinaryColumn(problem, x)) {
                continue;
            }
            // The scan over y makes a long row quadratic: check per x too.
            if (pastDeadline()) {
                break;
            }

            for (Index py = 0; py < row.size() && accepted < max_cuts_per_family_; ++py) {
                if (px == py) {
                    continue;
                }
                const Index y = row.indices[py];
                const Real ay = row.values[py];
                if (!isBinaryColumn(problem, y) || ay <= 1e-9) {
                    continue;
                }
                ++stats.attempted;

                Real ub0 = rhs / ax;
                Real ub1 = (rhs - ay) / ax;
                if (implied_bound_domain_feedback_) {
                    const Real residual =
                        minimum - ax * problem.col_lower[x] - ay * problem.col_lower[y];
                    const Real capacity = rhs - residual + slack;
                    ub0 = std::min(problem.col_upper[x], capacity / ax);
                    ub1 = std::min(problem.col_upper[x], (capacity - ay) / ax);
                }
                if (!std::isfinite(ub0) || !std::isfinite(ub1)) {
                    continue;
                }
                if (ub1 >= ub0 - 1e-9) {
                    continue;
                }

                Cut cut;
                cut.family = CutFamily::ImpliedBound;
                cut.lower = -kInf;
                cut.upper = ub0;
                if (x < y) {
                    cut.indices = {x, y};
                    cut.values = {1.0, ub0 - ub1};
                } else {
                    cut.indices = {y, x};
                    cut.values = {ub0 - ub1, 1.0};
                }
                if (addViolatedCut(std::move(cut), primals, pool, stats)) {
                    ++accepted;
                }
            }
        }
    }

    // Generate implied-bound cuts from probing-derived VUBs/VLBs.
    if (vb_store_ != nullptr) {
        for (Index j = 0;
             j < problem.num_cols && accepted < max_cuts_per_family_ && !pastDeadline(); ++j) {
            if (isBinaryColumn(problem, j)) {
                continue;
            }

            // VUB cuts: x_j <= a*y + b translates to x_j - a*y <= b.
            for (const auto& vub : vb_store_->vubs(j)) {
                if (accepted >= max_cuts_per_family_) {
                    break;
                }
                if (vub.binary_var < 0 || vub.binary_var >= static_cast<Index>(primals.size())) {
                    continue;
                }
                if (std::abs(vub.coeff) < 1e-10) {
                    continue;
                }
                ++stats.attempted;

                Cut cut;
                cut.family = CutFamily::ImpliedBound;
                cut.lower = -kInf;
                cut.upper = vub.constant;
                if (j < vub.binary_var) {
                    cut.indices = {j, vub.binary_var};
                    cut.values = {1.0, -vub.coeff};
                } else {
                    cut.indices = {vub.binary_var, j};
                    cut.values = {-vub.coeff, 1.0};
                }
                if (addViolatedCut(std::move(cut), primals, pool, stats)) {
                    ++accepted;
                }
            }

            // VLB cuts: x_j >= a*y + b translates to -x_j + a*y <= -b.
            for (const auto& vlb : vb_store_->vlbs(j)) {
                if (accepted >= max_cuts_per_family_) {
                    break;
                }
                if (vlb.binary_var < 0 || vlb.binary_var >= static_cast<Index>(primals.size())) {
                    continue;
                }
                if (std::abs(vlb.coeff) < 1e-10) {
                    continue;
                }
                ++stats.attempted;

                Cut cut;
                cut.family = CutFamily::ImpliedBound;
                cut.lower = vlb.constant;
                cut.upper = kInf;
                if (j < vlb.binary_var) {
                    cut.indices = {j, vlb.binary_var};
                    cut.values = {1.0, -vlb.coeff};
                } else {
                    cut.indices = {vlb.binary_var, j};
                    cut.values = {-vlb.coeff, 1.0};
                }
                if (addViolatedCut(std::move(cut), primals, pool, stats)) {
                    ++accepted;
                }
            }
        }
    }

    return accepted;
}

Int SeparatorManager::separateClique(const LpProblem& problem, std::span<const Real> primals,
                                     CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    std::unordered_set<std::uint64_t> seen_pairs;
    auto countAttempts = [&stats](std::int64_t pairs) { addSaturated(stats.attempted, pairs); };

    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs) || rhs <= 0.0) {
            continue;
        }

        auto row = problem.matrix.row(i);
        std::vector<std::pair<Index, Real>> binaries;
        binaries.reserve(static_cast<std::size_t>(row.size()));
        bool nonnegative = true;
        // The two largest binary coefficients: no pair conflicts unless they do.
        Real largest = 0.0;
        Real second = 0.0;
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (a < 0.0 || problem.col_lower[j] < -1e-12) {
                nonnegative = false;
                break;
            }
            if (isBinaryColumn(problem, j) && a > 1e-9) {
                binaries.push_back({j, a});
                if (a > largest) {
                    second = largest;
                    largest = a;
                } else if (a > second) {
                    second = a;
                }
            }
        }
        // Without a conflicting pair the pair loop below finds nothing, and it
        // is quadratic: an aggregated knapsack row of 190k binaries (turia,
        // #738) took the whole time limit in it. Its pairs still count as
        // attempted, as the loop would count them, for the family's demotion.
        if (!nonnegative || binaries.size() < 2) {
            continue;
        }
        const auto n = static_cast<std::int64_t>(binaries.size());
        if (largest + second <= rhs + 1e-9) {
            countAttempts(n * (n - 1) / 2);
            continue;
        }

        // Only a pair with x_p + x_q - 1 >= min_violation_ can be pooled, so
        // a binary below 1 + min_violation_ - max_j x_j pairs with none (#742).
        // The pair walk visits the rest in row order, as a walk over every
        // pair would meet them, and counts the pairs it skips as attempted.
        // A conflicting pair goes into seen_pairs only once it is violated:
        // the set then holds candidate cuts, not every conflicting pair of a
        // long row (78 GB on one row of 70,000 binaries). A pair not violated
        // here is not violated in a later row either, so the cuts are the same.
        Real x_max = -kInf;
        for (const auto& [j, a] : binaries) {
            x_max = std::max(x_max, primalAt(primals, j));
        }
        const Real x_min = 1.0 + min_violation_ - x_max - 1e-9;
        std::vector<Index> support;
        for (Index p = 0; p < static_cast<Index>(binaries.size()); ++p) {
            if (primalAt(primals, binaries[p].first) >= x_min) {
                support.push_back(p);
            }
        }
        // The pairs that precede (p, q), p < q, in row order: those of the
        // first p binaries, then (p, p+1) .. (p, q-1).
        auto pairsBefore = [n](std::int64_t p, std::int64_t q) {
            return p * (n - 1) - p * (p - 1) / 2 + (q - p - 1);
        };

        std::int64_t walked = n * (n - 1) / 2;
        bool stopped = false;
        const auto m = static_cast<Index>(support.size());
        for (Index sp = 0; sp < m && !stopped; ++sp) {
            for (Index sq = sp + 1; sq < m; ++sq) {
                const Index p = support[sp];
                const Index q = support[sq];
                if (pastDeadline()) {
                    walked = pairsBefore(p, q);
                    stopped = true;
                    break;
                }
                const Index a = binaries[p].first;
                const Index b = binaries[q].first;
                const Real ca = binaries[p].second;
                const Real cb = binaries[q].second;
                if (ca + cb <= rhs + 1e-9) {
                    continue;
                }

                const Index lo = std::min(a, b);
                const Index hi = std::max(a, b);
                // addViolatedCut's violation test of x_lo + x_hi <= 1, taken
                // first: coefficient strengthening never changes a cut on two
                // binaries, so the test sees the cut addViolatedCut would.
                if (std::max(0.0, primalAt(primals, lo) + primalAt(primals, hi) - 1.0) <
                    min_violation_) {
                    continue;
                }
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) << 32U) |
                    static_cast<std::uint32_t>(hi);
                if (!seen_pairs.insert(key).second) {
                    continue;
                }

                Cut cut;
                cut.family = CutFamily::Clique;
                cut.lower = -kInf;
                cut.upper = 1.0;
                cut.indices = {lo, hi};
                cut.values = {1.0, 1.0};
                if (addViolatedCut(std::move(cut), primals, pool, stats)) {
                    ++accepted;
                    if (accepted >= max_cuts_per_family_) {
                        walked = pairsBefore(p, q) + 1;
                        stopped = true;
                        break;
                    }
                }
            }
        }
        countAttempts(walked);
    }

    accepted += separateCliqueTableCover(problem, primals, pool, stats, accepted);
    return accepted;
}

Int SeparatorManager::separateCliqueTableCover(const LpProblem& problem,
                                               std::span<const Real> primals, CutPool& pool,
                                               CutFamilyStats& stats, Int already_accepted) {
    if (clique_table_ == nullptr) {
        return 0;
    }
    const Int budget = max_cuts_per_family_ - already_accepted;
    if (budget <= 0) {
        return 0;
    }

    // The table generates maximal-clique inequalities into a scratch pool so
    // that acceptance, efficacy and family statistics still flow through the
    // manager's common addViolatedCut path.
    CutPool scratch;
    clique_table_->separateCliqueCover(problem, primals, scratch, min_violation_, budget);
    // Charge only the candidates actually produced, not every clique in the
    // table. Counting the whole table would push the family past CutManager's
    // demotion threshold after a single round on any table of a few cliques.
    addSaturated(stats.attempted, scratch.size());

    Int accepted = 0;
    for (Index k = 0; k < scratch.size() && accepted < budget; ++k) {
        Cut cut = scratch[k];
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

Int SeparatorManager::separateZeroHalf(const LpProblem& problem, std::span<const Real> primals,
                                       CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs) || rhs <= 0.0) {
            continue;
        }
        ++stats.attempted;

        auto row = problem.matrix.row(i);
        Cut cut;
        cut.family = CutFamily::ZeroHalf;
        cut.lower = -kInf;
        cut.upper = std::floor(0.5 * rhs + 1e-9);
        bool valid = true;
        // Seed from the right-hand side, as MIR, mod-k and Strong CG do. A row
        // whose integer coefficients are all even -- the canonical {0,1/2} cut
        // -- rounds no coefficient at all, and all of the cut's strength comes
        // from flooring the scaled right-hand side. Starting at false would
        // discard exactly that cut.
        bool changed = (cut.upper + 1e-9 < 0.5 * rhs);
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (a < 0.0 || problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
            if (problem.col_type[j] == VarType::Continuous) {
                continue;
            }
            // Plain floor, with no snapping tolerance. Chvatal-Gomory
            // rounding is a relaxation only while floor(t*a_j) <= t*a_j: the
            // rounded term must not exceed the original, or the left-hand side
            // is strengthened and flooring the right-hand side is no longer
            // justified. Adding a tolerance before the floor rounds a
            // coefficient just below an integer *up*, which strengthens that
            // term by up to the tolerance times the column's upper bound and
            // can cut off integer-feasible points.
            const Real rounded = std::floor(0.5 * a);
            if (rounded <= 0.0) {
                continue;
            }
            // Compare against the *scaled* coefficient. `rounded` is
            // floor(0.5*a), so testing it against the unscaled `a` reports
            // "rounding changed something" for essentially every coefficient
            // above 1 and makes the flag useless as a strengthening test.
            if (rounded + 1e-9 < 0.5 * a) {
                changed = true;
            }
            cut.indices.push_back(j);
            cut.values.push_back(rounded);
        }
        if (!valid || !changed || cut.indices.empty()) {
            continue;
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

Int SeparatorManager::separateMixing(const LpProblem& problem, std::span<const Real> primals,
                                     CutPool& pool, CutFamilyStats& stats) {
    Int accepted = 0;
    constexpr Real kScale = 1.0 / 3.0;
    for (Index i = 0; i < problem.num_rows && accepted < max_cuts_per_family_ && !pastDeadline();
         ++i) {
        if (problem.row_upper[i] >= kInf || problem.row_lower[i] > -kInf) {
            continue;
        }
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs) || rhs <= 0.0) {
            continue;
        }
        ++stats.attempted;

        auto row = problem.matrix.row(i);
        Cut cut;
        cut.family = CutFamily::Mixing;
        cut.lower = -kInf;
        cut.upper = std::floor(kScale * rhs + 1e-9);
        bool valid = true;
        // Seed from the right-hand side, as MIR, mod-k and Strong CG do: a row
        // whose coefficients are all multiples of 3 rounds no coefficient, and
        // all of the cut's strength comes from flooring the scaled right-hand
        // side. Starting at false would discard exactly that cut.
        bool changed = (cut.upper + 1e-9 < kScale * rhs);
        for (Index p = 0; p < row.size(); ++p) {
            const Index j = row.indices[p];
            const Real a = row.values[p];
            if (a < 0.0 || problem.col_lower[j] < -1e-12) {
                valid = false;
                break;
            }
            if (problem.col_type[j] == VarType::Continuous) {
                continue;
            }
            // Plain floor, with no snapping tolerance. Chvatal-Gomory
            // rounding is a relaxation only while floor(t*a_j) <= t*a_j: the
            // rounded term must not exceed the original, or the left-hand side
            // is strengthened and flooring the right-hand side is no longer
            // justified. Adding a tolerance before the floor rounds a
            // coefficient just below an integer *up*, which strengthens that
            // term by up to the tolerance times the column's upper bound and
            // can cut off integer-feasible points.
            const Real rounded = std::floor(kScale * a);
            if (rounded <= 0.0) {
                continue;
            }
            // Compare against the *scaled* coefficient. `rounded` is
            // floor(kScale*a), so testing it against the unscaled `a` reports
            // "rounding changed something" for essentially every coefficient
            // and makes the flag useless as a strengthening test.
            if (rounded + 1e-9 < kScale * a) {
                changed = true;
            }
            cut.indices.push_back(j);
            cut.values.push_back(rounded);
        }
        if (!valid || !changed || cut.indices.empty()) {
            continue;
        }
        if (addViolatedCut(std::move(cut), primals, pool, stats)) {
            ++accepted;
        }
    }
    return accepted;
}

}  // namespace mipx
