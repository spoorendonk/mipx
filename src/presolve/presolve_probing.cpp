// Translated from HiGHS 1.16: highs/presolve/HPresolveProbing.cpp
// (HPresolve::runProbing, computeProbingScore) and highs/mip/
// HighsImplications.cpp (HighsImplications::runProbing,
// computeImplications). HiGHS's licence is in enumeration.h.

#include "presolve_probing.h"

#include "mipx/deadline.h"
#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "presolve_clique_table.h"
#include "propagator_domain.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace mipx {

namespace {

// The caps of HiGHS's computeProbingScore.
constexpr std::int64_t kMaxImplicationProduct = 5000;
constexpr std::int64_t kMaxImplicationSum = 100;

// HiGHS's primal feasibility tolerance (mipdata_->feastol).
constexpr Real kFeasTol = 1e-6;

std::uint64_t mix64(std::uint64_t x) {
    // splitmix64's finalizer.
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/// A probe's bounds on a non-binary column it tightened.
struct Implied {
    Index col = -1;
    Real lower = 0.0;
    Real upper = 0.0;
};

/// HiGHS's HighsImplications::runProbing and computeImplications over one
/// presolve call (hasProbed and the implications are the call's: HiGHS's
/// shrinkProblem rebuilds them in prepareProbing).
class Prober {
public:
    Prober(const LpProblem& problem, DomainPropagator& dp, PropagatorDomain& domain,
           PresolveCliqueTable& table, BinaryProbing& result)
        : problem_(problem),
          dp_(dp),
          domain_(domain),
          table_(table),
          result_(result),
          has_probed_(2 * static_cast<std::size_t>(problem.num_cols), 0),
          col_substituted_(static_cast<std::size_t>(problem.num_cols), 0),
          max_entries_(100000 + problem.matrix.numNonzeros()) {}

    [[nodiscard]] bool isBinary(Index j) const {
        return problem_.col_type[j] != VarType::Continuous && dp_.getLower(j) == 0.0 &&
               dp_.getUpper(j) == 1.0;
    }
    [[nodiscard]] bool isFixed(Index j) const { return dp_.getLower(j) == dp_.getUpper(j); }
    [[nodiscard]] std::int64_t numImplications() const { return num_implications_; }

    /// HighsImplications::runProbing: false when `col` is not probed.
    /// `num_reductions` counts the bounds it tightens.
    bool runProbing(Index col, Index& num_reductions) {
        if (!isBinary(col) || probed(col, 1) || probed(col, 0) ||
            table_.getSubstitution(col) != nullptr) {
            return false;
        }
        if (computeImplications(col, 1, up_) || domain_.infeasible() ||
            table_.getSubstitution(col) != nullptr) {
            return true;
        }
        if (computeImplications(col, 0, down_) || domain_.infeasible() ||
            table_.getSubstitution(col) != nullptr) {
            return true;
        }

        // Both lists are by column; a column in both takes the hull of its
        // two bounds.
        std::size_t u = 0;
        std::size_t d = 0;
        while (u < up_.size() && d < down_.size()) {
            if (up_[u].col < down_[d].col) {
                ++u;
                continue;
            }
            if (down_[d].col < up_[u].col) {
                ++d;
                continue;
            }
            const Index j = up_[u].col;
            const Real lb_down = std::max(dp_.getLower(j), down_[d].lower);
            const Real ub_down = std::min(dp_.getUpper(j), down_[d].upper);
            const Real lb_up = std::max(dp_.getLower(j), up_[u].lower);
            const Real ub_up = std::min(dp_.getUpper(j), up_[u].upper);
            ++u;
            ++d;
            if (col_substituted_[static_cast<std::size_t>(j)] != 0 || isFixed(j)) {
                continue;
            }
            if (lb_down == ub_down && lb_up == ub_up && std::abs(lb_down - lb_up) > kFeasTol) {
                // Both probes fix x_j: x_j = lb_down + (lb_up - lb_down) x_col.
                result_.implied_substitutions.push_back({j, col, lb_down, lb_up - lb_down});
                col_substituted_[static_cast<std::size_t>(j)] = 1;
                ++num_reductions;
                continue;
            }
            const Real lb = std::min(lb_down, lb_up);
            const Real ub = std::max(ub_down, ub_up);
            const bool continuous = problem_.col_type[j] == VarType::Continuous;
            if (lb > dp_.getLower(j)) {
                if (continuous) {
                    result_.continuous_hulls.push_back({j, lb, kInf});
                }
                domain_.changeLower(j, lb);
                ++num_reductions;
                ++result_.bounds_tightened;
                if (domain_.infeasible()) {
                    return true;
                }
            }
            if (ub < dp_.getUpper(j)) {
                if (continuous) {
                    result_.continuous_hulls.push_back({j, -kInf, ub});
                }
                domain_.changeUpper(j, ub);
                ++num_reductions;
                ++result_.bounds_tightened;
                if (domain_.infeasible()) {
                    return true;
                }
            }
        }
        has_probed_[index(col, 0)] = 1;
        has_probed_[index(col, 1)] = 1;
        return true;
    }

private:
    static std::size_t index(Index col, Index val) {
        return 2 * static_cast<std::size_t>(col) + static_cast<std::size_t>(val);
    }
    [[nodiscard]] bool probed(Index col, Index val) const {
        return has_probed_[index(col, val)] != 0;
    }

    /// HighsImplications::computeImplications: probe x_col = val. True when
    /// the probe failed (the literal is then fixed off) or the column is
    /// fixed; otherwise `implied` holds the probe's non-binary bounds, by
    /// column, and its binary implications are in the table.
    bool computeImplications(Index col, Index val, std::vector<Implied>& implied) {
        if (!domain_.propagate() || isFixed(col)) {
            return true;
        }
        dp_.pushCheckpoint();
        domain_.mark();
        const std::size_t start = dp_.numChanges();
        const Real value = val == 1 ? 1.0 : 0.0;
        dp_.setBound(col, value, value);
        if (!domain_.propagate()) {
            dp_.popCheckpoint();
            domain_.mark();
            domain_.clearInfeasible();
            ++result_.failed_literals;
            table_.vertexInfeasible(domain_, col, val);
            return true;
        }

        // The probe's changes, the table's own implications of x_col = val
        // left out (and all of the table's once it is large): HiGHS's
        // Reason::cliqueTable test. Only binaries are fixed by the table.
        const bool skip_all_table = table_.getNumEntries() >= max_entries_;
        const auto& ranges = domain_.cliqueRanges();
        auto range = std::lower_bound(
            ranges.begin(), ranges.end(), start,
            [](const PropagatorDomain::CliqueRange& r, std::size_t pos) { return r.end <= pos; });
        const std::size_t end = dp_.numChanges();
        changed_.clear();
        implied.clear();
        for (std::size_t i = start; i < end; ++i) {
            while (range != ranges.end() && range->end <= i) {
                ++range;
            }
            const Index j = dp_.changedColumn(i);
            if (j == col) {
                continue;
            }
            const bool from_table = range != ranges.end() && range->begin <= i;
            if (from_table && (skip_all_table || range->col == col)) {
                continue;
            }
            changed_.push_back(j);
        }
        // changed_ holds every kept change for now; split after the
        // backtrack, as the base domain decides what is binary.
        std::sort(changed_.begin(), changed_.end());
        changed_.erase(std::unique(changed_.begin(), changed_.end()), changed_.end());
        values_.clear();
        for (const Index j : changed_) {
            values_.push_back({j, dp_.getLower(j), dp_.getUpper(j)});
        }
        dp_.popCheckpoint();
        domain_.mark();

        for (const Implied& c : values_) {
            if (!isBinary(c.col)) {
                implied.push_back(c);
                num_implications_ += (c.lower > dp_.getLower(c.col) ? 1 : 0) +
                                     (c.upper < dp_.getUpper(c.col) ? 1 : 0);
                continue;
            }
            // x_col = val forces x_j = c.lower: x_col = val and x_j =
            // 1 - c.lower is a conflict.
            const Index implied_val = c.lower == 1.0 ? 1 : 0;
            ++result_.cliques_added;
            table_.addClique(domain_, {{col, val}, {c.col, 1 - implied_val}});
            if (domain_.infeasible() || isFixed(col)) {
                return true;
            }
        }
        has_probed_[index(col, val)] = 1;
        return false;
    }

    const LpProblem& problem_;
    DomainPropagator& dp_;
    PropagatorDomain& domain_;
    PresolveCliqueTable& table_;
    BinaryProbing& result_;
    std::vector<std::uint8_t> has_probed_;
    /// HiGHS's colsubstituted: a column is substituted at most once.
    std::vector<std::uint8_t> col_substituted_;
    Index max_entries_;
    std::int64_t num_implications_ = 0;
    std::vector<Implied> up_;
    std::vector<Implied> down_;
    std::vector<Index> changed_;
    std::vector<Implied> values_;
};

}  // namespace

BinaryProbing probeBinaries(const LpProblem& problem, const Deadline& deadline,
                            PresolveCliqueTable& table, CliqueExtraction extraction,
                            bool merge_cliques, ProbingState& state) {
    BinaryProbing result;
    result.lower = problem.col_lower;
    result.upper = problem.col_upper;
    const auto n = static_cast<std::size_t>(problem.num_cols);
    if (n == 0 || problem.num_rows == 0) {
        return result;
    }
    state.num_probes.resize(n, 0);

    DomainPropagator dp;
    dp.load(problem);
    if (!dp.prepareTimedPropagation(deadline)) {
        result.stopped_at_deadline = true;
        return result;
    }
    PropagatorDomain domain(dp, &table, problem.num_rows, deadline);
    domain.recordCliqueRanges(true);
    if (!prepareCliqueTable(domain, table, problem, extraction)) {
        result.infeasible = true;
        return result;
    }
    Prober prober(problem, dp, domain, table, result);

    // Binaries with many implications on other binaries first.
    std::vector<std::tuple<std::int64_t, std::int64_t, std::uint64_t, Index>> binaries;
    if (!table.isFull()) {
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (!prober.isBinary(j)) {
                continue;
            }
            const auto up = static_cast<std::int64_t>(table.getNumImplications(j, true));
            const auto down = static_cast<std::int64_t>(table.getNumImplications(j, false));
            const std::int64_t product = std::min(kMaxImplicationProduct, up * down) /
                                         (1 + std::int64_t{state.num_probes[j]});
            const std::int64_t sum = std::min(kMaxImplicationSum, up + down);
            binaries.emplace_back(-product, -sum, mix64(static_cast<std::uint64_t>(j)), j);
        }
    }
    if (!binaries.empty()) {
        std::sort(binaries.begin(), binaries.end());

        // HiGHS's probingNumDelCol: each changed column counts once, if
        // fixed when first seen at the base level.
        std::vector<std::uint8_t> seen(n, 0);
        std::size_t num_changed = 0;
        const auto count_fixed = [&] {
            for (; num_changed < dp.numChanges(); ++num_changed) {
                const Index j = dp.changedColumn(num_changed);
                if (seen[static_cast<std::size_t>(j)] == 0) {
                    seen[static_cast<std::size_t>(j)] = 1;
                    if (prober.isFixed(j)) {
                        ++state.num_del_col;
                    }
                }
            }
        };
        count_fixed();

        const auto nnz = static_cast<std::int64_t>(problem.matrix.numNonzeros());
        const Index num_cliques_start = table.numCliques();
        const Index num_del_start = state.num_del_col;
        const auto calc_num_del = [&] {
            return state.num_del_col - num_del_start +
                   static_cast<Index>(result.implied_substitutions.size() +
                                      table.getSubstitutions().size());
        };
        Index num_del = calc_num_del();
        std::int64_t splay_contingent =
            table.numNeighbourhoodQueries() + std::max<std::int64_t>(100000, 10 * nnz);
        std::int64_t num_fail = 0;
        const Index old_num_probed = state.num_probed;
        const Index size = problem.num_rows + problem.num_cols;
        const std::int64_t max_new = std::max<std::int64_t>(1000000, 2 * nnz);

        for (const auto& binary : binaries) {
            const Index i = std::get<3>(binary);
            if (table.getSubstitution(i) != nullptr || !prober.isBinary(i)) {
                continue;
            }
            if (deadline.passed()) {
                result.stopped_at_deadline = true;
                break;
            }
            const bool tighten_limits = state.num_probed - old_num_probed >= 2500;
            const Index threshold = tighten_limits ? std::min<Index>(1000, size / 20)
                                                   : std::max<Index>(1000, size / 20);
            result.early_abort = num_del > threshold;
            if (result.early_abort) {
                break;
            }
            if (table.isFull() || table.numCliques() - num_cliques_start > max_new ||
                prober.numImplications() > max_new) {
                break;
            }
            if (table.numNeighbourhoodQueries() > splay_contingent) {
                break;
            }
            if (state.probing_contingent - state.num_probed < 0) {
                break;
            }

            Index num_bound_changes = 0;
            Index num_new_cliques = -table.numCliques();
            if (!prober.runProbing(i, num_bound_changes)) {
                continue;
            }
            state.probing_contingent += num_bound_changes;
            num_new_cliques = std::max<Index>(num_new_cliques + table.numCliques(), 0);
            count_fixed();
            const Index new_num_del = calc_num_del();
            if (new_num_del > num_del) {
                state.probing_contingent += num_del;
                splay_contingent += 100 * std::int64_t{new_num_del + num_del_start};
                splay_contingent += 1000 * std::int64_t{num_new_cliques};
                num_del = new_num_del;
                num_fail = 0;
            } else if (num_new_cliques == 0) {
                splay_contingent -= (tighten_limits ? 250 : 100) * num_fail;
                ++num_fail;
            } else {
                splay_contingent += 1000 * std::int64_t{num_new_cliques};
                num_fail = 0;
            }
            ++state.num_probed;
            ++state.num_probes[static_cast<std::size_t>(i)];
            ++result.probed;
            if (domain.infeasible()) {
                result.infeasible = true;
                return result;
            }
        }
    }

    // A failed probe's vertexInfeasible and the hull bounds are not yet
    // propagated; finaliseCliqueTable's cleanupFixed needs the domain at its
    // fixpoint.
    if (!domain.propagate()) {
        result.infeasible = true;
        return result;
    }
    // One entry per column, its tightest hull bound on each side.
    auto& hulls = result.continuous_hulls;
    std::stable_sort(hulls.begin(), hulls.end(),
                     [](const TableReductions::HullBound& a, const TableReductions::HullBound& b) {
                         return a.col < b.col;
                     });
    std::size_t kept = 0;
    for (const TableReductions::HullBound& hull : hulls) {
        if (kept > 0 && hulls[kept - 1].col == hull.col) {
            hulls[kept - 1].lower = std::max(hulls[kept - 1].lower, hull.lower);
            hulls[kept - 1].upper = std::min(hulls[kept - 1].upper, hull.upper);
        } else {
            hulls[kept++] = hull;
        }
    }
    hulls.resize(kept);
    finaliseCliqueTable(domain, dp, table, problem, extraction, merge_cliques, result);
    if (!result.infeasible) {
        result.row_visits = domain.rowVisits();
        result.stopped_at_deadline = result.stopped_at_deadline || domain.stoppedAtDeadline();
    }
    return result;
}

}  // namespace mipx
