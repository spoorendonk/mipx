// Translated from HiGHS 1.16: highs/mip/HighsImplications.cpp
// (HighsImplications::runProbing, computeImplications), for presolve probing
// and the probing of the root's separation (#903). HiGHS's licence is in
// enumeration.h.

#pragma once

#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "presolve_clique_table.h"
#include "presolve_probing.h"
#include "propagator_domain.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mipx {

/// HiGHS's primal feasibility tolerance (mipdata_->feastol).
inline constexpr Real kProbeFeasTol = 1e-6;

/// A probe's bounds on a non-binary column it tightened.
struct ProbeImplied {
    Index col = -1;
    Real lower = 0.0;
    Real upper = 0.0;
};

/// HiGHS's HighsImplications::runProbing and computeImplications, for one
/// presolve call or one separation call: hasProbed and the implications are
/// the object's (in presolve HiGHS's shrinkProblem rebuilds them too, in
/// prepareProbing).
class BinaryProber {
public:
    BinaryProber(const LpProblem& problem, DomainPropagator& dp, PropagatorDomain& domain,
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

    /// HiGHS's hasProbed: the probe of x_col = val ran to its end.
    [[nodiscard]] bool probed(Index col, Index val) const {
        return has_probed_[index(col, val)] != 0;
    }
    /// The non-binary bounds of the last probe at `val`, by column; those of
    /// the last runProbing's column only if probed(col, val) holds.
    [[nodiscard]] const std::vector<ProbeImplied>& implied(Index val) const {
        return val == 1 ? up_ : down_;
    }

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
            if (lb_down == ub_down && lb_up == ub_up && std::abs(lb_down - lb_up) > kProbeFeasTol) {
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

    /// HighsImplications::computeImplications: probe x_col = val. True when
    /// the probe failed (the literal is then fixed off) or the column is
    /// fixed; otherwise `implied` holds the probe's non-binary bounds, by
    /// column, and its binary implications are in the table.
    bool computeImplications(Index col, Index val, std::vector<ProbeImplied>& implied) {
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
        // changed_ holds every kept change; split after the backtrack, as
        // the base domain decides what is binary.
        std::sort(changed_.begin(), changed_.end());
        changed_.erase(std::unique(changed_.begin(), changed_.end()), changed_.end());
        values_.clear();
        for (const Index j : changed_) {
            values_.push_back({j, dp_.getLower(j), dp_.getUpper(j)});
        }
        dp_.popCheckpoint();
        domain_.mark();

        // Split before a clique is added, as HiGHS partitions them: addClique
        // may fix a literal and propagate the base domain, which can leave a
        // general integer column in [0, 1]. The probe did not fix that one,
        // and a conflict read off its bounds cut off every point (#984).
        const auto binaries =
            std::stable_partition(values_.begin(), values_.end(),
                                  [&](const ProbeImplied& c) { return !isBinary(c.col); });
        for (auto c = values_.begin(); c != binaries; ++c) {
            implied.push_back(*c);
            num_implications_ += (c->lower > dp_.getLower(c->col) ? 1 : 0) +
                                 (c->upper < dp_.getUpper(c->col) ? 1 : 0);
        }
        for (auto it = binaries; it != values_.end(); ++it) {
            const ProbeImplied& c = *it;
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
    std::vector<ProbeImplied> up_;
    std::vector<ProbeImplied> down_;
    std::vector<Index> changed_;
    std::vector<ProbeImplied> values_;
};

}  // namespace mipx
