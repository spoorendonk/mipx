#include "mipx/symmetry_fixing.h"

#include "mipx/domain.h"
#include "mipx/lp_problem.h"
#include "mipx/symmetry_detection.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace mipx {

namespace {

/// Propagation on the model's bounds that counts what it reads.
class CountedPropagator {
public:
    CountedPropagator(const LpProblem& problem, std::uint64_t& work)
        : problem_(problem), work_(work) {
        dp_.load(problem);
        work_ += static_cast<std::uint64_t>(problem.matrix.numNonzeros()) +
                 static_cast<std::uint64_t>(problem.num_cols);
    }

    [[nodiscard]] bool propagate() {
        // propagate()'s own default budget, passed in to count the visits.
        const Int budget = static_cast<Int>(std::min<std::int64_t>(
            std::int64_t{DomainPropagator::kMaxRowRounds} * std::max<Index>(problem_.num_rows, 1),
            std::numeric_limits<Int>::max()));
        const std::uint64_t entries_before = dp_.entriesVisited();
        Int rows_left = budget;
        const bool feasible = dp_.propagateWithRowBudget(rows_left);
        work_ += static_cast<std::uint64_t>(budget - rows_left) +
                 (dp_.entriesVisited() - entries_before);
        return feasible;
    }

    DomainPropagator& domain() { return dp_; }

    [[nodiscard]] bool isFree(Index j) const {
        return isBinaryColumn(problem_, j) && dp_.getLower(j) == 0.0 && dp_.getUpper(j) == 1.0;
    }

private:
    const LpProblem& problem_;
    std::uint64_t& work_;
    DomainPropagator dp_;
};

/// Zero or in an interval: its bounds alone do not say which values it takes.
bool isSemi(VarType type) {
    return type == VarType::SemiContinuous || type == VarType::SemiInteger;
}

/// The set of generators each column is moved by, two generators that move a
/// common column being in the same set. Named by one of its columns.
std::vector<Index> generatorSets(const std::vector<ColumnPermutation>& generators, Index num_cols) {
    std::vector<Index> parent(static_cast<std::size_t>(num_cols));
    std::iota(parent.begin(), parent.end(), Index{0});
    const auto root = [&](Index j) {
        while (parent[j] != j) {
            parent[j] = parent[parent[j]];
            j = parent[j];
        }
        return j;
    };
    for (const auto& gen : generators) {
        for (const Index j : gen.cols) {
            parent[root(j)] = root(gen.cols.front());
        }
    }
    for (Index j = 0; j < num_cols; ++j) {
        parent[j] = root(j);
    }
    return parent;
}

/// The objective of the point with `leader` at one and every other column at
/// its lower bound, if the point is feasible. No tolerance: a point that
/// misses a row by rounding is no reason to fix anything. None for a model
/// with semi-continuous columns, which may not take their lower bound.
std::optional<Real> unitPoint(const LpProblem& p, const DomainPropagator& dp, Index leader) {
    std::vector<Real> x(static_cast<std::size_t>(p.num_cols));
    Real objective = 0.0;
    for (Index j = 0; j < p.num_cols; ++j) {
        x[j] = j == leader ? 1.0 : dp.getLower(j);
        if (x[j] == -kInf || isSemi(p.col_type[j])) {
            return std::nullopt;
        }
        objective += p.obj[j] * x[j];
    }
    for (Index i = 0; i < p.num_rows; ++i) {
        const auto row = p.matrix.row(i);
        Real activity = 0.0;
        for (Index k = 0; k < row.size(); ++k) {
            activity += row.values[k] * x[row.indices[k]];
        }
        if (activity < p.row_lower[i] || activity > p.row_upper[i]) {
            return std::nullopt;
        }
    }
    return objective;
}

/// A lower bound on the objective over the domain.
Real leastObjective(const LpProblem& p, const DomainPropagator& dp) {
    Real objective = 0.0;
    for (Index j = 0; j < p.num_cols; ++j) {
        if (p.obj[j] != 0.0) {
            objective += p.obj[j] * (p.obj[j] > 0.0 ? dp.getLower(j) : dp.getUpper(j));
        }
    }
    return objective;
}

/// One round: the orbits of `found`, a detection on `problem`.
class Round {
public:
    Round(const LpProblem& problem, const SymmetryDetectionResult& found, std::uint64_t work_limit,
          SymmetryFixingResult& result)
        : problem_(problem),
          found_(found),
          work_limit_(work_limit),
          result_(result),
          prop_(problem, result.work) {}

    /// False when the model has no feasible point.
    bool run() {
        if (!prop_.propagate()) {
            return false;
        }
        std::vector<const std::vector<Index>*> chosen;
        if (!chooseOrbits(chosen)) {
            return false;
        }
        // At the start of the round only, as the point it compares with need
        // not have its largest value at the other orbits' first columns.
        if (!chosen.empty() && fixByObjective(*chosen.front())) {
            return prop_.propagate();
        }
        return std::ranges::all_of(
            chosen, [&](const auto* orbit) { return result_.work_limit_reached || split(*orbit); });
    }

    DomainPropagator& domain() { return prop_.domain(); }

private:
    bool outOfWork() {
        result_.work_limit_reached = result_.work_limit_reached || result_.work >= work_limit_;
        return result_.work_limit_reached;
    }

    void setToZero(const std::vector<Index>& orbit) {
        for (const Index j : orbit) {
            prop_.domain().setBound(j, 0.0, 0.0);
        }
    }

    /// Of each generator set, the orbit whose first column at one sends most
    /// of its other columns to zero, the larger on a tie. The largest orbit of
    /// all comes first. What this fixes holds for every feasible point.
    bool chooseOrbits(std::vector<const std::vector<Index>*>& chosen) {
        struct Best {
            const std::vector<Index>* orbit = nullptr;
            Index zeros = -1;
        };
        const std::vector<Index> sets = generatorSets(found_.generators, problem_.num_cols);
        std::map<Index, Best> best;
        auto& dp = prop_.domain();
        for (const auto& orbit : found_.orbits) {
            if (outOfWork()) {
                break;
            }
            const Index leader = orbit.front();
            if (!prop_.isFree(leader)) {
                continue;
            }
            dp.pushCheckpoint();
            dp.setBound(leader, 1.0, 1.0);
            const bool feasible = prop_.propagate();
            const auto zeros = static_cast<Index>(
                std::ranges::count_if(orbit, [&](Index j) { return dp.getUpper(j) == 0.0; }));
            dp.popCheckpoint();
            if (!feasible) {
                // Nor can any other column of the orbit be one.
                setToZero(orbit);
                if (!prop_.propagate()) {
                    return false;
                }
                continue;
            }
            Best& b = best[sets[leader]];
            if (b.orbit == nullptr || zeros > b.zeros ||
                (zeros == b.zeros && orbit.size() > b.orbit->size())) {
                b = {&orbit, zeros};
            }
        }
        for (const auto& [set, b] : best) {
            chosen.push_back(b.orbit);
        }
        std::ranges::stable_sort(chosen, std::ranges::greater{},
                                 [](const auto* orbit) { return orbit->size(); });
        return true;
    }

    /// Fix the orbit's first column at one if the orbit at zero cannot beat
    /// that column alone at one.
    bool fixByObjective(const std::vector<Index>& orbit) {
        const Index leader = orbit.front();
        if (!prop_.isFree(leader)) {
            return false;
        }
        result_.work += static_cast<std::uint64_t>(problem_.matrix.numNonzeros()) +
                        2 * static_cast<std::uint64_t>(problem_.num_cols);
        auto& dp = prop_.domain();
        const auto unit = unitPoint(problem_, dp, leader);
        if (!unit) {
            return false;
        }
        dp.pushCheckpoint();
        setToZero(orbit);
        const bool no_better = !prop_.propagate() || leastObjective(problem_, dp) >= *unit;
        dp.popCheckpoint();
        if (no_better) {
            ++result_.orbits;
            dp.setBound(leader, 1.0, 1.0);
        }
        return no_better;
    }

    /// Either the orbit's first column is one or all of the orbit is zero.
    bool split(const std::vector<Index>& orbit) {
        const Index leader = orbit.front();
        auto& dp = prop_.domain();
        if (dp.getUpper(leader) == 0.0) {
            setToZero(orbit);
            return prop_.propagate();
        }
        if (!prop_.isFree(leader) || outOfWork()) {
            return true;
        }
        ++result_.orbits;
        dp.pushCheckpoint();
        dp.setBound(leader, 1.0, 1.0);
        const bool one = prop_.propagate();
        fixed_at_one_.clear();
        if (one) {
            dp.collectTightenedColumns(touched_);
            for (const Index j : touched_) {
                if (problem_.col_type[j] != VarType::Continuous && !isSemi(problem_.col_type[j]) &&
                    dp.getLower(j) == dp.getUpper(j)) {
                    fixed_at_one_.emplace_back(j, dp.getLower(j));
                }
            }
        }
        dp.popCheckpoint();

        dp.pushCheckpoint();
        setToZero(orbit);
        const bool zero = prop_.propagate();
        if (one && zero) {
            std::erase_if(fixed_at_one_, [&](const auto& fixing) {
                const auto& [j, value] = fixing;
                return dp.getLower(j) != value || dp.getUpper(j) != value;
            });
        }
        dp.popCheckpoint();

        if (!one && !zero) {
            return false;
        }
        if (!one) {
            setToZero(orbit);
        } else if (!zero) {
            dp.setBound(leader, 1.0, 1.0);
        } else {
            for (const auto& [j, value] : fixed_at_one_) {
                dp.setBound(j, value, value);
            }
        }
        return prop_.propagate();
    }

    const LpProblem& problem_;
    const SymmetryDetectionResult& found_;
    std::uint64_t work_limit_;
    SymmetryFixingResult& result_;
    CountedPropagator prop_;
    std::vector<Index> touched_;
    std::vector<std::pair<Index, Real>> fixed_at_one_;
};

}  // namespace

SymmetryFixingResult fixBySymmetry(LpProblem& problem, const SymmetryFixingOptions& options) {
    SymmetryFixingResult result;
    const auto free_integer = [&](Index j) {
        return problem.col_type[j] != VarType::Continuous && !isSemi(problem.col_type[j]) &&
               problem.col_lower[j] < problem.col_upper[j];
    };
    Index integers = 0;
    for (Index j = 0; j < problem.num_cols; ++j) {
        integers += free_integer(j) ? 1 : 0;
    }
    while (result.work < options.work_limit) {
        const std::uint64_t round_limit =
            std::min(options.work_limit, result.work + options.round_work_limit);
        SymmetryDetectionOptions detection;
        detection.work_limit = std::min(detection.work_limit, round_limit - result.work);
        const SymmetryDetectionResult found = detectSymmetry(problem, detection);
        result.work += found.work;
        result.work_limit_reached = found.work_limit_reached;
        // Skipped: the model has SOS sets or indicator rows.
        if (found.skipped || found.orbits.empty()) {
            return result;
        }
        ++result.rounds;
        Round round(problem, found, round_limit, result);
        if (!round.run()) {
            result.infeasible = true;
            return result;
        }
        // Only the fixings go on. The continuous bounds of this round hold for
        // the optimum it kept, and the next one can keep another.
        Index fixed = 0;
        const DomainPropagator& dp = round.domain();
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (free_integer(j) && dp.getLower(j) == dp.getUpper(j)) {
                problem.col_lower[j] = problem.col_upper[j] = dp.getLower(j);
                ++fixed;
            }
        }
        result.columns_fixed += fixed;
        if (fixed == 0 || result.work_limit_reached ||
            static_cast<Real>(fixed) < options.min_round_share * static_cast<Real>(integers)) {
            return result;
        }
    }
    result.work_limit_reached = true;
    return result;
}

}  // namespace mipx
