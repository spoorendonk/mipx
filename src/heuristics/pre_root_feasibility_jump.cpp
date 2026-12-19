#include "pre_root_feasibility_jump.h"

#include "common.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mipx::heuristic_detail {
namespace {

constexpr std::uint64_t kFirstWorkPerNonzero = 256;
constexpr Real kScoreTol = 1e-10;
// The objective phase: the least relative gain of a better point, and its work in all as
// a multiple of its work since the last one. Both are those of HiGHS's jump.
constexpr Real kMinObjectiveGain = 1e-4;
constexpr std::uint64_t kObjectiveWorkRounds = 4;
// Most work of the objective phase, about half a second. Without it the caller's deadline
// would pick the point on a model of some million nonzeros, and repeats would differ.
constexpr std::uint64_t kMaxObjectiveWork = 1ULL << 28;

class DenseSet {
public:
    explicit DenseSet(Index size) : positions_(size, -1) {}

    void set(Index index, bool present) {
        const Index position = positions_[index];
        if (present && position < 0) {
            positions_[index] = size();
            members_.push_back(index);
        } else if (!present && position >= 0) {
            swapPositions(position, size() - 1);
            members_.pop_back();
            positions_[index] = -1;
        }
    }

    void swapPositions(Index left, Index right) {
        std::swap(members_[left], members_[right]);
        positions_[members_[left]] = left;
        positions_[members_[right]] = right;
    }

    [[nodiscard]] Index operator[](Index position) const { return members_[position]; }
    [[nodiscard]] Index size() const { return static_cast<Index>(members_.size()); }
    [[nodiscard]] auto begin() const { return members_.begin(); }
    [[nodiscard]] auto end() const { return members_.end(); }

private:
    std::vector<Index> positions_;
    std::vector<Index> members_;
};

struct RowPenalty {
    Real activity = 0.0;
    Real lower_weight = 1.0;
    Real upper_weight = 1.0;

    [[nodiscard]] Real cost(Real at, Real lower, Real upper) const {
        return lower_weight * std::max(0.0, lower - at) + upper_weight * std::max(0.0, at - upper);
    }
};

struct Jump {
    Real lower = 0.0;
    Real upper = 0.0;
    Real target = 0.0;
    Real score = 0.0;
    bool integral = false;
    bool follows_rows = false;  // Its target is recomputed when its rows change.
};

struct Breakpoint {
    Real value;
    Real slope_increase;
};

// Luteberget and Sartor, Feasibility Jump, sections 2.2–2.5.
// The target is refreshed only for the variable that moves. Scores for
// its neighbors stay current via the change in each shared row's contribution.
//
// `fresh_targets` departs from the paper on purpose (#875). A binary has only
// one other value, so its target cannot go stale, but the best value of another
// column depends on its rows. A continuous slack whose target dates from when
// its row had room keeps it when the row becomes violated: that jump repairs
// nothing, so the column never moves and the target is never refreshed. Neither
// kind of search finds a point on every model where the other one does.
//
// With `objective_work_per_nonzero` above 0 the search goes on from its first point
// (#941), as HiGHS's does: each local minimum without a violated row raises a weight
// on the objective, which the scores then count, and moves a random column. Targets
// ignore the objective. It differs from HiGHS's on purpose in two things: HiGHS notes
// that a raise made a jump improving only when one of the column's rows changes, and
// here that is noted at once. And each point kept here is checked on fresh row sums,
// at the cost of a pass over the model.
class JumpSearch {
public:
    JumpSearch(const LpProblem& problem, std::uint64_t seed, Deadline deadline, bool fresh_targets,
               std::uint64_t work_per_nonzero, std::span<const Real> start,
               std::uint64_t objective_work_per_nonzero)
        : problem_(problem),
          start_(start),
          deadline_(deadline),
          fresh_targets_(fresh_targets),
          limit_(work_per_nonzero * std::max(1, problem.matrix.numNonzeros()) +
                 4ULL * (static_cast<std::uint64_t>(problem.num_rows) + problem.num_cols)),
          objective_work_(objective_work_per_nonzero * std::max(1, problem.matrix.numNonzeros())),
          rng_(seed),
          values_(problem.num_cols),
          jumps_(problem.num_cols),
          rows_(problem.num_rows),
          largest_shift_(problem.num_rows, 0.0),
          violated_(problem.num_rows),
          improving_(problem.num_cols),
          stale_(fresh_targets ? problem.num_cols : 0) {}

    PreRootJumpResult run() {
        if (initialize()) {
            search();
            keepLastClimb();
        }
        return {std::move(best_), std::move(first_), work_, timed_out_};
    }

private:
    // Ends at the first point without an objective phase, else at a work cap.
    void search() {
        while (true) {
            Index next = -1;
            if (violated_.size() == 0 && improvesBest()) {
                // A climb through better and better points checks only its last one, or
                // the checks would use up the work (#941). Without a violated row an
                // improving jump that violates none gains in the objective.
                if (best_ && improvesOn(climbed_)) {
                    renewLimit();
                }
                if (best_ && improving_.size() > 0) {
                    next = sampleImproving();
                }
                if (next < 0 || !keepsRows(next)) {
                    // A fresh CSR dot product can expose drift in the running sums.
                    // Rebuild scores only if that check finds violations to repair.
                    if (!recomputeActivities()) {
                        return;
                    }
                    if (violated_.size() > 0) {
                        if (!refreshAllJumps()) {
                            return;
                        }
                        next = -1;
                    } else if (!recordPoint()) {
                        return;
                    }
                }
            }
            if (next < 0) {
                next = improving_.size() == 0 ? escapeLocalMinimum() : sampleImproving();
            }
            if (next < 0 || !move(next)) {
                return;
            }
        }
    }

    // Whether the jump of column j leaves each row as it needs to be. Its visits are
    // at most those of the move that follows, and are not charged.
    [[nodiscard]] bool keepsRows(Index j) const {
        const Real change = jumps_[j].target - values_[j];
        const auto col = problem_.matrix.col(j);
        for (Index k = 0; k < col.size(); ++k) {
            const Index i = col.indices[k];
            const Real activity = rows_[i].activity + col.values[k] * change;
            if (!(activity >= problem_.row_lower[i] - kFeasTol &&
                  activity <= problem_.row_upper[i] + kFeasTol)) {
                return false;
            }
        }
        return true;
    }

    // A cap or the deadline can end the search within a climb. One pass over the model,
    // outside both, then keeps the point it got to.
    void keepLastClimb() {
        if (!best_ || violated_.size() > 0 || !improvesBest()) {
            return;
        }
        limit_ = work_ + problem_.matrix.numNonzeros() + problem_.num_rows + problem_.num_cols;
        next_clock_check_ = std::numeric_limits<std::uint64_t>::max();
        if (recomputeActivities() && violated_.size() == 0) {
            recordPoint();
        }
    }

    [[nodiscard]] bool improvesOn(Real objective) const {
        return objective - objective_ > kMinObjectiveGain * std::max(1.0, std::abs(objective_));
    }

    [[nodiscard]] bool improvesBest() const { return !best_ || improvesOn(best_->objective); }

    // At a better point, checked or not, the search gets its work cap anew.
    void renewLimit() {
        climbed_ = objective_;
        limit_ = std::min(work_ + objective_work_, objective_limit_);
    }

    // Keeps the current values as the best point. False: the search ends here.
    bool recordPoint() {
        if (!spend(values_.size())) {
            return false;
        }
        objective_ = computeObjective(problem_, values_);
        if (!std::isfinite(objective_)) {
            return false;
        }
        if (best_ && !improvesBest()) {
            return true;  // Only drift in the running objective made it look better.
        }
        const bool first = !best_;
        if (!first && !first_) {
            first_ = std::move(best_);
        }
        best_ = HeuristicSolution{values_, objective_};
        if (objective_work_ == 0) {
            return false;
        }
        if (first) {
            // A start without a violated row needed no scores until now.
            if (!jumps_ready_ && !prepareJumps()) {
                return false;
            }
            objective_limit_ =
                work_ + std::min(kMaxObjectiveWork, kObjectiveWorkRounds * objective_work_);
        }
        renewLimit();
        return true;
    }

    bool spend(std::uint64_t visits) {
        if (visits > limit_ - work_) {
            return false;
        }
        work_ += visits;
        if (work_ >= next_clock_check_) {
            next_clock_check_ = work_ + 1024;
            timed_out_ = deadline_.passed();
            return !timed_out_;
        }
        return true;
    }

    bool initialize() {
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (!spend(1)) {
                return false;
            }
            auto& jump = jumps_[j];
            const VarType type = problem_.col_type[j];
            if (type == VarType::SemiContinuous || type == VarType::SemiInteger) {
                return false;  // A semicontinuous domain must be linearized first.
            }
            jump.integral = type != VarType::Continuous;
            jump.lower = problem_.col_lower[j];
            jump.upper = problem_.col_upper[j];
            if (jump.integral) {
                jump.lower = std::ceil(jump.lower);
                jump.upper = std::floor(jump.upper);
            }
            if (!(jump.lower <= jump.upper)) {
                return false;
            }
            jump.follows_rows = fresh_targets_ && jump.lower < jump.upper && !hasTwoValues(jump);
            Real from = start_.empty() || !std::isfinite(start_[j]) ? 0.0 : start_[j];
            if (jump.integral) {
                from = std::round(from);
            }
            values_[j] = std::clamp(from, jump.lower, jump.upper);
            if (!std::isfinite(values_[j])) {
                return false;
            }
        }
        if (!recomputeActivities()) {
            return false;
        }
        return violated_.size() == 0 || prepareJumps();
    }

    bool prepareJumps() {
        jumps_ready_ = true;
        // The first column read may build CSC. Charge its passes even when
        // another root phase has already built it, so the cap stays reproducible.
        return spend(2ULL * problem_.matrix.numNonzeros() + problem_.num_cols) &&
               boundRowShifts() && refreshAllJumps();
    }

    // The most that one jump can change each row's activity. It is infinite when
    // a column of the row has an infinite range, or a target that follows the row.
    bool boundRowShifts() {
        for (Index i = 0; i < problem_.num_rows; ++i) {
            const auto row = problem_.matrix.row(i);
            if (!spend(1ULL + row.size())) {
                return false;
            }
            for (Index k = 0; k < row.size(); ++k) {
                const auto& jump = jumps_[row.indices[k]];
                if (row.values[k] != 0.0 && jump.lower < jump.upper) {
                    const Real shift = jump.follows_rows
                                           ? kInf
                                           : std::abs(row.values[k]) * (jump.upper - jump.lower);
                    largest_shift_[i] = std::max(largest_shift_[i], shift);
                }
            }
        }
        return true;
    }

    bool recomputeActivities() {
        for (Index i = 0; i < problem_.num_rows; ++i) {
            const auto row = problem_.matrix.row(i);
            if (!spend(1ULL + row.size())) {
                return false;
            }
            Real activity = 0.0;
            for (Index k = 0; k < row.size(); ++k) {
                activity += row.values[k] * values_[row.indices[k]];
            }
            if (!std::isfinite(activity)) {
                return false;
            }
            setActivity(i, activity);
        }
        return true;
    }

    void setActivity(Index i, Real activity) {
        rows_[i].activity = activity;
        violated_.set(i, activity < problem_.row_lower[i] - kFeasTol ||
                             activity > problem_.row_upper[i] + kFeasTol);
    }

    bool refreshAllJumps() {
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (!refreshJump(j)) {
                return false;
            }
        }
        return true;
    }

    static bool hasTwoValues(const Jump& jump) {
        return jump.integral && jump.upper - jump.lower == 1.0;
    }

    // Each column once, after all the row changes that made it stale.
    bool refreshStaleJumps() {
        while (stale_.size() > 0) {
            const Index j = stale_[stale_.size() - 1];
            stale_.set(j, false);
            if (!refreshJump(j)) {
                return false;
            }
        }
        return true;
    }

    bool refreshJump(Index j) {
        const auto col = problem_.matrix.col(j);
        if (!spend(1ULL + col.size())) {
            return false;
        }
        auto& jump = jumps_[j];
        const Real current = values_[j];
        Real target = current;
        if (col.size() > 0 && jump.lower < jump.upper) {
            if (hasTwoValues(jump)) {
                target = current == jump.lower ? jump.upper : jump.lower;
            } else if (!minimizeColumn(j, col, target)) {
                return false;
            }
        }
        jump.target = target;
        jump.score = 0.0;
        if (target != current) {
            if (!spend(col.size())) {
                return false;
            }
            for (Index k = 0; k < col.size(); ++k) {
                const Index i = col.indices[k];
                const auto& row = rows_[i];
                const Real next = row.activity + col.values[k] * (target - current);
                jump.score += row.cost(row.activity, problem_.row_lower[i], problem_.row_upper[i]) -
                              row.cost(next, problem_.row_lower[i], problem_.row_upper[i]);
            }
            jump.score -= objective_weight_ * problem_.obj[j] * (target - current);
        }
        improving_.set(j, jump.score > kScoreTol);
        return true;
    }

    bool minimizeColumn(Index j, SparseVectorView col, Real& target) {
        const auto& jump = jumps_[j];
        const Real current = values_[j];
        points_.clear();
        auto add = [&](Real value, Real increase) {
            if (std::isfinite(value)) {
                points_.push_back({value, increase});
            }
        };
        Real slope = 0.0;
        auto hinge = [&](Real bound, Real weight, Real rhs, Real coeff, bool on_left) {
            if (!std::isfinite(bound) || coeff == 0.0) {
                return;
            }
            const Real rise = weight * std::abs(coeff);
            if (on_left) {
                slope -= rise;
            }
            const Real point = current + (bound - rhs) / coeff;
            if (jump.integral) {
                // Interpolate the penalty across adjacent integers. Splitting
                // the slope increase this way preserves the cost on the lattice.
                const Real left = std::floor(point);
                const Real fraction = point - left;
                add(left, (1.0 - fraction) * rise);
                if (fraction > 0.0) {
                    add(left + 1.0, fraction * rise);
                }
            } else {
                add(point, rise);
            }
        };
        for (Index k = 0; k < col.size(); ++k) {
            const Index i = col.indices[k];
            const auto& row = rows_[i];
            const Real coeff = col.values[k];
            hinge(problem_.row_lower[i], row.lower_weight, row.activity, coeff, coeff > 0.0);
            hinge(problem_.row_upper[i], row.upper_weight, row.activity, coeff, coeff < 0.0);
        }
        add(jump.lower, 0.0);
        add(jump.upper, 0.0);
        if (jump.integral) {
            add(current - 1.0, 0.0);
            add(current + 1.0, 0.0);
        }
        // An unbounded side has no endpoint. When there is also no distinct
        // feasible breakpoint, give the column a finite alternative there.
        if (!jump.integral && (!std::isfinite(jump.lower) || !std::isfinite(jump.upper)) &&
            std::ranges::none_of(points_, [&](const auto& p) {
                return p.value >= jump.lower && p.value <= jump.upper && p.value != current;
            })) {
            const Real step =
                std::max(1.0, std::abs(current) * std::numeric_limits<Real>::epsilon());
            if (!std::isfinite(jump.lower)) {
                add(current - step, 0.0);
            }
            if (!std::isfinite(jump.upper)) {
                add(current + step, 0.0);
            }
        }
        if (!spend(points_.size() * (3 + std::bit_width(points_.size())))) {
            return false;
        }
        std::ranges::sort(points_, {}, &Breakpoint::value);
        // Integrate the slope out from the current value in both directions.
        // This keeps costs near the current point independent of far bounds.
        auto middle = points_.begin();
        while (middle != points_.end() && middle->value < current) {
            slope += middle->slope_increase;
            ++middle;
        }
        Real best_cost = kInf;
        // Definition 1 takes the smallest minimizer, independent of sweep order.
        const auto consider = [&](Real value, Real cost) {
            if (value != current && (cost < best_cost || (cost == best_cost && value < target))) {
                target = value;
                best_cost = cost;
            }
        };
        Real cost = 0.0;
        Real previous = current;
        Real left_slope = slope;
        for (auto it = middle; it != points_.begin();) {
            const auto& [value, increase] = *--it;
            if (value < jump.lower) {
                break;
            }
            cost += left_slope * (value - previous);
            consider(value, cost);
            left_slope -= increase;
            previous = value;
        }
        cost = 0.0;
        previous = current;
        for (auto it = middle; it != points_.end() && it->value <= jump.upper; ++it) {
            cost += slope * (it->value - previous);
            consider(it->value, cost);
            slope += it->slope_increase;
            previous = it->value;
        }
        return true;
    }

    Index sampleImproving() {
        const Index count = improving_.size();
        const Index samples = sampleIndex(1000) == 0 ? 1 : std::min<Index>(25, count);
        if (!spend(samples)) {
            return -1;
        }
        Index best = improving_[0];
        for (Index t = 0; t < samples; ++t) {
            if (samples < count) {
                improving_.swapPositions(t, t + sampleIndex(count - t));
            }
            const Index candidate = improving_[t];
            if (t == 0 || jumps_[candidate].score > jumps_[best].score) {
                best = candidate;
            }
        }
        return best;
    }

    Index sampleIndex(Index count) {
        return std::uniform_int_distribution<Index>(0, count - 1)(rng_);
    }

    // Only reached with an objective phase, at a point no better than the best one.
    Index raiseObjectiveWeight() {
        if (!spend(values_.size())) {
            return -1;
        }
        objective_weight_ += 1.0;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            auto& jump = jumps_[j];
            if (problem_.obj[j] != 0.0 && jump.target != values_[j]) {
                jump.score -= problem_.obj[j] * (jump.target - values_[j]);
                improving_.set(j, jump.score > kScoreTol);
            }
        }
        return sampleIndex(problem_.num_cols);
    }

    Index escapeLocalMinimum() {
        if (violated_.size() == 0) {
            return raiseObjectiveWeight();
        }
        for (const Index i : violated_) {
            const auto row = problem_.matrix.row(i);
            if (!spend(1ULL + row.size())) {
                return -1;
            }
            auto& penalty = rows_[i];
            const bool lower = penalty.activity < problem_.row_lower[i] - kFeasTol;
            (lower ? penalty.lower_weight : penalty.upper_weight) += 1.0;
            const Real bound = lower ? problem_.row_lower[i] : problem_.row_upper[i];
            const Real violation = lower ? bound - penalty.activity : penalty.activity - bound;
            for (Index k = 0; k < row.size(); ++k) {
                const Index j = row.indices[k];
                auto& jump = jumps_[j];
                if (jump.follows_rows) {
                    stale_.set(j, true);
                    continue;
                }
                const Real shift = row.values[k] * (jump.target - values_[j]);
                jump.score += std::min(violation, lower ? shift : -shift);
                improving_.set(j, jump.score > kScoreTol);
            }
        }
        if (!refreshStaleJumps()) {
            return -1;
        }
        const auto row = problem_.matrix.row(violated_[sampleIndex(violated_.size())]);
        if (!spend(row.size())) {
            return -1;
        }
        Index best = -1;
        for (const Index j : row.indices) {
            if (jumps_[j].target != values_[j] &&
                (best < 0 || jumps_[j].score > jumps_[best].score)) {
                best = j;
            }
        }
        return best;
    }

    bool move(Index moved) {
        const Real change = jumps_[moved].target - values_[moved];
        values_[moved] = jumps_[moved].target;
        objective_ += problem_.obj[moved] * change;
        const auto col = problem_.matrix.col(moved);
        for (Index k = 0; k < col.size(); ++k) {
            const Index i = col.indices[k];
            const Real old_activity = rows_[i].activity;
            const Real new_activity = old_activity + col.values[k] * change;
            if (!std::isfinite(new_activity)) {
                return false;
            }
            const Real lower = problem_.row_lower[i];
            const Real upper = problem_.row_upper[i];
            // When no jump can violate the row, before or after this move, it adds
            // nothing to any score, and its entries need no visit (#895).
            if (std::min(old_activity, new_activity) - largest_shift_[i] >= lower &&
                std::max(old_activity, new_activity) + largest_shift_[i] <= upper) {
                if (!spend(1)) {
                    return false;
                }
                setActivity(i, new_activity);
                continue;
            }
            const auto row = problem_.matrix.row(i);
            if (!spend(1ULL + row.size())) {
                return false;
            }
            const auto& penalty = rows_[i];
            const Real base_change =
                penalty.cost(new_activity, lower, upper) - penalty.cost(old_activity, lower, upper);
            for (Index p = 0; p < row.size(); ++p) {
                const Index j = row.indices[p];
                auto& jump = jumps_[j];
                if (j == moved) {
                    continue;
                }
                if (jump.follows_rows) {
                    stale_.set(j, true);
                    continue;
                }
                if (jump.target == values_[j]) {
                    continue;
                }
                const Real shift = row.values[p] * (jump.target - values_[j]);
                const Real shifted_change = penalty.cost(new_activity + shift, lower, upper) -
                                            penalty.cost(old_activity + shift, lower, upper);
                jump.score += base_change - shifted_change;
                improving_.set(j, jump.score > kScoreTol);
            }
            setActivity(i, new_activity);
        }
        return refreshStaleJumps() && refreshJump(moved);
    }

    const LpProblem& problem_;
    std::span<const Real> start_;  // Empty: every column starts at 0.
    Deadline deadline_;
    bool fresh_targets_;
    std::uint64_t limit_;
    std::uint64_t objective_work_;  // Cap since the last better point. 0: no objective phase.
    std::uint64_t objective_limit_ = 0;
    std::uint64_t work_ = 0;
    std::uint64_t next_clock_check_ = 0;
    std::mt19937_64 rng_;
    std::vector<Real> values_;
    std::vector<Jump> jumps_;
    std::vector<RowPenalty> rows_;
    std::vector<Real> largest_shift_;
    DenseSet violated_;
    DenseSet improving_;
    DenseSet stale_;
    std::vector<Breakpoint> points_;
    std::optional<HeuristicSolution> best_;
    std::optional<HeuristicSolution> first_;  // Set once best_ is a later point.
    Real objective_ = 0.0;  // Of values_, kept up to date from the first point on.
    Real climbed_ = kInf;   // The objective of the last better point, checked or not.
    Real objective_weight_ = 0.0;
    bool jumps_ready_ = false;
    bool timed_out_ = false;
};

}  // namespace

PreRootJumpResult runPreRootFeasibilityJump(const LpProblem& problem, std::uint64_t seed,
                                            Deadline deadline, Int fresh_retries,
                                            Int fresh_work_per_nonzero, std::span<const Real> start,
                                            Int objective_work_per_nonzero) {
    if (!start.empty() && start.size() != static_cast<std::size_t>(problem.num_cols)) {
        throw std::invalid_argument(
            "runPreRootFeasibilityJump: the start point needs one value per column");
    }
    const bool has_objective = std::ranges::any_of(problem.obj, [](Real c) { return c != 0.0; });
    const std::uint64_t objective_work =
        has_objective ? static_cast<std::uint64_t>(std::max(0, objective_work_per_nonzero)) : 0;
    PreRootJumpResult result;
    for (Int t = 0; t <= fresh_retries && !result.solution && !deadline.passed(); ++t) {
        const std::uint64_t earlier = result.work;
        const bool fresh = t > 0;
        result = JumpSearch(problem, seed + static_cast<std::uint64_t>(t), deadline, fresh,
                            fresh ? static_cast<std::uint64_t>(fresh_work_per_nonzero)
                                  : kFirstWorkPerNonzero,
                            start, objective_work)
                     .run();
        result.work += earlier;
    }
    return result;
}

}  // namespace mipx::heuristic_detail
