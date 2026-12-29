#include "pre_root_local_mip.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// Ported from the author's mip-heuristics (MIT, commit b0eedf2), one worker without its
// shared pool. The method is Lin, Zou and Cai, "An Efficient Local Search Solver for Mixed
// Integer Programming", CP 2024, doi:10.4230/LIPIcs.CP.2024.19. Where the two differ, this
// follows mip-heuristics, which follows the authors' own code: rows are sampled, a row that
// stays violated scores its full weight, and a lift move ignores the tabu list.

namespace mipx::heuristic_detail {

namespace {

constexpr Real kFeasTol = 1e-6;
constexpr Real kObjectiveTol = 1e-9;  // By which a better point must be better.
constexpr Real kZero = 1e-15;
constexpr Real kScoreTol = 5e-7;            // Between two scores, sums of weights.
constexpr Real kViolationChange = 5e-7;     // Between two violations of a row.
constexpr std::uint64_t kPollWork = 65536;  // Work, or steps, between looks at the clock.
constexpr Real kConstructionShare = 0.1;    // Of the work limit.

constexpr Int kRestartSteps = 200000;     // Steps without progress before a restart.
constexpr Int kRebuildSteps = 100000;     // Steps between fresh row sums.
constexpr Int kFeasibleCheckSteps = 100;  // The same while feasible.
// Steps before a random walk, counted from the last better point or return to feasibility.
constexpr Int kPlateauSteps = 5000;
constexpr Int kMaxRandomWalks = 20;
constexpr Real kWalkShare = 0.2;  // Share of the integer columns a random walk moves.
constexpr Real kWalkWindow = 64.0;

constexpr Real kSmoothShare = 3e-4;
constexpr Index kViolatedRows = 12;
constexpr Int kViolatedMoves = 2250;
constexpr Int kSatisfiedMoves = 80;
constexpr Index kFlips = 5000;
constexpr Int kEasyColumns = 5;
constexpr Int kTabuBase = 3;
constexpr Int kTabuRange = 10;
constexpr Int kTightPerColumn = 4;  // Of the construction.

Real violationOf(Real activity, Real lower, Real upper) {
    return std::max(0.0, activity - upper) + std::max(0.0, lower - activity);
}

// A set of rows with O(1) changes, read by position.
class IndexSet {
public:
    explicit IndexSet(Index n) : position_(n, -1) { items_.reserve(n); }

    void add(Index i) {
        if (position_[i] < 0) {
            position_[i] = static_cast<Index>(items_.size());
            items_.push_back(i);
        }
    }

    void remove(Index i) {
        const Index at = position_[i];
        if (at >= 0) {
            items_[at] = items_.back();
            position_[items_[at]] = at;
            items_.pop_back();
            position_[i] = -1;
        }
    }

    void clear() {
        for (const Index i : items_) {
            position_[i] = -1;
        }
        items_.clear();
    }

    [[nodiscard]] bool contains(Index i) const { return position_[i] >= 0; }
    [[nodiscard]] bool empty() const { return items_.empty(); }
    [[nodiscard]] Index size() const { return static_cast<Index>(items_.size()); }
    [[nodiscard]] const std::vector<Index>& items() const { return items_; }

private:
    std::vector<Index> items_;
    std::vector<Index> position_;  // -1 when absent.
};

struct Move {
    Index col = -1;
    Real value = 0.0;
    Real score = -kInf;
    Real bonus = 0.0;
};

class LocalMipSearch {
public:
    LocalMipSearch(const LpProblem& problem, std::uint64_t seed, Deadline deadline,
                   std::uint64_t max_work, std::uint64_t stall_work)
        : problem_(problem),
          deadline_(deadline),
          max_work_(max_work),
          stall_work_(stall_work),
          rng_(seed),
          lower_(problem.col_lower.begin(), problem.col_lower.end()),
          upper_(problem.col_upper.begin(), problem.col_upper.end()),
          integer_(problem.num_cols, 0),
          binary_(problem.num_cols, 0),
          value_(problem.num_cols, 0.0),
          activity_(problem.num_rows, 0.0),
          weight_(problem.num_rows, 1),
          violated_(problem.num_rows),
          satisfied_(problem.num_rows),
          row_violation_(problem.num_rows, -1.0),
          tabu_up_(problem.num_cols, 0),
          tabu_down_(problem.num_cols, 0),
          lift_target_(problem.num_cols, 0.0),
          lift_score_(problem.num_cols, 0.0),
          lift_stale_(problem.num_cols, 1),
          lift_listed_(problem.num_cols, 0) {
        for (Index j = 0; j < problem.num_cols; ++j) {
            integer_[j] = problem.col_type[j] != VarType::Continuous ? 1 : 0;
            if (integer_[j] != 0) {
                lower_[j] = std::ceil(lower_[j] - kFeasTol);
                upper_[j] = std::floor(upper_[j] + kFeasTol);
            }
            empty_domain_ = empty_domain_ || lower_[j] > upper_[j];
            if (integer_[j] != 0 && lower_[j] == 0.0 && upper_[j] == 1.0) {
                binary_[j] = 1;
                binaries_.push_back(j);
            }
            if (std::abs(problem.obj[j]) >= kZero) {
                costed_.push_back(j);
            }
        }
        buildCostedRows();
    }

    PreRootLocalMipResult run(std::span<const Real> start) {
        PreRootLocalMipResult result;
        if (empty_domain_ || problem_.num_cols == 0) {
            return result;
        }
        given_start_ = !start.empty();
        if (!given_start_) {
            construct();
        } else {
            for (Index j = 0; j < problem_.num_cols; ++j) {
                value_[j] = toDomain(j, std::isfinite(start[j]) ? start[j] : 0.0);
            }
        }
        search();
        if (found_) {
            result.solution = asSolution(std::move(best_value_));
        }
        if (!first_value_.empty()) {
            result.first = asSolution(std::move(first_value_));
        }
        result.work = work_;
        result.first_work = first_work_;
        result.timed_out = timed_out_;
        return result;
    }

private:
    // The running objective drifts; a point's own is summed afresh.
    [[nodiscard]] HeuristicSolution asSolution(std::vector<Real> values) const {
        Real objective = problem_.obj_offset;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            objective += problem_.obj[j] * values[j];
        }
        return {std::move(values), objective};
    }

    // The entries of each row whose column has a cost: the others' lift score is always 0,
    // so a move need not mark them.
    void buildCostedRows() {
        costed_start_.reserve(static_cast<std::size_t>(problem_.num_rows) + 1);
        costed_start_.push_back(0);
        for (Index i = 0; i < problem_.num_rows; ++i) {
            for (const Index j : problem_.matrix.row(i).indices) {
                if (std::abs(problem_.obj[j]) >= kZero) {
                    costed_index_.push_back(j);
                }
            }
            costed_start_.push_back(costed_index_.size());
        }
    }

    std::uint64_t pick(std::uint64_t n) { return rng_() % n; }

    // Uniform on [0, 1), the same with every standard library.
    Real coin() { return static_cast<Real>(rng_() >> 11) * 0x1.0p-53; }

    [[nodiscard]] Real toDomain(Index j, Real v) const {
        return std::max(lower_[j], std::min(upper_[j], integer_[j] != 0 ? std::round(v) : v));
    }

    [[nodiscard]] Real nearestZero(Index j) const { return toDomain(j, 0.0); }

    [[nodiscard]] bool isViolated(Index i, Real activity) const {
        return activity > problem_.row_upper[i] + kFeasTol ||
               activity < problem_.row_lower[i] - kFeasTol;
    }

    [[nodiscard]] bool isEquality(Index i) const {
        return problem_.row_lower[i] == problem_.row_upper[i];
    }

    // --- The start ---

    // Each column once, the longest first: the value among its bounds, the one nearest 0 and
    // up to four tight moves that leaves the fewest rows violated, then the least violation.
    void construct() {
        for (Index j = 0; j < problem_.num_cols; ++j) {
            value_[j] = nearestZero(j);
        }
        const auto limit =
            static_cast<std::uint64_t>(static_cast<Real>(max_work_) * kConstructionShare);
        sumRows();
        std::vector<std::pair<Index, std::uint32_t>> key(problem_.num_cols);
        std::vector<Index> order(problem_.num_cols);
        for (Index j = 0; j < problem_.num_cols; ++j) {
            order[j] = j;
            key[j] = {-problem_.matrix.col(j).size(), static_cast<std::uint32_t>(rng_())};
        }
        std::ranges::sort(
            order, [&](Index a, Index b) { return std::pair(key[a], a) < std::pair(key[b], b); });

        std::uint64_t next_poll = work_ + kPollWork;
        std::vector<Real> candidates;
        for (const Index j : order) {
            if (work_ >= limit) {
                break;
            }
            if (work_ >= next_poll) {
                if (deadline_.passed()) {
                    break;  // The search polls at once, and ends there.
                }
                next_poll = work_ + kPollWork;
            }
            candidates.clear();
            for (const Real bound : {lower_[j], upper_[j]}) {
                if (std::isfinite(bound)) {
                    candidates.push_back(bound);
                }
            }
            const auto col = problem_.matrix.col(j);
            work_ += col.size() + 1;
            Int tight = 0;
            for (Index p = 0; p < col.size() && tight < kTightPerColumn; ++p) {
                const Index i = col.indices[p];
                if (!isViolated(i, activity_[i]) || std::abs(col.values[p]) < kZero) {
                    continue;
                }
                const Real shift = violatedShift(i, j, col.values[p]);
                if (std::abs(shift) >= kZero) {
                    candidates.push_back(toDomain(j, value_[j] + shift));
                    ++tight;
                }
            }
            constructColumn(j, candidates, limit);
        }
    }

    void constructColumn(Index j, std::span<const Real> candidates, std::uint64_t limit) {
        const auto col = problem_.matrix.col(j);
        Real best = value_[j];
        Real best_change = 0.0;
        Int best_rows = 0;
        for (const Real candidate : candidates) {
            const Real delta = candidate - value_[j];
            if (!std::isfinite(candidate) || std::abs(delta) < kZero) {
                continue;
            }
            work_ += col.size();
            Real change = 0.0;
            Int rows = 0;
            for (Index p = 0; p < col.size(); ++p) {
                const Index i = col.indices[p];
                const Real after = activity_[i] + col.values[p] * delta;
                change += violationOf(after, problem_.row_lower[i], problem_.row_upper[i]) -
                          violationOf(activity_[i], problem_.row_lower[i], problem_.row_upper[i]);
                rows += static_cast<Int>(isViolated(i, activity_[i])) -
                        static_cast<Int>(isViolated(i, after));
            }
            if (rows > best_rows || (rows == best_rows && change < best_change - 1e-12)) {
                best = candidate;
                best_change = change;
                best_rows = rows;
            }
            if (work_ >= limit) {
                break;
            }
        }
        const Real delta = best - value_[j];
        if (std::abs(delta) > kZero) {
            work_ += col.size();
            value_[j] = best;
            for (Index p = 0; p < col.size(); ++p) {
                activity_[col.indices[p]] += col.values[p] * delta;
            }
        }
    }

    // The shift that satisfies a violated row, rounded away from 0 for an integer column.
    [[nodiscard]] Real violatedShift(Index i, Index j, Real coefficient) const {
        const Real gap = activity_[i] > problem_.row_upper[i] + kFeasTol
                             ? activity_[i] - problem_.row_upper[i]
                             : activity_[i] - problem_.row_lower[i];
        Real shift = -gap / coefficient;
        if (integer_[j] != 0) {
            shift = shift > 0.0 ? std::ceil(shift) : std::floor(shift);
        }
        return std::clamp(value_[j] + shift, lower_[j], upper_[j]) - value_[j];
    }

    // --- The state ---

    void sumRows() {
        work_ += static_cast<std::uint64_t>(problem_.matrix.numNonzeros()) + problem_.num_rows;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            activity_[i] = rowActivity(i);
        }
    }

    [[nodiscard]] Real rowActivity(Index i) const {
        const auto row = problem_.matrix.row(i);
        Real sum = 0.0;
        for (Index p = 0; p < row.size(); ++p) {
            sum += row.values[p] * value_[row.indices[p]];
        }
        return sum;
    }

    // Fresh row sums, and the two sets from them. True when no row is violated.
    bool recheck() {
        sumRows();
        violated_.clear();
        satisfied_.clear();
        for (Index i = 0; i < problem_.num_rows; ++i) {
            if (isViolated(i, activity_[i])) {
                violated_.add(i);
            } else if (!isEquality(i)) {
                satisfied_.add(i);
            }
        }
        return violated_.empty();
    }

    void rebuild() {
        was_infeasible_ = true;
        feasible_steps_ = 0;
        recheck();
        staleAllLifts();
        work_ += problem_.num_cols;
        objective_ = problem_.obj_offset;
        for (const Index j : costed_) {
            objective_ += problem_.obj[j] * value_[j];
        }
    }

    void apply(const Move& move) {
        const Index j = move.col;
        const Real delta = move.value - value_[j];
        auto& tabu = delta > 0.0 ? tabu_down_ : tabu_up_;
        tabu[j] = step_ + kTabuBase + static_cast<std::int64_t>(pick(kTabuRange));
        if (std::abs(delta) < kZero) {
            return;
        }
        value_[j] = move.value;
        objective_ += problem_.obj[j] * delta;
        const auto col = problem_.matrix.col(j);
        work_ += col.size();
        // While infeasible the lifts are not read, and the next feasible state renews them all.
        const bool mark = !was_infeasible_ && !all_lifts_stale_;
        if (mark) {
            staleLift(j);
        }
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            activity_[i] += col.values[p] * delta;
            const bool now = isViolated(i, activity_[i]);
            if (now != violated_.contains(i)) {
                if (now) {
                    violated_.add(i);
                    satisfied_.remove(i);
                } else {
                    violated_.remove(i);
                    if (!isEquality(i)) {
                        satisfied_.add(i);
                    }
                }
            }
            if (mark) {
                work_ += costed_start_[i + 1] - costed_start_[i];
                for (std::size_t k = costed_start_[i]; k < costed_start_[i + 1]; ++k) {
                    staleLift(costed_index_[k]);
                }
            }
        }
    }

    // --- Lift moves: the furthest a column can go for the objective with every row kept ---

    void staleLift(Index j) {
        if (lift_stale_[j] == 0) {
            lift_stale_[j] = 1;
            stale_lifts_.push_back(j);
        }
    }

    void staleAllLifts() {
        work_ += costed_.size();
        all_lifts_stale_ = true;
        stale_lifts_.clear();
        lifts_.clear();
        for (const Index j : costed_) {
            lift_stale_[j] = 1;
            lift_listed_[j] = 0;
        }
    }

    void renewLifts() {
        for (const Index j : all_lifts_stale_ ? costed_ : stale_lifts_) {
            if (lift_stale_[j] != 0) {
                renewLift(j);
            }
        }
        stale_lifts_.clear();
        all_lifts_stale_ = false;
    }

    // Whether a row of the column is violated with the column at `value`.
    bool breaksRow(Index j, Real value) {
        const auto col = problem_.matrix.col(j);
        work_ += col.size();
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            if (isViolated(i, activity_[i] + col.values[p] * (value - value_[j]))) {
                return true;
            }
        }
        return false;
    }

    void renewLift(Index j) {
        lift_stale_[j] = 0;
        lift_score_[j] = 0.0;
        const Real cost = problem_.obj[j];
        if (std::abs(cost) >= kZero) {
            Real lo = lower_[j];
            Real hi = upper_[j];
            const auto col = problem_.matrix.col(j);
            work_ += col.size();
            for (Index p = 0; p < col.size(); ++p) {
                const Index i = col.indices[p];
                const Real a = col.values[p];
                if (std::abs(a) < kZero) {
                    continue;
                }
                const Real rest = activity_[i] - a * value_[j];
                // An infinite side gives an infinite bound, which binds nothing.
                const Real at_lower = (problem_.row_lower[i] - rest) / a;
                const Real at_upper = (problem_.row_upper[i] - rest) / a;
                lo = std::max(lo, a > 0.0 ? at_lower : at_upper);
                hi = std::min(hi, a > 0.0 ? at_upper : at_lower);
            }
            const Real exact_lo = lo;
            const Real exact_hi = hi;
            if (integer_[j] != 0) {
                lo = std::ceil(lo - kFeasTol);
                hi = std::floor(hi + kFeasTol);
            }
            Real target = toDomain(j, cost > 0.0 ? lo : hi);
            // Unlike the reference: the rounding's tolerance is the column's, so a large
            // coefficient can make it break a row. One step back is inside the range.
            if (integer_[j] != 0 && (target < exact_lo || target > exact_hi) &&
                breaksRow(j, target)) {
                target += cost > 0.0 ? 1.0 : -1.0;
            }
            if (lo <= hi && std::isfinite(target) && std::abs(target - value_[j]) >= kZero) {
                lift_target_[j] = target;
                lift_score_[j] = -cost * (target - value_[j]);
            }
        }
        // A column that stops gaining leaves the list when it is next read.
        if (lift_score_[j] > 0.0 && lift_listed_[j] == 0) {
            lift_listed_[j] = 1;
            lifts_.push_back(j);
        }
    }

    // The lift that gains most, tabu or not: it can only improve a feasible point.
    Move bestLift() {
        renewLifts();
        Move best;
        best.score = 0.0;
        work_ += lifts_.size();
        std::erase_if(lifts_, [&](Index j) {
            if (lift_score_[j] <= 0.0) {
                lift_listed_[j] = 0;
                return true;
            }
            if (lift_score_[j] > best.score) {
                best = {j, lift_target_[j], lift_score_[j], 0.0};
            }
            return false;
        });
        return best;
    }

    // --- Moves and their scores ---

    // The shift of a column that brings one row to its nearest side.
    [[nodiscard]] Real tightShift(Index i, Index j, Real coefficient) const {
        if (std::abs(coefficient) < kZero) {
            return 0.0;
        }
        const Real above = activity_[i] - problem_.row_upper[i];
        const Real below = activity_[i] - problem_.row_lower[i];
        const bool violated = isViolated(i, activity_[i]);
        Real gap = std::abs(above) <= std::abs(below) ? above : below;
        if (violated) {
            gap = activity_[i] > problem_.row_upper[i] + kFeasTol ? above : below;
        }
        Real shift = -gap / coefficient;
        if (integer_[j] != 0) {
            // An equality is missed by either rounding, so it keeps the sign rule of the
            // reference. Else a violated row is reached and a satisfied one not left.
            const bool down =
                isEquality(i) ? coefficient > 0.0 : (violated ? shift <= 0.0 : shift > 0.0);
            shift = down ? std::floor(shift) : std::ceil(shift);
        }
        return std::clamp(value_[j] + shift, lower_[j], upper_[j]) - value_[j];
    }

    // The shift that takes one column alone just past the best objective.
    [[nodiscard]] Real breakthroughShift(Index j) const {
        if (objective_ < best_objective_ - kObjectiveTol) {
            return 0.0;
        }
        const Real cost = problem_.obj[j];
        Real shift = -(objective_ - best_objective_ + kObjectiveTol) / cost;
        if (integer_[j] != 0) {
            shift = cost > 0.0 ? std::floor(shift) : std::ceil(shift);
        }
        return std::clamp(value_[j] + shift, lower_[j], upper_[j]) - value_[j];
    }

    void addShift(Index j, Real shift) { addValue(j, toDomain(j, value_[j] + shift)); }

    void addValue(Index j, Real value) {
        if (std::isfinite(value) && std::abs(value - value_[j]) >= kZero) {
            batch_.emplace_back(j, value);
        }
    }

    void addTightMoves(Index i, Int& budget) {
        const auto row = problem_.matrix.row(i);
        for (Index p = 0; p < row.size() && budget > 0; ++p, --budget) {
            ++work_;
            addShift(row.indices[p], tightShift(i, row.indices[p], row.values[p]));
        }
    }

    [[nodiscard]] bool beatsBest(Index j, Real value) const {
        return found_ &&
               objective_ + problem_.obj[j] * (value - value_[j]) < best_objective_ - kObjectiveTol;
    }

    // The score: weights of the rows and the objective made better, less those made worse.
    // The bonus breaks ties: a point past the best, and rows brought strictly inside.
    Move scored(Index j, Real value) {
        const Real delta = value - value_[j];
        const Real gain = -problem_.obj[j] * delta;
        const auto objective_weight = static_cast<Real>(objective_weight_);
        Move move{j, value, 0.0, beatsBest(j, value) ? objective_weight : 0.0};
        if (std::abs(gain) > kObjectiveTol) {
            move.score = gain > 0.0 ? objective_weight : -objective_weight;
        }
        const auto col = problem_.matrix.col(j);
        work_ += col.size();
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            const Real lower = problem_.row_lower[i];
            const Real upper = problem_.row_upper[i];
            const Real old_activity = activity_[i];
            const Real new_activity = old_activity + col.values[p] * delta;
            if (row_violation_[i] < 0.0) {
                row_violation_[i] = violationOf(old_activity, lower, upper);
                scored_rows_.push_back(i);
            }
            const Real old_violation = row_violation_[i];
            const Real new_violation = violationOf(new_activity, lower, upper);
            const auto weight = static_cast<Real>(weight_[i]);
            const bool was = old_violation > kFeasTol;
            const bool now = new_violation > kFeasTol;
            if (was != now) {
                move.score += was ? weight : -weight;
            } else if (was && std::abs(new_violation - old_violation) > kViolationChange) {
                move.score += new_violation < old_violation ? weight : -weight;
            }
            const auto inside = [&](Real activity) {
                return activity < upper - kFeasTol && activity > lower + kFeasTol;
            };
            if (!now && inside(new_activity) && !inside(old_activity)) {
                move.bonus += weight;
            }
        }
        return move;
    }

    // The best move of the batch that is not tabu. With `aspire`, a tabu move that beats the
    // best point counts too.
    Move bestOfBatch(bool aspire) {
        Move best;
        work_ += batch_.size();
        for (const auto& [j, value] : batch_) {
            const auto until = value > value_[j] ? tabu_up_[j] : tabu_down_[j];
            if (step_ < until && !(aspire && beatsBest(j, value))) {
                continue;
            }
            const Move move = scored(j, value);
            if (move.score > best.score + kScoreTol ||
                (move.score > best.score - kScoreTol && move.bonus > best.bonus)) {
                best = move;
            }
        }
        forgetViolations();
        return best;
    }

    void forgetViolations() {
        for (const Index i : scored_rows_) {
            row_violation_[i] = -1.0;
        }
        scored_rows_.clear();
    }

    // Weights go up at a local optimum: the violated rows', or the objective's when there
    // are none. Seldom, those of the satisfied rows go down instead.
    void updateWeights() {
        if (coin() >= kSmoothShare) {
            if (violated_.empty()) {
                ++objective_weight_;
            }
            work_ += violated_.size();
            for (const Index i : violated_.items()) {
                ++weight_[i];
            }
            return;
        }
        if (found_ && objective_ < best_objective_ && objective_weight_ > 1) {
            --objective_weight_;
        }
        work_ += satisfied_.size();
        for (const Index i : satisfied_.items()) {
            weight_[i] = std::max<std::uint64_t>(weight_[i] - 1, 1);
        }
    }

    void sampleViolatedRows() {
        sampled_.clear();
        const Index sample = std::min(3 * kViolatedRows, violated_.size());
        for (Index s = 0; s < sample; ++s) {
            sampled_.push_back(sample == violated_.size()
                                   ? violated_.items()[s]
                                   : violated_.items()[pick(violated_.size())]);
        }
        if (std::ssize(sampled_) > kViolatedRows) {
            std::partial_sort(sampled_.begin(), sampled_.begin() + kViolatedRows, sampled_.end(),
                              [&](Index a, Index b) { return weight_[a] > weight_[b]; });
            sampled_.resize(kViolatedRows);
        }
    }

    // The paper's Algorithm 2, also run from a feasible point no lift improves. Each stage
    // is tried only when those before it give no move with a positive score.
    Move explore() {
        // However the feasible state was lost: the lifts are not marked until the next one.
        if (!violated_.empty() && !was_infeasible_ && !all_lifts_stale_) {
            staleAllLifts();
        }
        was_infeasible_ = !violated_.empty();

        // Tight moves in violated rows, and breakthrough moves once there is a point.
        batch_.clear();
        sampleViolatedRows();
        Int budget = kViolatedMoves;
        for (const Index i : sampled_) {
            addTightMoves(i, budget);
        }
        if (found_) {
            work_ += costed_.size();
            for (const Index j : costed_) {
                addShift(j, breakthroughShift(j));
            }
        }
        Move best = bestOfBatch(true);
        if (best.score > kScoreTol) {
            return best;
        }

        // Tight moves in a satisfied row.
        if (!satisfied_.empty()) {
            batch_.clear();
            budget = kSatisfiedMoves;
            addTightMoves(satisfied_.items()[pick(satisfied_.size())], budget);
            takeBetter(best, bestOfBatch(false));
        }
        if (best.score > kScoreTol) {
            return best;
        }

        // Flips of binary columns.
        if (!binaries_.empty()) {
            batch_.clear();
            const std::size_t offset = pick(binaries_.size());
            const std::size_t count = std::min<std::size_t>(binaries_.size(), kFlips);
            for (std::size_t k = 0; k < count; ++k) {
                const Index j = binaries_[(offset + k) % binaries_.size()];
                addValue(j, value_[j] < 0.5 ? 1.0 : 0.0);
            }
            takeBetter(best, bestOfBatch(true));
        }
        if (best.score > kScoreTol) {
            return best;
        }

        // A local optimum: new weights, then the least bad move of one violated row.
        updateWeights();
        if (!violated_.empty()) {
            batch_.clear();
            const Index i = violated_.items()[pick(violated_.size())];
            budget = std::numeric_limits<Int>::max();
            addTightMoves(i, budget);
            const Move fallback = bestOfBatch(false);
            if (fallback.col >= 0 &&
                (best.col < 0 || fallback.score > best.score + kScoreTol ||
                 (fallback.score > best.score - kScoreTol && fallback.bonus > best.bonus))) {
                best = fallback;
            }
        }
        if (best.col < 0 && !violated_.empty()) {
            best = randomMove(violated_.items()[pick(violated_.size())]);
        }
        return best.col >= 0 ? best : easyMove();
    }

    static void takeBetter(Move& best, const Move& other) {
        if (other.col >= 0 && other.score > best.score + kScoreTol) {
            best = other;
        }
    }

    // A small random step of one column of a row.
    Move randomMove(Index i) {
        const auto row = problem_.matrix.row(i);
        if (row.size() == 0) {
            return {};
        }
        const Index j = row.indices[pick(row.size())];
        Real value;
        if (binary_[j] != 0) {
            value = value_[j] < 0.5 ? 1.0 : 0.0;
        } else if (integer_[j] != 0) {
            value = toDomain(j, value_[j] + (pick(2) == 0 ? 1.0 : -1.0));
        } else {
            const Real range =
                std::isfinite(lower_[j]) ? std::min(upper_[j], lower_[j] + 1e6) - lower_[j] : 1e6;
            value = toDomain(j, value_[j] + (coin() - 0.5) * 0.2 * range);
        }
        if (std::abs(value - value_[j]) <= kZero) {
            return {};
        }
        const Move move = scored(j, value);
        forgetViolations();
        return move;
    }

    // A few random columns to 0, a bound or the middle.
    Move easyMove() {
        batch_.clear();
        for (Int s = 0; s < std::min<Int>(kEasyColumns, problem_.num_cols); ++s) {
            const auto j = static_cast<Index>(pick(problem_.num_cols));
            addValue(j, nearestZero(j));
            if (lower_[j] < 0.0) {
                addValue(j, lower_[j]);
            }
            if (upper_[j] > 0.0) {
                addValue(j, upper_[j]);
            }
            if (integer_[j] == 0) {
                addValue(j, 0.5 * (lower_[j] + upper_[j]));
            }
        }
        return bestOfBatch(false);
    }

    // --- The search ---

    // Moves a fifth of the integer columns to another value each, drawn evenly.
    void randomWalk() {
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (integer_[j] == 0 || coin() > kWalkShare) {
                continue;
            }
            if (binary_[j] != 0) {
                value_[j] = value_[j] < 0.5 ? 1.0 : 0.0;
                continue;
            }
            Real lo = lower_[j];
            Real hi = upper_[j];
            if (!std::isfinite(lo) || !std::isfinite(hi) || hi - lo > 1e18) {
                lo = value_[j] - kWalkWindow;
                hi = value_[j] + kWalkWindow;
            }
            if (hi - lo >= 1.0) {
                const Real shift = 1.0 + std::floor(coin() * (hi - lo));
                value_[j] = toDomain(j, lo + std::fmod(value_[j] - lo + shift, hi - lo + 1.0));
            }
        }
        std::ranges::fill(weight_, 1);
        objective_weight_ = 1;
        rebuild();
    }

    // From the best point and from a random one in turn.
    void restart() {
        ++restarts_;
        if (found_ && restarts_ % 2 == 1) {
            value_ = best_value_;
        } else {
            for (Index j = 0; j < problem_.num_cols; ++j) {
                if (binary_[j] != 0) {
                    value_[j] = pick(2) == 0 ? 0.0 : 1.0;
                } else if (integer_[j] != 0) {
                    const Real lo = std::max(lower_[j], -1e8);
                    const Real hi = std::min(upper_[j], lo + 100.0);
                    value_[j] = toDomain(j, lo + coin() * (hi - lo));
                } else {
                    const Real lo = std::isfinite(lower_[j]) ? lower_[j] : -1e6;
                    const Real hi = std::isfinite(upper_[j]) ? upper_[j] : lo + 1e6;
                    value_[j] = toDomain(j, hi > lo ? lo + coin() * (hi - lo) : lo);
                }
            }
        }
        rebuild();
        std::ranges::fill(tabu_up_, 0);
        std::ranges::fill(tabu_down_, 0);
    }

    [[nodiscard]] bool isBetter() const {
        return !found_ || objective_ < best_objective_ - kObjectiveTol;
    }

    // Keeps the present point if it is better than the best, and feasible on fresh row sums.
    bool keepIfBetter() {
        if (!violated_.empty() || !isBetter() || !recheck()) {
            return false;
        }
        keepPoint();
        return true;
    }

    // The caller has found it feasible on fresh row sums, and better than the best.
    void keepPoint() {
        if (!found_) {
            first_work_ = work_;
            best_is_start_ = given_start_ && step_ == 0;
        } else if (best_is_start_) {
            best_is_start_ = false;
        } else if (first_value_.empty()) {
            first_value_ = std::move(best_value_);
        }
        found_ = true;
        best_objective_ = objective_;
        best_value_ = value_;
        best_work_ = work_;
        idle_steps_ = 0;
        walks_ = 0;
    }

    // One step from a feasible point. False when the search has nothing left to try.
    bool feasibleStep() {
        const bool check = was_infeasible_ || feasible_steps_ % kFeasibleCheckSteps == 0;
        was_infeasible_ = false;
        ++feasible_steps_;
        if (check && !recheck()) {
            return true;
        }
        // The first point always comes here, as it was reached from an infeasible one.
        if (check && isBetter()) {
            keepPoint();
            if (stall_work_ == 0) {
                return false;
            }
        }
        // Unlike the reference, which checks every better point with a pass over the model: a
        // run of lifts keeps its points at the checks above and at its end.
        Move move = bestLift();
        if (move.col < 0) {
            if (!check) {
                keepIfBetter();
                if (!violated_.empty()) {
                    return true;
                }
            }
            move = explore();
        }
        if (move.col >= 0) {
            apply(move);
            ++idle_steps_;
        }
        if (idle_steps_ >= kPlateauSteps && !keepIfBetter()) {
            if (walks_ >= kMaxRandomWalks) {
                return false;
            }
            ++walks_;
            idle_steps_ = 0;
            randomWalk();
        }
        return true;
    }

    void search() {
        rebuild();
        std::uint64_t next_poll = 0;
        std::uint64_t steps_since_poll = 0;
        for (step_ = 0; work_ < max_work_; ++step_) {
            if (found_ && work_ - best_work_ >= stall_work_ && !keepIfBetter()) {
                return;
            }
            if (work_ >= next_poll || ++steps_since_poll > kPollWork) {
                if (deadline_.passed()) {
                    timed_out_ = true;
                    break;
                }
                next_poll = work_ + kPollWork;
                steps_since_poll = 0;
            }
            const std::uint64_t before = work_;
            if (violated_.empty()) {
                if (!feasibleStep()) {
                    return;
                }
            } else if (const Move move = explore(); move.col >= 0) {
                apply(move);
                idle_steps_ = violated_.empty() ? 0 : idle_steps_ + 1;
            }
            if (step_ > 0 && step_ % kRebuildSteps == 0) {
                rebuild();
            }
            // Without rows, costs or a column to move, a step looks at nothing.
            if (work_ == before) {
                ++work_;
            }
            if (idle_steps_ >= kRestartSteps) {
                idle_steps_ = 0;
                restart();
            }
        }
        keepIfBetter();
    }

    const LpProblem& problem_;
    Deadline deadline_;
    std::uint64_t max_work_;
    std::uint64_t stall_work_;
    std::mt19937_64 rng_;

    std::vector<Real> lower_;  // An integer column's bounds are rounded inwards.
    std::vector<Real> upper_;
    std::vector<std::uint8_t> integer_;
    std::vector<std::uint8_t> binary_;  // An integer column on [0, 1].
    std::vector<Index> binaries_;
    std::vector<Index> costed_;
    std::vector<std::size_t> costed_start_;
    std::vector<Index> costed_index_;
    bool empty_domain_ = false;

    std::vector<Real> value_;
    std::vector<Real> activity_;
    Real objective_ = 0.0;
    std::vector<std::uint64_t> weight_;
    std::uint64_t objective_weight_ = 1;
    IndexSet violated_;
    IndexSet satisfied_;               // Without the equalities.
    std::vector<Real> row_violation_;  // Of the rows this batch has scored, else -1.
    std::vector<Index> scored_rows_;
    std::vector<std::int64_t> tabu_up_;  // The step from which the column may go up again.
    std::vector<std::int64_t> tabu_down_;

    std::vector<Real> lift_target_;
    std::vector<Real> lift_score_;
    std::vector<std::uint8_t> lift_stale_;
    std::vector<std::uint8_t> lift_listed_;
    std::vector<Index> stale_lifts_;
    std::vector<Index> lifts_;  // The columns with a positive score, and some without.
    bool all_lifts_stale_ = true;

    std::vector<std::pair<Index, Real>> batch_;
    std::vector<Index> sampled_;

    std::int64_t step_ = 0;
    std::uint64_t work_ = 0;
    std::uint64_t best_work_ = 0;
    std::uint64_t first_work_ = 0;
    bool timed_out_ = false;
    bool was_infeasible_ = true;  // Whether the last move came from an infeasible point.
    Int feasible_steps_ = 0;
    Int idle_steps_ = 0;
    Int walks_ = 0;
    Int restarts_ = 0;

    bool found_ = false;
    Real best_objective_ = kInf;
    std::vector<Real> best_value_;
    std::vector<Real> first_value_;  // Once there is a better one.
    bool given_start_ = false;
    bool best_is_start_ = false;  // The caller's own point: not one to give back as the first.
};

}  // namespace

PreRootLocalMipResult runPreRootLocalMip(const LpProblem& problem, std::uint64_t seed,
                                         Deadline deadline, std::uint64_t max_work,
                                         std::uint64_t stall_work, std::span<const Real> start) {
    if (!start.empty() && start.size() != static_cast<std::size_t>(problem.num_cols)) {
        throw std::invalid_argument("runPreRootLocalMip: the start needs one value per column");
    }
    return LocalMipSearch(problem, seed, deadline, max_work, stall_work).run(start);
}

}  // namespace mipx::heuristic_detail
