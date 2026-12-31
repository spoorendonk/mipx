#include "set_local_search.h"

#include "../presolve/set_rows.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

// Umetani 2017 (arXiv 1604.08448), Algorithms 3 (4-FNLS) and 4 (WLS). The paper takes
// rows with 0/1 coefficients. Here a row's penalty is read at the sums a flip leads to, for
// any coefficient; on 0/1 rows that is the paper's evaluation.
//
// What the paper leaves open, and what this does:
// - The first weights, "sufficiently large": a violation as large as the row's largest
//   coefficient costs more than any one column.
// - The increase (12) while there is no feasible point, where z(x*) is infinite: the most
//   violated row gets its first weight on top, the others their share of it.
// - The rows of the neighbour list of a column at 0, which step 35 reads: made when first
//   needed, as those of a column at 1.
// - Ties go to the lowest column, in a neighbour list to the first.

namespace mipx::heuristic_detail {

namespace {

constexpr Real kInfinity = std::numeric_limits<Real>::infinity();
constexpr Real kFeasTol = 1e-6;
constexpr Real kRowTol = 1e-9;        // On the kept row sums, relative to the largest coefficient.
constexpr Real kObjectiveTol = 1e-9;  // By which a better point must be better.
constexpr Real kFirstWeight = 1.1;    // Times the largest cost.
constexpr Index kListPerRow = 5;      // The paper's alpha.
constexpr Real kNegativeShare = 0.1;  // Of the columns at 1, after a decrease of the weights.
constexpr std::uint64_t kPollWork = 65536;
constexpr std::uint64_t kRebuildPasses = 100;  // Passes over the matrix between fresh sums.
// Entries of the neighbour lists kept. Beyond it they are dropped and made again.
constexpr std::size_t kListEntries = std::size_t{1} << 26;

class SetLocalSearch {
public:
    SetLocalSearch(const LpProblem& problem, Deadline deadline, std::uint64_t max_work, Real cutoff)
        : problem_(problem),
          deadline_(deadline),
          max_work_(max_work),
          best_objective_(cutoff),
          value_(problem.num_cols, 0),
          penalty_(problem.num_cols, 0.0),
          sum_(problem.num_rows, 0.0),
          over_(problem.num_rows, 0.0),
          under_(problem.num_rows, 0.0),
          largest_(problem.num_rows, 0.0),
          first_weight_(problem.num_rows, 0.0),
          move_(problem.num_rows, 0.0),
          move_mark_(problem.num_rows, 0),
          second_(problem.num_rows, 0.0),
          second_mark_(problem.num_rows, 0),
          list_(problem.num_cols),
          common_(problem.num_cols, 0),
          partner_(problem.num_cols, -1),
          partner_change_(problem.num_cols, 0.0) {
        for (const Real cost : problem.obj) {
            largest_cost_ = std::max(largest_cost_, std::abs(cost));
        }
        if (largest_cost_ == 0.0) {
            largest_cost_ = 1.0;
        }
        for (Index i = 0; i < problem.num_rows; ++i) {
            for (const Real a : problem.matrix.row(i).values) {
                largest_[i] = std::max(largest_[i], std::abs(a));
            }
            if (largest_[i] > 0.0) {
                first_weight_[i] = kFirstWeight * largest_cost_ / largest_[i];
            }
        }
        over_ = first_weight_;
        under_ = first_weight_;
    }

    SetLocalSearchResult run() {
        SetLocalSearchResult result;
        rebuild();
        while (!stopped()) {
            if (work_ - rebuilt_at_ > kRebuildPasses * nonzeros()) {
                rebuild();
            }
            descend();
            ++result.descents;
            if (stopped()) {
                break;
            }
            // Nothing to raise is a point as good as the best, within the tolerance.
            if (reachesBest() || !raiseWeights()) {
                lowerWeights();
            }
        }
        result.work = work_;
        result.timed_out = timed_out_;
        if (!best_.empty()) {
            std::vector<Real> values(best_.begin(), best_.end());
            result.solution = HeuristicSolution{std::move(values), best_objective_};
        }
        return result;
    }

private:
    [[nodiscard]] std::uint64_t nonzeros() const {
        return static_cast<std::uint64_t>(problem_.matrix.numNonzeros()) + problem_.num_cols + 1;
    }

    bool stopped() {
        if (work_ >= max_work_) {
            return true;
        }
        if (!timed_out_ && work_ >= poll_at_) {
            poll_at_ = work_ + kPollWork;
            timed_out_ = deadline_.passed();
        }
        return timed_out_;
    }

    [[nodiscard]] Real violation(Index i, Real sum) const {
        return std::max({0.0, sum - problem_.row_upper[i], problem_.row_lower[i] - sum});
    }
    [[nodiscard]] Real price(Index i, Real sum) const {
        if (sum > problem_.row_upper[i]) {
            return over_[i] * (sum - problem_.row_upper[i]);
        }
        return sum < problem_.row_lower[i] ? under_[i] * (problem_.row_lower[i] - sum) : 0.0;
    }
    // What the moves u and v of row i's sum cost together beyond what they cost apart.
    [[nodiscard]] Real cross(Index i, Real u, Real v) const {
        const Real s = sum_[i];
        return (price(i, s + u + v) - price(i, s + u)) - (price(i, s + v) - price(i, s));
    }
    [[nodiscard]] Real step(Index j, Real a) const { return value_[j] != 0 ? -a : a; }
    // The change of the penalized objective when column j flips: (4) of the paper.
    [[nodiscard]] Real change(Index j) const { return step(j, problem_.obj[j]) + penalty_[j]; }
    [[nodiscard]] bool rowViolated(Index i) const {
        return violation(i, sum_[i]) > std::min(kRowTol * std::max(1.0, largest_[i]), kFeasTol);
    }
    // Whether no single flip leaves the row's sides, so that it adds nothing to penalty_.
    [[nodiscard]] bool quiet(Index i, Real sum) const {
        return sum - largest_[i] >= problem_.row_lower[i] &&
               sum + largest_[i] <= problem_.row_upper[i];
    }

    [[nodiscard]] Real prices() const {
        Real total = 0.0;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            total += price(i, sum_[i]);
        }
        return total;
    }
    // Whether the penalized objective is at least the best. raiseWeights() lifts it to the
    // best, so that without the slack for rounding it could stay just below for good.
    [[nodiscard]] bool reachesBest() const {
        const Real priced = prices();
        const Real size = std::max(1.0, std::abs(objective_) + priced);
        return objective_ + priced >= best_objective_ - kObjectiveTol * size;
    }

    // Row sums, objective and flip penalties afresh.
    void rebuild() {
        objective_ = problem_.obj_offset;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            objective_ += value_[j] != 0 ? problem_.obj[j] : 0.0;
        }
        std::ranges::fill(penalty_, 0.0);
        violated_ = 0;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            const auto row = problem_.matrix.row(i);
            Real sum = 0.0;
            for (Index p = 0; p < row.size(); ++p) {
                sum += value_[row.indices[p]] != 0 ? row.values[p] : 0.0;
            }
            sum_[i] = sum;
            violated_ += rowViolated(i) ? 1 : 0;
            const Real now = price(i, sum);
            for (Index p = 0; p < row.size(); ++p) {
                const Index j = row.indices[p];
                penalty_[j] += price(i, sum + step(j, row.values[p])) - now;
            }
        }
        work_ += 2 * nonzeros();
        rebuilt_at_ = work_;
    }

    void flip(Index j) {
        const auto col = problem_.matrix.col(j);
        objective_ += step(j, problem_.obj[j]);
        const Real back = -penalty_[j];
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            const Real before = sum_[i];
            const Real after = before + step(j, col.values[p]);
            violated_ -= rowViolated(i) ? 1 : 0;
            sum_[i] = after;
            violated_ += rowViolated(i) ? 1 : 0;
            if (quiet(i, before) && quiet(i, after)) {
                continue;
            }
            const auto row = problem_.matrix.row(i);
            const Real shift = price(i, before) - price(i, after);
            for (Index q = 0; q < row.size(); ++q) {
                const Index k = row.indices[q];
                const Real d = step(k, row.values[q]);
                penalty_[k] += (price(i, after + d) - price(i, before + d)) + shift;
            }
            work_ += row.size();
        }
        value_[j] ^= 1;
        penalty_[j] = back;
        work_ += col.size() + 1;
    }

    // Keeps the point when it is feasible and better than the best, on fresh sums.
    void keepIfBetter() {
        if (violated_ != 0 ||
            objective_ >= best_objective_ - kObjectiveTol * std::max(1.0, std::abs(objective_))) {
            return;
        }
        rebuild();
        for (Index i = 0; i < problem_.num_rows; ++i) {
            if (violation(i, sum_[i]) > kFeasTol) {
                return;
            }
        }
        if (objective_ < best_objective_) {
            best_objective_ = objective_;
            best_ = value_;
        }
    }

    // The neighbours of j: the columns that share most rows with it, most first.
    const std::vector<Index>& neighbours(Index j) {
        auto& list = list_[j];
        if (!list.empty()) {
            return list;
        }
        for (const Index i : problem_.matrix.col(j).indices) {
            const auto row = problem_.matrix.row(i);
            for (const Index k : row.indices) {
                if (common_[k]++ == 0 && k != j) {
                    list.push_back(k);
                }
            }
            work_ += row.size();
        }
        const auto size =
            std::min(list.size(), static_cast<std::size_t>(kListPerRow) * problem_.num_rows);
        std::ranges::partial_sort(list, list.begin() + static_cast<std::ptrdiff_t>(size), {},
                                  [this](Index k) { return std::pair(-common_[k], k); });
        for (const Index k : list) {
            common_[k] = 0;
        }
        common_[j] = 0;
        list.resize(size);
        list.shrink_to_fit();
        listed_ += size;
        return list;
    }

    void dropListsWhenFull() {
        if (listed_ > kListEntries) {
            for (auto& list : list_) {
                std::vector<Index>().swap(list);
            }
            listed_ = 0;
        }
    }

    // Writes the flip of j into move_, on top of what this mark's flips wrote before.
    void addMove(Index j) {
        const auto col = problem_.matrix.col(j);
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            if (move_mark_[i] != mark_) {
                move_mark_[i] = mark_;
                move_[i] = 0.0;
            }
            move_[i] += step(j, col.values[p]);
        }
        work_ += col.size();
    }

    // What flipping j costs beyond change(j) once the flips in move_ are made: (7).
    [[nodiscard]] Real crossed(Index j) {
        const auto col = problem_.matrix.col(j);
        Real total = 0.0;
        for (Index p = 0; p < col.size(); ++p) {
            const Index i = col.indices[p];
            if (move_mark_[i] == mark_) {
                total += cross(i, move_[i], step(j, col.values[p]));
            }
        }
        work_ += col.size();
        return total;
    }

    // The same for the swap of j and k, beyond what the swap costs alone.
    [[nodiscard]] Real crossedSwap(Index j, Index k) {
        const auto first = problem_.matrix.col(j);
        const auto second = problem_.matrix.col(k);
        ++second_now_;
        for (Index p = 0; p < first.size(); ++p) {
            second_mark_[first.indices[p]] = second_now_;
            second_[first.indices[p]] = step(j, first.values[p]);
        }
        Real total = 0.0;
        for (Index p = 0; p < second.size(); ++p) {
            const Index i = second.indices[p];
            const Real d = step(k, second.values[p]);
            if (second_mark_[i] == second_now_) {
                second_[i] += d;
            } else if (move_mark_[i] == mark_) {
                total += cross(i, move_[i], d);
            }
        }
        for (const Index i : first.indices) {
            if (move_mark_[i] == mark_) {
                total += cross(i, move_[i], second_[i]);
            }
        }
        work_ += 2 * first.size() + second.size();
        return total;
    }

    // The columns at 1 by rising key.
    template <class Key>
    void orderOnes(Key key) {
        order_.clear();
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (value_[j] != 0) {
                order_.emplace_back(key(j), j);
            }
        }
        std::ranges::sort(order_);
        work_ += problem_.num_cols;
    }

    bool flipOne() {
        Index best = -1;
        Real least = -tolerance_;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (const Real d = change(j); d < least) {
                least = d;
                best = j;
            }
        }
        work_ += problem_.num_cols;
        if (best < 0) {
            return false;
        }
        flip(best);
        return true;
    }

    bool swapOne() {
        orderOnes([this](Index j) { return change(j); });
        for (const auto& [own, j] : order_) {
            if (stopped()) {
                return false;
            }
            dropListsWhenFull();
            partner_[j] = -1;
            partner_change_[j] = kInfinity;
            ++mark_;
            addMove(j);
            for (const Index k : neighbours(j)) {
                if (value_[k] != 0) {
                    continue;
                }
                if (const Real d = own + change(k) + crossed(k); d < partner_change_[j]) {
                    partner_change_[j] = d;
                    partner_[j] = k;
                }
            }
            if (partner_change_[j] < -tolerance_) {
                flip(j);
                flip(partner_[j]);
                return true;
            }
        }
        return false;
    }

    // Two swaps at once. Only right after swapOne() found nothing: it reads the partners.
    bool swapTwo() {
        orderOnes([this](Index j) { return partner_change_[j]; });
        for (const auto& [own, j] : order_) {
            if (stopped() || partner_[j] < 0) {  // Those without a partner are last.
                return false;
            }
            dropListsWhenFull();
            const Index k = partner_[j];
            ++mark_;
            addMove(j);
            addMove(k);
            Index best = -1;
            Real least = -tolerance_;
            for (const Index l : neighbours(k)) {
                if (value_[l] == 0 || l == j || partner_[l] < 0 || partner_[l] == k) {
                    continue;
                }
                const Real d = own + partner_change_[l] + crossedSwap(l, partner_[l]);
                if (d < least) {
                    least = d;
                    best = l;
                }
            }
            if (best >= 0) {
                flip(j);
                flip(k);
                flip(best);
                flip(partner_[best]);
                return true;
            }
        }
        return false;
    }

    // To a local optimum under the weights as they are: Algorithm 3.
    void descend() {
        const Real heaviest = std::max(std::ranges::max(over_), std::ranges::max(under_));
        tolerance_ = 1e-9 * largest_cost_ + 1e-13 * heaviest;
        keepIfBetter();
        while (!stopped() && (flipOne() || swapOne() || swapTwo())) {
            keepIfBetter();
        }
    }

    // By the factor that makes it pay to set a tenth of the columns at 1 to 0.
    void lowerWeights() {
        std::vector<Real> ratio;
        std::size_t ones = 0;
        for (Index j = 0; j < problem_.num_cols; ++j) {
            if (value_[j] != 0) {
                ++ones;
                if (problem_.obj[j] > 0.0 && penalty_[j] > 0.0) {
                    ratio.push_back(problem_.obj[j] / penalty_[j]);
                }
            }
        }
        Real factor = 0.5;  // When no factor does that.
        const auto wanted = static_cast<std::size_t>(
            std::ceil(kNegativeShare * static_cast<Real>(std::max<std::size_t>(ones, 1))));
        if (ratio.size() >= wanted) {
            const auto nth = ratio.begin() + static_cast<std::ptrdiff_t>(wanted - 1);
            std::ranges::nth_element(ratio, nth, std::ranges::greater{});
            factor = std::min(*nth, 1.0) * (1.0 - 1e-4);
        }
        for (Index i = 0; i < problem_.num_rows; ++i) {
            over_[i] *= factor;
            under_[i] *= factor;
        }
        for (Real& p : penalty_) {
            p *= factor;
        }
        work_ += problem_.num_cols + problem_.num_rows;
    }

    // By (12), with each row's violation in units of its largest coefficient. False when it
    // changes no weight.
    bool raiseWeights() {
        Real squares = 0.0;
        Real most = 0.0;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            if (rowViolated(i)) {
                const Real y = violation(i, sum_[i]) / largest_[i];
                squares += y * y;
                most = std::max(most, y);
            }
        }
        work_ += problem_.num_rows;
        if (most == 0.0) {
            return false;
        }
        const Real missing =
            best_objective_ < kInfinity ? best_objective_ - objective_ - prices() : 0.0;
        bool changed = false;
        for (Index i = 0; i < problem_.num_rows; ++i) {
            if (!rowViolated(i)) {
                continue;
            }
            const Real y = violation(i, sum_[i]) / largest_[i];
            const Real more = best_objective_ < kInfinity ? missing / squares * y / largest_[i]
                                                          : first_weight_[i] * y / most;
            const bool above = sum_[i] > problem_.row_upper[i];
            const auto row = problem_.matrix.row(i);
            const Real now = price(i, sum_[i]);
            for (Index p = 0; p < row.size(); ++p) {
                penalty_[row.indices[p]] -=
                    price(i, sum_[i] + step(row.indices[p], row.values[p])) - now;
            }
            Real& weight = (above ? over_ : under_)[i];
            changed = changed || weight + more != weight;
            weight += more;
            const Real then = price(i, sum_[i]);
            for (Index p = 0; p < row.size(); ++p) {
                penalty_[row.indices[p]] +=
                    price(i, sum_[i] + step(row.indices[p], row.values[p])) - then;
            }
            work_ += 2 * row.size();
        }
        return changed;
    }

    const LpProblem& problem_;
    Deadline deadline_;
    std::uint64_t max_work_;
    std::uint64_t work_ = 0;
    std::uint64_t poll_at_ = 0;
    std::uint64_t rebuilt_at_ = 0;
    bool timed_out_ = false;

    Real best_objective_;  // The cutoff until there is a point.
    std::vector<std::uint8_t> best_;
    std::vector<std::uint8_t> value_;
    Real objective_ = 0.0;
    std::vector<Real> penalty_;  // What a flip of the column changes in the rows' prices.
    std::vector<Real> sum_;
    Index violated_ = 0;

    std::vector<Real> over_;  // The weights of a sum above and below the row's sides.
    std::vector<Real> under_;
    std::vector<Real> largest_;  // Coefficient of the row, by size.
    std::vector<Real> first_weight_;
    Real largest_cost_ = 0.0;
    Real tolerance_ = 0.0;

    std::vector<Real> move_;  // Of the row's sum, valid where the mark is mark_.
    std::vector<std::uint64_t> move_mark_;
    std::uint64_t mark_ = 0;
    std::vector<Real> second_;
    std::vector<std::uint64_t> second_mark_;
    std::uint64_t second_now_ = 0;

    std::vector<std::vector<Index>> list_;
    std::size_t listed_ = 0;
    std::vector<Index> common_;
    std::vector<Index> partner_;  // The paper's pi, and what the swap with it changes.
    std::vector<Real> partner_change_;
    std::vector<std::pair<Real, Index>> order_;
};

// A row x + y >= 1, which countSetRows() takes as a packing row of the complements.
bool isCoveringPair(const LpProblem& problem, Index i) {
    const auto row = problem.matrix.row(i);
    return row.size() == 2 && row.values[0] == row.values[1] &&
           (problem.row_lower[i] > 0.0 || problem.row_upper[i] < 0.0) &&
           classifySetRow(problem, i) == SetRow::kPacking;
}

}  // namespace

bool setLocalSearchApplies(const LpProblem& problem, Index added_rows) {
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (!isBinaryColumn(problem, j)) {
            return false;
        }
    }
    const SetRowCounts counts = countSetRows(problem, added_rows);
    Index wanted = counts.covering + counts.partitioning;
    for (Index i = 0; i < problem.num_rows - added_rows; ++i) {
        wanted += isCoveringPair(problem, i) ? 1 : 0;
    }
    return counts.rows > 0 && 2 * wanted >= counts.rows;
}

SetLocalSearchResult runSetLocalSearch(const LpProblem& problem, Deadline deadline,
                                       std::uint64_t max_work, Real cutoff) {
    return SetLocalSearch(problem, deadline, max_work, cutoff).run();
}

}  // namespace mipx::heuristic_detail
