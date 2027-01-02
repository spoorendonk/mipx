#include "mipx/domain.h"

#include "mipx/clique_table.h"
#include "mipx/deadline.h"
#include "mipx/implication_graph.h"
#include "mipx/objective_propagator.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>

namespace mipx {

bool DomainPropagator::acceptContinuousUpper(Real lower, Real upper, Real& bound) {
    if (std::fabs(bound - lower) <= kContinuousSnapTol) {
        bound = lower;
    }
    if (std::isinf(upper)) {
        return true;
    }
    if (bound + kContinuousMinChange >= upper) {
        return false;
    }
    const Real width =
        std::isinf(lower) ? std::max(std::fabs(upper), std::fabs(bound)) : upper - lower;
    return upper - bound >= kContinuousMinShrink * width;
}

bool DomainPropagator::acceptContinuousLower(Real lower, Real upper, Real& bound) {
    if (std::fabs(upper - bound) <= kContinuousSnapTol) {
        bound = upper;
    }
    if (std::isinf(lower)) {
        return true;
    }
    if (bound - kContinuousMinChange <= lower) {
        return false;
    }
    const Real width =
        std::isinf(upper) ? std::max(std::fabs(lower), std::fabs(bound)) : upper - lower;
    return bound - lower >= kContinuousMinShrink * width;
}

void DomainPropagator::load(const LpProblem& problem, bool record_reasons, Index global_rows) {
    num_cols_ = problem.num_cols;
    num_rows_ = problem.num_rows;
    matrix_ = problem.matrix;
    row_lower_ = problem.row_lower;
    row_upper_ = problem.row_upper;
    col_type_ = problem.col_type;
    implied_.clear();
    lower_ = problem.col_lower;
    upper_ = problem.col_upper;

    changes_.clear();
    checkpoint_stack_.clear();
    clique_cursor_.reset();
    clique_tightenings_ = 0;
    paused_reasons_.reset();
    if (record_reasons) {
        if (!reasons_) {
            reasons_.emplace();
        }
        reasons_->load(lower_, upper_, col_type_);
    } else {
        reasons_.reset();
    }
    global_rows_ = global_rows < 0 ? num_rows_ : global_rows;
    reason_level_ = 0;

    row_in_queue_.assign(num_rows_, false);
    queue_.clear();

    objective_tightenings_ = 0;
    objective_infeasible_ = false;
    entries_visited_ = 0;
    row_visits_ = {};
    resetActivities();
}

void DomainPropagator::setImpliedIntegers(std::span<const Index> cols) {
    if (cols.empty()) {
        return;
    }
    implied_.assign(num_cols_, 0);
    for (const Index j : cols) {
        implied_[j] = 1;
    }
    resetActivities();  // columnRange() reads the marks
}

void DomainPropagator::explainLoadedBounds(std::span<const Real> lower, std::span<const Real> upper,
                                           Real cutoff) {
    reasons_->load(lower, upper, col_type_);
    for (Index col = 0; col < num_cols_; ++col) {
        if (lower_[col] > lower[col]) {
            reasons_->record({col, false, lower_[col]}, BoundReasonSource::Objective, {}, -1,
                             {.cutoff = cutoff});
        }
        if (upper_[col] < upper[col]) {
            reasons_->record({col, true, upper_[col]}, BoundReasonSource::Objective, {}, -1,
                             {.cutoff = cutoff});
        }
    }
}

void DomainPropagator::setActivityFilter(bool enabled) {
    activity_filter_ = enabled;
    resetActivities();
}

void DomainPropagator::resetActivities() {
    activity_.clear();
    activity_mark_.clear();
    activity_pending_.clear();
    col_range_.clear();
    activity_synced_ = changes_.size();
    tracked_rows_ = 0;
    crossed_cols_ = 0;
    if (!activity_filter_) {
        return;
    }
    activity_.assign(num_rows_, {});
    const auto starts = matrix_.csr_row_starts();
    for (Index i = 0; i < num_rows_; ++i) {
        RowActivity& act = activity_[i];
        if (!std::isinf(row_lower_[i])) {
            act.sides = std::max(act.sides, std::abs(row_lower_[i]));
        }
        if (!std::isinf(row_upper_[i])) {
            act.sides = std::max(act.sides, std::abs(row_upper_[i]));
        }
        const auto length = static_cast<Real>(starts[i + 1] - starts[i]);
        act.rounding = static_cast<float>(4 * (length + 8) * std::numeric_limits<Real>::epsilon());
    }
    activity_mark_.assign(num_cols_, false);
    col_range_.resize(num_cols_);
    for (Index j = 0; j < num_cols_; ++j) {
        crossed_cols_ += crossed(lower_[j], upper_[j]) ? 1 : 0;
        col_range_[j] = columnRange(j);
    }
}

Real DomainPropagator::columnRange(Index col) const {
    const Real lb = lower_[col];
    const Real ub = upper_[col];
    // A crossed column is counted in crossed_cols_, which stops all skips.
    if (crossed(lb, ub)) {
        return 0.0;
    }
    Real range = std::max<Real>(ub - lb, 0.0);
    // The full visit rounds a derived bound of an integer column to an
    // integer, which can tighten past a fractional bound by up to one unit.
    if (isWhole(col) && ((std::isfinite(lb) && lb != std::floor(lb)) ||
                         (std::isfinite(ub) && ub != std::floor(ub)))) {
        range += 1.0;
    }
    return range;
}

void DomainPropagator::syncActivities() {
    const std::size_t end = changes_.size();
    if (activity_synced_ >= end) {
        activity_synced_ = end;
        return;
    }
    // A column's first new entry holds its bounds as of the last sync.
    for (std::size_t i = activity_synced_; i < end; ++i) {
        const auto& change = changes_[i];
        if (!activity_mark_[change.col]) {
            activity_mark_[change.col] = true;
            activity_pending_.push_back({change.col, change.old_lower, change.old_upper});
        }
    }
    activity_synced_ = end;
    for (const auto& pending : activity_pending_) {
        activity_mark_[pending.col] = false;
        applyActivityDelta(pending.col, pending.lower, pending.upper);
    }
    activity_pending_.clear();
}

void DomainPropagator::applyActivityDelta(Index col, Real old_lower, Real old_upper) {
    const Real new_lower = lower_[col];
    const Real new_upper = upper_[col];
    if (old_lower == new_lower && old_upper == new_upper) {
        return;
    }
    crossed_cols_ +=
        (crossed(new_lower, new_upper) ? 1 : 0) - (crossed(old_lower, old_upper) ? 1 : 0);
    const Real range = columnRange(col);
    col_range_[col] = range;
    if (tracked_rows_ == 0) {
        return;
    }
    // Mirror the full visit's terms, products and classification exactly.
    const auto shift = [](RowActivity& row, Real& sum, Index& infinite, Real from, Real to) {
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        Real moved = 0.0;
        if (std::isinf(from)) {
            --infinite;
        } else {
            sum -= from;
            row.magnitude -= std::abs(from);
            moved += std::abs(from);
        }
        if (std::isinf(to)) {
            ++infinite;
        } else {
            sum += to;
            row.magnitude += std::abs(to);
            moved += std::abs(to);
        }
        row.error += 4 * kEps * (moved + std::abs(sum));
    };
    const bool lower_moved = old_lower != new_lower;
    const bool upper_moved = old_upper != new_upper;
    const auto cv = matrix_.col(col);
    entries_visited_ += cv.size();
    const auto update = [&](RowActivity& row, Real a) {
        // The lower bound feeds the minimum activity when a > 0, the upper one
        // otherwise.
        if (lower_moved) {
            shift(row, a > 0 ? row.min : row.max, a > 0 ? row.inf_min : row.inf_max, a * old_lower,
                  a * new_lower);
        }
        if (upper_moved) {
            shift(row, a > 0 ? row.max : row.min, a > 0 ? row.inf_max : row.inf_min, a * old_upper,
                  a * new_upper);
        }
        row.magnitude = std::max<Real>(row.magnitude, 0.0);
        // Not a NaN term, of a zero entry in an unbounded column.
        row.threshold = std::max(row.threshold, std::abs(a) * range);
    };
    const Real old_bound = lower_moved ? old_lower : old_upper;
    const Real new_bound = lower_moved ? new_lower : new_upper;
    if (lower_moved != upper_moved && std::isfinite(old_bound) && std::isfinite(new_bound)) {
        // Nearly every change: one side, between finite bounds. The same
        // operations in the same order as update()'s, so the same bits,
        // without its branches on each entry (#932).
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        for (Index k = 0; k < cv.size(); ++k) {
            RowActivity& row = activity_[cv.indices[k]];
            if (!row.tracked) {
                continue;
            }
            const Real a = cv.values[k];
            const Real from = a * old_bound;
            const Real to = a * new_bound;
            const Real moved = std::abs(from) + std::abs(to);
            if (!(moved <= std::numeric_limits<Real>::max())) [[unlikely]] {
                update(row, a);  // a product overflowed
                continue;
            }
            Real& sum = (a > 0) == lower_moved ? row.min : row.max;
            const Real shifted = sum - from + to;
            sum = shifted;
            row.error += 4 * kEps * (moved + std::abs(shifted));
            row.magnitude = std::max<Real>(row.magnitude - std::abs(from) + std::abs(to), 0.0);
            row.threshold = std::max(row.threshold, std::abs(a) * range);
        }
        return;
    }
    for (Index k = 0; k < cv.size(); ++k) {
        RowActivity& row = activity_[cv.indices[k]];
        if (row.tracked) {
            update(row, cv.values[k]);
        }
    }
}

Real DomainPropagator::rowSlack(Index row) const {
    const RowActivity& act = activity_[row];
    // A lower bound on the full visit's row tolerance, which also counts the
    // terms. A side can tighten column j only when its slack is below
    // |a_j| times j's range, and fails only when the slack is negative.
    const Real row_tol = kTol * act.sides;
    Real slack = kInf;
    const auto limit = [&slack](Index infinite, Real room) {
        if (infinite >= 2) {
            return;
        }
        // A single infinite term's column may get a bound. A NaN or an
        // overflow counts as unknown too: a fresh sum may well be finite.
        if (infinite == 1 || !std::isfinite(room)) {
            slack = -kInf;
        } else {
            slack = std::min(slack, room);
        }
    };
    if (row_upper_[row] != kInf) {
        limit(act.inf_min, row_upper_[row] + row_tol - act.min);
    }
    if (row_lower_[row] != -kInf) {
        limit(act.inf_max, act.max - row_lower_[row] + row_tol);
    }
    return slack;
}

bool DomainPropagator::rowIsQuiet(Index row) const {
    const RowActivity& act = activity_[row];
    if (!act.tracked) {
        return false;
    }
    // The full visit returns here before looking at any column.
    if (act.inf_min >= 2 && act.inf_max >= 2) {
        return true;
    }
    // Otherwise it checks every column of the row for a crossing. A NaN
    // anywhere fails the test.
    return crossed_cols_ == 0 && rowSlack(row) >= neededSlack(act, act.threshold);
}

bool DomainPropagator::rowIsQuietRefreshed(Index row, SparseVectorView entries) {
    RowActivity& act = activity_[row];
    if (!act.tracked || crossed_cols_ > 0) {
        return false;
    }
    const Real slack = rowSlack(row);
    if (!(slack >= neededSlack(act, 0.0))) {
        return false;
    }
    Real threshold = 0.0;
    for (Index k = 0; k < entries.size(); ++k) {
        const Real term = std::abs(entries.values[k]) * col_range_[entries.indices[k]];
        if (term > slack) {
            return false;
        }
        threshold = std::max(threshold, term);
    }
    act.threshold = threshold;
    return slack >= neededSlack(act, threshold);
}

bool DomainPropagator::prepareTimedPropagation(const Deadline& deadline) const {
    return (!deadline.isSet() || matrix_.ensureCSC(deadline)) && !deadline.passed();
}

void DomainPropagator::setObjectiveCutoff(const ObjectivePropagator* objective, Real cutoff) {
    objective_ = objective;
    objective_cutoff_ = cutoff;
}

void DomainPropagator::setCliqueTable(const CliqueTable* table, BoundReasonScope scope) {
    clique_table_ = table;
    clique_scope_ = scope;
}

void DomainPropagator::setBound(Index col, Real lower, Real upper,
                                std::span<const BranchDecision> path) {
    setBound(col, lower, upper, path, BoundReasonSource::Opaque, {.node_local = true},
             reason_level_);
}

void DomainPropagator::setBranchBound(Index col, bool is_upper, Real value, Int level) {
    setBound(col, is_upper ? -kInf : value, is_upper ? value : kInf, {}, BoundReasonSource::Branch,
             {}, level);
}

void DomainPropagator::setCutoffBound(Index col, Real lower, Real upper, Real cutoff) {
    setBound(col, lower, upper, {}, BoundReasonSource::Objective, {.cutoff = cutoff}, 0);
}

void DomainPropagator::setExplainedBound(BoundEndpoint endpoint, BoundReasonSource source,
                                         std::span<const BoundReasonId> supports,
                                         BoundReasonScope scope) {
    const auto [col, is_upper, value] = endpoint;
    setBound(col, is_upper ? -kInf : value, is_upper ? value : kInf, {}, source, scope, 0,
             supports);
}

BoundReasonId DomainPropagator::setDeferredBound(BoundEndpoint endpoint, BoundReasonSource source,
                                                 BoundReasonScope scope) {
    const auto [col, is_upper, value] = endpoint;
    if (is_upper ? value >= upper_[col] - kTol : value <= lower_[col] + kTol) {
        return kNoBoundReason;
    }
    reasons_->first_deferred_ = std::min(reasons_->first_deferred_, reasons_->size());
    if (reasons_->isContinuous(col)) {
        reasons_->reserveWeaker(col, is_upper);
    }
    const auto id = reasons_->size();
    setExplainedBound(endpoint, source, {}, scope);
    return id;
}

void DomainPropagator::settleDeferredBounds(
    std::span<const BoundReasonId> ids,
    std::span<const std::optional<DeferredBoundReason>> reasons) {
    reasons_->settle(ids, reasons, reason_level_);
}

void DomainPropagator::recordInputBound(BoundEndpoint endpoint,
                                        std::span<const BranchDecision> path,
                                        BoundReasonSource source, BoundReasonScope scope, Int level,
                                        std::span<const BoundReasonId> supports) {
    if (!reasons_) {
        return;
    }
    if (source != BoundReasonSource::Opaque) {
        reasons_->record(endpoint, source, reasons_->store(supports), -1, scope, level);
        return;
    }
    const auto previous = reasons_->current(endpoint.col, endpoint.is_upper);
    Real recorded = reasons_->reason(previous).endpoint.value;
    for (const auto& decision : path) {
        if (decision.level <= 0 || decision.variable != endpoint.col ||
            decision.is_upper != endpoint.is_upper) {
            continue;
        }
        const bool entailed =
            endpoint.is_upper ? endpoint.value <= decision.bound : endpoint.value >= decision.bound;
        const bool tightens =
            endpoint.is_upper ? decision.bound < recorded - kTol : decision.bound > recorded + kTol;
        if (entailed && tightens) {
            reasons_->record({endpoint.col, endpoint.is_upper, decision.bound},
                             BoundReasonSource::Branch, {}, -1, {}, decision.level);
            recorded = decision.bound;
        }
    }
    if (recorded != endpoint.value) {
        reasons_->record(endpoint, source, {}, -1, scope, level);
    }
}

void DomainPropagator::setBound(Index col, Real lower, Real upper,
                                std::span<const BranchDecision> path, BoundReasonSource source,
                                BoundReasonScope scope, Int level,
                                std::span<const BoundReasonId> supports) {
    Real old_lower = lower_[col];
    Real old_upper = upper_[col];
    bool changed = false;

    if (lower > lower_[col] + kTol) {
        lower_[col] = lower;
        changed = true;
        recordInputBound({col, false, lower}, path, source, scope, level, supports);
    }
    if (upper < upper_[col] - kTol) {
        upper_[col] = upper;
        changed = true;
        recordInputBound({col, true, upper}, path, source, scope, level, supports);
    }

    changed |= isWhole(col) && roundBounds(col);

    if (changed) {
        changes_.push_back({col, old_lower, old_upper});
        enqueueColumn(col);
        if (reasons_) {
            // Retain the two endpoints even when this column has no rows.
            (void)checkCrossing(col);
        }
    }
}

bool DomainPropagator::roundBounds(Index col) {
    const Real rounded_lb = roundedLower(col, lower_[col]);
    const Real rounded_ub = roundedUpper(col, upper_[col]);
    bool changed = false;
    if (rounded_lb > lower_[col] + kTol) {
        lower_[col] = rounded_lb;
        recordRounding(col, false, rounded_lb);
        changed = true;
    }
    if (rounded_ub < upper_[col] - kTol) {
        upper_[col] = rounded_ub;
        recordRounding(col, true, rounded_ub);
        changed = true;
    }
    return changed;
}

Real DomainPropagator::getLower(Index col) const {
    return lower_[col];
}

Real DomainPropagator::getUpper(Index col) const {
    return upper_[col];
}

bool DomainPropagator::propagate(Int max_iterations) {
    if (max_iterations <= 0) {
        const int64_t budget = int64_t{kMaxRowRounds} * std::max<Index>(num_rows_, 1);
        max_iterations =
            static_cast<Int>(std::min<int64_t>(budget, std::numeric_limits<Int>::max()));
    }
    return propagateWithRowBudget(max_iterations);
}

bool DomainPropagator::propagateWithRowBudget(Int& row_visits_left, const Deadline* deadline) {
    objective_infeasible_ = false;
    if (row_visits_left <= 0 || (deadline != nullptr && deadline->passed())) {
        return true;
    }
    const bool feasible = propagate(row_visits_left, 0, deadline);
    if (!feasible && reasons_ && !reasons_->contradiction()) {
        reasons_->fail(
            BoundReasonSource::Opaque, {}, -1,
            {.node_local = true, .cutoff = objective_infeasible_ ? objective_cutoff_ : kInf});
    }
    return feasible;
}

void DomainPropagator::seedRows() {
    if (queue_.empty()) {
        for (Index i = 0; i < num_rows_; ++i) {
            queue_.push_back(i);
            row_in_queue_[i] = true;
        }
    }
}

bool DomainPropagator::propagateRows(Int& visits_left, InferencePass* pass, bool sweep,
                                     const Deadline* deadline) {
    while (visits_left > 0 && (deadline == nullptr || !deadline->passed())) {
        Index row;
        if (!queue_.empty()) {
            row = queue_.back();
            queue_.pop_back();
            row_in_queue_[row] = false;
        } else if (sweep && pass != nullptr && pass->next_unvisited_row > 0) {
            // Use the full sweep as a fallback so rows woken by a bound
            // change stay ahead of unrelated rows in the bounded pass.
            row = --pass->next_unvisited_row;
            if (pass->visited_rows[row]) {
                continue;
            }
        } else {
            break;
        }

        --visits_left;
        if (pass != nullptr) {
            pass->visited_rows[row] = true;
            ++pass->work.rows.visits;
        }
        const auto before = changes_.size();
        const bool feasible =
            propagateRow(row, pass, pass != nullptr ? &pass->work.rows : nullptr, deadline);
        if (deadline != nullptr && deadline->passed()) {
            if (feasible && !row_in_queue_[row]) {
                queue_.push_back(row);
                row_in_queue_[row] = true;
            }
            return feasible;
        }
        if (!feasible) {
            return false;
        }
        if (sweep && pass != nullptr && pass->inferenceAllowance() > 0 &&
            clique_table_ != nullptr && clique_table_->numCliques() > 0 &&
            changes_.size() != before) {
            break;
        }
    }
    return true;
}

void DomainPropagator::prioritizeChangedCliques(InferencePass& pass,
                                                std::size_t first_change) const {
    if (pass.incident_cliques) {
        auto& pending = *pass.incident_cliques;
        if (pass.cliques_left == 0) {
            pending.clear();
        } else {
            pending.erase(pending.begin(), pending.begin() + pass.next_clique);
        }
        for (std::size_t i = first_change; i < changes_.size(); ++i) {
            for (const bool complemented : {false, true}) {
                const auto incident = clique_table_->cliquesOf({changes_[i].col, complemented});
                pending.insert(pending.end(), incident.begin(), incident.end());
            }
        }
        std::ranges::sort(pending);
        const auto duplicate_tail = std::ranges::unique(pending);
        pending.erase(duplicate_tail.begin(), duplicate_tail.end());
        pass.next_clique = 0;
        pass.cliques_left = static_cast<Index>(pending.size());
        return;
    }
    pass.cliques_left = clique_table_->numCliques();
    for (std::size_t i = first_change; i < changes_.size(); ++i) {
        for (const bool complemented : {false, true}) {
            const auto incident = clique_table_->cliquesOf({changes_[i].col, complemented});
            if (!incident.empty()) {
                pass.next_clique = incident.front();
                return;
            }
        }
    }
}

bool DomainPropagator::propagateWithInferenceBudget(Int& visits_left, DomainPropagationWork& work,
                                                    Index first_clique) {
    return propagateWithInactiveCuts(visits_left, work, {}, first_clique);
}

bool DomainPropagator::propagateWithInactiveCuts(Int& visits_left, DomainPropagationWork& work,
                                                 std::span<const Cut* const> inactive,
                                                 Index first_clique, bool sweep_active_rows) {
    return propagateBudgeted(visits_left, work, inactive, first_clique, sweep_active_rows, nullptr);
}

bool DomainPropagator::propagateNewRows(Index first, Int& visits_left, DomainPropagationWork& work,
                                        const Deadline* deadline) {
    return propagateBudgeted(visits_left, work, {}, 0, false, deadline, first);
}

bool DomainPropagator::propagateBudgeted(Int& visits_left, DomainPropagationWork& work,
                                         std::span<const Cut* const> inactive, Index first_clique,
                                         bool sweep_active_rows, const Deadline* deadline,
                                         std::optional<Index> first_new_row) {
    const auto stopped = [&] { return deadline != nullptr && deadline->passed(); };
    if (visits_left <= 0 || stopped()) {
        return true;
    }
    const Index num_cliques = clique_table_ != nullptr ? clique_table_->numCliques() : 0;
    InferencePass pass{visits_left, visits_left / 2,
                       work,        first_clique,
                       num_cliques, {},
                       num_rows_,   std::vector<bool>(num_rows_),
                       std::nullopt};
    if (implication_graph_ != nullptr) {
        pass.seen.resize(num_cols_);
    }
    const bool seeded_rows = first_new_row.has_value();
    auto clique_revision = changes_.size();
    if (seeded_rows) {
        for (Index row = std::max<Index>(0, *first_new_row); row < num_rows_; ++row) {
            if (!row_in_queue_[row]) {
                queue_.push_back(row);
                row_in_queue_[row] = true;
            }
        }
        pass.incident_cliques.emplace();
        pass.cliques_left = 0;
        if (!propagateRows(visits_left, &pass, false, deadline)) {
            return false;
        }
        if (num_cliques > 0) {
            prioritizeChangedCliques(pass, clique_revision);
        }
        clique_revision = changes_.size();
    }
    bool feasible =
        stopped() || propagateCliques(&pass, !seeded_rows && implication_graph_ != nullptr);
    for (Index j = 0; !seeded_rows && feasible && pass.inferenceAllowance() > 0 &&
                      j < static_cast<Index>(pass.seen.size()) && !stopped();
         ++j) {
        if (lower_[j] > upper_[j] - kTol) {
            feasible = checkCrossing(j) && propagateImplications(j, &pass);
        }
    }
    for (const Cut* cut : inactive) {
        if (!feasible || visits_left <= 0 || stopped() ||
            (sweep_active_rows && pass.inferenceAllowance() <= 0)) {
            break;
        }
        if (!cut->isUnconditionalGlobal()) {
            continue;
        }
        if (sweep_active_rows) {
            pass.chargeInference(1);
        } else {
            --visits_left;
        }
        ++work.inactive_cuts.visits;
        feasible = propagateActivity({cut->indices, cut->values}, cut->lower, cut->upper, -1, &pass,
                                     &work.inactive_cuts, deadline);
    }
    while (feasible && visits_left > 0 && !stopped()) {
        // Exhaust woken rows and pending clique work before starting or
        // resuming a scan of unrelated rows.
        if (!propagateRows(visits_left, &pass, false, deadline)) {
            return false;
        }
        if (stopped()) {
            break;
        }
        if (num_cliques > 0 && pass.inferenceAllowance() > 0) {
            if (changes_.size() != clique_revision) {
                prioritizeChangedCliques(pass, clique_revision);
                clique_revision = changes_.size();
            }
            if (pass.cliques_left > 0) {
                feasible = propagateCliques(&pass);
                continue;
            }
        }
        if (!sweep_active_rows) {
            break;
        }
        const auto before = changes_.size();
        feasible = propagateRows(visits_left, &pass, true, deadline);
        if (changes_.size() == before || pass.inferenceAllowance() <= 0 || num_cliques == 0) {
            break;
        }
    }
    return feasible;
}

bool DomainPropagator::propagate(Int& row_visits_left, Int objective_passes,
                                 const Deadline* deadline) {
    seedRows();
    if (!propagateRows(row_visits_left, nullptr, true, deadline)) {
        return false;
    }
    if (deadline != nullptr && deadline->passed()) {
        return true;
    }

    // Run clique propagation after row-based propagation converges.
    if (clique_table_ != nullptr && queue_.empty()) {
        // A clique can fix a column that is in no row, which wakes no row but
        // may act in other cliques.
        do {
            if (!propagateCliques()) {
                return false;
            }
        } while (incremental_cliques_ && queue_.empty() && clique_cursor_ != changes_.size());
        // If clique propagation changed bounds, re-run row propagation.
        if (!queue_.empty()) {
            return row_visits_left == 0 || propagate(row_visits_left, objective_passes, deadline);
        }
    }

    // The objective row last: it is dense, so it runs once per fixpoint of
    // the sparse rows rather than whenever one of its columns moves.
    if (objective_ != nullptr && queue_.empty() && objective_passes < kMaxObjectivePasses) {
        if (!propagateObjective()) {
            return false;
        }
        if (!queue_.empty()) {
            return row_visits_left == 0 ||
                   propagate(row_visits_left, objective_passes + 1, deadline);
        }
    }

    return true;
}

bool DomainPropagator::propagateObjective(bool follow_implications) {
    std::vector<ObjectivePropagator::BoundUpdate> updates;
    ObjectivePropagator::BoundUpdate crossing;
    const auto objective_row = objective_->row();
    entries_visited_ += objective_row.size();
    const auto min_reasons =
        reasons_ ? activityReasons(objective_row, true) : BoundReasonSupportRun{};
    const BoundReasonScope scope{.cutoff = objective_cutoff_};
    const auto record = [&](const ObjectivePropagator::BoundUpdate& upd, bool is_upper, Real value,
                            bool applied) -> BoundReasonId {
        if (!reasons_) {
            return kNoBoundReason;
        }
        if (is_upper != upd.cutoff_is_upper) {
            return recordRounding(upd.col, is_upper, value, applied);
        }
        const auto term = std::ranges::lower_bound(objective_row.indices, upd.col) -
                          objective_row.indices.begin();
        auto supports = min_reasons;
        supports.excluded = static_cast<std::size_t>(term);
        return reasons_->record({upd.col, is_upper, value}, BoundReasonSource::Objective, supports,
                                -1, scope, 0, applied);
    };
    const bool feasible = objective_->propagate(objective_cutoff_, lower_, upper_, updates,
                                                reasons_ ? &crossing : nullptr);
    if (!feasible) {
        objective_infeasible_ = true;
        if (!reasons_) {
            return false;
        }
        if (crossing.col < 0) {
            reasons_->fail(BoundReasonSource::Objective, min_reasons, -1, scope);
        } else {
            const Index j = crossing.col;
            const auto lower = crossing.new_lower == lower_[j]
                                   ? reasons_->current(j, false)
                                   : record(crossing, false, crossing.new_lower, false);
            const auto upper = crossing.new_upper == upper_[j]
                                   ? reasons_->current(j, true)
                                   : record(crossing, true, crossing.new_upper, false);
            reasons_->fail(BoundReasonSource::Crossing, reasons_->store({lower, upper}), j, scope);
        }
        return false;
    }
    for (const auto& upd : updates) {
        const Index j = upd.col;
        recordChange(j);
        if (upd.new_lower > lower_[j] + kTol) {
            lower_[j] = upd.new_lower;
            record(upd, false, upd.new_lower, true);
            ++objective_tightenings_;
        }
        if (upd.new_upper < upper_[j] - kTol) {
            upper_[j] = upd.new_upper;
            record(upd, true, upd.new_upper, true);
            ++objective_tightenings_;
        }
        // The objective row rounds only by the column's type.
        const bool rounded = isImpliedInteger(j) && roundBounds(j);
        if ((reasons_ || rounded) && !checkCrossing(j) && rounded) {
            objective_infeasible_ = true;
            return false;
        }
        enqueueColumn(j);
        if (follow_implications && implication_graph_ != nullptr &&
            col_type_[j] != VarType::Continuous && lower_[j] > upper_[j] - kTol) {
            if (!propagateImplications(j)) {
                return false;
            }
        }
    }
    return true;
}

std::vector<Index> DomainPropagator::takeWokenCliques() {
    std::vector<Index> woken;
    const auto wake = [&](Index col) {
        const bool one = lower_[col] > 0.5;
        if (!one && upper_[col] >= 0.5) {
            return;
        }
        const auto acting = clique_table_->cliquesOf({col, !one});
        woken.insert(woken.end(), acting.begin(), acting.end());
        std::ranges::copy_if(
            clique_table_->cliquesOf({col, one}), std::back_inserter(woken),
            [&](Index clique) { return clique_table_->clique(clique).is_equality; });
    };
    if (!clique_cursor_) {
        for (Index col = 0; col < num_cols_; ++col) {
            wake(col);
        }
    } else {
        for (std::size_t i = *clique_cursor_; i < changes_.size(); ++i) {
            wake(changes_[i].col);
        }
    }
    clique_cursor_ = changes_.size();
    std::ranges::sort(woken);
    const auto repeated = std::ranges::unique(woken);
    woken.erase(repeated.begin(), repeated.end());
    return woken;
}

bool DomainPropagator::propagateCliques(InferencePass* pass, bool reserve_implications) {
    if (clique_table_ == nullptr) {
        return true;
    }

    std::vector<CliqueTable::BoundUpdate> updates;
    CliqueTable::PropagationFailure failure;
    // Leave room for the implications a clique fixing can trigger, even
    // when the clique table could spend the whole inference allowance.
    Int allowance = 0;
    if (pass != nullptr) {
        allowance = std::min(pass->inferenceAllowance(), pass->cliques_left);
        if (allowance <= 0) {
            return true;
        }
        if (reserve_implications) {
            allowance = std::min(allowance, std::max<Int>(1, pass->inferenceAllowance() / 2));
        }
    }
    Int visits_left = allowance;
    auto* failure_out = reasons_ ? &failure : nullptr;
    std::vector<Index> woken;
    if (pass == nullptr && incremental_cliques_) {
        woken = takeWokenCliques();
        if (woken.empty()) {
            return true;  // An empty selection would mean the whole table.
        }
    }
    const auto selected = pass != nullptr && pass->incident_cliques
                              ? std::span<const Index>(*pass->incident_cliques)
                              : std::span<const Index>(woken);
    Index first = 0;
    const bool feasible = clique_table_->propagateImpl(
        lower_, upper_, updates, failure_out, pass == nullptr ? nullptr : &visits_left,
        pass == nullptr ? first : pass->next_clique, selected);
    if (pass != nullptr) {
        const Int visits = allowance - visits_left;
        pass->chargeInference(visits);
        pass->cliques_left -= visits;
        pass->work.cliques.visits += visits;
    }
    // Take all antecedents from the input of this batch. An earlier update
    // can otherwise hide the endpoint that triggered a later clique.
    const auto literalReason = [&](const Literal& literal, bool value) {
        return reasons_->current(literal.var, value == literal.complemented);
    };
    const auto supportsFor = [&](Index clique, Index one, Index exclude) {
        const auto& literals = clique_table_->clique(clique).literals;
        const auto begin = reasons_->beginSupports();
        if (one >= 0) {
            reasons_->addSupport(literalReason(literals[one], true));
        } else {
            for (Index k = 0; k < static_cast<Index>(literals.size()); ++k) {
                const auto& literal = literals[k];
                if (k != exclude && literal.var >= 0 && literal.var < num_cols_) {
                    reasons_->addSupport(literalReason(literal, false));
                }
            }
        }
        return reasons_->endSupports(begin);
    };
    const auto record = [&](const CliqueTable::BoundUpdate& upd,
                            const BoundReasonSupportRun& supports, bool is_upper, Real value,
                            bool applied) {
        return reasons_->record({upd.col, is_upper, value}, BoundReasonSource::Clique, supports,
                                upd.clique, clique_scope_,
                                clique_scope_.node_local ? reason_level_ : 0, applied);
    };
    if (!feasible) {
        if (!reasons_) {
            return false;
        }
        if (failure.crossing.col < 0) {
            const auto begin = supportsFor(failure.clique, failure.fixed_one, -1).begin;
            if (failure.other_one >= 0) {
                reasons_->addSupport(literalReason(
                    clique_table_->clique(failure.clique).literals[failure.other_one], true));
            }
            reasons_->fail(BoundReasonSource::Clique, reasons_->endSupports(begin), failure.clique,
                           clique_scope_);
            return false;
        }
        const auto& upd = failure.crossing;
        const Index j = upd.col;
        const auto supports = supportsFor(upd.clique, upd.fixed_one, upd.target);
        const auto lower = upd.new_lower == lower_[j]
                               ? reasons_->current(j, false)
                               : record(upd, supports, false, upd.new_lower, false);
        const auto upper = upd.new_upper == upper_[j]
                               ? reasons_->current(j, true)
                               : record(upd, supports, true, upd.new_upper, false);
        reasons_->fail(BoundReasonSource::Crossing, reasons_->store({lower, upper}), j);
        return false;
    }
    std::vector<BoundReasonSupportRun> batch_supports;
    if (reasons_) {
        batch_supports.reserve(updates.size());
        for (const auto& upd : updates) {
            batch_supports.push_back(supportsFor(upd.clique, upd.fixed_one, upd.target));
        }
    }

    for (std::size_t i = 0; i < updates.size(); ++i) {
        const auto& upd = updates[i];
        if (upd.col < 0 || upd.col >= num_cols_) {
            continue;
        }

        bool changed = false;
        bool recorded = false;
        if (upd.new_lower > lower_[upd.col] + kTol) {
            if (!recorded) {
                recordChange(upd.col);
                recorded = true;
            }
            lower_[upd.col] = upd.new_lower;
            ++(pass != nullptr ? pass->work.cliques.tightenings : clique_tightenings_);
            if (reasons_) {
                record(upd, batch_supports[i], false, upd.new_lower, true);
            }
            changed = true;
        }
        if (upd.new_upper < upper_[upd.col] - kTol) {
            if (!recorded) {
                recordChange(upd.col);
                recorded = true;
            }
            upper_[upd.col] = upd.new_upper;
            ++(pass != nullptr ? pass->work.cliques.tightenings : clique_tightenings_);
            if (reasons_) {
                record(upd, batch_supports[i], true, upd.new_upper, true);
            }
            changed = true;
        }

        if (!checkCrossing(upd.col)) {
            return false;
        }

        if (changed) {
            enqueueColumn(upd.col);
            if (pass != nullptr && pass->follow_implications &&
                !propagateImplications(upd.col, pass)) {
                return false;
            }
        }
    }

    return true;
}

void DomainPropagator::pushCheckpoint() {
    checkpoint_stack_.push_back(
        {static_cast<Index>(changes_.size()), reason_level_, clique_cursor_});
    if (reasons_) {
        reasons_->pushCheckpoint();
    }
}

void DomainPropagator::pauseReasons() {
    assert(!checkpoint_stack_.empty() && changes_.size() == checkpoint_stack_.back().changes);
    if (reasons_) {
        paused_reasons_ = std::exchange(reasons_, std::nullopt);
        paused_at_ = checkpoint_stack_.size();
    }
}

void DomainPropagator::popCheckpoint() {
    if (paused_reasons_ && checkpoint_stack_.size() == paused_at_) {
        reasons_ = std::exchange(paused_reasons_, std::nullopt);
    }
    const auto [target, level, clique_cursor] = checkpoint_stack_.back();
    checkpoint_stack_.pop_back();
    reason_level_ = level;
    // What the cliques of earlier changes gave since the push is undone too, so
    // those changes are visited again.
    clique_cursor_ = clique_cursor;

    // Each undone column moves the stored activities from its bounds now to
    // its restored ones.
    if (activity_filter_) {
        syncActivities();
        for (auto i = static_cast<std::size_t>(target); i < changes_.size(); ++i) {
            const Index col = changes_[i].col;
            if (!activity_mark_[col]) {
                activity_mark_[col] = true;
                activity_pending_.push_back({col, lower_[col], upper_[col]});
            }
        }
    }

    // Undo changes in reverse order.
    while (static_cast<Index>(changes_.size()) > target) {
        auto& c = changes_.back();
        lower_[c.col] = c.old_lower;
        upper_[c.col] = c.old_upper;
        changes_.pop_back();
    }
    if (activity_filter_) {
        for (const auto& pending : activity_pending_) {
            activity_mark_[pending.col] = false;
            applyActivityDelta(pending.col, pending.lower, pending.upper);
        }
        activity_pending_.clear();
        activity_synced_ = changes_.size();
    }
    if (reasons_) {
        reasons_->popCheckpoint();
    }

    // Clear propagation queue since bounds have been restored.
    for (Index row : queue_) {
        row_in_queue_[row] = false;
    }
    queue_.clear();
}

Int DomainPropagator::numTightened() const {
    Index base = checkpoint_stack_.empty() ? 0 : checkpoint_stack_.back().changes;
    return static_cast<Int>(changes_.size()) - base;
}

void DomainPropagator::collectTightenedColumns(std::vector<Index>& columns) const {
    const auto base = checkpoint_stack_.empty() ? 0 : checkpoint_stack_.back().changes;
    collectTightenedColumns(columns, static_cast<std::size_t>(base));
}

void DomainPropagator::collectTightenedColumns(std::vector<Index>& columns,
                                               std::size_t from) const {
    columns.clear();
    columns.reserve(changes_.size() - from);
    for (std::size_t i = from; i < changes_.size(); ++i) {
        columns.push_back(changes_[i].col);
    }
    std::ranges::sort(columns);
    const auto duplicate_tail = std::ranges::unique(columns);
    columns.erase(duplicate_tail.begin(), duplicate_tail.end());
}

void DomainPropagator::queueChangedRows(std::size_t from) {
    for (std::size_t i = from; i < changes_.size(); ++i) {
        enqueueColumn(changes_[i].col);
    }
}

bool DomainPropagator::checkCrossing(Index col) {
    if (!crossed(lower_[col], upper_[col])) {
        return true;
    }
    if (reasons_) {
        reasons_->fail(
            BoundReasonSource::Crossing,
            reasons_->store({reasons_->current(col, false), reasons_->current(col, true)}), col);
    }
    return false;
}

BoundReasonId DomainPropagator::recordRounding(Index col, bool is_upper, Real value, bool applied) {
    if (!reasons_) {
        return kNoBoundReason;
    }
    return reasons_->record({col, is_upper, value}, BoundReasonSource::IntegerRounding,
                            reasons_->store({reasons_->current(col, is_upper)}), -1, {}, 0,
                            applied);
}

BoundReasonSupportRun DomainPropagator::activityReasons(SparseVectorView row, bool minimum) {
    const auto begin = reasons_->beginSupports();
    for (Index k = 0; k < row.size(); ++k) {
        reasons_->addSupport(
            row.values[k] == 0 ? kNoBoundReason
                               : reasons_->current(row.indices[k], (row.values[k] < 0) == minimum));
    }
    return reasons_->endSupports(begin);
}

bool DomainPropagator::propagateRow(Index row, InferencePass* pass, PropagationWork* work,
                                    const Deadline* deadline, bool follow_implications) {
    // The stored activities can prove this visit a no-op (#722), perhaps only
    // once the row's threshold is as low as its columns' ranges now allow.
    if (activity_filter_) {
        syncActivities();
        if (rowIsQuiet(row)) {
            ++row_visits_.quiet;
            return true;
        }
    }
    const auto entries = matrix_.row(row);
    if (activity_filter_ && rowIsQuietRefreshed(row, entries)) {
        // Charged as the full visit it stands for: callers bound their work by
        // this count, so a cheaper charge would let them search further.
        entries_visited_ += entries.size();
        ++row_visits_.refreshed;
        return true;
    }
    ++row_visits_.full;
    return propagateActivity(entries, row_lower_[row], row_upper_[row], row, pass, work, deadline,
                             follow_implications);
}

bool DomainPropagator::propagateActivity(SparseVectorView rv, Real rl, Real ru, Index row,
                                         InferencePass* pass, PropagationWork* work,
                                         const Deadline* deadline, bool follow_implications) {
    const bool track = row >= 0 && activity_filter_;
    entries_visited_ += rv.size();
    if (deadline != nullptr && deadline->passed()) {
        return true;
    }
    // Save the endpoints that contributed to each activity sum at the visit's
    // first deduction, before it changes any: most visits deduce nothing. If
    // an earlier implication tightens the target itself, subtracting its live
    // contribution weakens the residual deduction from the saved endpoints.
    // The row's upper side only ever uses the minimum activity, its lower
    // side the maximum.
    BoundReasonTrail::ActivitySupports min_reasons;
    BoundReasonTrail::ActivitySupports max_reasons;
    bool explained = !reasons_;
    const auto saveReasons = [&] {
        if (explained) {
            return;
        }
        explained = true;
        if (!std::isinf(ru)) {
            min_reasons.ids = activityReasons(rv, true);
        }
        if (!std::isinf(rl)) {
            max_reasons.ids = activityReasons(rv, false);
        }
    };
    const BoundReasonSource source = row >= 0 ? BoundReasonSource::Row : BoundReasonSource::Opaque;
    const BoundReasonScope scope{.node_local = row >= global_rows_};
    const Int level = scope.node_local ? reason_level_ : 0;

    // Compute activity bounds for the row.
    // Track finite sums and count of infinite contributions separately.
    Real act_min = 0.0;
    Real act_max = 0.0;
    Index inf_min_count = 0;
    Index inf_max_count = 0;
    Index inf_min_col = -1;  // Valid only when inf_min_count == 1.
    Index inf_max_col = -1;
    Real magnitude = 0.0;
    Real threshold = 0.0;
    // The row's magnitude: its finite sides and its largest finite term.
    Real scale = 1.0;
    if (!std::isinf(rl)) {
        scale = std::max(scale, std::abs(rl));
    }
    if (!std::isinf(ru)) {
        scale = std::max(scale, std::abs(ru));
    }

    for (Index k = 0; k < rv.size(); ++k) {
        if (deadline != nullptr && k % 256 == 0 && deadline->passed()) {
            return true;
        }
        Index j = rv.indices[k];
        Real a = rv.values[k];
        Real lb = lower_[j];
        Real ub = upper_[j];

        Real contrib_min = (a > 0) ? a * lb : a * ub;
        Real contrib_max = (a > 0) ? a * ub : a * lb;

        if (std::isinf(contrib_min)) {
            ++inf_min_count;
            inf_min_col = j;
        } else {
            act_min += contrib_min;
            scale = std::max(scale, std::abs(contrib_min));
        }

        if (std::isinf(contrib_max)) {
            ++inf_max_count;
            inf_max_col = j;
        } else {
            act_max += contrib_max;
            scale = std::max(scale, std::abs(contrib_max));
        }

        if (track) {
            magnitude += std::isinf(contrib_min) ? 0.0 : std::abs(contrib_min);
            magnitude += std::isinf(contrib_max) ? 0.0 : std::abs(contrib_max);
            threshold = std::max(threshold, std::abs(a) * col_range_[j]);
        }
    }

    if (track) {
        RowActivity& stored = activity_[row];
        tracked_rows_ += stored.tracked ? 0 : 1;
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        stored.min = act_min;
        stored.max = act_max;
        stored.magnitude = magnitude;
        stored.threshold = threshold;
        stored.error = static_cast<Real>(rv.size()) * kEps * magnitude;
        stored.inf_min = inf_min_count;
        stored.inf_max = inf_max_count;
        stored.tracked = true;
    }

    // The row holds to kTol relative to its magnitude (#236). An absolute
    // kTol is below the rounding of the activity sums once terms reach about
    // 1e8, and a point exactly on the row read as infeasible. The derived
    // bounds below take the same slack, so a term smaller than it (a tiny
    // coefficient) bounds nothing instead of amplifying the sums' rounding
    // by 1/|a| into a crossing.
    const Real row_tol = kTol * scale;
    if (inf_min_count == 0 && act_min > ru + row_tol) {
        if (reasons_) {
            reasons_->fail(source, activityReasons(rv, true), row, scope);
        }
        return false;
    }
    if (inf_max_count == 0 && act_max < rl - row_tol) {
        if (reasons_) {
            reasons_->fail(source, activityReasons(rv, false), row, scope);
        }
        return false;
    }

    // If both sides have 2+ infinite contributions, no tightening is possible.
    if (inf_min_count >= 2 && inf_max_count >= 2) {
        return true;
    }

    // Where no column is crossed, leave alone those whose range the slack of
    // both sides covers. A side with one infinite term bounds only that
    // term's column, which is never left alone.
    // A slack that overflows (or is NaN) covers nothing.
    bool skip_covered = track && crossed_cols_ == 0;
    Real slack = kInf;
    const auto limitSlack = [&](Real room) {
        skip_covered = skip_covered && std::isfinite(room);
        slack = std::min(slack, room);
    };
    if (!std::isinf(ru) && inf_min_count == 0) {
        limitSlack(ru + row_tol - act_min);
    }
    if (!std::isinf(rl) && inf_max_count == 0) {
        limitSlack(act_max - rl + row_tol);
    }

    // Try to tighten each variable's bounds.
    for (Index k = 0; k < rv.size(); ++k) {
        if (deadline != nullptr && k % 256 == 0 && deadline->passed()) {
            return true;
        }
        Index j = rv.indices[k];
        Real a = rv.values[k];
        if (skip_covered && j != inf_min_col && j != inf_max_col &&
            slack >= neededSlack(activity_[row], std::abs(a) * col_range_[j])) {
            continue;
        }

        // Compute residual activity bounds excluding variable j.
        Real res_min;
        bool res_min_finite;
        if (inf_min_count == 0) {
            res_min_finite = true;
            Real contrib_min_j = (a > 0) ? a * lower_[j] : a * upper_[j];
            res_min = act_min - contrib_min_j;
        } else if (inf_min_count == 1 && inf_min_col == j) {
            // j was the only infinite contributor; residual is finite.
            res_min_finite = true;
            res_min = act_min;
        } else {
            // 2+ infinite contributions, or 1 but from another variable.
            res_min_finite = false;
            res_min = -kInf;
        }

        Real res_max;
        bool res_max_finite;
        if (inf_max_count == 0) {
            res_max_finite = true;
            Real contrib_max_j = (a > 0) ? a * upper_[j] : a * lower_[j];
            res_max = act_max - contrib_max_j;
        } else if (inf_max_count == 1 && inf_max_col == j) {
            res_max_finite = true;
            res_max = act_max;
        } else {
            res_max_finite = false;
            res_max = kInf;
        }

        // Derive new bounds. A derived bound carries the rounding of the row
        // sums and the inexactness of the other columns' bounds, both scaled
        // by the coefficients, so on an integer column it can miss an integer
        // by far more than kTol (#235: 1.9e-7 with terms near 1e7), and
        // rounding at kTol turned that into a whole-unit crossing. Integer
        // candidates round at the LP's feasibility scale before they are
        // compared, so a bound only ever tightens to an integer.
        const bool integral = isWhole(j);
        Real new_ub = kInf;
        if (a > 0 && !std::isinf(ru) && res_min_finite) {
            new_ub = (ru + row_tol - res_min) / a;
        } else if (a < 0 && !std::isinf(rl) && res_max_finite) {
            new_ub = (rl - row_tol - res_max) / a;
        }
        Real new_lb = -kInf;
        if (a > 0 && !std::isinf(rl) && res_max_finite) {
            new_lb = (rl - row_tol - res_max) / a;
        } else if (a < 0 && !std::isinf(ru) && res_min_finite) {
            new_lb = (ru + row_tol - res_min) / a;
        }
        // Written so that a NaN is dropped too.
        if (!(std::abs(new_ub) <= kMaxDerivedBound)) {
            new_ub = kInf;
        }
        if (!(std::abs(new_lb) <= kMaxDerivedBound)) {
            new_lb = -kInf;
        }
        if (integral) {
            new_ub = roundedUpper(j, new_ub);
            new_lb = roundedLower(j, new_lb);
        } else {
            // Both against the domain before this row changes it, as HiGHS.
            const bool keep_ub =
                !std::isinf(new_ub) && acceptContinuousUpper(lower_[j], upper_[j], new_ub);
            const bool keep_lb =
                !std::isinf(new_lb) && acceptContinuousLower(lower_[j], upper_[j], new_lb);
            if (!keep_ub) {
                new_ub = kInf;
            }
            if (!keep_lb) {
                new_lb = -kInf;
            }
        }

        const Real old_lower = lower_[j];
        const Real old_upper = upper_[j];
        bool changed = false;
        if (new_ub < upper_[j] - kTol || new_lb > lower_[j] + kTol) {
            saveReasons();
        }
        if (new_ub < upper_[j] - kTol) {
            recordChange(j);
            upper_[j] = new_ub;
            if (reasons_) {
                reasons_->recordActivity({j, true, new_ub}, source,
                                         a > 0 ? min_reasons : max_reasons,
                                         static_cast<std::size_t>(k), row, scope, level);
            }
            changed = true;
        }
        if (new_lb > lower_[j] + kTol) {
            recordChange(j);
            lower_[j] = new_lb;
            if (reasons_) {
                reasons_->recordActivity({j, false, new_lb}, source,
                                         a > 0 ? max_reasons : min_reasons,
                                         static_cast<std::size_t>(k), row, scope, level);
            }
            changed = true;
        }
        // The other bound may still be fractional (a model bound).
        if (changed && integral) {
            const Real rounded_lb = roundedLower(j, lower_[j]);
            const Real rounded_ub = roundedUpper(j, upper_[j]);
            if (rounded_lb > lower_[j] + kTol) {
                recordChange(j);
                lower_[j] = rounded_lb;
                recordRounding(j, false, rounded_lb);
            }
            if (rounded_ub < upper_[j] - kTol) {
                recordChange(j);
                upper_[j] = rounded_ub;
                recordRounding(j, true, rounded_ub);
            }
        }

        // Check infeasibility.
        if (!checkCrossing(j)) {
            return false;
        }

        if (changed) {
            if (work != nullptr) {
                work->tightenings += (lower_[j] > old_lower) + (upper_[j] < old_upper);
            }
            enqueueColumn(j);
            // Propagate binary implications when a variable becomes fixed.
            if (follow_implications && implication_graph_ != nullptr &&
                col_type_[j] != VarType::Continuous && lower_[j] > upper_[j] - kTol) {
                if (!propagateImplications(j, pass)) {
                    return false;
                }
            }
        }
    }

    return true;
}

bool DomainPropagator::propagateImplications(Index col, InferencePass* pass) {
    if (implication_graph_ == nullptr) {
        return true;
    }

    std::vector<Index> worklist;
    worklist.push_back(col);

    while (!worklist.empty()) {
        Index cur = worklist.back();
        worklist.pop_back();

        if (!implication_graph_->isBinary(cur)) {
            continue;
        }
        if (pass != nullptr) {
            if (pass->inferenceAllowance() <= 0) {
                break;
            }
            if (pass->seen[cur]) {
                continue;
            }
            pass->seen[cur] = true;
        }

        // Determine the fixed value.
        bool fixed_val = (lower_[cur] > 0.5);
        const auto& imps = implication_graph_->implications(cur, fixed_val);
        entries_visited_ += imps.size();
        for (const auto& imp : imps) {
            if (pass != nullptr) {
                if (pass->inferenceAllowance() <= 0) {
                    return true;
                }
                pass->chargeInference(1);
                ++pass->work.implications.visits;
            }
            const auto before = changes_.size();
            if (!propagateImplication(cur, imp,
                                      pass != nullptr ? &pass->work.implications : nullptr)) {
                return false;
            }
            const Index j = imp.to_var;
            if (changes_.size() != before && lower_[j] > upper_[j] - kTol) {
                worklist.push_back(j);
            }
        }
    }

    return true;
}

bool DomainPropagator::propagateImplication(Index from, const BinaryImplication& edge,
                                            PropagationWork* work) {
    const Index col = edge.to_var;
    if (col < 0 || col >= num_cols_) {
        return true;
    }
    const bool is_upper = !edge.to_val;
    const Real value = edge.to_val ? 1.0 : 0.0;
    const bool changed = is_upper ? value < upper_[col] - kTol : value > lower_[col] + kTol;
    if (changed) {
        const auto support =
            reasons_ ? reasons_->current(from, lower_[from] <= 0.5) : kNoBoundReason;
        recordChange(col);
        (is_upper ? upper_[col] : lower_[col]) = value;
        if (work != nullptr) {
            ++work->tightenings;
        }
        if (reasons_) {
            reasons_->record({col, is_upper, value}, BoundReasonSource::Implication,
                             reasons_->store({support}), from, implication_scope_,
                             implication_scope_.node_local ? reason_level_ : 0);
        }
    }
    if (!checkCrossing(col)) {
        return false;
    }
    if (changed) {
        enqueueColumn(col);
    }
    return true;
}

void DomainPropagator::recordChange(Index col) {
    changes_.push_back({col, lower_[col], upper_[col]});
}

void DomainPropagator::enqueueColumn(Index col) {
    auto cv = matrix_.col(col);
    for (Index k = 0; k < cv.size(); ++k) {
        Index row = cv.indices[k];
        if (!row_in_queue_[row]) {
            row_in_queue_[row] = true;
            queue_.push_back(row);
        }
    }
}

}  // namespace mipx
