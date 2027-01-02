#pragma once

#include "mipx/bound_reasons.h"
#include "mipx/branch_decision.h"
#include "mipx/core.h"
#include "mipx/lp_problem.h"
#include "mipx/propagation_scheduler.h"
#include "mipx/sparse_matrix.h"

#include <cmath>
#include <vector>

namespace mipx {

class CliqueTable;
class Deadline;
class DualSimplexSolver;
class ImplicationGraph;
class ObjectivePropagator;
class ReducedCostFixer;
struct Cut;
struct BinaryImplication;

struct PropagationWork {
    std::uint64_t visits = 0;
    std::uint64_t tightenings = 0;
};

struct DomainPropagationWork {
    PropagationWork rows;
    PropagationWork cliques;
    PropagationWork implications;
    PropagationWork inactive_cuts;
    PropagationWork objective;
    PropagationWork reduced_cost;
};

/// How the visits of matrix rows since load() were answered, with the stored
/// activities on (#891). Visits of rows the filter is off for are all full.
struct RowVisitCounts {
    std::uint64_t quiet = 0;      // by the stored activities, reading no entry
    std::uint64_t refreshed = 0;  // after one scan for the row's largest range term
    std::uint64_t full = 0;       // activities summed again, then the columns
};

/// Price the exact column bounds of an optimal LP, independently of any
/// bounds already tightened in the cutoff working domain.
struct ScheduledReducedCostInput {
    const DualSimplexSolver& lp;
    const ReducedCostFixer& fixer;
    Real incumbent;
};

struct ScheduledPropagationInputs {
    std::span<const Cut* const> inactive = {};
    Index first_clique = 0;
    bool sweep_rows = true;
    std::optional<Index> first_new_row = std::nullopt;
    const Deadline* deadline = nullptr;
    const ScheduledReducedCostInput* reduced_cost = nullptr;
    PropagationScheduler* history = nullptr;
};

class DomainPropagator {
public:
    /// Bound tolerance: a column crossed by up to kTol counts as feasible,
    /// and a row violated by up to kTol times its magnitude (the largest of
    /// 1, its finite sides and its finite activity terms).
    static constexpr Real kTol = 1e-8;
    /// Integer column bounds round to the nearest integer within this.
    static constexpr Real kIntRoundTol = 1e-6;
    /// The same for a column of setImpliedIntegers(), which can be off a whole
    /// number by up to 1e-5 in a solution (ImpliedIntegers::kMaxError).
    static constexpr Real kImpliedRoundTol = 1e-5 + kIntRoundTol;
    /// Row propagations per propagate() call, in passes over the rows. Two
    /// integer columns of one row can push each other a unit at a time for
    /// ever when their other bounds are infinite, every step on the undo
    /// stack (#242: 2e7 steps in 7 s, 3 GB). Like the objective cap, it only
    /// stops tightening early.
    static constexpr Int kMaxRowRounds = 100;
    /// A bound derived from a row is dropped when its magnitude is above this,
    /// as in HiGHS (HighsDomain, |bound| * 1e-14 > feastol 1e-6). Two rows over
    /// integer columns without a bound on one side can raise each other's
    /// bounds by a factor a visit, and the passes of a dive's nodes add up:
    /// they reached 1e306 and infinity, where the node LP has no verdict
    /// (#1207). Objective bounds need no such limit: the cutoff row's read only
    /// the sides of the columns that they do not set, so they cannot raise
    /// each other.
    static constexpr Real kMaxDerivedBound = 1e8;

    /// HiGHS's acceptance of a continuous column's bound derived from a row
    /// (HighsDomain::adjustedUb/adjustedLb, feastol 1e-6, epsilon 1e-9): a
    /// bound within kContinuousSnapTol of the opposite bound snaps to it, and
    /// is kept only if the old bound is infinite, or it tightens by more than
    /// kContinuousMinChange and by at least kContinuousMinShrink of the
    /// domain's width (of the larger magnitude of the two bounds when the
    /// opposite bound is infinite). Without it, continuous bounds creep a
    /// little per sweep, and the presolve enumeration of one sub-MIP took 34
    /// sweeps per assignment (#911).
    static constexpr Real kContinuousSnapTol = 1e-9;
    static constexpr Real kContinuousMinChange = 1000.0 * 1e-6;
    static constexpr Real kContinuousMinShrink = 0.3;
    /// Whether to accept `bound` as the new upper (lower) bound of a
    /// continuous column with bounds [lower, upper]; snaps `bound` first.
    static bool acceptContinuousUpper(Real lower, Real upper, Real& bound);
    static bool acceptContinuousLower(Real lower, Real upper, Real& bound);

    /// Initialize with problem data. When recording, rows after global_rows
    /// are local to this domain. A negative global_rows makes all rows global.
    void load(const LpProblem& problem, bool record_reasons = false, Index global_rows = -1);

    /// Right after load(): these continuous columns are whole in every solution
    /// of the rows, so round their bounds. In the recorded reasons they stay
    /// continuous: a conflict takes their bounds back to discrete ones.
    void setImpliedIntegers(std::span<const Index> cols);
    [[nodiscard]] bool isImpliedInteger(Index col) const {
        return !implied_.empty() && implied_[col] != 0;
    }

    /// Prepare the column index for a timed pass, polling its deadline during
    /// the transpose. An unset deadline leaves column access lazy.
    [[nodiscard]] bool prepareTimedPropagation(const Deadline& deadline) const;

    [[nodiscard]] const BoundReasonTrail* boundReasons() const {
        return reasons_ ? &*reasons_ : nullptr;
    }
    void setReasonLevel(Int level) { reason_level_ = level; }
    /// Record no reasons until the last checkpoint is popped: boundReasons() is
    /// null meanwhile. Call it right after pushCheckpoint().
    void pauseReasons();
    /// Count what the reasons take into `work`, or not if null. The counts must
    /// outlive the propagator or the next call.
    void countReasonWork(BoundReasonWork* work) {
        if (reasons_) {
            reasons_->work_ = work;
        }
    }
    void setBranchBound(Index col, bool is_upper, Real value, Int level);
    /// Set bounds that hold at every node under this objective cutoff.
    void setCutoffBound(Index col, Real lower, Real upper, Real cutoff);
    /// Right after load() with reasons: the model's own bounds are these, and
    /// the tighter ones that were loaded hold only under `cutoff`. This changes
    /// how the loaded bounds are explained, not the bounds.
    void explainLoadedBounds(std::span<const Real> lower, std::span<const Real> upper, Real cutoff);
    /// Set a bound that follows from the given recorded bounds within scope.
    void setExplainedBound(BoundEndpoint endpoint, BoundReasonSource source,
                           std::span<const BoundReasonId> supports, BoundReasonScope scope);
    /// Set a bound that is known to hold within scope, but whose reason is only
    /// worked out if a conflict asks for it. Returns its id, or kNoBoundReason
    /// if it does not tighten the domain. The propagator must record reasons,
    /// and they support no conflict until settleDeferredBounds().
    BoundReasonId setDeferredBound(BoundEndpoint endpoint, BoundReasonSource source,
                                   BoundReasonScope scope);
    /// Give all the deferred bounds, in the order they were set, their reasons,
    /// which may only use bounds recorded before the first of them. One without
    /// a reason counts as local to the node. So does one on a continuous column
    /// whose reason explains only a weaker bound, which the trail then holds
    /// before it. The trail is then as if the reasons had been given at once.
    void settleDeferredBounds(std::span<const BoundReasonId> ids,
                              std::span<const std::optional<DeferredBoundReason>> reasons);

    /// Set an implication graph to use during propagation. Optional.
    /// The graph pointer must remain valid for the lifetime of the propagator.
    void setImplicationGraph(const ImplicationGraph* graph, BoundReasonScope scope = {}) {
        implication_graph_ = graph;
        implication_scope_ = scope;
    }

    /// Attach a clique table for clique-based propagation.
    /// The clique table must outlive the propagator.
    void setCliqueTable(const CliqueTable* table, BoundReasonScope scope = {});

    /// True once a clique table has been attached. Lets a caller assert that
    /// the attachment actually happened rather than assuming it.
    [[nodiscard]] bool hasCliqueTable() const { return clique_table_ != nullptr; }
    /// Have propagate() visit only the cliques that the columns fixed since its
    /// last visit can act in, instead of the whole table. Off by default.
    void setIncrementalCliques(bool enabled) { incremental_cliques_ = enabled; }
    /// Number of bounds that propagate() has tightened by cliques since load().
    [[nodiscard]] std::uint64_t numCliqueTightenings() const { return clique_tightenings_; }

    /// Attach the objective cutoff row c^T x + offset <= cutoff (#117). It is
    /// propagated after the rows and cliques reach a fixpoint, and whatever it
    /// tightens is fed back to them. The propagator must outlive this object.
    /// Restore any deductions made at the old cutoff before weakening it.
    void setObjectiveCutoff(const ObjectivePropagator* objective, Real cutoff);

    /// Bounds the objective row tightened since load().
    [[nodiscard]] Int numObjectiveTightenings() const { return objective_tightenings_; }

    /// True when the last propagate() failed on the objective row, i.e. the
    /// domain cannot hold a point better than the cutoff.
    [[nodiscard]] bool objectiveInfeasible() const { return objective_infeasible_; }

    /// Set variable bounds. A supplied path explains the bounds imported
    /// here without separately applying or scheduling each decision.
    void setBound(Index col, Real lower, Real upper, std::span<const BranchDecision> path = {});

    /// Get variable bounds.
    [[nodiscard]] Real getLower(Index col) const;
    [[nodiscard]] Real getUpper(Index col) const;
    /// Those of all columns.
    [[nodiscard]] std::span<const Real> lowerBounds() const { return lower_; }
    [[nodiscard]] std::span<const Real> upperBounds() const { return upper_; }

    /// Run propagation. Returns false if infeasibility detected.
    /// @param max_iterations  Maximum row propagation iterations (0 = the
    ///        default budget, kMaxRowRounds passes' worth over the rows).
    bool propagate(Int max_iterations = 0);

    /// Debit one visit per evaluated row, including a contradictory row.
    /// Running out of budget or time leaves the partial deductions in place.
    bool propagateWithRowBudget(Int& row_visits_left, const Deadline* deadline = nullptr);

    /// Run row, clique and binary implication propagation with a shared cap.
    /// Inference may spend up to half the cap. Newly appended cliques are
    /// visited first, starting at first_clique. No objective cutoff is used.
    bool propagateWithInferenceBudget(Int& visits_left, DomainPropagationWork& work,
                                      Index first_clique = 0);
    /// Also visit eligible inactive pool rows. These are external constraints,
    /// so their deductions wake active rows and their proofs are opaque to replay.
    bool propagateWithInactiveCuts(Int& visits_left, DomainPropagationWork& work,
                                   std::span<const Cut* const> inactive, Index first_clique = 0,
                                   bool sweep_active_rows = true);
    /// Visit newly appended rows and any active rows woken by deductions.
    bool propagateNewRows(Index first, Int& visits_left, DomainPropagationWork& work,
                          const Deadline* deadline = nullptr);
    /// Charge one unit per row, clique or implication edge, and one per block
    /// of up to 16 columns in a cutoff scan. Attach a cutoff only to a scoped
    /// working domain. An optional history carries samples across input events.
    bool propagateScheduled(Int& visits_left, DomainPropagationWork& work,
                            PropagationScheduleStats& stats,
                            const ScheduledPropagationInputs& inputs);

    /// Checkpoint/restore for tree search backtracking.
    void pushCheckpoint();
    void popCheckpoint();

    /// Skip a row visit that the row's stored activities prove to be a no-op
    /// (#722). On by default; off visits every row in full, which the tests
    /// compare against. Either way the bounds and the row budget come out the
    /// same.
    void setActivityFilter(bool enabled);

    /// Get number of tightened bounds since last checkpoint.
    [[nodiscard]] Int numTightened() const;
    /// Collect distinct columns tightened since the last checkpoint, in column order.
    void collectTightenedColumns(std::vector<Index>& columns) const;
    /// The same since the trail had `from` entries.
    void collectTightenedColumns(std::vector<Index>& columns, std::size_t from) const;
    /// Queue the rows of every column changed since the trail had `from`
    /// entries. popCheckpoint() empties the queue, the rows of changes it
    /// leaves in place included: for a caller that goes on from those
    /// without having propagated them.
    void queueChangedRows(std::size_t from);
    /// The bound-change trail: its length and the column of its i-th entry
    /// (popCheckpoint truncates it), for a caller that reacts to each change.
    [[nodiscard]] std::size_t numChanges() const { return changes_.size(); }
    [[nodiscard]] Index changedColumn(std::size_t i) const { return changes_[i].col; }
    /// Entries read since load() by full visits of rows and the objective row,
    /// by activity updates and in the implication graph: a deterministic
    /// measure of the work done. A visit that a scan of the row settles is
    /// charged as the full visit it replaces; a scan that a full visit follows
    /// is not charged. Clique propagation is not counted.
    [[nodiscard]] std::uint64_t entriesVisited() const { return entries_visited_; }
    [[nodiscard]] const RowVisitCounts& rowVisitCounts() const { return row_visits_; }
    /// Rows a bound change has queued for the next propagate(). With none,
    /// propagate() sweeps every row; a caller whose domain is already at a
    /// propagation fixpoint can skip that sweep, which finds nothing.
    [[nodiscard]] bool hasQueuedRows() const { return !queue_.empty(); }

private:
    void setBound(Index col, Real lower, Real upper, std::span<const BranchDecision> path,
                  BoundReasonSource source, BoundReasonScope scope, Int level,
                  std::span<const BoundReasonId> supports = {});
    void recordInputBound(BoundEndpoint endpoint, std::span<const BranchDecision> path,
                          BoundReasonSource source, BoundReasonScope scope, Int level,
                          std::span<const BoundReasonId> supports);
    [[nodiscard]] bool checkCrossing(Index col);
    /// Whether the column's bounds round to whole numbers, and how far a whole
    /// number may lie outside a bound and still be kept.
    [[nodiscard]] bool isWhole(Index col) const {
        return col_type_[col] != VarType::Continuous || isImpliedInteger(col);
    }
    [[nodiscard]] Real roundTol(Index col) const {
        return isImpliedInteger(col) ? kImpliedRoundTol : kIntRoundTol;
    }
    /// A bound rounded to a whole number. A marked column's other bound may be
    /// that number but for the margin, as 3 - 5e-7 where it is loaded: then the
    /// rounded bound stops there, as passing it would empty the domain.
    [[nodiscard]] Real roundedLower(Index col, Real lower) const {
        const Real tol = roundTol(col);
        const Real whole = std::ceil(lower - tol);
        const Real upper = upper_[col];
        return isImpliedInteger(col) && whole > upper && whole <= upper + tol ? upper : whole;
    }
    [[nodiscard]] Real roundedUpper(Index col, Real upper) const {
        const Real tol = roundTol(col);
        const Real whole = std::floor(upper + tol);
        const Real lower = lower_[col];
        return isImpliedInteger(col) && whole < lower && whole >= lower - tol ? lower : whole;
    }
    /// Round the column's bounds as they are now; true if that moved one.
    bool roundBounds(Index col);
    BoundReasonId recordRounding(Index col, bool is_upper, Real value, bool applied = true);
    /// Add the endpoints that the row's least (or greatest) activity rests on to
    /// the trail's supports, one a term. Only while recording reasons.
    BoundReasonSupportRun activityReasons(SparseVectorView row, bool minimum);

    struct InferencePass {
        Int& shared_visits_left;
        Int inference_visits_left;
        DomainPropagationWork& work;
        Index next_clique;
        Index cliques_left;
        std::vector<bool> seen;
        Index next_unvisited_row;
        std::vector<bool> visited_rows;
        std::optional<std::vector<Index>> incident_cliques;
        bool follow_implications = true;

        [[nodiscard]] Int inferenceAllowance() const {
            return std::min(shared_visits_left, inference_visits_left);
        }
        void chargeInference(Int visits) {
            shared_visits_left -= visits;
            inference_visits_left -= visits;
        }
    };

    void seedRows();
    bool propagateBudgeted(Int& visits_left, DomainPropagationWork& work,
                           std::span<const Cut* const> inactive, Index first_clique,
                           bool sweep_active_rows, const Deadline* deadline,
                           std::optional<Index> first_new_row = std::nullopt);
    bool propagateRows(Int& visits_left, InferencePass* pass = nullptr, bool sweep = true,
                       const Deadline* deadline = nullptr);
    bool propagateRow(Index row, InferencePass* pass, PropagationWork* work,
                      const Deadline* deadline, bool follow_implications = true);
    /// The visit itself. source_row is -1 for a row outside the matrix; for a
    /// matrix row, only propagateRow calls this, with the activities in sync.
    bool propagateActivity(SparseVectorView row, Real lower, Real upper, Index source_row,
                           InferencePass* pass, PropagationWork* work,
                           const Deadline* deadline = nullptr, bool follow_implications = true);
    void prioritizeChangedCliques(InferencePass& pass, std::size_t first_change) const;

    /// propagate() after `objective_passes` passes of the objective row,
    /// debiting the same row budget when clique or objective updates wake rows.
    bool propagate(Int& row_visits_left, Int objective_passes, const Deadline* deadline);

    /// Propagate the objective cutoff row. Returns false if no point of the
    /// domain improves on the cutoff.
    bool propagateObjective(bool follow_implications = true);
    bool propagateReducedCost(const ScheduledReducedCostInput& input);

    /// Propagate clique constraints. Returns false if infeasibility detected.
    bool propagateCliques(InferencePass* pass = nullptr, bool reserve_implications = false);

    /// The cliques that the columns fixed since the last call can act in, by
    /// index. The first call also takes the columns that load() found fixed.
    [[nodiscard]] std::vector<Index> takeWokenCliques();

    /// Record a bound change for the undo stack.
    void recordChange(Index col);

    /// Add all rows containing column col to the propagation queue.
    void enqueueColumn(Index col);

    /// Propagate binary implications when a binary variable gets fixed.
    /// Returns false if infeasibility detected.
    bool propagateImplications(Index col, InferencePass* pass = nullptr);
    bool propagateImplication(Index from, const BinaryImplication& edge, PropagationWork* work);

    // Problem data
    Index num_cols_ = 0;
    Index num_rows_ = 0;
    SparseMatrix matrix_{0, 0};
    std::vector<Real> row_lower_;
    std::vector<Real> row_upper_;
    std::vector<VarType> col_type_;
    std::vector<char> implied_;  // setImpliedIntegers(); empty without any

    // Current bounds
    std::vector<Real> lower_;
    std::vector<Real> upper_;

    // Change stack for checkpoint/restore
    struct BoundChange {
        Index col;
        Real old_lower;
        Real old_upper;
    };
    struct Checkpoint {
        Index changes;
        Int level;
        std::optional<std::size_t> clique_cursor;
    };
    std::vector<BoundChange> changes_;
    std::vector<Checkpoint> checkpoint_stack_;

    // Stored row activities (#722). They only ever skip a row visit, or a
    // column of one, that the full visit in propagateActivity would leave
    // without effect; every other visit sums the row again and refreshes them,
    // so they never decide a bound.
    // One cache line: a bound change touches one per entry of its column.
    struct alignas(64) RowActivity {
        Real min = 0.0;        // finite part of the minimum activity
        Real max = 0.0;        // finite part of the maximum activity
        Real magnitude = 0.0;  // sum of the finite |terms| of both
        Real threshold = 0.0;  // at least max_j |a_j| times column j's range
        Real error = 0.0;      // bound on each stored sum's distance from the exact one
        Real sides = 1.0;      // the largest of 1 and the row's finite |sides|
        Index inf_min = 0;     // infinite terms of the minimum activity
        Index inf_max = 0;
        float rounding = 0.0F;  // of sums over the row, relative to its magnitude
        bool tracked = false;   // set by the row's first full visit
    };
    static_assert(sizeof(RowActivity) == 64);
    struct PendingBounds {
        Index col;
        Real lower;
        Real upper;
    };
    void resetActivities();
    /// Fold the change stack's new entries into the stored activities.
    void syncActivities();
    void applyActivityDelta(Index col, Real old_lower, Real old_upper);
    /// True when a full visit of matrix row `row` would leave everything as it
    /// is.
    [[nodiscard]] bool rowIsQuiet(Index row) const;
    /// rowIsQuiet after setting the row's threshold, which bound changes only
    /// ever raise, to its largest term now.
    [[nodiscard]] bool rowIsQuietRefreshed(Index row, SparseVectorView entries);
    /// The activity either side of the row leaves: no column whose range term
    /// needs at most this (neededSlack) can be tightened. kInf when neither
    /// side can tighten any column, -kInf when that is not known.
    [[nodiscard]] Real rowSlack(Index row) const;
    /// The slack at which a column of range term `term` is out of reach of the
    /// full visit: the term and a margin for the stored sums' drift and for
    /// the visit's own rounding.
    [[nodiscard]] static Real neededSlack(const RowActivity& act, Real term) {
        return term + act.error + act.rounding * (act.magnitude + act.sides + term);
    }
    /// The column's range as the filter sees it; times |a|, its range term.
    [[nodiscard]] Real columnRange(Index col) const;
    /// No point in [lower, upper]. A lower bound of +inf (an upper one of -inf)
    /// admits none, though it does not exceed an infinite opposite bound: rows
    /// that tighten for ever push a bound there by overflow, and the column
    /// would then pass for one fixed at infinity (#862). checkCrossing and the
    /// activity filter share this, or the filter skips a visit that fails
    /// (#876).
    [[nodiscard]] static bool crossed(Real lower, Real upper) {
        return lower > upper + kTol || lower == kInf || upper == -kInf;
    }

    std::uint64_t entries_visited_ = 0;
    bool activity_filter_ = true;
    RowVisitCounts row_visits_;
    std::vector<RowActivity> activity_;
    std::vector<Real> col_range_;      // columnRange of the bounds folded in
    std::size_t activity_synced_ = 0;  // entries of changes_ folded in
    Index tracked_rows_ = 0;
    Index crossed_cols_ = 0;  // columns whose bounds are crossed()
    std::vector<bool> activity_mark_;
    std::vector<PendingBounds> activity_pending_;

    std::optional<BoundReasonTrail> reasons_;
    std::optional<BoundReasonTrail> paused_reasons_;  // of pauseReasons()
    std::size_t paused_at_ = 0;                       // the checkpoints when it was called
    Int reason_level_ = 0;
    Index global_rows_ = 0;

    // Propagation queue
    std::vector<bool> row_in_queue_;
    std::vector<Index> queue_;

    // Optional implication graph for enhanced propagation.
    const ImplicationGraph* implication_graph_ = nullptr;
    BoundReasonScope implication_scope_;

    // Clique table for clique-based propagation (not owned).
    const CliqueTable* clique_table_ = nullptr;
    BoundReasonScope clique_scope_;

    // Objective cutoff row (not owned).
    const ObjectivePropagator* objective_ = nullptr;
    Real objective_cutoff_ = kInf;
    Int objective_tightenings_ = 0;
    bool objective_infeasible_ = false;
    bool incremental_cliques_ = false;
    // The changes whose cliques are visited, or nothing before the first visit.
    std::optional<std::size_t> clique_cursor_;
    std::uint64_t clique_tightenings_ = 0;

    /// Objective passes per propagate() call. Each pass that tightens hands
    /// the rows another round, and a continuous column can creep towards its
    /// limit through such rounds without ever reaching a fixpoint; the cap
    /// only stops tightening early, so it never costs validity.
    static constexpr Int kMaxObjectivePasses = 32;
};

}  // namespace mipx
