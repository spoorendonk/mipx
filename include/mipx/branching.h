#pragma once

#include "mipx/bnb_node.h"
#include "mipx/core.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/symmetry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

/// Check if a value is integer within tolerance.
inline bool isIntegral(Real val, Real tol = 1e-6) {
    return std::abs(val - std::round(val)) <= tol;
}

/// Fractionality: distance to nearest integer.
inline Real fractionality(Real val) {
    return std::abs(val - std::round(val));
}

/// Interface for branching variable selection.
class BranchingRule {
public:
    virtual ~BranchingRule() = default;

    /// Select a fractional integer variable to branch on.
    /// Returns the variable index, or -1 if all integer variables are integral.
    virtual Index select(std::span<const Real> primal_values, std::span<const VarType> var_types,
                         std::span<const Real> col_lower,
                         std::span<const Real> col_upper) const = 0;
};

/// Branch on the variable with fractionality closest to 0.5.
class MostFractionalBranching : public BranchingRule {
public:
    Index select(std::span<const Real> primal_values, std::span<const VarType> var_types,
                 std::span<const Real> col_lower, std::span<const Real> col_upper) const override;
};

/// Branch on the first fractional integer variable found.
class FirstFractionalBranching : public BranchingRule {
public:
    Index select(std::span<const Real> primal_values, std::span<const VarType> var_types,
                 std::span<const Real> col_lower, std::span<const Real> col_upper) const override;
};

enum class BranchDecisionReason {
    StrongProbe,
    ReliablePrediction,
    Fallback,
    SiblingReuse,
    Forced,
    ConflictOverride,
    GeneralDisjunction,
    InferenceOverride,
    CutoffOverride,
    RestartDiversification,
    TreeLookahead,
};

struct BranchSelectionTrace {
    BranchDecisionReason reason = BranchDecisionReason::Fallback;
    Index previous_variable = -1;
    std::optional<Real> winning_score{};
    std::optional<Real> competing_score{};
};

/// One side of a branching that a strong-branch probe closed: the LP's
/// objective cutoff (DualSimplexSolver::setObjectiveCutoff) was proved there.
struct ClosedBranchSide {
    Index variable = -1;
    bool up = false;
    Real bound = -kInf;  // the child's proven bound, at least the cutoff
};

/// What showed that a side of a branching holds nothing the search needs.
enum class RefutedBy {
    Propagation,  // before the probe's LP, which is then not solved
    Lp,           // the probe's LP is infeasible
    Cutoff,       // the probe's LP stopped at the objective cutoff
};

/// A side a strong-branch probe refuted (#921): below the node, only the other
/// side of the column is left to search.
struct RefutedBranchSide {
    Index variable = -1;
    bool up = false;
    RefutedBy by = RefutedBy::Lp;
};

/// Whether propagation refutes the side of @p variable with this new bound, a
/// lower one if @p up.
using BranchSideCheck = std::function<bool(Index variable, bool up, Real bound)>;

struct BranchingSelection {
    Index variable = -1;
    /// Set only for a caller that asked to stop at the first refuted side. It
    /// is a side of `variable`, which was then not chosen by score.
    std::optional<RefutedBranchSide> refuted{};
    bool used_pseudocost = false;
    bool used_reliable_pseudocost = false;
    Index inference_baseline = -1;
    Index cutoff_baseline = -1;
    /// Unperturbed pseudocost winner, if a competitive set was diversified.
    Index restart_baseline = -1;
    /// The sides the probes closed, on any column, the chosen one or not.
    std::vector<ClosedBranchSide> closed_sides{};

    /// The bound a probe proved for that side of @p var, or -kInf.
    [[nodiscard]] Real closedBound(Index var, bool up) const {
        for (const auto& side : closed_sides) {
            if (side.variable == var && side.up == up) {
                return side.bound;
            }
        }
        return -kInf;
    }
};

struct MipDirectionalInferenceStats {
    uint64_t samples = 0;
    uint64_t tightened_columns = 0;
    uint64_t cutoffs = 0;
    uint64_t skipped = 0;
};

struct MipBranchInferenceStats {
    MipDirectionalInferenceStats down;
    MipDirectionalInferenceStats up;
};

struct MipDirectionalCutoffStats {
    uint64_t qualified_attempts = 0;
    uint64_t cutoffs = 0;
};

struct MipBranchCutoffStats {
    MipDirectionalCutoffStats down;
    MipDirectionalCutoffStats up;
};

struct MipDirectionalSubtreeStats {
    std::uint64_t closed = 0;
    std::uint64_t processed_nodes = 0;
    std::uint64_t lp_iterations = 0;
    std::uint64_t queued_prunes = 0;
    std::uint64_t unqualified = 0;
    std::uint64_t unfinished_at_node_limit = 0;
};

struct MipBranchSubtreeStats {
    MipDirectionalSubtreeStats down;
    MipDirectionalSubtreeStats up;
};

struct InferenceCoverageBand {
    /// A challenger exists within the score gap.
    uint64_t close = 0;
    /// The winner and a close challenger both have at least four samples per direction.
    uint64_t ready = 0;
    /// A ready challenger has a strictly better weaker-direction mean.
    uint64_t favored = 0;
};

struct InferenceCoveragePath {
    static constexpr std::array<int, 3> kGapPercents = {0, 1, 5};
    uint64_t decisions = 0;
    /// Cumulative bands. Each decision contributes at most once per counter.
    std::array<InferenceCoverageBand, kGapPercents.size()> bands{};
    uint64_t selection_changes = 0;
    /// The final branch differs from the baseline after applying arbitration to both.
    uint64_t surviving_changes = 0;
};

struct BranchInferenceCoverageStats {
    InferenceCoveragePath reliable;
    InferenceCoveragePath fallback;

    /// Both columns are the results of the same downstream arbitration rule.
    void recordArbitration(const BranchingSelection& selection, Index chosen,
                           Index baseline_chosen);
};

/// Live first-pass histories in original model column order. Each working
/// column maps to an entry in history. An empty mapping uses the working index.
struct BranchInferenceCoverage {
    std::span<const MipBranchInferenceStats> history;
    std::span<const Index> original_columns;
    BranchInferenceCoverageStats& stats;
    bool select_by_inference = false;
};

struct CutoffComparisonPath {
    uint64_t decisions = 0;
    uint64_t ready_pairs = 0;
    uint64_t favored_decisions = 0;
    uint64_t selection_changes = 0;
    uint64_t surviving_changes = 0;
};

enum class BranchCutoffScoreMode { Off, RecordOnly, Score };

struct BranchCutoffComparisonStats {
    CutoffComparisonPath reliable;
    CutoffComparisonPath fallback;

    void recordArbitration(const BranchingSelection& selection, Index chosen,
                           Index baseline_chosen);
};

/// Live first-LP dispositions in original model column order.
struct BranchCutoffComparison {
    std::span<const MipBranchCutoffStats> history;
    std::span<const Index> original_columns;
    BranchCutoffComparisonStats& stats;
    bool select_by_cutoff = false;
};

struct BranchDualDegeneracyStats {
    std::uint64_t eligible = 0;
    std::uint64_t zero_reduced_cost = 0;
    std::uint64_t unavailable = 0;
    /// Ten bins [i/10, (i+1)/10), followed by a bin for exactly 1.
    std::array<std::uint64_t, 11> histogram{};

    void record(std::optional<LpDualDegeneracy> measurement);
};

struct BranchRestartDiversification {
    std::uint64_t seed = 0;
    Int restart_index = 0;
    Int node_id = 0;
};

struct BranchSelectionHistories {
    const BranchInferenceCoverage* inference = nullptr;
    const BranchCutoffComparison* cutoff = nullptr;
    BranchDualDegeneracyStats* dual_degeneracy = nullptr;
    const BranchRestartDiversification* restart_diversification = nullptr;
    Int tree_lookahead_probe_cap = 0;
};

struct TreeBranchLookaheadStats {
    Int comparisons = 0;
    Int selection_changes = 0;
    Int lp_solves = 0;
    Int lp_iterations = 0;
    double lp_work_units = 0.0;
};

struct BranchingTelemetry {
    Int selections = 0;
    Int strong_branch_calls = 0;
    Int strong_branch_probes = 0;
    Int strong_branch_probe_iters = 0;
    double strong_branch_probe_work_units = 0.0;
    /// Probes the ranking loop solved on the node's LP although planned
    /// probing was on, because the pass's plan missed them (#798). Always 0
    /// unless the plan and the loop disagree.
    Int strong_branch_unplanned_probes = 0;
    /// Probes run from a pass's plan, on probe threads (#799); included in
    /// strong_branch_probes.
    Int strong_branch_planned_probes = 0;
    /// Probes stopped at the LP's objective cutoff (#889).
    Int strong_branch_cutoffs = 0;
    /// Basis factorizations in and for the probes, the probes that started
    /// from the node's factors (#890), and the wall time of strong branching,
    /// its tree lookahead included.
    Int strong_branch_refactors = 0;
    Int strong_branch_kept_starts = 0;
    double strong_branch_seconds = 0.0;
    /// Selections made with the probing budget spent (#915).
    Int strong_branch_over_budget = 0;
    /// Selections whose probes, or the propagation before them, closed a side,
    /// or that took a column which beats the one the pseudocosts would have
    /// taken.
    Int strong_branch_paid = 0;
    Int pseudocost_uses = 0;
    Int pseudocost_hits = 0;
    /// Pseudocost samples recorded from strong-branch probes.
    Int pseudocost_updates_strong = 0;
    /// Pseudocost samples recorded from solved child nodes in the tree.
    Int pseudocost_updates_tree = 0;
    /// Child nodes whose LP ended infeasible, cut off or without an optimum,
    /// so gave no gain to record.
    Int pseudocost_tree_skipped = 0;
    /// Column chosen for the first ordinary root split, in working columns.
    Index root_branch_variable = -1;
    TreeBranchLookaheadStats tree_lookahead{};

    BranchingTelemetry& operator+=(const BranchingTelemetry& other) {
        selections += other.selections;
        strong_branch_calls += other.strong_branch_calls;
        strong_branch_probes += other.strong_branch_probes;
        strong_branch_probe_iters += other.strong_branch_probe_iters;
        strong_branch_probe_work_units += other.strong_branch_probe_work_units;
        strong_branch_unplanned_probes += other.strong_branch_unplanned_probes;
        strong_branch_planned_probes += other.strong_branch_planned_probes;
        strong_branch_cutoffs += other.strong_branch_cutoffs;
        strong_branch_refactors += other.strong_branch_refactors;
        strong_branch_kept_starts += other.strong_branch_kept_starts;
        strong_branch_seconds += other.strong_branch_seconds;
        strong_branch_over_budget += other.strong_branch_over_budget;
        strong_branch_paid += other.strong_branch_paid;
        pseudocost_uses += other.pseudocost_uses;
        pseudocost_hits += other.pseudocost_hits;
        pseudocost_updates_strong += other.pseudocost_updates_strong;
        pseudocost_updates_tree += other.pseudocost_updates_tree;
        pseudocost_tree_skipped += other.pseudocost_tree_skipped;
        tree_lookahead.comparisons += other.tree_lookahead.comparisons;
        tree_lookahead.selection_changes += other.tree_lookahead.selection_changes;
        tree_lookahead.lp_solves += other.tree_lookahead.lp_solves;
        tree_lookahead.lp_iterations += other.tree_lookahead.lp_iterations;
        tree_lookahead.lp_work_units += other.tree_lookahead.lp_work_units;
        return *this;
    }
};

/// One directional observation from a strong-branch probe.
struct StrongBranchPseudocostSample {
    Index variable = -1;
    bool up_direction = false;
    Real gain_per_unit = 0.0;
    /// BranchScoreMode::Hybrid: the probe closed its side, which counts as a
    /// cutoff and has no gain.
    bool cutoff = false;
    /// BranchScoreMode::Hybrid with setProbeEveryUnreliable(), and Hybrid or
    /// Product with setProbeRivals(): the probe stopped at its iteration limit,
    /// which counts toward reliability and has no gain.
    bool limited = false;
};

/// What a child node showed about its branching besides its LP's gain, for
/// BranchScoreMode::Hybrid (#913).
struct BranchOutcomeSample {
    Index variable = -1;
    bool up_direction = false;
    /// The child was closed before its LP.
    bool cutoff = false;
    /// Bound changes of the child's first propagation pass, if it had one.
    std::optional<Int> inferences{};
};

/// What a solved child node's LP says about the branching that created it:
/// the branching decision, the parent's LP value of the variable and LP
/// objective, and the child's LP outcome (#199).
struct TreePseudocostSample {
    BranchDecision branch;
    Real branch_value = 0.0;
    Real parent_objective = -kInf;
    Status status = Status::Error;
    Real objective = 0.0;
    /// The child's LP reached the incumbent's objective, so the node is cut
    /// off; its gain is bounded by the cutoff, not measured by the branching.
    bool cutoff = false;

    [[nodiscard]] std::optional<Real> gainPerUnit() const;

    [[nodiscard]] static TreePseudocostSample fromChild(const BnbNode& child, Status status,
                                                        Real objective, bool cutoff = false) {
        return {child.branch, child.branch_value, child.parent_objective,
                status,       objective,          cutoff};
    }
};

/// How a branching candidate's two directional gains make one score. Hybrid
/// follows HiGHS's HighsPseudocost::getScore as a whole (#913): the product of
/// the gains over the squared average cost, then, with small weights, the
/// conflict, cutoff and inference histories. In it a side with no sample takes
/// the average cost, a closed side is a cutoff and not a cost, and the score
/// alone ranks the candidates to probe.
enum class BranchScoreMode { LargerGain, Balanced, Product, Hybrid };

/// What a strong-branching probe starts from (#890): the node's basis alone,
/// factorized anew, its pricing weights as setBasis() leaves them (reset, unless
/// the LP is at that basis already); the node's factors
/// too, the updates of the probe before it rolled back, with unit weights; or
/// its pricing weights as well.
enum class ProbeStart { Basis, Factors, FactorsAndWeights };

class ReliabilityBranching {
public:
    static constexpr Int kDefaultStrongBranchProbeBudget = 8;

    ReliabilityBranching() = default;

    void reset(Index num_cols);
    void setScoreMode(BranchScoreMode mode) { score_mode_ = mode; }
    [[nodiscard]] BranchScoreMode scoreMode() const { return score_mode_; }
    void setBalancedScore(bool enabled) {
        setScoreMode(enabled ? BranchScoreMode::Balanced : BranchScoreMode::LargerGain);
    }
    void setReliabilityThreshold(Int t) { reliability_threshold_ = std::max<Int>(1, t); }
    [[nodiscard]] Int reliabilityThreshold() const { return reliability_threshold_; }
    void setStrongBranchMaxCandidates(Int c) {
        strong_branch_max_candidates_ = std::max<Int>(1, c);
    }
    /// Directional probes per strong-branch call. A pair is the smallest
    /// useful budget; below 2 no probe runs, which disables strong branching.
    void setStrongBranchProbeBudget(Int b) { strong_branch_probe_budget_ = std::max<Int>(0, b); }
    [[nodiscard]] Int strongBranchProbeBudget() const { return strong_branch_probe_budget_; }
    /// Threads for one strong-branch pass's probes (#798). 0, the default,
    /// probes serially on the node's LP. From 1 up, a pass plans its fresh
    /// probes, runs each on a copy of the node's LP taken before probing,
    /// across up to this many threads, and consumes the outcomes in
    /// candidate order, so the selection and the recorded samples do not
    /// depend on the count. Without TBB the planned probes run on this thread.
    void setStrongBranchProbeThreads(Int threads) {
        strong_branch_probe_threads_ = std::max<Int>(0, threads);
    }
    [[nodiscard]] Int strongBranchProbeThreads() const { return strong_branch_probe_threads_; }
    void setProbeStart(ProbeStart start) { probe_start_ = start; }
    /// Bound all probing by a share of the search's LP iterations, as HiGHS
    /// does (#915). Off by default. The budget is (100,000 + S / 2) / 4, where
    /// S is the search's iterations outside probes and heuristics. Past half of
    /// it the samples that make a column reliable fall linearly from the
    /// threshold to 1; past all of it they are 0, so only a forced selection
    /// probes. HiGHS drops the division by 4 after its third restart; here it
    /// always applies, and each root restart counts anew.
    void setStrongBranchLpBudgetEnabled(bool enabled) { strong_branch_lp_budget_ = enabled; }
    [[nodiscard]] bool strongBranchLpBudgetEnabled() const { return strong_branch_lp_budget_; }
    /// The LP iterations so far: the search's, without probes and heuristics,
    /// and the probes'. Not while another thread selects.
    void setSpentLpIterations(std::int64_t search, std::int64_t probes) {
        spent_search_iterations_ = search;
        spent_probe_iterations_ = probes;
    }
    /// The counts set above, and the probe iterations they allow.
    [[nodiscard]] std::int64_t spentSearchIterations() const { return spent_search_iterations_; }
    [[nodiscard]] std::int64_t spentProbeIterations() const { return spent_probe_iterations_; }
    [[nodiscard]] std::int64_t strongBranchLpBudget() const {
        if (budget_by_yield_) {
            return 25'000 + (spent_search_iterations_ >> budget_halvings_);
        }
        return (100'000 + spent_search_iterations_ / 2) / 4;
    }
    /// Let the budget's share of the search's LP iterations, 1/8 without this,
    /// follow what the probes yield. After every kYieldPeriod probe iterations
    /// it doubles, up to 1, if at least half of the selections that probed
    /// since then paid (BranchingTelemetry::strong_branch_paid), and halves,
    /// down to 1/32, if fewer did. Off by default, and without effect unless
    /// the LP budget is on.
    void setBudgetByYield(bool enabled) { budget_by_yield_ = enabled; }
    [[nodiscard]] bool budgetByYield() const {
        return budget_by_yield_ && strong_branch_lp_budget_;
    }
    /// The share is 1 / budgetShareDivisor().
    [[nodiscard]] Int budgetShareDivisor() const { return Int{1} << budget_halvings_; }
    /// Take that step if one is due, after setSpentLpIterations(). @p solve
    /// counts from the start of the solve. Not while another thread selects.
    void stepBudgetShare(const BranchingTelemetry& solve);
    static constexpr std::int64_t kYieldPeriod = 5'000;
    /// The samples per side that make a column reliable, once the probes of a
    /// selection under way have added these iterations to the spent ones.
    [[nodiscard]] Int probeReliability(std::int64_t pending_iterations = 0) const;
    /// Probe until the best-scored column is reliable, not only where none is
    /// (#920). Off by default, and without effect unless the LP budget above is
    /// on, as it adds probes. The best-scored column that is neither reliable
    /// nor probed at this node is probed next, until a reliable or probed one
    /// scores at least as high, or the probe budget of the call is spent; the
    /// best of those is the choice. Spending the LP budget on the way makes
    /// every column reliable. Unlike HiGHS, an unprobed column keeps its
    /// predicted score. A forced selection probes as without it.
    void setProbeUntilBestReliable(bool enabled) { probe_until_best_reliable_ = enabled; }
    [[nodiscard]] bool probeUntilBestReliable() const { return probe_until_best_reliable_; }
    [[nodiscard]] bool probesUntilBestReliable() const {
        return (probe_until_best_reliable_ || probe_every_unreliable_ || probe_rivals_) &&
               strong_branch_lp_budget_;
    }
    /// Probe every column that is not reliable, the best-scored one first, also
    /// those that score below a reliable or probed one (#945). It includes
    /// setProbeUntilBestReliable(), and like it needs the LP budget, which then
    /// caps the probing together with kEveryProbeBudget and
    /// kEveryMaxCandidates. In Hybrid mode a probe that stops at its iteration
    /// limit then counts toward its column's reliability, without a cost
    /// sample: otherwise a column whose probes all stop there would be probed
    /// at every node.
    void setProbeEveryUnreliable(bool enabled) { probe_every_unreliable_ = enabled; }
    [[nodiscard]] bool probesEveryUnreliable() const {
        return (probe_every_unreliable_ || probe_rivals_) && strong_branch_lp_budget_;
    }
    /// Choose the columns to probe by the spread of their cost samples, not by
    /// their count: every column whose gain a t-test at 10 % puts below that of
    /// the best-scored one on neither side. The others are reliable. A column
    /// with fewer than two samples on a side cannot be tested and goes by its
    /// count, as without this setting, and so do all while the best-scored one
    /// has no sample on a side. When the best-scored column has no rival, it is
    /// branched on without a probe. Off by default. It probes as
    /// setProbeEveryUnreliable() does, within the same limits, and like it needs
    /// the LP budget. A probe that stops at its iteration limit counts toward
    /// its column's reliability in Product mode too.
    // Hendel, "Enhancing MIP branching decisions by using the sample variance
    // of pseudo costs", CPAIOR 2015, Definition 5 (#1140).
    void setProbeRivals(bool enabled) { probe_rivals_ = enabled; }
    [[nodiscard]] bool probesRivals() const { return probe_rivals_ && strong_branch_lp_budget_; }
    /// The least probe budget of a call, unless it is below 2, and the most
    /// candidates of a call when every unreliable column is probed.
    static constexpr Int kEveryProbeBudget = 200;
    static constexpr Int kEveryMaxCandidates = 1000;
    void setStrongBranchIterLimit(Int iters) {
        strong_branch_iter_limit_ = std::max<Int>(1, iters);
    }
    void setPseudocostFallback(Real fallback) {
        pseudocost_fallback_ = std::max<Real>(1e-8, fallback);
    }
    void setSymmetryManager(const SymmetryManager* manager) { symmetry_manager_ = manager; }
    /// Continuous columns, sorted, that equations over integer columns make
    /// whole, to be candidates beside the integer ones. reset() clears them.
    /// They are scored as integer columns are, and lose a tie to one. A
    /// selection takes none unless an integer column is fractional: without
    /// one the point is integral, whatever these columns' values.
    void setImpliedIntegers(std::span<const Index> cols) {
        implied_integers_.assign(cols.begin(), cols.end());
    }
    /// How far from a whole number such a column's value has to be. A solution
    /// holds the column to within 1e-5 of one, so both children exclude the LP
    /// point by far more than that.
    static constexpr Real kImpliedMinDistance = 1e-4;
    /// Whether column @p var is one of them and may be branched on at @p value:
    /// that is far enough from a whole number, and either child has a whole
    /// number within these bounds, which need not be whole themselves.
    [[nodiscard]] bool canBranchOnImplied(Index var, Real value, Real lower, Real upper) const;

    /// Whether both sides have enough observations to go without a probe: cost
    /// samples, and in Hybrid mode the probes that closed the side, which the
    /// other modes sample as a cost, and those setProbeEveryUnreliable() and
    /// setProbeRivals() count. HiGHS counts cost samples alone, but also ends strong branching
    /// by its share of the LP iterations.
    [[nodiscard]] bool isReliable(Index var) const;
    [[nodiscard]] Real upPseudoCost(Index var) const;
    [[nodiscard]] Real downPseudoCost(Index var) const;
    [[nodiscard]] Int upReliability(Index var) const;
    [[nodiscard]] Int downReliability(Index var) const;

    void updatePseudoCost(Index var, bool up_direction, Real gain_per_unit);

    /// The mean of all cost samples, or the pseudocost fallback before the
    /// first one: any positive cost ranks the unsampled columns alike.
    [[nodiscard]] Real averagePseudoCost() const {
        return average_cost_.meanOr(pseudocost_fallback_);
    }
    /// The cost a node estimate takes for one side. In Hybrid mode a side below
    /// the reliability threshold is blended toward the average cost.
    [[nodiscard]] Real estimateCost(Index var, bool up_direction) const;

    /// The histories that only Hybrid mode's score reads.
    void addCutoff(Index var, bool up_direction);
    void addInferences(Index var, bool up_direction, Int inferences);
    void recordOutcome(const BranchOutcomeSample& sample);
    /// Open one learned conflict, whose bounds then weigh more than those of
    /// the conflicts before it; addConflictBound() adds each of its bounds.
    void beginConflict();
    void addConflictBound(Index var, bool is_upper);
    [[nodiscard]] Int cutoffs(Index var, bool up_direction) const;
    /// The mean bound changes of a side's children, empty before the first one.
    [[nodiscard]] std::optional<Real> meanInferences(Index var, bool up_direction) const;
    /// A side's conflict score, a bound of the latest conflict counting 1.
    [[nodiscard]] Real conflictScore(Index var, bool up_direction) const;

    /// Hybrid mode's score of a candidate with these two gains.
    [[nodiscard]] Real hybridScore(Index var, Real down_gain, Real up_gain) const {
        return hybridScore(var, down_gain, up_gain, averagePseudoCost());
    }

    /// Record a probe's sample: a cost, or a cutoff.
    void recordProbe(const StrongBranchPseudocostSample& sample);

    /// Record the pseudocost sample a solved child node yields: the gain of
    /// its LP objective over the parent's, per unit of branching distance.
    /// Only an optimal child LP that is not cut off carries a gain; an
    /// infeasible or cut-off child, or one whose LP stopped early, is counted
    /// as skipped and records nothing. Hybrid mode differs in two ways, as
    /// HiGHS does: an infeasible or stopped LP is a cutoff, and an optimal one
    /// past the cutoff still carries its gain.
    /// Returns true when a cost sample was recorded.
    bool updateFromChild(const TreePseudocostSample& sample, BranchingTelemetry& telemetry);

    BranchingSelection select(DualSimplexSolver& lp, const LpProblem& problem,
                              std::span<const Real> primal_values, std::span<const Real> col_lower,
                              std::span<const Real> col_upper, Real node_objective,
                              bool force_strong_branch, BranchingTelemetry& telemetry);

    /// Nonnegative conflict activity in model column order biases pseudocost
    /// ranking. An empty span disables the bias. Gain observations are unweighted.
    BranchingSelection selectWithConflictActivity(DualSimplexSolver& lp, const LpProblem& problem,
                                                  std::span<const Real> primal_values,
                                                  std::span<const Real> col_lower,
                                                  std::span<const Real> col_upper,
                                                  Real node_objective, bool force_strong_branch,
                                                  BranchingTelemetry& telemetry,
                                                  std::span<const Real> conflict_activity);

    /// Optionally observe pseudocost selection with the same conflict activity scoring.
    BranchingSelection selectWithInferenceCoverage(
        DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
        std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
        bool force_strong_branch, BranchingTelemetry& telemetry,
        std::span<const Real> conflict_activity, const BranchInferenceCoverage* coverage);

    BranchingSelection selectWithHistories(DualSimplexSolver& lp, const LpProblem& problem,
                                           std::span<const Real> primal_values,
                                           std::span<const Real> col_lower,
                                           std::span<const Real> col_upper, Real node_objective,
                                           bool force_strong_branch, BranchingTelemetry& telemetry,
                                           std::span<const Real> conflict_activity,
                                           BranchSelectionHistories histories);

    /// With `refutes`, the selection stops at the first side that this check or
    /// a probe's LP refutes, and names it in the result (#921). Both sides of a
    /// column are checked before either is solved; planned probes are all
    /// checked before any is, so the result does not depend on the threads. A
    /// side whose refutation leaves the column's bounds as they are does not
    /// count.
    BranchingSelection selectWithBranchTrace(
        DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
        std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
        bool force_strong_branch, BranchingTelemetry& telemetry,
        std::span<const Real> conflict_activity, BranchSelectionHistories histories,
        BranchSelectionTrace* trace, const BranchSideCheck* refutes = nullptr);

    /// Read the batch's pseudocosts and collect this node's probe observations
    /// for ordered application after every node in the batch has finished.
    /// A negative probe_threads takes the rule's own count
    /// (setStrongBranchProbeThreads); from 0 up it applies to this call only,
    /// so batch tasks sharing one rule can probe with different counts (#799).
    /// The probe iterations in `telemetry`, which an earlier round of the node
    /// spent (#921), count against the LP budget as the rule's own do.
    BranchingSelection selectDeferred(DualSimplexSolver& lp, const LpProblem& problem,
                                      std::span<const Real> primal_values,
                                      std::span<const Real> col_lower,
                                      std::span<const Real> col_upper, Real node_objective,
                                      Int probe_budget, BranchingTelemetry& telemetry,
                                      std::vector<StrongBranchPseudocostSample>& samples,
                                      Int probe_threads = -1,
                                      const BranchSideCheck* refutes = nullptr) const;

private:
    template <typename RecordProbe>
    BranchingSelection selectWithProbeSink(
        DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
        std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
        bool force_strong_branch, Int probe_budget, Int probe_threads,
        std::int64_t uncounted_probe_iterations, BranchingTelemetry& telemetry,
        std::span<const Real> conflict_activity, BranchSelectionHistories histories,
        BranchSelectionTrace* trace, const BranchSideCheck* refutes,
        RecordProbe record_probe) const;

    struct PseudoCost {
        Real up = 0.0;
        Real down = 0.0;
        Int up_count = 0;
        Int down_count = 0;
        // The sums of squared deviations from the means, for probesRivals().
        Real up_squares = 0.0;
        Real down_squares = 0.0;
    };

    struct RunningMean {
        Real mean = 0.0;
        std::int64_t count = 0;

        void add(Real value) {
            ++count;
            mean += (value - mean) / static_cast<Real>(count);
        }
        [[nodiscard]] Real meanOr(Real fallback) const { return count > 0 ? mean : fallback; }
    };

    // One side of a column, as Hybrid mode's score reads it.
    struct SideHistory {
        Int cutoffs = 0;
        Int probe_cutoffs = 0;  // Those of cutoffs that a probe found.
        Int limited_probes = 0;
        RunningMean inferences;
        Real conflict = 0.0;  // In units of conflict_weight_.
    };
    struct ColumnHistory {
        SideHistory down;
        SideHistory up;
    };

    [[nodiscard]] bool isReliable(Index var, Int needed) const;
    [[nodiscard]] SideHistory& side(Index var, bool up_direction) {
        auto& history = histories_[var];
        return up_direction ? history.up : history.down;
    }
    [[nodiscard]] Real hybridScore(Index var, Real down_gain, Real up_gain,
                                   Real average_cost) const;

    // Scalar modes keep their ordinary Real score. Product scores keep
    // a normalized mantissa and exponent, even outside the range of Real.
    struct RankScore {
        static constexpr Int kScalarExponent = std::numeric_limits<Int>::max();
        static constexpr Int kZeroProductExponent = std::numeric_limits<Int>::min();
        Real mantissa = 0.0;
        Int exponent = kScalarExponent;

        std::partial_ordering operator<=>(const RankScore& other) const;
        bool operator==(const RankScore& other) const = default;
        [[nodiscard]] bool isFinite() const { return std::isfinite(mantissa); }
        [[nodiscard]] std::optional<Real> traceValue() const;
        [[nodiscard]] RankScore weightedBy(Real factor) const;
        [[nodiscard]] Real log1p() const;
        [[nodiscard]] Real gapFrom(RankScore winner) const;
    };

    struct Candidate {
        Index var = -1;
        Real value = 0.0;
        Real down_dist = 0.0;
        Real up_dist = 0.0;
        Real down_gain = 0.0;
        Real up_gain = 0.0;
        RankScore objective_score;
        RankScore pseudo_score;
        Real prefilter_score = 0.0;
        bool reliable = false;
        bool implied = false;  // One of implied_integers_.
        // With probesRivals(): whether it may beat the best-scored column.
        // Empty for one that cannot be tested.
        std::optional<bool> rival{};

        [[nodiscard]] bool winsHistoryTie(const Candidate& other, bool objective_only) const {
            const auto score = objective_only ? objective_score : pseudo_score;
            const auto other_score = objective_only ? other.objective_score : other.pseudo_score;
            return score > other_score || (score == other_score && precedes(other));
        }
        // The order of two with the same score.
        [[nodiscard]] bool precedes(const Candidate& other) const {
            return implied != other.implied ? !implied : var < other.var;
        }
    };

    [[nodiscard]] bool isReliable(const Candidate& candidate, Int needed) const;
    // Whether the samples show the gain of @p other to be below that of @p best
    // on neither side.
    [[nodiscard]] bool mayBeat(const Candidate& best, const Candidate& other) const;
    // Set Candidate::rival of all of them.
    void markRivals(std::span<Candidate> candidates, Int needed) const;

    static void compareInference(const BranchInferenceCoverage& coverage,
                                 std::span<const Candidate> candidates, RankScore winner_score,
                                 BranchingSelection& selection, BranchSelectionTrace* trace);
    static Index compareCutoffs(const BranchCutoffComparison& comparison,
                                std::span<const Candidate> candidates, RankScore winner_score,
                                const BranchingSelection& selection, BranchSelectionTrace* trace);

    [[nodiscard]] bool inRange(Index var) const {
        return var >= 0 && var < static_cast<Index>(pseudocosts_.size());
    }

    [[nodiscard]] Real safeUpCost(Index var) const;
    [[nodiscard]] Real safeDownCost(Index var) const;
    [[nodiscard]] static RankScore directionalScore(BranchScoreMode mode, Real down_gain,
                                                    Real up_gain);

    const SymmetryManager* symmetry_manager_ = nullptr;
    [[nodiscard]] bool isCanonicalCandidate(Index var, std::span<const Real> primal_values) const {
        if (symmetry_manager_ == nullptr) {
            return true;
        }
        const Index canon = symmetry_manager_->canonical(var);
        if (canon == var) {
            return true;
        }
        return isIntegral(primal_values[canon]);
    }

    std::vector<Index> implied_integers_;
    std::vector<PseudoCost> pseudocosts_;
    std::vector<ColumnHistory> histories_;
    RunningMean average_cost_;
    RunningMean average_inferences_;
    std::int64_t total_cutoffs_ = 0;
    Real total_conflict_ = 0.0;
    Real conflict_weight_ = 1.0;
    Int reliability_threshold_ = 4;
    Int strong_branch_max_candidates_ = 8;
    Int strong_branch_probe_budget_ = kDefaultStrongBranchProbeBudget;  // Directional probes.
    Int strong_branch_probe_threads_ = 0;  // 0: serial probes on the node's LP.
    Int strong_branch_iter_limit_ = 60;
    ProbeStart probe_start_ = ProbeStart::Factors;
    bool strong_branch_lp_budget_ = false;
    bool probe_until_best_reliable_ = false;
    bool probe_every_unreliable_ = false;
    bool probe_rivals_ = false;
    bool budget_by_yield_ = false;
    // The budget's share of the search's iterations is 2 to the minus this.
    Int budget_halvings_ = 3;
    // The counts at the last step of the share.
    std::int64_t yield_iterations_ = 0;
    Int yield_probed_ = 0;
    Int yield_paid_ = 0;
    std::int64_t spent_search_iterations_ = 0;
    std::int64_t spent_probe_iterations_ = 0;
    Real pseudocost_fallback_ = 1.0;
    BranchScoreMode score_mode_ = BranchScoreMode::LargerGain;
    static constexpr Real kStrongInfeasibleGain = 1e4;
};

/// Pseudocost-based node estimate for a solved node.
///
///   estimate = lp_bound + sum_{j fractional} min(f_j * down_j, (1 - f_j) * up_j)
///
/// where f_j is the fractional part of x_j, and down_j / up_j are the rule's
/// per-unit pseudocosts. Directions with no observations fall back to the
/// rule's pseudocost fallback (see ReliabilityBranching::setPseudocostFallback),
/// so the estimate is always finite when lp_bound is finite. A non-finite
/// lp_bound is returned unchanged.
[[nodiscard]] Real pseudocostNodeEstimate(const ReliabilityBranching& rule,
                                          const LpProblem& problem,
                                          std::span<const Real> primal_values, Real lp_bound);

/// The list for a node's children to start from (BnbNode::inherited_bounds): the node's own list
/// `parent` and, linked to it, the bounds of integer columns that lower/upper hold tighter than
/// entry_lower/entry_upper, the bounds the node had with `parent` applied. `parent` itself if there
/// are none, so null without one. Integer bounds are rounded, so they pass no error down the tree;
/// continuous ones are left out.
std::shared_ptr<const InheritedBounds> boundsForChildren(
    const LpProblem& problem, std::shared_ptr<const InheritedBounds> parent,
    std::span<const Real> entry_lower, std::span<const Real> entry_upper,
    std::span<const Real> lower, std::span<const Real> upper, Real cutoff);

/// Create two child nodes by branching on variable branch_var with value branch_val.
/// Left child: x_j <= floor(branch_val), right child: x_j >= ceil(branch_val).
std::pair<BnbNode, BnbNode> createChildren(BnbNode parent, Index branch_var, Real branch_val);

/// Split a violated SOS2 at an interior position. Both sides keep that position.
std::vector<BnbNode> createSos2Children(BnbNode parent, std::span<const Index> members,
                                        std::size_t split, std::span<const Real> lower,
                                        std::span<const Real> upper);

/// Create the two support branches, recording both bounds for each excluded member.
std::vector<BnbNode> createSosChildren(BnbNode parent, std::span<const Index> left_excluded,
                                       std::span<const Index> right_excluded,
                                       std::span<const Real> lower, std::span<const Real> upper);

}  // namespace mipx
