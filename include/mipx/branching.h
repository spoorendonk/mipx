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
#include <limits>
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

struct BranchingSelection {
    Index variable = -1;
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

enum class BranchScoreMode { LargerGain, Balanced, Product };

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
    void setBalancedScore(bool enabled) {
        setScoreMode(enabled ? BranchScoreMode::Balanced : BranchScoreMode::LargerGain);
    }
    void setReliabilityThreshold(Int t) { reliability_threshold_ = std::max<Int>(1, t); }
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
    void setStrongBranchIterLimit(Int iters) {
        strong_branch_iter_limit_ = std::max<Int>(1, iters);
    }
    void setPseudocostFallback(Real fallback) {
        pseudocost_fallback_ = std::max<Real>(1e-8, fallback);
    }
    void setSymmetryManager(const SymmetryManager* manager) { symmetry_manager_ = manager; }

    [[nodiscard]] bool isReliable(Index var) const;
    [[nodiscard]] Real upPseudoCost(Index var) const;
    [[nodiscard]] Real downPseudoCost(Index var) const;
    [[nodiscard]] Int upReliability(Index var) const;
    [[nodiscard]] Int downReliability(Index var) const;

    void updatePseudoCost(Index var, bool up_direction, Real gain_per_unit);

    /// Record the pseudocost sample a solved child node yields: the gain of
    /// its LP objective over the parent's, per unit of branching distance.
    /// Only an optimal child LP that is not cut off carries a gain; an
    /// infeasible or cut-off child, or one whose LP stopped early, is counted
    /// as skipped and records nothing.
    /// Returns true when a sample was recorded.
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

    BranchingSelection selectWithBranchTrace(
        DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
        std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
        bool force_strong_branch, BranchingTelemetry& telemetry,
        std::span<const Real> conflict_activity, BranchSelectionHistories histories,
        BranchSelectionTrace* trace);

    /// Read the batch's pseudocosts and collect this node's probe observations
    /// for ordered application after every node in the batch has finished.
    /// A negative probe_threads takes the rule's own count
    /// (setStrongBranchProbeThreads); from 0 up it applies to this call only,
    /// so batch tasks sharing one rule can probe with different counts (#799).
    BranchingSelection selectDeferred(DualSimplexSolver& lp, const LpProblem& problem,
                                      std::span<const Real> primal_values,
                                      std::span<const Real> col_lower,
                                      std::span<const Real> col_upper, Real node_objective,
                                      Int probe_budget, BranchingTelemetry& telemetry,
                                      std::vector<StrongBranchPseudocostSample>& samples,
                                      Int probe_threads = -1) const;

private:
    template <typename RecordProbe>
    BranchingSelection selectWithProbeSink(
        DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
        std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
        bool force_strong_branch, Int probe_budget, Int probe_threads,
        BranchingTelemetry& telemetry, std::span<const Real> conflict_activity,
        BranchSelectionHistories histories, BranchSelectionTrace* trace,
        RecordProbe record_probe) const;

    struct PseudoCost {
        Real up = 0.0;
        Real down = 0.0;
        Int up_count = 0;
        Int down_count = 0;
    };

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

        [[nodiscard]] bool winsHistoryTie(const Candidate& other, bool objective_only) const {
            const auto score = objective_only ? objective_score : pseudo_score;
            const auto other_score = objective_only ? other.objective_score : other.pseudo_score;
            return score > other_score || (score == other_score && var < other.var);
        }
    };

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

    std::vector<PseudoCost> pseudocosts_;
    Int reliability_threshold_ = 4;
    Int strong_branch_max_candidates_ = 8;
    Int strong_branch_probe_budget_ = kDefaultStrongBranchProbeBudget;  // Directional probes.
    Int strong_branch_probe_threads_ = 0;  // 0: serial probes on the node's LP.
    Int strong_branch_iter_limit_ = 60;
    ProbeStart probe_start_ = ProbeStart::Factors;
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
