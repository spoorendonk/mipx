#include "mipx/branching.h"
#include "mipx/deadline.h"
#include "mipx/solve_clock.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#ifdef MIPX_HAS_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#endif

// One selection of ReliabilityBranching: the candidates and their shortlist,
// one or two passes of strong branching over it, and the prediction where no
// probe decides.

namespace mipx {

namespace {

struct ChildSplit {
    Index col;
    Real value;
    Real lower;
    Real upper;
    std::vector<BasisStatus> basis;
};

std::optional<ChildSplit> firstChildSplit(const DualSimplexSolver& lp, const LpProblem& problem,
                                          std::span<const Real> lower, std::span<const Real> upper,
                                          Index first_col, Real first_lower, Real first_upper) {
    const auto point = lp.getPrimalValues();
    for (Index col = 0; col < problem.num_cols; ++col) {
        const Real lb = col == first_col ? first_lower : lower[col];
        const Real ub = col == first_col ? first_upper : upper[col];
        const Real value = point[col];
        if (problem.col_type[col] != VarType::Continuous && ub - lb > 1e-12 &&
            std::isfinite(value) && !isIntegral(value)) {
            return ChildSplit{col, value, lb, ub, lp.getBasis()};
        }
    }
    return std::nullopt;
}

}  // namespace

// Lives for one call of selectWithBranchTrace() or selectDeferred(). `rule` is
// the branching rule, which the tree's threads may read at the same time: a run
// writes to it only through record_probe, which selectDeferred() points at the
// caller's list instead.
// The arguments come first, then what the phases share, under the phase that
// sets it.
struct ReliabilityBranching::SelectRun {
    // ---- The call's arguments ----
    const ReliabilityBranching& rule;
    DualSimplexSolver& lp;
    const LpProblem& problem;
    const std::span<const Real> primal_values;
    const std::span<const Real> col_lower;
    const std::span<const Real> col_upper;
    const Real node_objective;
    const bool force_strong_branch;
    const Int given_probe_budget;
    const Int probe_threads;
    const std::int64_t uncounted_probe_iterations;
    BranchingTelemetry& telemetry;
    const std::span<const Real> conflict_activity;
    const BranchSelectionHistories histories;
    BranchSelectionTrace* const trace;
    const BranchSideCheck* const refutes;
    const std::function<void(const StrongBranchPseudocostSample&)> record_probe;

    SelectRun(const ReliabilityBranching& branching, DualSimplexSolver& node_lp,
              const LpProblem& model, std::span<const Real> point, std::span<const Real> lower,
              std::span<const Real> upper, Real objective, bool force_probes, Int budget,
              Int threads, std::int64_t uncounted_iterations, BranchingTelemetry& counts,
              std::span<const Real> activity, const BranchSelectionHistories& observed,
              BranchSelectionTrace* trace_out, const BranchSideCheck* side_check,
              std::function<void(const StrongBranchPseudocostSample&)> sink)
        : rule(branching),
          lp(node_lp),
          problem(model),
          primal_values(point),
          col_lower(lower),
          col_upper(upper),
          node_objective(objective),
          force_strong_branch(force_probes),
          given_probe_budget(budget),
          probe_threads(threads),
          uncounted_probe_iterations(uncounted_iterations),
          telemetry(counts),
          conflict_activity(activity),
          histories(observed),
          trace(trace_out),
          refutes(side_check),
          record_probe(std::move(sink)) {}
    SelectRun(const SelectRun&) = delete;
    SelectRun& operator=(const SelectRun&) = delete;

    BranchingSelection run();

    // ---- The phases, in order ----
    // False without a fractional column.
    bool collectCandidates();
    // Strong branching. The column it chose, or -1.
    Index probe();
    void predict();

    // ---- What holds from the start ----
    BranchingSelection selection{};
    const bool every = rule.probesEveryUnreliable() && !force_strong_branch;
    const bool rivals = rule.probesRivals() && !force_strong_branch && given_probe_budget >= 2;
    const Int probe_budget = every && given_probe_budget >= 2
                                 ? std::max(given_probe_budget, kEveryProbeBudget)
                                 : given_probe_budget;
    const Int max_candidates = every ? kEveryMaxCandidates : rule.strong_branch_max_candidates_;
    const Int needed_at_start = rule.probeReliability(uncounted_probe_iterations);
    const bool hybrid = rule.score_mode_ == BranchScoreMode::Hybrid;
    const bool score_conflicts =
        !hybrid && conflict_activity.size() == static_cast<std::size_t>(problem.num_cols);
    const bool until_best = rule.probesUntilBestReliable() && !force_strong_branch;

    // ---- collectCandidates() ----
    std::vector<Candidate> candidates{};
    void addCandidate(Index j, bool implied);
    // LargerGain in place of Product where a gain is not finite; probe() may
    // find that out later.
    BranchScoreMode mode = rule.score_mode_;

    // ---- run(), and probe() before its second pass ----
    // The first of the candidates, which it sorts.
    std::span<const Candidate> shortlist{};
    [[nodiscard]] std::span<const Candidate> makeShortlist();
    [[nodiscard]] Real conflictWeight(Index variable) const;
    // Of the shortlist, or null. A pass with until_best sets it again.
    const Candidate* best_reliable = nullptr;
    [[nodiscard]] const Candidate* bestReliable() const;

    // ---- probe(): what its passes share ----
    bool may_retry = false;
    struct ProbeOutcome {
        LpResult result;
        std::optional<ChildSplit> split{};
    };
    struct CachedProbe {
        Index variable;
        bool up;
        ProbeOutcome outcome;
    };
    struct ProbePass;
    std::vector<CachedProbe> cached_probes{};
    std::vector<StrongBranchPseudocostSample> pending_samples{};
    Int fresh_probes_remaining = probe_budget;
    Int lookahead_remaining = histories.tree_lookahead_probe_cap;
    const bool lookahead = lookahead_remaining > 0 && !force_strong_branch;
    Int distinct_probed = 0;
    std::int64_t selection_probe_iterations = uncounted_probe_iterations;
    bool started_probing = false;
    // The node's basis with its factors (#890), for the probes of both passes.
    std::optional<DualSimplexSolver::KeptBasis> kept_basis{};
    const bool keep_weights = rule.probe_start_ == ProbeStart::FactorsAndWeights;
    void countProbeStart(const DualSimplexSolver& probe_lp) const;
    // The best score of the columns compared, and the best without its conflict
    // term, to count how often that term decides (telemetry only).
    struct {
        Int columns = 0;
        Real best = -kInf;
        Real winner_without = -kInf;
        Real best_without = -kInf;
        void add(Real score, Real conflict_term) {
            const Real without = score - kConflictTermWeight * conflict_term;
            ++columns;
            best_without = std::max(best_without, without);
            if (score > best) {
                best = score;
                winner_without = without;
            }
        }
    } term_race{};
    void countConflictTerm(Index best_strong);

    // ---- predict() ----
    void recordPrediction(const Candidate& winner, bool reliable) const;
    void observeHistories(RankScore winner_score);
    void diversify(const Candidate& winner);
};

// One pass of strong branching over the shortlist of `s`. A second one, by
// another score, takes over the probes of the first.
struct ReliabilityBranching::SelectRun::ProbePass {
    SelectRun& s;

    // The column to branch on, -1 where the predictions decide, or nothing where
    // a product is not finite.
    std::optional<Index> run();

    // ---- The phases, in order ----
    // Solves all of the pass's fresh probes ahead, on copies of the LP.
    void planPass();
    // Sets the pairs, or the side that is refuted.
    void probeCandidates(const Candidate* next);
    void rankPairs();
    // Compares the two best pairs by the LPs one level deeper.
    void lookAhead();

    // ---- What holds from the start ----
    const bool planned_probing = s.probe_threads > 0;
    const bool replay = s.may_retry && s.mode != BranchScoreMode::Product;
    // One stopped at the LP's objective cutoff closes its side as well.
    static bool closesSide(const LpResult& probe) {
        return probe.status == Status::Infeasible || probe.status == Status::ObjectiveCutoff;
    }
    struct ProbedPair {
        Index variable;
        Real value;
        Real down_gain;
        Real up_gain;
        ProbeOutcome down;
        ProbeOutcome up;
    };
    std::vector<ProbedPair> pairs{};
    Real average_cost = s.rule.averagePseudoCost();
    [[nodiscard]] RankScore pairRank(Index variable, Real down_gain, Real up_gain,
                                     Int closed_sides) const;
    [[nodiscard]] RankScore pairScoreOf(const ProbedPair& pair) const;
    void updateAverageCost();

    // ---- The next column to probe ----
    // Probing until the best-scored column is settled (#920). A column is
    // settled by its samples, whose count the LP budget lowers as this
    // selection spends it, or by a probe here, whatever the probe's status:
    // one stopped at its iteration limit may leave no sample.
    std::vector<Index> skipped{};
    void rescore();
    const Candidate* nextUnsettled();
    std::span<const Candidate>::iterator in_order = s.shortlist.begin();
    const Candidate* nextCandidate();

    // ---- run(): the node's basis, which it puts back at the end ----
    std::vector<BasisStatus> saved_basis{};
    Deadline deadline{};

    // ---- The probes ----
    [[nodiscard]] const ProbeOutcome* cachedResult(Index variable, bool up) const;
    // Planned probes (#798), run on copies of the node's LP, and their
    // outcomes: all of this pass's fresh probes, before the loop below, or
    // with until_best one candidate's at a time, inside it.
    struct PlannedProbe {
        Index variable;
        bool up;
        Real lower;
        Real upper;
    };
    std::vector<PlannedProbe> planned{};
    std::vector<ProbeOutcome> planned_outcomes{};
    [[nodiscard]] const ProbeOutcome* plannedResult(Index variable, bool up) const;
    void countFreshProbe(Index variable, bool up, const ProbeOutcome& outcome);
    ProbeOutcome probeDirection(const Candidate& c, bool up, Real lower, Real upper,
                                const ProbeOutcome* cached);
    [[nodiscard]] Real probeGain(const LpResult& probe, Real predicted) const;
    void record(const Candidate& c, bool up, const LpResult& probe, Real gain);
    // One candidate's directions, as the ranking loop and the probe plan
    // both read them, so the plan holds exactly the fresh probes the
    // loop asks for until it stops.
    struct CandidateProbes {
        Real orig_lb;
        Real orig_ub;
        Real down_ub;
        Real up_lb;
        bool solve_down;
        bool solve_up;
        const ProbeOutcome* cached_down;
        const ProbeOutcome* cached_up;
        bool new_candidate;
        bool skip;
    };
    [[nodiscard]] CandidateProbes candidateProbes(const Candidate& c, Int fresh_remaining,
                                                  Int distinct) const;
    Int planProbes(const Candidate& c, const CandidateProbes& p);
    // Whether the bound left by refuting a side is news to the node. An LP
    // value just outside the column's bounds leaves the bound it has, and
    // a node tightened by that would meet the same point again, forever.
    static bool refutingTightens(const CandidateProbes& p, bool up) {
        return up ? p.down_ub < p.orig_ub : p.up_lb > p.orig_lb;
    }
    // Stop at a side that needs no LP to be refuted (#921). It leaves the
    // sample of an infeasible one.
    bool refuteUnsolved(const Candidate& c, const CandidateProbes& p);
    bool refutedByProbe(const Candidate& c, const CandidateProbes& p, bool up,
                        const LpResult& probe);
    void runPlan();

    // ---- rankPairs(); probeCandidates() resets the winner ----
    std::optional<Index> winner = -1;
    std::optional<RankScore> best_score{};
    std::optional<RankScore> competing_score{};
    struct LookaheadPair {
        Index col;
        Real split_value;
        RankScore score;
        std::optional<ChildSplit> down;
        std::optional<ChildSplit> up;
    };
    std::array<std::optional<LookaheadPair>, 2> lookahead_pairs{};
    [[nodiscard]] bool isImplied(Index variable) const;
    void consider(Index variable, RankScore score);
    void rankPair(ProbedPair& pair);

    // ---- lookAhead() ----
    std::optional<Real> grandchildBound(const ChildSplit& split, Real lower, Real upper);
    std::optional<Real> childGain(const LookaheadPair& pair, bool up);
    std::optional<RankScore> pairScore(const LookaheadPair& pair);
};

BranchingSelection ReliabilityBranching::selectWithBranchTrace(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity, BranchSelectionHistories histories,
    BranchSelectionTrace* trace, const BranchSideCheck* refutes) {
    SelectRun selection(
        *this, lp, problem, primal_values, col_lower, col_upper, node_objective,
        force_strong_branch, strong_branch_probe_budget_, strong_branch_probe_threads_, 0,
        telemetry, conflict_activity, histories, trace, refutes,
        [this](const StrongBranchPseudocostSample& sample) { recordProbe(sample); });
    return selection.run();
}

BranchingSelection ReliabilityBranching::selectDeferred(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    Int probe_budget, BranchingTelemetry& telemetry,
    std::vector<StrongBranchPseudocostSample>& samples, Int probe_threads,
    const BranchSideCheck* refutes) const {
    SelectRun selection(
        *this, lp, problem, primal_values, col_lower, col_upper, node_objective, false,
        probe_budget, probe_threads < 0 ? strong_branch_probe_threads_ : probe_threads,
        telemetry.strong_branch_probe_iters, telemetry, {}, {}, nullptr, refutes,
        [&samples](const StrongBranchPseudocostSample& sample) { samples.push_back(sample); });
    return selection.run();
}

BranchingSelection ReliabilityBranching::SelectRun::run() {
    if (trace != nullptr) {
        *trace = {};
    }
    ++telemetry.selections;
    telemetry.strong_branch_over_budget += needed_at_start == 0;
    if (!collectCandidates()) {
        return std::move(selection);
    }
    shortlist = makeShortlist();
    best_reliable = bestReliable();
    if (const Index best_strong = probe(); best_strong >= 0) {
        selection.variable = best_strong;
    } else {
        predict();
    }
    return std::move(selection);
}

void ReliabilityBranching::SelectRun::addCandidate(Index j, bool implied) {
    const Real value = primal_values[j];
    const Real floor_v = std::floor(value);
    const Real ceil_v = std::ceil(value);
    const Real down_dist = std::max<Real>(0.0, value - floor_v);
    const Real up_dist = std::max<Real>(0.0, ceil_v - value);
    if (down_dist <= 1e-8 || up_dist <= 1e-8)
        return;

    Candidate c;
    c.var = j;
    c.implied = implied;
    c.value = value;
    c.down_dist = down_dist;
    c.up_dist = up_dist;
    c.reliable = rule.isReliable(j, needed_at_start);
    c.down_gain = down_dist * rule.safeDownCost(j);
    c.up_gain = up_dist * rule.safeUpCost(j);
    candidates.push_back(c);
}

bool ReliabilityBranching::SelectRun::collectCandidates() {
    candidates.reserve(static_cast<std::size_t>(problem.num_cols));
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] == VarType::Continuous)
            continue;
        if (col_lower[j] >= col_upper[j] - 1e-12)
            continue;
        if (!isIntegral(primal_values[j])) {
            addCandidate(j, false);
        }
    }

    if (candidates.empty())
        return false;
    for (const Index j : rule.implied_integers_) {
        if (rule.canBranchOnImplied(j, primal_values[j], col_lower[j], col_upper[j])) {
            addCandidate(j, true);
        }
    }

    if (histories.dual_degeneracy != nullptr) {
        histories.dual_degeneracy->record(lp.measureDualDegeneracy());
    }

    if (rule.symmetry_manager_ != nullptr) {
        std::vector<Candidate> filtered;
        filtered.reserve(candidates.size());
        for (const auto& c : candidates) {
            if (rule.isCanonicalCandidate(c.var, primal_values)) {
                filtered.push_back(c);
            }
        }
        if (!filtered.empty()) {
            candidates.swap(filtered);
        }
    }

    if (mode == BranchScoreMode::Product && std::ranges::any_of(candidates, [](const Candidate& c) {
            return !std::isfinite(c.down_gain) || !std::isfinite(c.up_gain);
        })) {
        mode = BranchScoreMode::LargerGain;
    }
    return true;
}

// Bound the conflict boost so LP gains remain relevant.
Real ReliabilityBranching::SelectRun::conflictWeight(Index variable) const {
    return 2.0 - 1.0 / (1.0 + std::max<Real>(0.0, conflict_activity[variable]));
}

std::span<const ReliabilityBranching::Candidate> ReliabilityBranching::SelectRun::makeShortlist() {
    for (auto& c : candidates) {
        if (hybrid) {
            c.prefilter_score = rule.hybridScore(c.var, c.down_gain, c.up_gain);
            c.objective_score = c.pseudo_score = {c.prefilter_score};
            continue;
        }
        c.objective_score = directionalScore(mode, c.down_gain, c.up_gain);
        c.pseudo_score = c.objective_score;
        if (score_conflicts) {
            c.pseudo_score = c.pseudo_score.weightedBy(conflictWeight(c.var));
        }
        c.prefilter_score =
            0.5 - std::abs(fractionality(c.value) - 0.5) + 0.15 * c.pseudo_score.log1p();
    }
    std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b) {
        if (a.prefilter_score != b.prefilter_score) {
            return a.prefilter_score > b.prefilter_score;
        }
        return a.precedes(b);
    });
    const auto listed =
        std::span(candidates)
            .first(std::min(candidates.size(), static_cast<std::size_t>(max_candidates)));
    if (rivals) {
        rule.markRivals(listed, needed_at_start);
    }
    return std::span<const Candidate>(listed);
}

const ReliabilityBranching::Candidate* ReliabilityBranching::SelectRun::bestReliable() const {
    const Candidate* best = nullptr;
    for (const auto& c : shortlist) {
        const RankScore best_score =
            best ? best->pseudo_score : RankScore{-kInf, c.pseudo_score.exponent};
        const bool wins_tie =
            best != nullptr && best->implied && !c.implied && c.pseudo_score == best_score;
        if (c.reliable && (wins_tie || c.pseudo_score > best_score)) {
            best = &c;
        }
    }
    return best;
}

void ReliabilityBranching::SelectRun::countProbeStart(const DualSimplexSolver& probe_lp) const {
    telemetry.strong_branch_refactors += probe_lp.getRefactorStats().total();
    telemetry.strong_branch_kept_starts += probe_lp.basisStartStats().kept_factors;
}

Index ReliabilityBranching::SelectRun::probe() {
    may_retry = mode == BranchScoreMode::Product && probe_budget >= 2;
    auto best_strong = ProbePass{*this}.run();
    if (!best_strong) {
        // Rebuild the shortlist before ranking. Reuse matching outcomes
        // and share the physical solve and candidate caps across both passes.
        mode = BranchScoreMode::LargerGain;
        shortlist = makeShortlist();
        best_reliable = bestReliable();
        best_strong = ProbePass{*this}.run();
    }
    if (hybrid && !selection.refuted) {
        countConflictTerm(best_strong.value_or(-1));
    }
    // The ranking can discard a candidate, but a completed direction still
    // supplies one valid observation from the LP that was actually solved.
    for (const auto& sample : pending_samples) {
        record_probe(sample);
        telemetry.pseudocost_updates_strong += !sample.cutoff && !sample.limited;
    }
    return best_strong.value_or(-1);
}

void ReliabilityBranching::SelectRun::countConflictTerm(Index best_strong) {
    // A probed winner met the reliable columns only where they were settled
    // together, not where every column was to be probed.
    if (until_best || best_strong < 0) {
        const bool all_listed = term_race.columns == 0 && best_reliable == nullptr;
        for (const auto& c : shortlist) {
            if (c.reliable || all_listed) {
                term_race.add(c.pseudo_score.mantissa, rule.conflictTerm(c.var));
            }
        }
    }
    telemetry.conflict_term_choices += term_race.columns > 1;
    telemetry.conflict_term_changes +=
        term_race.columns > 1 && term_race.best_without > term_race.winner_without + 1e-12;
}

std::optional<Index> ReliabilityBranching::SelectRun::ProbePass::run() {
    if (s.probe_budget < 2 ||
        (!s.until_best && !s.force_strong_branch && s.best_reliable != nullptr)) {
        return -1;
    }
    const Candidate* next = nextCandidate();
    if (s.until_best && next == nullptr) {
        s.best_reliable = s.bestReliable();
        return -1;
    }
    s.telemetry.strong_branch_calls += !s.started_probing;
    s.started_probing = true;
    struct Timer {
        double& seconds;
        const SolveClock::time_point start = SolveClock::now();
        ~Timer() { seconds += std::chrono::duration<double>(SolveClock::now() - start).count(); }
    } timer{s.telemetry.strong_branch_seconds};

    saved_basis = s.lp.getBasis();
    if (s.rule.probe_start_ != ProbeStart::Basis && !s.kept_basis) {
        s.kept_basis = s.lp.keepBasis();
    }
    const Int old_limit = s.lp.getIterationLimit();
    s.lp.setIterationLimit(s.rule.strong_branch_iter_limit_);

    const auto& options = s.lp.getOptions();
    deadline = options.stop_flag ? options.deadline.orStop(options.stop_flag) : options.deadline;

    if (planned_probing && !s.until_best) {
        planPass();
    }
    probeCandidates(next);
    if (!s.selection.refuted) {
        rankPairs();
        lookAhead();
    }
    s.lp.setIterationLimit(old_limit);
    s.lp.setBasis(saved_basis);
    return s.selection.refuted ? s.selection.refuted->variable : winner;
}

ReliabilityBranching::RankScore ReliabilityBranching::SelectRun::ProbePass::pairRank(
    Index variable, Real down_gain, Real up_gain, Int closed_sides) const {
    if (!s.hybrid) {
        const auto score = directionalScore(s.mode, down_gain, up_gain);
        // Against predictions, which carry the conflict weight.
        return s.until_best && s.score_conflicts ? score.weightedBy(s.conflictWeight(variable))
                                                 : score;
    }
    // HiGHS branches at once on a column with a closed side. The score
    // stays below 1.02, so 2 per closed side ranks those columns first.
    return RankScore{s.rule.hybridScore(variable, down_gain, up_gain, average_cost) +
                     2.0 * static_cast<Real>(closed_sides)};
}

ReliabilityBranching::RankScore ReliabilityBranching::SelectRun::ProbePass::pairScoreOf(
    const ProbedPair& pair) const {
    return pairRank(pair.variable, pair.down_gain, pair.up_gain,
                    closesSide(pair.down.result) + closesSide(pair.up.result));
}

// Hybrid ranks every pair under one average cost, which counts this
// pass's own samples: the first pass at the root has no others.
void ReliabilityBranching::SelectRun::ProbePass::updateAverageCost() {
    RunningMean average = s.rule.average_cost_;
    for (const auto& sample : s.pending_samples) {
        if (!sample.cutoff && !sample.limited) {
            average.add(sample.gain_per_unit);
        }
    }
    average_cost = average.meanOr(s.rule.pseudocost_fallback_);
}

void ReliabilityBranching::SelectRun::ProbePass::rescore() {
    const Int needed = s.rule.probeReliability(s.selection_probe_iterations);
    if (s.hybrid) {
        updateAverageCost();
    }
    for (auto& c : std::span(s.candidates).first(s.shortlist.size())) {
        if (std::ranges::contains(pairs, c.var, &ProbedPair::variable)) {
            // It goes by its probes, also where an earlier rescoring,
            // before they were complete, found it reliable.
            c.reliable = false;
            continue;
        }
        c.reliable = s.rule.isReliable(c, needed);
        if (s.hybrid) {
            // A side without a sample takes the average cost as it is now.
            const Real down =
                s.rule.downReliability(c.var) > 0 ? c.down_gain : c.down_dist * average_cost;
            const Real up = s.rule.upReliability(c.var) > 0 ? c.up_gain : c.up_dist * average_cost;
            c.objective_score =
                c.pseudo_score = {s.rule.hybridScore(c.var, down, up, average_cost)};
        }
    }
}

const ReliabilityBranching::Candidate* ReliabilityBranching::SelectRun::ProbePass::nextUnsettled() {
    rescore();
    std::optional<RankScore> settled;
    const auto settle = [&](RankScore score) {
        if (!settled || score > *settled) {
            settled = score;
        }
    };
    for (const auto& pair : pairs) {
        settle(pairScoreOf(pair));
    }
    const Candidate* next = nullptr;
    for (const auto& c : s.shortlist) {
        if (std::ranges::contains(pairs, c.var, &ProbedPair::variable)) {
            continue;
        }
        if (c.reliable) {
            settle(c.pseudo_score);
        } else if (!std::ranges::contains(skipped, c.var) &&
                   (next == nullptr || c.pseudo_score > next->pseudo_score)) {
            next = &c;
        }
    }
    return next != nullptr && (s.every || !settled || next->pseudo_score > *settled) ? next
                                                                                     : nullptr;
}

const ReliabilityBranching::Candidate* ReliabilityBranching::SelectRun::ProbePass::nextCandidate() {
    if (s.until_best) {
        // The pass after a product pass first takes over the columns
        // probed there, which are settled whatever they are predicted.
        for (const auto& c : s.shortlist) {
            if (std::ranges::contains(s.cached_probes, c.var, &CachedProbe::variable) &&
                !std::ranges::contains(pairs, c.var, &ProbedPair::variable) &&
                !std::ranges::contains(skipped, c.var)) {
                return &c;
            }
        }
        return nextUnsettled();
    }
    while (in_order != s.shortlist.end()) {
        const Candidate& c = *in_order++;
        if (s.force_strong_branch || !c.reliable) {
            return &c;
        }
    }
    return nullptr;
}

const ReliabilityBranching::SelectRun::ProbeOutcome*
ReliabilityBranching::SelectRun::ProbePass::cachedResult(Index variable, bool up) const {
    const auto cached = std::ranges::find_if(s.cached_probes, [&](const CachedProbe& p) {
        return p.variable == variable && p.up == up;
    });
    return cached == s.cached_probes.end() ? nullptr : &cached->outcome;
}

const ReliabilityBranching::SelectRun::ProbeOutcome*
ReliabilityBranching::SelectRun::ProbePass::plannedResult(Index variable, bool up) const {
    for (std::size_t i = 0; i < planned.size(); ++i) {
        if (planned[i].variable == variable && planned[i].up == up) {
            return &planned_outcomes[i];
        }
    }
    return nullptr;
}

void ReliabilityBranching::SelectRun::ProbePass::countFreshProbe(Index variable, bool up,
                                                                 const ProbeOutcome& outcome) {
    --s.fresh_probes_remaining;
    s.selection_probe_iterations += outcome.result.iterations;
    if (s.mode == BranchScoreMode::Product) {
        s.cached_probes.push_back({variable, up, outcome});
    }
}

ReliabilityBranching::SelectRun::ProbeOutcome
ReliabilityBranching::SelectRun::ProbePass::probeDirection(const Candidate& c, bool up, Real lower,
                                                           Real upper, const ProbeOutcome* cached) {
    if (cached != nullptr) {
        return *cached;
    }
    if (const ProbeOutcome* outcome = planned_probing ? plannedResult(c.var, up) : nullptr) {
        if (!s.until_best) {
            countFreshProbe(c.var, up, *outcome);
        }
        return *outcome;
    }
    s.telemetry.strong_branch_unplanned_probes += planned_probing;
    if (!s.kept_basis || !s.lp.returnToBasis(*s.kept_basis, s.keep_weights)) {
        s.lp.setBasis(saved_basis);
    }
    s.lp.setColBounds(c.var, lower, upper);
    const auto probe = s.lp.solve();
    s.countProbeStart(s.lp);
    ++s.telemetry.strong_branch_probes;
    s.telemetry.strong_branch_probe_iters += probe.iterations;
    s.telemetry.strong_branch_probe_work_units += probe.work_units;
    s.telemetry.strong_branch_cutoffs += probe.status == Status::ObjectiveCutoff;
    ProbeOutcome outcome{probe};
    if (s.lookahead && probe.status == Status::Optimal && std::isfinite(probe.objective) &&
        !deadline.passed()) {
        outcome.split =
            firstChildSplit(s.lp, s.problem, s.col_lower, s.col_upper, c.var, lower, upper);
    }
    s.lp.setColBounds(c.var, s.col_lower[c.var], s.col_upper[c.var]);
    countFreshProbe(c.var, up, outcome);
    return outcome;
}

Real ReliabilityBranching::SelectRun::ProbePass::probeGain(const LpResult& probe,
                                                           Real predicted) const {
    if (s.hybrid) {
        // A closed side ranks by rankPair()'s bonus, and by the gain
        // expected of it only among columns with as many closed sides.
        if (closesSide(probe)) {
            return predicted;
        }
        const Real gain = probe.objective - s.node_objective;
        return (probe.status == Status::Optimal || probe.status == Status::IterLimit) &&
                       std::isfinite(gain)
                   ? std::max<Real>(0.0, gain)
                   : 0.0;
    }
    if (closesSide(probe)) {
        return kStrongInfeasibleGain;
    }
    // Keep iteration-limited probes eligible using their partial
    // gain, as in the original reliability rule (#222).
    if (probe.status == Status::Optimal || probe.status == Status::IterLimit) {
        const Real gain = probe.objective - s.node_objective;
        return s.mode == BranchScoreMode::Product && !std::isfinite(gain)
                   ? gain
                   : std::max<Real>(0.0, gain);
    }
    return predicted;
}

void ReliabilityBranching::SelectRun::ProbePass::record(const Candidate& c, bool up,
                                                        const LpResult& probe, Real gain) {
    if (probe.status == Status::ObjectiveCutoff) {
        if (std::ranges::none_of(s.selection.closed_sides, [&](const auto& side) {
                return side.variable == c.var && side.up == up;
            })) {
            s.selection.closed_sides.push_back({c.var, up, probe.objective});
        }
        // The pseudocost gets the gain that was proved, not the score
        // of a closed side, which says more about the incumbent.
        gain = std::max<Real>(0.0, probe.objective - s.node_objective);
    }
    if (s.hybrid) {
        if (closesSide(probe)) {
            s.pending_samples.push_back({c.var, up, 0.0, true});
        } else if (probe.status == Status::Optimal &&
                   std::isfinite(probe.objective - s.node_objective)) {
            s.pending_samples.push_back({c.var, up, gain / (up ? c.up_dist : c.down_dist)});
        } else if (s.every && probe.status == Status::IterLimit) {
            s.pending_samples.push_back({c.var, up, 0.0, false, true});
        }
        return;
    }
    const StrongBranchPseudocostSample sample{c.var, up, gain / (up ? c.up_dist : c.down_dist)};
    if (s.rule.score_mode_ != BranchScoreMode::Product) {
        s.record_probe(sample);
        ++s.telemetry.pseudocost_updates_strong;
        return;
    }
    const bool observed =
        probe.status == Status::Infeasible ||
        ((probe.status == Status::Optimal || probe.status == Status::ObjectiveCutoff) &&
         std::isfinite(probe.objective - s.node_objective));
    // Without a count it would stay a rival at every node.
    const bool limited = s.rivals && probe.status == Status::IterLimit;
    if ((limited || (observed && std::isfinite(sample.gain_per_unit))) &&
        !(replay && std::ranges::any_of(s.pending_samples, [&](const auto& previous) {
              return previous.variable == c.var && previous.up_direction == up;
          }))) {
        s.pending_samples.push_back(
            limited ? StrongBranchPseudocostSample{c.var, up, 0.0, false, true} : sample);
    }
}

auto ReliabilityBranching::SelectRun::ProbePass::candidateProbes(const Candidate& c,
                                                                 Int fresh_remaining,
                                                                 Int distinct) const
    -> CandidateProbes {
    CandidateProbes p{};
    p.orig_lb = s.col_lower[c.var];
    p.orig_ub = s.col_upper[c.var];
    p.down_ub = std::floor(c.value);
    p.up_lb = std::ceil(c.value);
    p.solve_down = p.down_ub >= p.orig_lb - 1e-12;
    p.solve_up = p.up_lb <= p.orig_ub + 1e-12;
    p.cached_down = replay ? cachedResult(c.var, false) : nullptr;
    p.cached_up = replay ? cachedResult(c.var, true) : nullptr;
    const Int fresh_needed =
        (p.solve_down && p.cached_down == nullptr) + (p.solve_up && p.cached_up == nullptr);
    p.new_candidate = fresh_needed > 0 && p.cached_down == nullptr && p.cached_up == nullptr;
    p.skip = replay &&
             (fresh_needed > fresh_remaining || (p.new_candidate && distinct >= s.max_candidates));
    return p;
}

Int ReliabilityBranching::SelectRun::ProbePass::planProbes(const Candidate& c,
                                                           const CandidateProbes& p) {
    const auto before = planned.size();
    if (p.solve_down && p.cached_down == nullptr) {
        planned.push_back({c.var, false, p.orig_lb, p.down_ub});
    }
    if (p.solve_up && p.cached_up == nullptr) {
        planned.push_back({c.var, true, p.up_lb, p.orig_ub});
    }
    return static_cast<Int>(planned.size() - before);
}

bool ReliabilityBranching::SelectRun::ProbePass::refuteUnsolved(const Candidate& c,
                                                                const CandidateProbes& p) {
    if (s.refutes == nullptr) {
        return false;
    }
    for (const bool up : {false, true}) {
        if ((up ? p.cached_up : p.cached_down) != nullptr || !refutingTightens(p, up)) {
            continue;
        }
        const bool empty = !(up ? p.solve_up : p.solve_down);
        if (empty || (*s.refutes)(c.var, up, up ? p.up_lb : p.down_ub)) {
            const LpResult closed{Status::Infeasible};
            record(c, up, closed, probeGain(closed, up ? c.up_gain : c.down_gain));
            s.selection.refuted = {c.var, up, RefutedBy::Propagation};
            return true;
        }
    }
    return false;
}

bool ReliabilityBranching::SelectRun::ProbePass::refutedByProbe(const Candidate& c,
                                                                const CandidateProbes& p, bool up,
                                                                const LpResult& probe) {
    if (s.refutes == nullptr || !closesSide(probe) || !refutingTightens(p, up)) {
        return false;
    }
    s.selection.refuted = {
        c.var, up, probe.status == Status::ObjectiveCutoff ? RefutedBy::Cutoff : RefutedBy::Lp};
    return true;
}

void ReliabilityBranching::SelectRun::ProbePass::runPlan() {
    // Each probe starts from a copy of the node's LP as it stands
    // now, so its outcome depends on its bounds alone, not on the
    // thread that ran it or the probes that ran before it.
    planned_outcomes.assign(planned.size(), ProbeOutcome{});
    if (s.kept_basis && !planned.empty()) {
        // The copies take the factors along, but not their count.
        static_cast<void>(s.lp.returnToBasis(*s.kept_basis, s.keep_weights));
        s.telemetry.strong_branch_refactors += s.lp.takePendingRefactors();
    }
    std::vector<std::pair<Int, bool>> planned_starts(planned.size());
    const auto runPlanned = [&](DualSimplexSolver& probe_lp, std::size_t i) {
        const auto& p = planned[i];
        probe_lp = s.lp;
        probe_lp.setColBounds(p.variable, p.lower, p.upper);
        auto& outcome = planned_outcomes[i];
        outcome.result = probe_lp.solve();
        planned_starts[i] = {probe_lp.getRefactorStats().total(),
                             probe_lp.basisStartStats().kept_factors};
        if (s.lookahead && outcome.result.status == Status::Optimal &&
            std::isfinite(outcome.result.objective) && !deadline.passed()) {
            outcome.split = firstChildSplit(probe_lp, s.problem, s.col_lower, s.col_upper,
                                            p.variable, p.lower, p.upper);
        }
    };
    const auto shares = static_cast<std::size_t>(
        std::min<std::size_t>(static_cast<std::size_t>(s.probe_threads), planned.size()));
    const auto runShare = [&](std::size_t share) {
        DualSimplexSolver probe_lp;
        for (std::size_t i = share; i < planned.size(); i += shares) {
            runPlanned(probe_lp, i);
        }
    };
#ifdef MIPX_HAS_TBB
    if (shares > 1) {
        tbb::task_arena arena(static_cast<int>(shares));
        arena.execute([&] { tbb::parallel_for(std::size_t{0}, shares, runShare); });
    } else
#endif
    {
        for (std::size_t share = 0; share < shares; ++share) {
            runShare(share);
        }
    }
    for (const auto& [refactors, kept_start] : planned_starts) {
        s.telemetry.strong_branch_refactors += refactors;
        s.telemetry.strong_branch_kept_starts += kept_start;
    }
    for (const auto& outcome : planned_outcomes) {
        ++s.telemetry.strong_branch_probes;
        ++s.telemetry.strong_branch_planned_probes;
        s.telemetry.strong_branch_probe_iters += outcome.result.iterations;
        s.telemetry.strong_branch_probe_work_units += outcome.result.work_units;
        s.telemetry.strong_branch_cutoffs += outcome.result.status == Status::ObjectiveCutoff;
    }
    if (s.until_best) {
        // Both sides of one column are solved by now, and count even
        // where the down side ends the pass.
        for (std::size_t i = 0; i < planned.size(); ++i) {
            countFreshProbe(planned[i].variable, planned[i].up, planned_outcomes[i]);
        }
    }
}

void ReliabilityBranching::SelectRun::ProbePass::planPass() {
    Int plan_remaining = s.probe_budget;
    Int plan_fresh = s.fresh_probes_remaining;
    Int plan_distinct = s.distinct_probed;
    for (const auto& c : s.shortlist) {
        if (plan_remaining < 2)
            break;
        if (!s.force_strong_branch && c.reliable)
            continue;
        const auto p = candidateProbes(c, plan_fresh, plan_distinct);
        if (p.skip) {
            continue;
        }
        if (refuteUnsolved(c, p)) {
            break;
        }
        plan_distinct += p.new_candidate;
        plan_fresh -= planProbes(c, p);
        plan_remaining -= 2;
    }
    if (!s.selection.refuted) {
        runPlan();
    }
}

void ReliabilityBranching::SelectRun::ProbePass::probeCandidates(const Candidate* next) {
    Int remaining = s.probe_budget;
    for (; next != nullptr && remaining >= 2 && !s.selection.refuted; next = nextCandidate()) {
        const Candidate& c = *next;
        const auto probes = candidateProbes(c, s.fresh_probes_remaining, s.distinct_probed);
        const auto& [orig_lb, orig_ub, down_ub, up_lb, solve_down, solve_up, cached_down, cached_up,
                     new_candidate, skip] = probes;
        if (skip) {
            skipped.push_back(c.var);
            continue;
        }
        // A plan made above has checked its columns already.
        if ((!planned_probing || s.until_best) && refuteUnsolved(c, probes)) {
            break;
        }
        s.distinct_probed += new_candidate;
        if (planned_probing && s.until_best) {
            planned.clear();
            planProbes(c, probes);
            runPlan();
        }

        auto down_outcome = solve_down ? probeDirection(c, false, orig_lb, down_ub, cached_down)
                                       : ProbeOutcome{{Status::Infeasible}};
        const auto& down = down_outcome.result;
        if (down.status == Status::TimeLimit) {
            break;
        }
        const Real down_gain = probeGain(down, c.down_gain);
        if (s.mode == BranchScoreMode::Product && !std::isfinite(down_gain)) {
            winner.reset();
            break;
        }
        record(c, false, down, down_gain);
        if (refutedByProbe(c, probes, false, down)) {
            break;
        }
        --remaining;

        auto up_outcome = solve_up ? probeDirection(c, true, up_lb, orig_ub, cached_up)
                                   : ProbeOutcome{{Status::Infeasible}};
        const auto& up = up_outcome.result;
        if (up.status == Status::TimeLimit) {
            // The down sample stands. The unobserved up gain is zero
            // when an already strong down gain makes this pair eligible.
            // In product mode this competes as a zero product.
            if (s.hybrid ? closesSide(down) : down_gain >= kStrongInfeasibleGain) {
                pairs.push_back({c.var, c.value, down_gain, 0.0, down_outcome,
                                 ProbeOutcome{{Status::TimeLimit}}});
            }
            break;
        }
        const Real up_gain = probeGain(up, c.up_gain);
        if (s.mode == BranchScoreMode::Product && !std::isfinite(up_gain)) {
            winner.reset();
            break;
        }
        record(c, true, up, up_gain);
        if (refutedByProbe(c, probes, true, up)) {
            break;
        }
        --remaining;
        pairs.push_back(
            {c.var, c.value, down_gain, up_gain, std::move(down_outcome), std::move(up_outcome)});
    }
}

void ReliabilityBranching::SelectRun::ProbePass::rankPairs() {
    if (s.until_best) {
        rescore();
    } else if (s.hybrid) {
        updateAverageCost();
    }
    if (winner) {
        for (auto& pair : pairs) {
            if (s.hybrid) {
                s.term_race.add(pairScoreOf(pair).mantissa, s.rule.conflictTerm(pair.variable));
            }
            rankPair(pair);
        }
    }
    if (s.until_best && winner) {
        s.best_reliable = s.bestReliable();
        if (s.best_reliable != nullptr) {
            const auto score = s.best_reliable->pseudo_score;
            const bool wins_tie =
                !s.best_reliable->implied && best_score == score && isImplied(*winner);
            if (!best_score || wins_tie || score > *best_score) {
                winner = -1;
            } else if (s.trace && (!competing_score || score > *competing_score)) {
                competing_score = score;
            }
        }
    }

    if (s.trace && best_score) {
        *s.trace =
            BranchSelectionTrace{BranchDecisionReason::StrongProbe, -1, best_score->traceValue(),
                                 competing_score ? competing_score->traceValue() : std::nullopt};
    }
}

bool ReliabilityBranching::SelectRun::ProbePass::isImplied(Index variable) const {
    return std::ranges::binary_search(s.rule.implied_integers_, variable);
}

void ReliabilityBranching::SelectRun::ProbePass::consider(Index variable, RankScore score) {
    const bool wins_tie = !s.rule.implied_integers_.empty() && best_score == score &&
                          isImplied(*winner) && !isImplied(variable);
    if (wins_tie || score > best_score.value_or(RankScore{-kInf, score.exponent})) {
        if (s.trace) {
            competing_score = best_score;
        }
        best_score = score;
        winner = variable;
    } else if (s.trace && (!competing_score || score > *competing_score)) {
        competing_score = score;
    }
}

void ReliabilityBranching::SelectRun::ProbePass::rankPair(ProbedPair& pair) {
    const auto& down = pair.down.result;
    const auto& up = pair.up.result;
    const auto score = pairScoreOf(pair);
    consider(pair.variable, score);
    if (!s.lookahead || down.status != Status::Optimal || up.status != Status::Optimal ||
        !std::isfinite(down.objective) || !std::isfinite(up.objective) || !score.isFinite()) {
        return;
    }
    const auto entry = [&] {
        return LookaheadPair{pair.variable, pair.value, score, std::move(pair.down.split),
                             std::move(pair.up.split)};
    };
    if (!lookahead_pairs[0] || score > lookahead_pairs[0]->score) {
        lookahead_pairs[1] = std::move(lookahead_pairs[0]);
        lookahead_pairs[0] = entry();
    } else if (!lookahead_pairs[1] || score > lookahead_pairs[1]->score) {
        lookahead_pairs[1] = entry();
    }
}

void ReliabilityBranching::SelectRun::ProbePass::lookAhead() {
    auto& stats = s.telemetry.tree_lookahead;
    // A reliable column that scores above the second pair is the runner-up,
    // and has no probe to look ahead from.
    const bool second_pair_is_next =
        lookahead_pairs[1] && !(s.until_best && s.best_reliable != nullptr &&
                                s.best_reliable->pseudo_score > lookahead_pairs[1]->score);
    if (winner && lookahead_pairs[0] && second_pair_is_next && *winner == lookahead_pairs[0]->col &&
        std::isfinite(s.node_objective) &&
        std::ranges::all_of(lookahead_pairs,
                            [](const auto& pair) { return pair->down && pair->up; })) {
        const auto baseline = pairScore(*lookahead_pairs[0]);
        const auto challenger = baseline ? pairScore(*lookahead_pairs[1]) : std::nullopt;
        if (challenger && !deadline.passed()) {
            ++stats.comparisons;
            if (*challenger > *baseline) {
                if (s.trace) {
                    *s.trace =
                        BranchSelectionTrace{BranchDecisionReason::TreeLookahead, *winner,
                                             challenger->traceValue(), baseline->traceValue()};
                }
                winner = lookahead_pairs[1]->col;
                ++stats.selection_changes;
            }
        }
    }
}

std::optional<Real> ReliabilityBranching::SelectRun::ProbePass::grandchildBound(
    const ChildSplit& split, Real lower, Real upper) {
    auto& stats = s.telemetry.tree_lookahead;
    if (deadline.passed()) {
        return std::nullopt;
    }
    if (lower > upper) {
        return kInf;
    }
    if (s.lookahead_remaining == 0) {
        return std::nullopt;
    }
    --s.lookahead_remaining;
    s.lp.setColBounds(split.col, lower, upper);
    s.lp.setBasis(split.basis);
    const auto result = s.lp.solve();
    ++stats.lp_solves;
    stats.lp_iterations += result.iterations;
    stats.lp_work_units += result.work_units;
    std::optional<Real> bound;
    if (!deadline.passed()) {
        if (result.status == Status::Infeasible) {
            bound = kInf;  // Dual simplex validates the infeasibility ray.
        } else if (result.status == Status::Optimal) {
            bound = s.lp.checkedOptimalObjective();
        } else if (result.status == Status::ObjectiveCutoff) {
            bound = result.objective;
        }
    }
    s.lp.setColBounds(split.col, split.lower, split.upper);
    return bound;
}

std::optional<Real> ReliabilityBranching::SelectRun::ProbePass::childGain(const LookaheadPair& pair,
                                                                          bool up) {
    const auto& split = up ? *pair.up : *pair.down;
    s.lp.setColBounds(pair.col, up ? std::ceil(pair.split_value) : s.col_lower[pair.col],
                      up ? s.col_upper[pair.col] : std::floor(pair.split_value));
    const auto down_bound =
        grandchildBound(split, split.lower, std::min(split.upper, std::floor(split.value)));
    const auto up_bound =
        down_bound
            ? grandchildBound(split, std::max(split.lower, std::ceil(split.value)), split.upper)
            : std::nullopt;
    s.lp.setColBounds(pair.col, s.col_lower[pair.col], s.col_upper[pair.col]);
    if (!down_bound || !up_bound) {
        return std::nullopt;
    }
    const Real bound = std::min(*down_bound, *up_bound);
    if (bound == kInf) {
        return s.hybrid ? kInf : kStrongInfeasibleGain;
    }
    const Real gain = bound - s.node_objective;
    return std::isfinite(gain) ? std::optional{std::max<Real>(0.0, gain)} : std::nullopt;
}

auto ReliabilityBranching::SelectRun::ProbePass::pairScore(const LookaheadPair& pair)
    -> std::optional<RankScore> {
    const auto down = childGain(pair, false);
    const auto up = down ? childGain(pair, true) : std::nullopt;
    if (!up) {
        return std::nullopt;
    }
    const auto closed = [&](Real gain) { return s.hybrid && gain == kInf; };
    return pairRank(pair.col, closed(*down) ? 0.0 : *down, closed(*up) ? 0.0 : *up,
                    closed(*down) + closed(*up));
}

void ReliabilityBranching::SelectRun::predict() {
    if (best_reliable != nullptr) {
        selection.variable = best_reliable->var;
        selection.used_pseudocost = true;
        selection.used_reliable_pseudocost = true;
        recordPrediction(*best_reliable, true);
        observeHistories(best_reliable->pseudo_score);
        diversify(*best_reliable);
        ++telemetry.pseudocost_uses;
        ++telemetry.pseudocost_hits;
        return;
    }

    const auto best_it = std::max_element(shortlist.begin(), shortlist.end(),
                                          [](const Candidate& a, const Candidate& b) {
                                              if (a.pseudo_score != b.pseudo_score) {
                                                  return a.pseudo_score < b.pseudo_score;
                                              }
                                              return b.precedes(a);
                                          });

    selection.variable = (best_it == shortlist.end()) ? -1 : best_it->var;
    if (selection.variable >= 0) {
        selection.used_pseudocost = true;
        recordPrediction(*best_it, false);
        observeHistories(best_it->pseudo_score);
        diversify(*best_it);
        ++telemetry.pseudocost_uses;
    }
}

void ReliabilityBranching::SelectRun::recordPrediction(const Candidate& winner,
                                                       bool reliable) const {
    if (!trace) {
        return;
    }
    std::optional<RankScore> competing;
    for (const auto& candidate : shortlist) {
        if (candidate.var != winner.var && (!reliable || candidate.reliable) &&
            (!competing || candidate.pseudo_score > *competing)) {
            competing = candidate.pseudo_score;
        }
    }
    *trace = BranchSelectionTrace{
        reliable ? BranchDecisionReason::ReliablePrediction : BranchDecisionReason::Fallback, -1,
        winner.pseudo_score.traceValue(), competing ? competing->traceValue() : std::nullopt};
}

void ReliabilityBranching::SelectRun::observeHistories(RankScore winner_score) {
    const auto* cutoff = histories.cutoff;
    const bool score_cutoffs = cutoff != nullptr && cutoff->select_by_cutoff;
    const Index cutoff_candidate =
        cutoff != nullptr ? compareCutoffs(*cutoff, shortlist, winner_score, selection, trace) : -1;
    if (histories.inference != nullptr) {
        auto inference = *histories.inference;
        inference.select_by_inference &= !score_cutoffs;
        compareInference(inference, shortlist, winner_score, selection, trace);
    }
    if (score_cutoffs && cutoff_candidate >= 0) {
        selection.cutoff_baseline = selection.variable;
        selection.variable = cutoff_candidate;
        auto& stats = cutoff->stats;
        ++(selection.used_reliable_pseudocost ? stats.reliable : stats.fallback).selection_changes;
    }
}

void ReliabilityBranching::SelectRun::diversify(const Candidate& winner) {
    const auto* restart = histories.restart_diversification;
    if (restart == nullptr || restart->restart_index <= 0 || selection.variable != winner.var ||
        !winner.pseudo_score.isFinite() || winner.pseudo_score.mantissa <= 0.0) {
        return;
    }

    constexpr Real kPerturbation = 0.025;
    const RankScore minimum_score = winner.pseudo_score.weightedBy(0.95);
    const std::uint64_t phase_key =
        restart->seed ^
        (static_cast<std::uint64_t>(restart->restart_index) * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<std::uint64_t>(restart->node_id) * 0xbf58476d1ce4e5b9ULL);
    Index selected = winner.var;
    Real best_score = -kInf;
    Real competing_score = -kInf;
    Int eligible = 0;
    for (const auto& candidate : shortlist) {
        if ((winner.reliable && !candidate.reliable) || !candidate.pseudo_score.isFinite() ||
            candidate.pseudo_score < minimum_score) {
            continue;
        }
        const Real gap = candidate.pseudo_score.gapFrom(winner.pseudo_score);
        // SplitMix64 finalizer, using the upper 53 bits as a fraction.
        std::uint64_t key =
            phase_key + static_cast<std::uint64_t>(candidate.var) * 0x94d049bb133111ebULL;
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
        key ^= key >> 31;
        const Real uniform = static_cast<Real>(key >> 11) * 0x1.0p-53;
        const Real score = 1.0 - gap + kPerturbation * (2.0 * uniform - 1.0);
        if (score > best_score || (score == best_score && candidate.var < selected)) {
            if (trace) {
                competing_score = best_score;
            }
            selected = candidate.var;
            best_score = score;
        } else if (trace) {
            competing_score = std::max(competing_score, score);
        }
        ++eligible;
    }
    if (eligible > 1) {
        if (trace && selected != winner.var) {
            *trace = BranchSelectionTrace{BranchDecisionReason::RestartDiversification, winner.var,
                                          best_score, competing_score};
        }
        selection.restart_baseline = winner.var;
        selection.variable = selected;
    }
}

}  // namespace mipx
