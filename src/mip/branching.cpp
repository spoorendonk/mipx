#include "mipx/branching.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

namespace mipx {

namespace {

/// Integrality tolerance used when deciding which variables contribute to the
/// pseudocost node estimate. Matches the branching/LP integrality tolerance.
constexpr Real kPseudocostEstimateIntTol = 1e-6;
constexpr Real kNearTieRelativeGap = 0.01;

}  // namespace

void ReliabilityBranching::reset(Index num_cols) {
    pseudocosts_.assign(static_cast<std::size_t>(std::max<Index>(0, num_cols)), PseudoCost{});
    histories_.assign(pseudocosts_.size(), ColumnHistory{});
    implied_integers_.clear();
    average_cost_ = {};
    average_inferences_ = {};
    total_cutoffs_ = 0;
    total_conflict_ = 0.0;
    conflict_weight_ = 1.0;
    setSpentLpIterations(0, 0);
}

bool ReliabilityBranching::canBranchOnImplied(Index var, Real value, Real lower, Real upper) const {
    const Real down = std::floor(value);
    const Real up = std::ceil(value);
    return std::isfinite(value) && value - down > kImpliedMinDistance &&
           up - value > kImpliedMinDistance && down >= lower && up <= upper &&
           std::ranges::binary_search(implied_integers_, var);
}

Int ReliabilityBranching::probeReliability(std::int64_t pending_iterations) const {
    if (!strong_branch_lp_budget_) {
        return reliability_threshold_;
    }
    const std::int64_t budget = strongBranchLpBudget();
    const std::int64_t half = budget / 2;
    const std::int64_t spent = spent_probe_iterations_ + pending_iterations;
    if (spent > budget) {
        return 0;
    }
    if (spent <= half) {
        return reliability_threshold_;
    }
    const Real used = static_cast<Real>(spent - half) / static_cast<Real>(budget - half);
    return static_cast<Int>(reliability_threshold_ - used * (reliability_threshold_ - 1));
}

bool ReliabilityBranching::isReliable(Index var) const {
    return isReliable(var, probeReliability());
}

bool ReliabilityBranching::isReliable(Index var, Int needed) const {
    if (!inRange(var))
        return false;
    const auto& pc = pseudocosts_[var];
    const auto& [down, up] = histories_[var];
    return pc.up_count + up.probe_cutoffs + up.limited_probes >= needed &&
           pc.down_count + down.probe_cutoffs + down.limited_probes >= needed;
}

bool ReliabilityBranching::isReliable(const Candidate& candidate, Int needed) const {
    if (needed <= 0 || !candidate.rival) {
        return isReliable(candidate.var, needed);
    }
    // Probes stopped at their iteration limit leave the test as it was, so
    // they settle a column by their count.
    const auto& [down, up] = histories_[candidate.var];
    return !*candidate.rival || std::max(down.limited_probes, up.limited_probes) >= needed;
}

namespace {

// The 90 % quantile of Student's t-distribution: exact for 1 and 2 degrees of
// freedom, else its expansion about the normal quantile, right to 0.001.
Real studentQuantile90(Int freedom) {
    if (freedom <= 1) {
        return 3.0776835;
    }
    if (freedom == 2) {
        return 1.8856181;
    }
    constexpr Real z = 1.2815516;
    constexpr Real z2 = z * z;
    constexpr Real first = z * (z2 + 1.0) / 4.0;
    constexpr Real second = z * ((5.0 * z2 + 16.0) * z2 + 3.0) / 96.0;
    constexpr Real third = z * (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) / 384.0;
    const Real inverse = 1.0 / static_cast<Real>(freedom);
    return z + inverse * (first + inverse * (second + inverse * third));
}

struct GainSamples {
    Real mean;     // of the gains at the candidate's distance
    Real squares;  // the sum of their squared deviations
    Int count;
};

// The two-sample t-test: whether the mean gain of `other` is below that of
// `best`, at an error of 10 %.
bool surelyBelow(const GainSamples& best, const GainSamples& other) {
    const Int freedom = best.count + other.count - 2;
    const Real difference = best.mean - other.mean;
    // Equal means can differ by rounding, which no spread would excuse.
    if (best.count == 0 || other.count == 0 || freedom < 1 || !(difference > 1e-9 * best.mean)) {
        return false;
    }
    // The paper prints T with the pooled variance itself below the difference.
    // T has the t-distribution it names only with the root.
    const Real deviation = std::sqrt((best.squares + other.squares) / static_cast<Real>(freedom));
    const Real best_count = static_cast<Real>(best.count);
    const Real other_count = static_cast<Real>(other.count);
    return difference * std::sqrt(best_count * other_count / (best_count + other_count)) >=
           studentQuantile90(freedom) * deviation;
}

}  // namespace

bool ReliabilityBranching::mayBeat(const Candidate& best, const Candidate& other) const {
    const auto gains = [&](const Candidate& c, bool up) {
        const auto& pc = pseudocosts_[c.var];
        const Real distance = up ? c.up_dist : c.down_dist;
        return GainSamples{distance * (up ? pc.up : pc.down),
                           distance * distance * (up ? pc.up_squares : pc.down_squares),
                           up ? pc.up_count : pc.down_count};
    };
    return !surelyBelow(gains(best, false), gains(other, false)) &&
           !surelyBelow(gains(best, true), gains(other, true));
}

void ReliabilityBranching::markRivals(std::span<Candidate> candidates, Int needed) const {
    if (candidates.empty()) {
        return;
    }
    auto* best = &candidates.front();
    for (auto& c : candidates) {
        if (c.winsHistoryTie(*best, false)) {
            best = &c;
        }
    }
    const auto samples = [&](const Candidate& c) {
        return std::min(upReliability(c.var), downReliability(c.var));
    };
    const bool testable = samples(*best) >= 1;
    bool alone = testable;
    for (auto& c : candidates) {
        c.rival.reset();
        if (testable && samples(c) >= 2) {
            c.rival = mayBeat(*best, c);
        }
        c.reliable = isReliable(c, needed);
        alone = alone && (c.reliable || &c == best);
    }
    if (alone) {
        best->rival = false;
        best->reliable = true;
    }
}

Real ReliabilityBranching::upPseudoCost(Index var) const {
    if (!inRange(var))
        return pseudocost_fallback_;
    const auto& pc = pseudocosts_[var];
    if (pc.up_count <= 0)
        return score_mode_ == BranchScoreMode::Hybrid ? averagePseudoCost() : pseudocost_fallback_;
    return std::max<Real>(pc.up, 1e-8);
}

Real ReliabilityBranching::downPseudoCost(Index var) const {
    if (!inRange(var))
        return pseudocost_fallback_;
    const auto& pc = pseudocosts_[var];
    if (pc.down_count <= 0)
        return score_mode_ == BranchScoreMode::Hybrid ? averagePseudoCost() : pseudocost_fallback_;
    return std::max<Real>(pc.down, 1e-8);
}

Int ReliabilityBranching::upReliability(Index var) const {
    if (!inRange(var))
        return 0;
    return pseudocosts_[var].up_count;
}

Int ReliabilityBranching::downReliability(Index var) const {
    if (!inRange(var))
        return 0;
    return pseudocosts_[var].down_count;
}

void ReliabilityBranching::updatePseudoCost(Index var, bool up_direction, Real gain_per_unit) {
    if (!inRange(var) || !std::isfinite(gain_per_unit))
        return;
    gain_per_unit = std::max<Real>(gain_per_unit, 0.0);

    auto& pc = pseudocosts_[var];
    if (up_direction) {
        const Real weighted = pc.up * static_cast<Real>(pc.up_count);
        ++pc.up_count;
        const Real deviation = gain_per_unit - pc.up;
        pc.up = (weighted + gain_per_unit) / static_cast<Real>(pc.up_count);
        pc.up_squares += std::max(0.0, deviation * (gain_per_unit - pc.up));
    } else {
        const Real weighted = pc.down * static_cast<Real>(pc.down_count);
        ++pc.down_count;
        const Real deviation = gain_per_unit - pc.down;
        pc.down = (weighted + gain_per_unit) / static_cast<Real>(pc.down_count);
        pc.down_squares += std::max(0.0, deviation * (gain_per_unit - pc.down));
    }
    average_cost_.add(gain_per_unit);
}

Real ReliabilityBranching::estimateCost(Index var, bool up_direction) const {
    const Real cost = up_direction ? upPseudoCost(var) : downPseudoCost(var);
    const Int samples = up_direction ? upReliability(var) : downReliability(var);
    if (score_mode_ != BranchScoreMode::Hybrid || samples == 0 ||
        samples >= reliability_threshold_) {
        return cost;
    }
    const Real own_weight =
        0.9 + 0.1 * static_cast<Real>(samples) / static_cast<Real>(reliability_threshold_);
    return own_weight * cost + (1.0 - own_weight) * averagePseudoCost();
}

void ReliabilityBranching::addCutoff(Index var, bool up_direction) {
    if (!inRange(var)) {
        return;
    }
    ++side(var, up_direction).cutoffs;
    ++total_cutoffs_;
}

void ReliabilityBranching::addInferences(Index var, bool up_direction, Int inferences) {
    if (!inRange(var)) {
        return;
    }
    side(var, up_direction).inferences.add(static_cast<Real>(inferences));
    average_inferences_.add(static_cast<Real>(inferences));
}

void ReliabilityBranching::recordOutcome(const BranchOutcomeSample& sample) {
    if (sample.cutoff) {
        addCutoff(sample.variable, sample.up_direction);
    }
    if (sample.inferences) {
        addInferences(sample.variable, sample.up_direction, *sample.inferences);
    }
}

void ReliabilityBranching::beginConflict() {
    conflict_weight_ *= 1.02;
    if (conflict_weight_ > 1000.0) {
        const Real scale = 1.0 / conflict_weight_;
        conflict_weight_ = 1.0;
        total_conflict_ *= scale;
        for (auto& history : histories_) {
            history.down.conflict *= scale;
            history.up.conflict *= scale;
        }
    }
}

void ReliabilityBranching::addConflictBound(Index var, bool is_upper) {
    if (!inRange(var)) {
        return;
    }
    // Branching up raises the lower bound, so that one counts for the up side.
    side(var, !is_upper).conflict += conflict_weight_;
    total_conflict_ += conflict_weight_;
}

Int ReliabilityBranching::cutoffs(Index var, bool up_direction) const {
    if (!inRange(var)) {
        return 0;
    }
    return up_direction ? histories_[var].up.cutoffs : histories_[var].down.cutoffs;
}

std::optional<Real> ReliabilityBranching::meanInferences(Index var, bool up_direction) const {
    if (!inRange(var)) {
        return std::nullopt;
    }
    const auto& inferences =
        up_direction ? histories_[var].up.inferences : histories_[var].down.inferences;
    return inferences.count > 0 ? std::optional{inferences.mean} : std::nullopt;
}

Real ReliabilityBranching::conflictScore(Index var, bool up_direction) const {
    if (!inRange(var)) {
        return 0.0;
    }
    return (up_direction ? histories_[var].up.conflict : histories_[var].down.conflict) /
           conflict_weight_;
}

namespace {

// A term of HighsPseudocost::getScore: the product of the two sides over the
// squared average, mapped to [0, 1].
Real hybridTerm(Real down, Real up, Real average) {
    constexpr Real kMin = 1e-6;
    const Real product =
        std::max(up, kMin) * std::max(down, kMin) / std::max(kMin, average * average);
    return 1.0 - 1.0 / (1.0 + product);
}

}  // namespace

Real ReliabilityBranching::conflictTerm(Index var) const {
    return hybridTerm(conflictScore(var, false), conflictScore(var, true),
                      total_conflict_ / (conflict_weight_ * static_cast<Real>(histories_.size())));
}

Real ReliabilityBranching::hybridScore(Index var, Real down_gain, Real up_gain,
                                       Real average_cost) const {
    if (!inRange(var)) {
        return 0.0;
    }
    // HighsPseudocost::getScore, with its degeneracy factor at 1.
    const auto rate = [](std::int64_t cutoffs, std::int64_t samples) {
        return static_cast<Real>(cutoffs) /
               std::max<Real>(1.0, static_cast<Real>(cutoffs) + static_cast<Real>(samples));
    };
    const auto& costs = pseudocosts_[var];
    const auto& [down, up] = histories_[var];
    const Real conflict = conflictTerm(var);
    const Real cutoff =
        hybridTerm(rate(down.cutoffs, costs.down_count), rate(up.cutoffs, costs.up_count),
                   rate(total_cutoffs_, average_cost_.count));
    const Real inference =
        hybridTerm(down.inferences.mean, up.inferences.mean, average_inferences_.mean);
    return hybridTerm(down_gain, up_gain, average_cost) + kConflictTermWeight * conflict +
           1e-4 * (cutoff + inference);
}

void ReliabilityBranching::recordProbe(const StrongBranchPseudocostSample& sample) {
    if (sample.limited) {
        if (inRange(sample.variable)) {
            ++side(sample.variable, sample.up_direction).limited_probes;
        }
        return;
    }
    if (sample.cutoff) {
        addCutoff(sample.variable, sample.up_direction);
        if (inRange(sample.variable)) {
            ++side(sample.variable, sample.up_direction).probe_cutoffs;
        }
    } else {
        updatePseudoCost(sample.variable, sample.up_direction, sample.gain_per_unit);
    }
}

std::optional<Real> TreePseudocostSample::gainPerUnit() const {
    if (status != Status::Optimal || cutoff || !std::isfinite(parent_objective) ||
        !std::isfinite(objective) || !std::isfinite(branch_value)) {
        return std::nullopt;
    }
    // is_upper means the child tightened x_j's upper bound: the down branch.
    const Real dist = branch.is_upper ? branch_value - branch.bound : branch.bound - branch_value;
    if (!std::isfinite(dist) || !(dist > 1e-8)) {
        return std::nullopt;
    }
    const Real gain = std::max<Real>(0.0, objective - parent_objective) / dist;
    return std::isfinite(gain) ? std::optional{gain} : std::nullopt;
}

bool ReliabilityBranching::updateFromChild(const TreePseudocostSample& sample,
                                           BranchingTelemetry& telemetry) {
    const Index var = sample.branch.variable;
    if (!inRange(var) || !std::isfinite(sample.parent_objective)) {
        return false;  // Root, or a node not made by createChildren().
    }
    if (score_mode_ == BranchScoreMode::Hybrid) {
        if (sample.status == Status::Infeasible || sample.status == Status::ObjectiveCutoff) {
            addCutoff(var, !sample.branch.is_upper);
        } else if (sample.status == Status::Optimal && sample.cutoff) {
            TreePseudocostSample solved = sample;
            solved.cutoff = false;
            return updateFromChild(solved, telemetry);
        }
    }
    if (sample.status != Status::Optimal || !std::isfinite(sample.objective) || sample.cutoff) {
        ++telemetry.pseudocost_tree_skipped;
        return false;
    }
    const auto gain = sample.gainPerUnit();
    if (!gain) {
        return false;
    }
    updatePseudoCost(var, !sample.branch.is_upper, *gain);
    ++telemetry.pseudocost_updates_tree;
    return true;
}

Real ReliabilityBranching::safeUpCost(Index var) const {
    return upPseudoCost(var);
}

Real ReliabilityBranching::safeDownCost(Index var) const {
    return downPseudoCost(var);
}

std::partial_ordering ReliabilityBranching::RankScore::operator<=>(const RankScore& other) const {
    if (exponent != other.exponent) {
        return exponent <=> other.exponent;
    }
    return mantissa <=> other.mantissa;
}

std::optional<Real> ReliabilityBranching::RankScore::traceValue() const {
    if (!isFinite()) {
        return std::nullopt;
    }
    if (exponent == kScalarExponent || mantissa == 0.0) {
        return mantissa;
    }
    if (exponent > std::numeric_limits<Real>::max_exponent) {
        return std::nullopt;
    }
    const Real value = std::ldexp(mantissa, exponent);
    return std::isfinite(value) && value != 0.0 ? std::optional{value} : std::nullopt;
}

ReliabilityBranching::RankScore ReliabilityBranching::RankScore::weightedBy(Real factor) const {
    if (exponent == kScalarExponent) {
        return {mantissa * factor};
    }
    if (mantissa == 0.0) {
        return *this;
    }
    int shift = 0;
    const Real weighted = std::frexp(mantissa * factor, &shift);
    return {weighted, exponent + shift};
}

Real ReliabilityBranching::RankScore::log1p() const {
    if (exponent == kScalarExponent) {
        return std::log1p(std::max<Real>(0.0, mantissa));
    }
    if (mantissa == 0.0) {
        return 0.0;
    }
    if (exponent <= std::numeric_limits<Real>::max_exponent) {
        return std::log1p(std::ldexp(mantissa, exponent));
    }
    // log(1 + x) = log(x) + log(1 + 1/x), without representing x.
    return std::log(mantissa) + exponent * std::numbers::ln2_v<Real> +
           std::log1p(std::ldexp(1.0 / mantissa, -exponent));
}

Real ReliabilityBranching::RankScore::gapFrom(RankScore winner) const {
    if (*this == winner) {
        return 0.0;
    }
    const Real aligned = exponent == winner.exponent || mantissa == 0.0
                             ? mantissa
                             : std::ldexp(mantissa, exponent - winner.exponent);
    return (winner.mantissa - aligned) / winner.mantissa;
}

ReliabilityBranching::RankScore ReliabilityBranching::directionalScore(BranchScoreMode mode,
                                                                       Real down_gain,
                                                                       Real up_gain) {
    if (mode == BranchScoreMode::Product) {
        if (down_gain == 0.0 || up_gain == 0.0) {
            return {0.0, RankScore::kZeroProductExponent};
        }
        int down_exp = 0;
        int up_exp = 0;
        int shift = 0;
        const Real down = std::frexp(down_gain, &down_exp);
        const Real up = std::frexp(up_gain, &up_exp);
        const Real mantissa = std::frexp(down * up, &shift);
        return {mantissa, down_exp + up_exp + shift};
    }
    const Real larger_gain = std::max(down_gain, up_gain);
    if (mode == BranchScoreMode::Balanced) {
        return {0.8 * std::min(down_gain, up_gain) + 0.2 * larger_gain};
    }
    return {larger_gain};
}

void BranchInferenceCoverageStats::recordArbitration(const BranchingSelection& selection,
                                                     Index chosen, Index baseline_chosen) {
    if (selection.inference_baseline >= 0 && chosen != baseline_chosen) {
        ++(selection.used_reliable_pseudocost ? reliable : fallback).surviving_changes;
    }
}

void BranchCutoffComparisonStats::recordArbitration(const BranchingSelection& selection,
                                                    Index chosen, Index baseline_chosen) {
    if (selection.cutoff_baseline >= 0 && chosen != baseline_chosen) {
        ++(selection.used_reliable_pseudocost ? reliable : fallback).surviving_changes;
    }
}

void ReliabilityBranching::compareInference(const BranchInferenceCoverage& coverage,
                                            std::span<const Candidate> candidates,
                                            RankScore winner_score, BranchingSelection& selection,
                                            BranchSelectionTrace* trace) {
    if (!winner_score.isFinite()) {
        return;
    }
    const Index winner = selection.variable;
    const bool reliable = selection.used_reliable_pseudocost;
    auto& path = reliable ? coverage.stats.reliable : coverage.stats.fallback;
    ++path.decisions;
    const auto weakerMean = [&](Index variable) -> std::optional<Real> {
        const auto columns = coverage.original_columns;
        const auto& sample = coverage.history[columns.empty() ? variable : columns[variable]];
        if (sample.down.samples < 4 || sample.up.samples < 4) {
            return std::nullopt;
        }
        return std::min(
            static_cast<Real>(sample.down.tightened_columns) /
                static_cast<Real>(sample.down.samples),
            static_cast<Real>(sample.up.tightened_columns) / static_cast<Real>(sample.up.samples));
    };

    enum class Evidence { None, Close, Ready, Favored };
    std::array<Evidence, InferenceCoveragePath::kGapPercents.size()> evidence{};
    const auto winner_mean = weakerMean(winner);
    const Candidate* best = nullptr;
    Real best_mean = winner_mean.value_or(0.0);
    Real competing_mean = best_mean;
    for (const auto& candidate : candidates) {
        if (candidate.var == winner || (reliable && !candidate.reliable) ||
            !candidate.pseudo_score.isFinite()) {
            continue;
        }
        const Real gap = candidate.pseudo_score.gapFrom(winner_score);
        if (gap > InferenceCoveragePath::kGapPercents.back() / 100.0) {
            continue;
        }
        Evidence observed = Evidence::Close;
        if (winner_mean) {
            if (const auto challenger_mean = weakerMean(candidate.var)) {
                observed = *challenger_mean > *winner_mean ? Evidence::Favored : Evidence::Ready;
                const bool best_tie = best != nullptr && *challenger_mean == best_mean &&
                                      candidate.winsHistoryTie(*best, false);
                if (coverage.select_by_inference && gap <= kNearTieRelativeGap) {
                    if (*challenger_mean > best_mean || best_tie) {
                        if (trace) {
                            competing_mean = best_mean;
                        }
                        best = &candidate;
                        best_mean = *challenger_mean;
                    } else if (trace) {
                        competing_mean = std::max(competing_mean, *challenger_mean);
                    }
                }
            }
        }
        for (std::size_t i = 0; i < evidence.size(); ++i) {
            if (gap <= InferenceCoveragePath::kGapPercents[i] / 100.0) {
                evidence[i] = std::max(evidence[i], observed);
            }
        }
    }
    for (std::size_t i = 0; i < evidence.size(); ++i) {
        path.bands[i].close += evidence[i] >= Evidence::Close;
        path.bands[i].ready += evidence[i] >= Evidence::Ready;
        path.bands[i].favored += evidence[i] == Evidence::Favored;
    }
    if (best != nullptr) {
        if (trace) {
            *trace = BranchSelectionTrace{BranchDecisionReason::InferenceOverride, winner,
                                          best_mean, competing_mean};
        }
        selection.inference_baseline = winner;
        selection.variable = best->var;
        ++path.selection_changes;
    }
}

Index ReliabilityBranching::compareCutoffs(const BranchCutoffComparison& comparison,
                                           std::span<const Candidate> candidates,
                                           RankScore winner_score,
                                           const BranchingSelection& selection,
                                           BranchSelectionTrace* trace) {
    if (!winner_score.isFinite()) {
        return -1;
    }
    const Index winner = selection.variable;
    const bool reliable = selection.used_reliable_pseudocost;
    auto& path = reliable ? comparison.stats.reliable : comparison.stats.fallback;
    ++path.decisions;
    const auto weakerRate = [&](Index variable) -> std::optional<Real> {
        const auto columns = comparison.original_columns;
        if (!columns.empty() && static_cast<std::size_t>(variable) >= columns.size()) {
            return std::nullopt;
        }
        const Index original = columns.empty() ? variable : columns[variable];
        if (original < 0 || static_cast<std::size_t>(original) >= comparison.history.size()) {
            return std::nullopt;
        }
        const auto& sample = comparison.history[original];
        if (sample.down.qualified_attempts < 4 || sample.up.qualified_attempts < 4) {
            return std::nullopt;
        }
        const auto rate = [](const MipDirectionalCutoffStats& direction) {
            return (static_cast<Real>(direction.cutoffs) + 1.0) /
                   (static_cast<Real>(direction.qualified_attempts) + 2.0);
        };
        return std::min(rate(sample.down), rate(sample.up));
    };

    const auto winner_rate = weakerRate(winner);
    if (!winner_rate) {
        return -1;
    }
    const Candidate* best = nullptr;
    Real best_rate = *winner_rate;
    Real competing_rate = best_rate;
    const RankScore minimum_score = winner_score.weightedBy(1.0 - kNearTieRelativeGap);
    for (const auto& candidate : candidates) {
        if (candidate.var == winner || (reliable && !candidate.reliable) ||
            !candidate.pseudo_score.isFinite() || candidate.pseudo_score < minimum_score) {
            continue;
        }
        const auto rate = weakerRate(candidate.var);
        if (!rate) {
            continue;
        }
        ++path.ready_pairs;
        const bool best_tie =
            best != nullptr && *rate == best_rate && candidate.winsHistoryTie(*best, true);
        if (*rate > best_rate || best_tie) {
            if (trace) {
                competing_rate = best_rate;
            }
            best = &candidate;
            best_rate = *rate;
        } else if (trace) {
            competing_rate = std::max(competing_rate, *rate);
        }
    }
    path.favored_decisions += best != nullptr;
    if (best != nullptr && comparison.select_by_cutoff && trace) {
        *trace = BranchSelectionTrace{BranchDecisionReason::CutoffOverride, winner, best_rate,
                                      competing_rate};
    }
    return best == nullptr ? -1 : best->var;
}

BranchingSelection ReliabilityBranching::select(DualSimplexSolver& lp, const LpProblem& problem,
                                                std::span<const Real> primal_values,
                                                std::span<const Real> col_lower,
                                                std::span<const Real> col_upper,
                                                Real node_objective, bool force_strong_branch,
                                                BranchingTelemetry& telemetry) {
    return selectWithConflictActivity(lp, problem, primal_values, col_lower, col_upper,
                                      node_objective, force_strong_branch, telemetry, {});
}

BranchingSelection ReliabilityBranching::selectWithConflictActivity(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity) {
    return selectWithInferenceCoverage(lp, problem, primal_values, col_lower, col_upper,
                                       node_objective, force_strong_branch, telemetry,
                                       conflict_activity, nullptr);
}

BranchingSelection ReliabilityBranching::selectWithInferenceCoverage(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity, const BranchInferenceCoverage* coverage) {
    return selectWithHistories(lp, problem, primal_values, col_lower, col_upper, node_objective,
                               force_strong_branch, telemetry, conflict_activity, {coverage});
}

BranchingSelection ReliabilityBranching::selectWithHistories(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity, BranchSelectionHistories histories) {
    return selectWithBranchTrace(lp, problem, primal_values, col_lower, col_upper, node_objective,
                                 force_strong_branch, telemetry, conflict_activity, histories,
                                 nullptr);
}

void BranchDualDegeneracyStats::record(std::optional<LpDualDegeneracy> measurement) {
    if (!measurement || measurement->eligible == 0) {
        ++unavailable;
        return;
    }
    const auto columns = static_cast<std::uint64_t>(measurement->eligible);
    const auto zeros = static_cast<std::uint64_t>(measurement->zero_reduced_cost);
    eligible += columns;
    zero_reduced_cost += zeros;
    ++histogram[10 * zeros / columns];
}

Real pseudocostNodeEstimate(const ReliabilityBranching& rule, const LpProblem& problem,
                            std::span<const Real> primal_values, Real lp_bound) {
    if (!std::isfinite(lp_bound)) {
        return lp_bound;
    }
    // Bound by col_type too: this is a public free function, so callers are
    // not guaranteed to hold MipSolver's num_cols == col_type.size() invariant.
    const Index n = std::min<Index>({problem.num_cols, static_cast<Index>(primal_values.size()),
                                     static_cast<Index>(problem.col_type.size())});
    Real penalty = 0.0;
    for (Index j = 0; j < n; ++j) {
        if (problem.col_type[j] == VarType::Continuous) {
            continue;
        }
        const Real value = primal_values[j];
        if (!std::isfinite(value)) {
            continue;
        }
        const Real frac = value - std::floor(value);
        if (frac <= kPseudocostEstimateIntTol || frac >= 1.0 - kPseudocostEstimateIntTol) {
            continue;
        }
        const Real down_gain = frac * rule.estimateCost(j, false);
        const Real up_gain = (1.0 - frac) * rule.estimateCost(j, true);
        const Real gain = std::min(down_gain, up_gain);
        if (std::isfinite(gain) && gain > 0.0) {
            penalty += gain;
        }
    }
    return lp_bound + penalty;
}

void InheritedBounds::tighten(std::span<Real> lower, std::span<Real> upper) const {
    for (const auto* list = this; list != nullptr; list = list->parent.get()) {
        list->visitOwn([&](std::uint32_t code, Real value) {
            const auto col = code / 2;
            if (code % 2 == 0) {
                lower[col] = std::max(lower[col], value);
            } else {
                upper[col] = std::min(upper[col], value);
            }
        });
    }
}

void InheritedBounds::add(std::uint32_t code, Real value) {
    using Limits = std::numeric_limits<std::int32_t>;
    if (value >= Limits::min() && value <= Limits::max() && value == std::trunc(value)) {
        bounds.push_back({code, static_cast<std::int32_t>(value)});
    } else {
        wide.push_back({code, value});
    }
}

std::shared_ptr<const InheritedBounds> boundsForChildren(
    const LpProblem& problem, std::shared_ptr<const InheritedBounds> parent,
    std::span<const Real> entry_lower, std::span<const Real> entry_upper,
    std::span<const Real> lower, std::span<const Real> upper, Real cutoff,
    std::span<const InheritedBounds::WideBound> reduced_cost) {
    const auto inherits = [&](std::size_t col) {
        return problem.col_type[col] == VarType::Integer ||
               problem.col_type[col] == VarType::Binary;
    };
    std::vector<std::uint32_t> tightened;  // InheritedBounds::Bound's codes.
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (!inherits(j)) {
            continue;
        }
        const auto code = 2 * static_cast<std::uint32_t>(j);
        if (lower[j] > entry_lower[j]) {
            tightened.push_back(code);
        }
        if (upper[j] < entry_upper[j]) {
            tightened.push_back(code + 1);
        }
    }
    if (tightened.empty()) {
        return parent;
    }
    InheritedBounds found;
    found.cutoff = cutoff;
    if (parent != nullptr) {
        found.cutoff = std::min(cutoff, parent->cutoff);
        if (parent->links < InheritedBounds::kMaxLinks) {
            found.links = parent->links + 1;
            found.parent = std::move(parent);
        } else {
            // Start a new chain: one list with every bound of the old one.
            for (const auto* list = parent.get(); list != nullptr; list = list->parent.get()) {
                list->visitOwn([&](std::uint32_t code, Real) { tightened.push_back(code); });
                found.reduced_cost.insert(found.reduced_cost.end(), list->reduced_cost.begin(),
                                          list->reduced_cost.end());
            }
            std::ranges::sort(tightened);
            const auto repeated = std::ranges::unique(tightened);
            tightened.erase(repeated.begin(), repeated.end());
        }
    }
    for (const auto code : tightened) {
        found.add(code, code % 2 == 0 ? lower[code / 2] : upper[code / 2]);
    }
    std::ranges::copy_if(reduced_cost, std::back_inserter(found.reduced_cost),
                         [&](const auto& bound) { return inherits(bound.code / 2); });
    found.bounds.shrink_to_fit();
    found.wide.shrink_to_fit();
    return std::make_shared<const InheritedBounds>(std::move(found));
}

namespace {

/// The caller adds at most `left_added` and `right_added` bound changes. The lists
/// are most of an open node's memory on some models, so they get no more room than
/// that: a push_back() onto a full list would double it (#1215).
std::pair<BnbNode, BnbNode> initializeChildren(BnbNode parent, std::size_t left_added,
                                               std::size_t right_added) {
    const std::size_t inherited = parent.bound_changes.size();
    BnbNode left;
    left.parent_id = parent.id;
    left.depth = parent.depth + 1;
    left.basis = parent.basis;
    left.estimate = parent.estimate;
    left.basis_rows = parent.basis_rows;
    left.tree_rows = parent.tree_rows;
    left.parent_objective = parent.lp_bound;
    left.bound_changes.reserve(inherited + left_added);
    left.bound_changes.assign(parent.bound_changes.begin(), parent.bound_changes.end());
    left.inherited_bounds = parent.inherited_bounds;
    left.local_cuts = parent.local_cuts;

    BnbNode right;
    right.parent_id = parent.id;
    right.depth = parent.depth + 1;
    right.basis = std::move(parent.basis);
    right.estimate = parent.estimate;
    right.basis_rows = parent.basis_rows;
    right.tree_rows = std::move(parent.tree_rows);
    right.parent_objective = parent.lp_bound;
    right.bound_changes = std::move(parent.bound_changes);
    right.bound_changes.reserve(inherited + right_added);
    right.inherited_bounds = std::move(parent.inherited_bounds);
    right.local_cuts = std::move(parent.local_cuts);

    return {std::move(left), std::move(right)};
}

}  // namespace

std::pair<BnbNode, BnbNode> createChildren(BnbNode parent, Index branch_var, Real branch_val) {
    auto [left, right] = initializeChildren(std::move(parent), 1, 1);
    left.branch = {branch_var, std::floor(branch_val), true, left.depth};
    right.branch = {branch_var, std::ceil(branch_val), false, right.depth};
    left.branch_value = right.branch_value = branch_val;
    left.bound_changes.push_back(left.branch);
    right.bound_changes.push_back(right.branch);
    return {std::move(left), std::move(right)};
}

std::vector<BnbNode> createSosChildren(BnbNode parent, std::span<const Index> left_excluded,
                                       std::span<const Index> right_excluded,
                                       std::span<const Real> lower, std::span<const Real> upper) {
    const Real bound = parent.lp_bound;
    auto [left, right] =
        initializeChildren(std::move(parent), 2 * left_excluded.size(), 2 * right_excluded.size());
    std::vector<BnbNode> children;
    children.reserve(2);
    const auto addSide = [&](BnbNode& child, std::span<const Index> excluded) {
        for (Index j : excluded) {
            if (lower[j] > 0.0 || upper[j] < 0.0) {
                return;
            }
            // Record both ends even when the node already has a zero bound:
            // temporary local tightenings need not carry over to its children.
            child.bound_changes.push_back({j, 0.0, true, child.depth});
            child.bound_changes.push_back({j, 0.0, false, child.depth});
        }
        child.lp_bound = bound;
        children.push_back(std::move(child));
    };
    addSide(left, left_excluded);
    addSide(right, right_excluded);
    return children;
}

}  // namespace mipx
