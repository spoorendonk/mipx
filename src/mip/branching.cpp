#include "mipx/branching.h"

#include "mipx/solve_clock.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#ifdef MIPX_HAS_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#endif

namespace mipx {

namespace {

/// Integrality tolerance used when deciding which variables contribute to the
/// pseudocost node estimate. Matches the branching/LP integrality tolerance.
constexpr Real kPseudocostEstimateIntTol = 1e-6;
constexpr Real kNearTieRelativeGap = 0.01;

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

Index MostFractionalBranching::select(std::span<const Real> primal_values,
                                      std::span<const VarType> var_types,
                                      std::span<const Real> col_lower,
                                      std::span<const Real> col_upper) const {
    Index best = -1;
    Real best_score = -1.0;  // Best = closest to 0.5.

    for (Index j = 0; j < static_cast<Index>(var_types.size()); ++j) {
        if (var_types[j] == VarType::Continuous)
            continue;
        // Skip fixed variables.
        if (col_lower[j] == col_upper[j])
            continue;

        Real val = primal_values[j];
        if (isIntegral(val))
            continue;

        Real frac = fractionality(val);
        // Score: closer to 0.5 is better. Use 0.5 - |frac - 0.5|.
        Real score = 0.5 - std::abs(frac - 0.5);
        if (score > best_score) {
            best_score = score;
            best = j;
        }
    }
    return best;
}

Index FirstFractionalBranching::select(std::span<const Real> primal_values,
                                       std::span<const VarType> var_types,
                                       std::span<const Real> col_lower,
                                       std::span<const Real> col_upper) const {
    for (Index j = 0; j < static_cast<Index>(var_types.size()); ++j) {
        if (var_types[j] == VarType::Continuous)
            continue;
        if (col_lower[j] == col_upper[j])
            continue;

        if (!isIntegral(primal_values[j])) {
            return j;
        }
    }
    return -1;
}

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
    budget_halvings_ = 3;
    yield_iterations_ = 0;
    yield_probed_ = 0;
    yield_paid_ = 0;
}

bool ReliabilityBranching::canBranchOnImplied(Index var, Real value, Real lower, Real upper) const {
    const Real down = std::floor(value);
    const Real up = std::ceil(value);
    return std::isfinite(value) && value - down > kImpliedMinDistance &&
           up - value > kImpliedMinDistance && down >= lower && up <= upper &&
           std::ranges::binary_search(implied_integers_, var);
}

void ReliabilityBranching::stepBudgetShare(const BranchingTelemetry& solve) {
    if (!budget_by_yield_ || spent_probe_iterations_ - yield_iterations_ < kYieldPeriod) {
        return;
    }
    const Int probed = solve.strong_branch_calls;
    const Int paid = solve.strong_branch_paid;
    const bool pays = 2 * (paid - yield_paid_) >= probed - yield_probed_;
    budget_halvings_ = std::clamp(budget_halvings_ + (pays ? -1 : 1), 0, 5);
    yield_iterations_ = spent_probe_iterations_;
    yield_probed_ = probed;
    yield_paid_ = paid;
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

Real ReliabilityBranching::hybridScore(Index var, Real down_gain, Real up_gain,
                                       Real average_cost) const {
    if (!inRange(var)) {
        return 0.0;
    }
    // HighsPseudocost::getScore, with its degeneracy factor at 1. Each term is
    // the product of the two sides over the squared average, mapped to [0, 1].
    static constexpr Real kMin = 1e-6;
    const auto term = [](Real down, Real up, Real average) {
        const Real product =
            std::max(up, kMin) * std::max(down, kMin) / std::max(kMin, average * average);
        return 1.0 - 1.0 / (1.0 + product);
    };
    const auto rate = [](std::int64_t cutoffs, std::int64_t samples) {
        return static_cast<Real>(cutoffs) /
               std::max<Real>(1.0, static_cast<Real>(cutoffs) + static_cast<Real>(samples));
    };
    const auto& costs = pseudocosts_[var];
    const auto& [down, up] = histories_[var];
    const Real conflict =
        term(conflictScore(var, false), conflictScore(var, true),
             total_conflict_ / (conflict_weight_ * static_cast<Real>(histories_.size())));
    const Real cutoff = term(rate(down.cutoffs, costs.down_count), rate(up.cutoffs, costs.up_count),
                             rate(total_cutoffs_, average_cost_.count));
    const Real inference = term(down.inferences.mean, up.inferences.mean, average_inferences_.mean);
    return term(down_gain, up_gain, average_cost) + 1e-2 * conflict + 1e-4 * (cutoff + inference);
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

BranchingSelection ReliabilityBranching::selectWithBranchTrace(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity, BranchSelectionHistories histories,
    BranchSelectionTrace* trace, const BranchSideCheck* refutes) {
    return selectWithProbeSink(
        lp, problem, primal_values, col_lower, col_upper, node_objective, force_strong_branch,
        strong_branch_probe_budget_, strong_branch_probe_threads_, 0, telemetry, conflict_activity,
        histories, trace, refutes,
        [&](const StrongBranchPseudocostSample& sample) { recordProbe(sample); });
}

BranchingSelection ReliabilityBranching::selectDeferred(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    Int probe_budget, BranchingTelemetry& telemetry,
    std::vector<StrongBranchPseudocostSample>& samples, Int probe_threads,
    const BranchSideCheck* refutes) const {
    return selectWithProbeSink(
        lp, problem, primal_values, col_lower, col_upper, node_objective, false, probe_budget,
        probe_threads < 0 ? strong_branch_probe_threads_ : probe_threads,
        telemetry.strong_branch_probe_iters, telemetry, {}, {}, nullptr, refutes,
        [&](const StrongBranchPseudocostSample& sample) { samples.push_back(sample); });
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

template <typename RecordProbe>
BranchingSelection ReliabilityBranching::selectWithProbeSink(
    DualSimplexSolver& lp, const LpProblem& problem, std::span<const Real> primal_values,
    std::span<const Real> col_lower, std::span<const Real> col_upper, Real node_objective,
    bool force_strong_branch, Int probe_budget, Int probe_threads,
    std::int64_t uncounted_probe_iterations, BranchingTelemetry& telemetry,
    std::span<const Real> conflict_activity, BranchSelectionHistories histories,
    BranchSelectionTrace* trace, const BranchSideCheck* refutes, RecordProbe record_probe) const {
    BranchingSelection selection;
    if (trace != nullptr) {
        *trace = {};
    }
    const bool every = probesEveryUnreliable() && !force_strong_branch;
    const bool rivals = probesRivals() && !force_strong_branch && probe_budget >= 2;
    if (every && probe_budget >= 2) {
        probe_budget = std::max(probe_budget, kEveryProbeBudget);
    }
    const Int max_candidates = every ? kEveryMaxCandidates : strong_branch_max_candidates_;
    ++telemetry.selections;
    const Int needed_at_start = probeReliability(uncounted_probe_iterations);
    telemetry.strong_branch_over_budget += needed_at_start == 0;

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<std::size_t>(problem.num_cols));
    const bool hybrid = score_mode_ == BranchScoreMode::Hybrid;
    const bool score_conflicts =
        !hybrid && conflict_activity.size() == static_cast<std::size_t>(problem.num_cols);

    const auto addCandidate = [&](Index j, bool implied) {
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
        c.reliable = isReliable(j, needed_at_start);
        c.down_gain = down_dist * safeDownCost(j);
        c.up_gain = up_dist * safeUpCost(j);
        candidates.push_back(c);
    };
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
        return selection;
    for (const Index j : implied_integers_) {
        if (canBranchOnImplied(j, primal_values[j], col_lower[j], col_upper[j])) {
            addCandidate(j, true);
        }
    }

    if (histories.dual_degeneracy != nullptr) {
        histories.dual_degeneracy->record(lp.measureDualDegeneracy());
    }

    if (symmetry_manager_ != nullptr) {
        std::vector<Candidate> filtered;
        filtered.reserve(candidates.size());
        for (const auto& c : candidates) {
            if (isCanonicalCandidate(c.var, primal_values)) {
                filtered.push_back(c);
            }
        }
        if (!filtered.empty()) {
            candidates.swap(filtered);
        }
    }

    auto mode = score_mode_;
    if (mode == BranchScoreMode::Product && std::ranges::any_of(candidates, [](const Candidate& c) {
            return !std::isfinite(c.down_gain) || !std::isfinite(c.up_gain);
        })) {
        mode = BranchScoreMode::LargerGain;
    }

    // Bound the conflict boost so LP gains remain relevant.
    const auto conflictWeight = [&](Index variable) {
        return 2.0 - 1.0 / (1.0 + std::max<Real>(0.0, conflict_activity[variable]));
    };
    const auto makeShortlist = [&] {
        for (auto& c : candidates) {
            if (hybrid) {
                c.prefilter_score = hybridScore(c.var, c.down_gain, c.up_gain);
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
            markRivals(listed, needed_at_start);
        }
        return std::span<const Candidate>(listed);
    };
    auto shortlist = makeShortlist();
    const auto bestReliable = [&]() -> const Candidate* {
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
    };

    const bool may_retry = mode == BranchScoreMode::Product && probe_budget >= 2;
    const Candidate* best_reliable = bestReliable();

    struct ProbeOutcome {
        LpResult result;
        std::optional<ChildSplit> split{};
    };
    struct CachedProbe {
        Index variable;
        bool up;
        ProbeOutcome outcome;
    };
    struct LookaheadPair {
        Index col;
        Real split_value;
        RankScore score;
        std::optional<ChildSplit> down;
        std::optional<ChildSplit> up;
    };
    std::vector<CachedProbe> cached_probes;
    std::vector<StrongBranchPseudocostSample> pending_samples;
    Int fresh_probes_remaining = probe_budget;
    Int lookahead_remaining = histories.tree_lookahead_probe_cap;
    const bool lookahead = lookahead_remaining > 0 && !force_strong_branch;
    Int distinct_probed = 0;
    std::int64_t selection_probe_iterations = uncounted_probe_iterations;
    bool started_probing = false;
    const bool until_best = probesUntilBestReliable() && !force_strong_branch;
    // The node's basis with its factors (#890), for the probes of both passes.
    std::optional<DualSimplexSolver::KeptBasis> kept_basis;
    const bool keep_weights = probe_start_ == ProbeStart::FactorsAndWeights;
    const auto countProbeStart = [&](const DualSimplexSolver& probe_lp) {
        telemetry.strong_branch_refactors += probe_lp.getRefactorStats().total();
        telemetry.strong_branch_kept_starts += probe_lp.basisStartStats().kept_factors;
    };
    const auto strongWinner = [&]() -> std::optional<Index> {
        // One stopped at the LP's objective cutoff closes its side as well.
        const auto closesSide = [](const LpResult& probe) {
            return probe.status == Status::Infeasible || probe.status == Status::ObjectiveCutoff;
        };
        struct ProbedPair {
            Index variable;
            Real value;
            Real down_gain;
            Real up_gain;
            ProbeOutcome down;
            ProbeOutcome up;
        };
        std::vector<ProbedPair> pairs;
        // The column that the pseudocosts alone would take.
        const Index predicted =
            std::ranges::max_element(shortlist, [](const Candidate& a, const Candidate& b) {
                return b.pseudo_score > a.pseudo_score;
            })->var;
        Real average_cost = averagePseudoCost();
        const auto pairRank = [&](Index variable, Real down_gain, Real up_gain, Int closed_sides) {
            if (!hybrid) {
                const auto score = directionalScore(mode, down_gain, up_gain);
                // Against predictions, which carry the conflict weight.
                return until_best && score_conflicts ? score.weightedBy(conflictWeight(variable))
                                                     : score;
            }
            // HiGHS branches at once on a column with a closed side. The score
            // stays below 1.02, so 2 per closed side ranks those columns first.
            return RankScore{hybridScore(variable, down_gain, up_gain, average_cost) +
                             2.0 * static_cast<Real>(closed_sides)};
        };
        const auto pairScoreOf = [&](const ProbedPair& pair) {
            return pairRank(pair.variable, pair.down_gain, pair.up_gain,
                            closesSide(pair.down.result) + closesSide(pair.up.result));
        };
        // Hybrid ranks every pair under one average cost, which counts this
        // pass's own samples: the first pass at the root has no others.
        const auto updateAverageCost = [&] {
            RunningMean average = average_cost_;
            for (const auto& sample : pending_samples) {
                if (!sample.cutoff && !sample.limited) {
                    average.add(sample.gain_per_unit);
                }
            }
            average_cost = average.meanOr(pseudocost_fallback_);
        };

        // Probing until the best-scored column is settled (#920). A column is
        // settled by its samples, whose count the LP budget lowers as this
        // selection spends it, or by a probe here, whatever the probe's status:
        // one stopped at its iteration limit may leave no sample.
        std::vector<Index> skipped;
        const auto rescore = [&] {
            const Int needed = probeReliability(selection_probe_iterations);
            if (hybrid) {
                updateAverageCost();
            }
            for (auto& c : std::span(candidates).first(shortlist.size())) {
                if (std::ranges::contains(pairs, c.var, &ProbedPair::variable)) {
                    // It goes by its probes, also where an earlier rescoring,
                    // before they were complete, found it reliable.
                    c.reliable = false;
                    continue;
                }
                c.reliable = isReliable(c, needed);
                if (hybrid) {
                    // A side without a sample takes the average cost as it is now.
                    const Real down =
                        downReliability(c.var) > 0 ? c.down_gain : c.down_dist * average_cost;
                    const Real up = upReliability(c.var) > 0 ? c.up_gain : c.up_dist * average_cost;
                    c.objective_score =
                        c.pseudo_score = {hybridScore(c.var, down, up, average_cost)};
                }
            }
        };
        const auto nextUnsettled = [&]() -> const Candidate* {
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
            for (const auto& c : shortlist) {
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
            return next != nullptr && (every || !settled || next->pseudo_score > *settled)
                       ? next
                       : nullptr;
        };
        auto in_order = shortlist.begin();
        const auto nextCandidate = [&]() -> const Candidate* {
            if (until_best) {
                // The pass after a product pass first takes over the columns
                // probed there, which are settled whatever they are predicted.
                for (const auto& c : shortlist) {
                    if (std::ranges::contains(cached_probes, c.var, &CachedProbe::variable) &&
                        !std::ranges::contains(pairs, c.var, &ProbedPair::variable) &&
                        !std::ranges::contains(skipped, c.var)) {
                        return &c;
                    }
                }
                return nextUnsettled();
            }
            while (in_order != shortlist.end()) {
                const Candidate& c = *in_order++;
                if (force_strong_branch || !c.reliable) {
                    return &c;
                }
            }
            return nullptr;
        };

        if (probe_budget < 2 || (!until_best && !force_strong_branch && best_reliable != nullptr)) {
            return -1;
        }
        const Candidate* next = nextCandidate();
        if (until_best && next == nullptr) {
            best_reliable = bestReliable();
            return -1;
        }
        telemetry.strong_branch_calls += !started_probing;
        started_probing = true;
        struct Timer {
            double& seconds;
            const SolveClock::time_point start = SolveClock::now();
            ~Timer() {
                seconds += std::chrono::duration<double>(SolveClock::now() - start).count();
            }
        } timer{telemetry.strong_branch_seconds};

        const auto saved_basis = lp.getBasis();
        if (probe_start_ != ProbeStart::Basis && !kept_basis) {
            kept_basis = lp.keepBasis();
        }
        const Int old_limit = lp.getIterationLimit();
        lp.setIterationLimit(strong_branch_iter_limit_);

        const auto& options = lp.getOptions();
        const auto deadline =
            options.stop_flag ? options.deadline.orStop(options.stop_flag) : options.deadline;
        const auto cachedResult = [&](Index variable, bool up) -> const ProbeOutcome* {
            const auto cached = std::ranges::find_if(cached_probes, [&](const CachedProbe& p) {
                return p.variable == variable && p.up == up;
            });
            return cached == cached_probes.end() ? nullptr : &cached->outcome;
        };
        // Planned probes (#798), run on copies of the node's LP, and their
        // outcomes: all of this pass's fresh probes, before the loop below, or
        // with until_best one candidate's at a time, inside it.
        struct PlannedProbe {
            Index variable;
            bool up;
            Real lower;
            Real upper;
        };
        const bool planned_probing = probe_threads > 0;
        std::vector<PlannedProbe> planned;
        std::vector<ProbeOutcome> planned_outcomes;
        const auto plannedResult = [&](Index variable, bool up) -> const ProbeOutcome* {
            for (std::size_t i = 0; i < planned.size(); ++i) {
                if (planned[i].variable == variable && planned[i].up == up) {
                    return &planned_outcomes[i];
                }
            }
            return nullptr;
        };
        const auto countFreshProbe = [&](Index variable, bool up, const ProbeOutcome& outcome) {
            --fresh_probes_remaining;
            selection_probe_iterations += outcome.result.iterations;
            if (mode == BranchScoreMode::Product) {
                cached_probes.push_back({variable, up, outcome});
            }
        };
        const auto probeDirection = [&](const Candidate& c, bool up, Real lower, Real upper,
                                        const ProbeOutcome* cached) {
            if (cached != nullptr) {
                return *cached;
            }
            if (const ProbeOutcome* outcome =
                    planned_probing ? plannedResult(c.var, up) : nullptr) {
                if (!until_best) {
                    countFreshProbe(c.var, up, *outcome);
                }
                return *outcome;
            }
            telemetry.strong_branch_unplanned_probes += planned_probing;
            if (!kept_basis || !lp.returnToBasis(*kept_basis, keep_weights)) {
                lp.setBasis(saved_basis);
            }
            lp.setColBounds(c.var, lower, upper);
            const auto probe = lp.solve();
            countProbeStart(lp);
            ++telemetry.strong_branch_probes;
            telemetry.strong_branch_probe_iters += probe.iterations;
            telemetry.strong_branch_probe_work_units += probe.work_units;
            telemetry.strong_branch_cutoffs += probe.status == Status::ObjectiveCutoff;
            ProbeOutcome outcome{probe};
            if (lookahead && probe.status == Status::Optimal && std::isfinite(probe.objective) &&
                !deadline.passed()) {
                outcome.split =
                    firstChildSplit(lp, problem, col_lower, col_upper, c.var, lower, upper);
            }
            lp.setColBounds(c.var, col_lower[c.var], col_upper[c.var]);
            countFreshProbe(c.var, up, outcome);
            return outcome;
        };
        const auto probeGain = [&](const LpResult& probe, Real predicted) {
            if (hybrid) {
                // A closed side ranks by rankPair()'s bonus, and by the gain
                // expected of it only among columns with as many closed sides.
                if (closesSide(probe)) {
                    return predicted;
                }
                const Real gain = probe.objective - node_objective;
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
                const Real gain = probe.objective - node_objective;
                return mode == BranchScoreMode::Product && !std::isfinite(gain)
                           ? gain
                           : std::max<Real>(0.0, gain);
            }
            return predicted;
        };
        const bool replay = may_retry && mode != BranchScoreMode::Product;
        const auto record = [&](const Candidate& c, bool up, const LpResult& probe, Real gain) {
            if (probe.status == Status::ObjectiveCutoff) {
                if (std::ranges::none_of(selection.closed_sides, [&](const auto& side) {
                        return side.variable == c.var && side.up == up;
                    })) {
                    selection.closed_sides.push_back({c.var, up, probe.objective});
                }
                // The pseudocost gets the gain that was proved, not the score
                // of a closed side, which says more about the incumbent.
                gain = std::max<Real>(0.0, probe.objective - node_objective);
            }
            if (hybrid) {
                if (closesSide(probe)) {
                    pending_samples.push_back({c.var, up, 0.0, true});
                } else if (probe.status == Status::Optimal &&
                           std::isfinite(probe.objective - node_objective)) {
                    pending_samples.push_back({c.var, up, gain / (up ? c.up_dist : c.down_dist)});
                } else if (every && probe.status == Status::IterLimit) {
                    pending_samples.push_back({c.var, up, 0.0, false, true});
                }
                return;
            }
            const StrongBranchPseudocostSample sample{c.var, up,
                                                      gain / (up ? c.up_dist : c.down_dist)};
            if (score_mode_ != BranchScoreMode::Product) {
                record_probe(sample);
                ++telemetry.pseudocost_updates_strong;
                return;
            }
            const bool observed =
                probe.status == Status::Infeasible ||
                ((probe.status == Status::Optimal || probe.status == Status::ObjectiveCutoff) &&
                 std::isfinite(probe.objective - node_objective));
            // Without a count it would stay a rival at every node.
            const bool limited = rivals && probe.status == Status::IterLimit;
            if ((limited || (observed && std::isfinite(sample.gain_per_unit))) &&
                !(replay && std::ranges::any_of(pending_samples, [&](const auto& previous) {
                      return previous.variable == c.var && previous.up_direction == up;
                  }))) {
                pending_samples.push_back(
                    limited ? StrongBranchPseudocostSample{c.var, up, 0.0, false, true} : sample);
            }
        };

        std::optional<Index> winner = -1;
        std::optional<RankScore> best_score;
        std::optional<RankScore> competing_score;
        std::array<std::optional<LookaheadPair>, 2> lookahead_pairs;
        const auto isImplied = [&](Index variable) {
            return std::ranges::binary_search(implied_integers_, variable);
        };
        const auto consider = [&](Index variable, RankScore score) {
            const bool wins_tie = !implied_integers_.empty() && best_score == score &&
                                  isImplied(*winner) && !isImplied(variable);
            if (wins_tie || score > best_score.value_or(RankScore{-kInf, score.exponent})) {
                if (trace) {
                    competing_score = best_score;
                }
                best_score = score;
                winner = variable;
            } else if (trace && (!competing_score || score > *competing_score)) {
                competing_score = score;
            }
        };
        const auto rankPair = [&](ProbedPair& pair) {
            const auto& down = pair.down.result;
            const auto& up = pair.up.result;
            const auto score = pairScoreOf(pair);
            consider(pair.variable, score);
            if (!lookahead || down.status != Status::Optimal || up.status != Status::Optimal ||
                !std::isfinite(down.objective) || !std::isfinite(up.objective) ||
                !score.isFinite()) {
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
        };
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
        const auto candidateProbes = [&](const Candidate& c, Int fresh_remaining,
                                         Int distinct) -> CandidateProbes {
            CandidateProbes p{};
            p.orig_lb = col_lower[c.var];
            p.orig_ub = col_upper[c.var];
            p.down_ub = std::floor(c.value);
            p.up_lb = std::ceil(c.value);
            p.solve_down = p.down_ub >= p.orig_lb - 1e-12;
            p.solve_up = p.up_lb <= p.orig_ub + 1e-12;
            p.cached_down = replay ? cachedResult(c.var, false) : nullptr;
            p.cached_up = replay ? cachedResult(c.var, true) : nullptr;
            const Int fresh_needed =
                (p.solve_down && p.cached_down == nullptr) + (p.solve_up && p.cached_up == nullptr);
            p.new_candidate =
                fresh_needed > 0 && p.cached_down == nullptr && p.cached_up == nullptr;
            p.skip = replay && (fresh_needed > fresh_remaining ||
                                (p.new_candidate && distinct >= max_candidates));
            return p;
        };
        const auto planProbes = [&](const Candidate& c, const CandidateProbes& p) -> Int {
            const auto before = planned.size();
            if (p.solve_down && p.cached_down == nullptr) {
                planned.push_back({c.var, false, p.orig_lb, p.down_ub});
            }
            if (p.solve_up && p.cached_up == nullptr) {
                planned.push_back({c.var, true, p.up_lb, p.orig_ub});
            }
            return static_cast<Int>(planned.size() - before);
        };
        // Whether the bound left by refuting a side is news to the node. An LP
        // value just outside the column's bounds leaves the bound it has, and
        // a node tightened by that would meet the same point again, forever.
        const auto refutingTightens = [](const CandidateProbes& p, bool up) {
            return up ? p.down_ub < p.orig_ub : p.up_lb > p.orig_lb;
        };
        // Stop at a side that needs no LP to be refuted (#921). It leaves the
        // sample of an infeasible one.
        const auto refuteUnsolved = [&](const Candidate& c, const CandidateProbes& p) {
            if (refutes == nullptr) {
                return false;
            }
            for (const bool up : {false, true}) {
                if ((up ? p.cached_up : p.cached_down) != nullptr || !refutingTightens(p, up)) {
                    continue;
                }
                const bool empty = !(up ? p.solve_up : p.solve_down);
                if (empty || (*refutes)(c.var, up, up ? p.up_lb : p.down_ub)) {
                    const LpResult closed{Status::Infeasible};
                    record(c, up, closed, probeGain(closed, up ? c.up_gain : c.down_gain));
                    selection.refuted = {c.var, up, RefutedBy::Propagation};
                    return true;
                }
            }
            return false;
        };
        const auto refutedByProbe = [&](const Candidate& c, const CandidateProbes& p, bool up,
                                        const LpResult& probe) {
            if (refutes == nullptr || !closesSide(probe) || !refutingTightens(p, up)) {
                return false;
            }
            selection.refuted = {
                c.var, up,
                probe.status == Status::ObjectiveCutoff ? RefutedBy::Cutoff : RefutedBy::Lp};
            return true;
        };
        const auto runPlan = [&] {
            // Each probe starts from a copy of the node's LP as it stands
            // now, so its outcome depends on its bounds alone, not on the
            // thread that ran it or the probes that ran before it.
            planned_outcomes.assign(planned.size(), ProbeOutcome{});
            if (kept_basis && !planned.empty()) {
                // The copies take the factors along, but not their count.
                static_cast<void>(lp.returnToBasis(*kept_basis, keep_weights));
                telemetry.strong_branch_refactors += lp.takePendingRefactors();
            }
            std::vector<std::pair<Int, bool>> planned_starts(planned.size());
            const auto runPlanned = [&](DualSimplexSolver& probe_lp, std::size_t i) {
                const auto& p = planned[i];
                probe_lp = lp;
                probe_lp.setColBounds(p.variable, p.lower, p.upper);
                auto& outcome = planned_outcomes[i];
                outcome.result = probe_lp.solve();
                planned_starts[i] = {probe_lp.getRefactorStats().total(),
                                     probe_lp.basisStartStats().kept_factors};
                if (lookahead && outcome.result.status == Status::Optimal &&
                    std::isfinite(outcome.result.objective) && !deadline.passed()) {
                    outcome.split = firstChildSplit(probe_lp, problem, col_lower, col_upper,
                                                    p.variable, p.lower, p.upper);
                }
            };
            const auto shares = static_cast<std::size_t>(
                std::min<std::size_t>(static_cast<std::size_t>(probe_threads), planned.size()));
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
                telemetry.strong_branch_refactors += refactors;
                telemetry.strong_branch_kept_starts += kept_start;
            }
            for (const auto& outcome : planned_outcomes) {
                ++telemetry.strong_branch_probes;
                ++telemetry.strong_branch_planned_probes;
                telemetry.strong_branch_probe_iters += outcome.result.iterations;
                telemetry.strong_branch_probe_work_units += outcome.result.work_units;
                telemetry.strong_branch_cutoffs += outcome.result.status == Status::ObjectiveCutoff;
            }
            if (until_best) {
                // Both sides of one column are solved by now, and count even
                // where the down side ends the pass.
                for (std::size_t i = 0; i < planned.size(); ++i) {
                    countFreshProbe(planned[i].variable, planned[i].up, planned_outcomes[i]);
                }
            }
        };
        if (planned_probing && !until_best) {
            Int plan_remaining = probe_budget;
            Int plan_fresh = fresh_probes_remaining;
            Int plan_distinct = distinct_probed;
            for (const auto& c : shortlist) {
                if (plan_remaining < 2)
                    break;
                if (!force_strong_branch && c.reliable)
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
            if (!selection.refuted) {
                runPlan();
            }
        }

        Int remaining = probe_budget;
        for (; next != nullptr && remaining >= 2 && !selection.refuted; next = nextCandidate()) {
            const Candidate& c = *next;
            const auto probes = candidateProbes(c, fresh_probes_remaining, distinct_probed);
            const auto& [orig_lb, orig_ub, down_ub, up_lb, solve_down, solve_up, cached_down,
                         cached_up, new_candidate, skip] = probes;
            if (skip) {
                skipped.push_back(c.var);
                continue;
            }
            // A plan made above has checked its columns already.
            if ((!planned_probing || until_best) && refuteUnsolved(c, probes)) {
                break;
            }
            distinct_probed += new_candidate;
            if (planned_probing && until_best) {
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
            if (mode == BranchScoreMode::Product && !std::isfinite(down_gain)) {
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
                if (hybrid ? closesSide(down) : down_gain >= kStrongInfeasibleGain) {
                    pairs.push_back({c.var, c.value, down_gain, 0.0, down_outcome,
                                     ProbeOutcome{{Status::TimeLimit}}});
                }
                break;
            }
            const Real up_gain = probeGain(up, c.up_gain);
            if (mode == BranchScoreMode::Product && !std::isfinite(up_gain)) {
                winner.reset();
                break;
            }
            record(c, true, up, up_gain);
            if (refutedByProbe(c, probes, true, up)) {
                break;
            }
            --remaining;
            pairs.push_back({c.var, c.value, down_gain, up_gain, std::move(down_outcome),
                             std::move(up_outcome)});
        }
        if (selection.refuted) {
            ++telemetry.strong_branch_paid;
            lp.setIterationLimit(old_limit);
            lp.setBasis(saved_basis);
            return selection.refuted->variable;
        }
        if (until_best) {
            rescore();
        } else if (hybrid) {
            updateAverageCost();
        }
        if (winner) {
            for (auto& pair : pairs) {
                rankPair(pair);
            }
        }
        if (until_best && winner) {
            best_reliable = bestReliable();
            if (best_reliable != nullptr) {
                const auto score = best_reliable->pseudo_score;
                const bool wins_tie =
                    !best_reliable->implied && best_score == score && isImplied(*winner);
                if (!best_score || wins_tie || score > *best_score) {
                    winner = -1;
                } else if (trace && (!competing_score || score > *competing_score)) {
                    competing_score = score;
                }
            }
        }
        const bool closed_side = std::ranges::any_of(pairs, [&](const ProbedPair& p) {
            return closesSide(p.down.result) || closesSide(p.up.result);
        });
        const auto predicted_pair = std::ranges::find(pairs, predicted, &ProbedPair::variable);
        const auto predicted_score = [&] {
            if (predicted_pair != pairs.end()) {
                return pairScoreOf(*predicted_pair);
            }
            const auto unprobed = std::ranges::find(shortlist, predicted, &Candidate::var);
            // On the scale of the pairs, which without until_best leaves out
            // the conflict weight.
            return until_best ? unprobed->pseudo_score
                              : pairRank(predicted, unprobed->down_gain, unprobed->up_gain, 0);
        }();
        bool beats_predicted = false;
        if (winner) {
            const auto taken_score =
                *winner < 0 && best_reliable != nullptr ? best_reliable->pseudo_score : best_score;
            beats_predicted = taken_score && *taken_score > predicted_score;
        }

        if (trace && best_score) {
            *trace = BranchSelectionTrace{
                BranchDecisionReason::StrongProbe, -1, best_score->traceValue(),
                competing_score ? competing_score->traceValue() : std::nullopt};
        }

        auto& stats = telemetry.tree_lookahead;
        const auto grandchildBound = [&](const ChildSplit& split, Real lower,
                                         Real upper) -> std::optional<Real> {
            if (deadline.passed()) {
                return std::nullopt;
            }
            if (lower > upper) {
                return kInf;
            }
            if (lookahead_remaining == 0) {
                return std::nullopt;
            }
            --lookahead_remaining;
            lp.setColBounds(split.col, lower, upper);
            lp.setBasis(split.basis);
            const auto result = lp.solve();
            ++stats.lp_solves;
            stats.lp_iterations += result.iterations;
            stats.lp_work_units += result.work_units;
            std::optional<Real> bound;
            if (!deadline.passed()) {
                if (result.status == Status::Infeasible) {
                    bound = kInf;  // Dual simplex validates the infeasibility ray.
                } else if (result.status == Status::Optimal) {
                    bound = lp.checkedOptimalObjective();
                } else if (result.status == Status::ObjectiveCutoff) {
                    bound = result.objective;
                }
            }
            lp.setColBounds(split.col, split.lower, split.upper);
            return bound;
        };
        const auto childGain = [&](const LookaheadPair& pair, bool up) -> std::optional<Real> {
            const auto& split = up ? *pair.up : *pair.down;
            lp.setColBounds(pair.col, up ? std::ceil(pair.split_value) : col_lower[pair.col],
                            up ? col_upper[pair.col] : std::floor(pair.split_value));
            const auto down_bound =
                grandchildBound(split, split.lower, std::min(split.upper, std::floor(split.value)));
            const auto up_bound =
                down_bound ? grandchildBound(split, std::max(split.lower, std::ceil(split.value)),
                                             split.upper)
                           : std::nullopt;
            lp.setColBounds(pair.col, col_lower[pair.col], col_upper[pair.col]);
            if (!down_bound || !up_bound) {
                return std::nullopt;
            }
            const Real bound = std::min(*down_bound, *up_bound);
            if (bound == kInf) {
                return hybrid ? kInf : kStrongInfeasibleGain;
            }
            const Real gain = bound - node_objective;
            return std::isfinite(gain) ? std::optional{std::max<Real>(0.0, gain)} : std::nullopt;
        };
        const auto pairScore = [&](const LookaheadPair& pair) -> std::optional<RankScore> {
            const auto down = childGain(pair, false);
            const auto up = down ? childGain(pair, true) : std::nullopt;
            if (!up) {
                return std::nullopt;
            }
            const auto closed = [&](Real gain) { return hybrid && gain == kInf; };
            return pairRank(pair.col, closed(*down) ? 0.0 : *down, closed(*up) ? 0.0 : *up,
                            closed(*down) + closed(*up));
        };
        // A reliable column that scores above the second pair is the runner-up,
        // and has no probe to look ahead from.
        const bool second_pair_is_next =
            lookahead_pairs[1] && !(until_best && best_reliable != nullptr &&
                                    best_reliable->pseudo_score > lookahead_pairs[1]->score);
        if (winner && lookahead_pairs[0] && second_pair_is_next &&
            *winner == lookahead_pairs[0]->col && std::isfinite(node_objective) &&
            std::ranges::all_of(lookahead_pairs,
                                [](const auto& pair) { return pair->down && pair->up; })) {
            const auto baseline = pairScore(*lookahead_pairs[0]);
            const auto challenger = baseline ? pairScore(*lookahead_pairs[1]) : std::nullopt;
            if (challenger && !deadline.passed()) {
                ++stats.comparisons;
                if (*challenger > *baseline) {
                    if (trace) {
                        *trace =
                            BranchSelectionTrace{BranchDecisionReason::TreeLookahead, *winner,
                                                 challenger->traceValue(), baseline->traceValue()};
                    }
                    winner = lookahead_pairs[1]->col;
                    beats_predicted = predicted_pair != pairs.end() ? *winner != predicted
                                                                    : *challenger > predicted_score;
                    ++stats.selection_changes;
                }
            }
        }
        // A pass that is run again in another score mode counts then.
        telemetry.strong_branch_paid += winner && (closed_side || beats_predicted);
        lp.setIterationLimit(old_limit);
        lp.setBasis(saved_basis);
        return winner;
    };

    auto best_strong = strongWinner();
    if (!best_strong) {
        // Rebuild the shortlist before ranking. Reuse matching outcomes
        // and share the physical solve and candidate caps across both passes.
        mode = BranchScoreMode::LargerGain;
        shortlist = makeShortlist();
        best_reliable = bestReliable();
        best_strong = strongWinner();
    }
    // The ranking can discard a candidate, but a completed direction still
    // supplies one valid observation from the LP that was actually solved.
    for (const auto& sample : pending_samples) {
        record_probe(sample);
        telemetry.pseudocost_updates_strong += !sample.cutoff && !sample.limited;
    }
    if (best_strong.value_or(-1) >= 0) {
        selection.variable = *best_strong;
        return selection;
    }

    const auto recordPrediction = [&](const Candidate& winner, bool reliable) {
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
            reliable ? BranchDecisionReason::ReliablePrediction : BranchDecisionReason::Fallback,
            -1, winner.pseudo_score.traceValue(),
            competing ? competing->traceValue() : std::nullopt};
    };

    const auto observeHistories = [&](RankScore winner_score) {
        const auto* cutoff = histories.cutoff;
        const bool score_cutoffs = cutoff != nullptr && cutoff->select_by_cutoff;
        const Index cutoff_candidate =
            cutoff != nullptr ? compareCutoffs(*cutoff, shortlist, winner_score, selection, trace)
                              : -1;
        if (histories.inference != nullptr) {
            auto inference = *histories.inference;
            inference.select_by_inference &= !score_cutoffs;
            compareInference(inference, shortlist, winner_score, selection, trace);
        }
        if (score_cutoffs && cutoff_candidate >= 0) {
            selection.cutoff_baseline = selection.variable;
            selection.variable = cutoff_candidate;
            auto& stats = cutoff->stats;
            ++(selection.used_reliable_pseudocost ? stats.reliable : stats.fallback)
                  .selection_changes;
        }
    };
    const auto diversify = [&](const Candidate& winner) {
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
                *trace = BranchSelectionTrace{BranchDecisionReason::RestartDiversification,
                                              winner.var, best_score, competing_score};
            }
            selection.restart_baseline = winner.var;
            selection.variable = selected;
        }
    };
    if (best_reliable != nullptr) {
        selection.variable = best_reliable->var;
        selection.used_pseudocost = true;
        selection.used_reliable_pseudocost = true;
        recordPrediction(*best_reliable, true);
        observeHistories(best_reliable->pseudo_score);
        diversify(*best_reliable);
        ++telemetry.pseudocost_uses;
        ++telemetry.pseudocost_hits;
        return selection;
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
    return selection;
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
    std::span<const Real> lower, std::span<const Real> upper, Real cutoff) {
    std::vector<std::uint32_t> tightened;  // InheritedBounds::Bound's codes.
    for (Index j = 0; j < problem.num_cols; ++j) {
        if (problem.col_type[j] != VarType::Integer && problem.col_type[j] != VarType::Binary) {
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
            }
            std::ranges::sort(tightened);
            const auto repeated = std::ranges::unique(tightened);
            tightened.erase(repeated.begin(), repeated.end());
        }
    }
    for (const auto code : tightened) {
        found.add(code, code % 2 == 0 ? lower[code / 2] : upper[code / 2]);
    }
    found.bounds.shrink_to_fit();
    found.wide.shrink_to_fit();
    return std::make_shared<const InheritedBounds>(std::move(found));
}

namespace {

std::pair<BnbNode, BnbNode> initializeChildren(BnbNode parent) {
    BnbNode left;
    left.parent_id = parent.id;
    left.depth = parent.depth + 1;
    left.basis = parent.basis;
    left.estimate = parent.estimate;
    left.basis_rows = parent.basis_rows;
    left.tree_rows = parent.tree_rows;
    left.parent_objective = parent.lp_bound;
    left.bound_changes = parent.bound_changes;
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
    right.inherited_bounds = std::move(parent.inherited_bounds);
    right.local_cuts = std::move(parent.local_cuts);

    return {std::move(left), std::move(right)};
}

}  // namespace

std::pair<BnbNode, BnbNode> createChildren(BnbNode parent, Index branch_var, Real branch_val) {
    auto [left, right] = initializeChildren(std::move(parent));
    left.branch = {branch_var, std::floor(branch_val), true, left.depth};
    right.branch = {branch_var, std::ceil(branch_val), false, right.depth};
    left.branch_value = right.branch_value = branch_val;
    left.bound_changes.push_back(left.branch);
    right.bound_changes.push_back(right.branch);
    return {std::move(left), std::move(right)};
}

std::vector<BnbNode> createSos2Children(BnbNode parent, std::span<const Index> members,
                                        std::size_t split, std::span<const Real> lower,
                                        std::span<const Real> upper) {
    return createSosChildren(std::move(parent), members.subspan(split + 1), members.first(split),
                             lower, upper);
}

std::vector<BnbNode> createSosChildren(BnbNode parent, std::span<const Index> left_excluded,
                                       std::span<const Index> right_excluded,
                                       std::span<const Real> lower, std::span<const Real> upper) {
    const Real bound = parent.lp_bound;
    auto [left, right] = initializeChildren(std::move(parent));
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
