#include "common.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <thread>
#include <utility>

namespace mipx {

namespace {

constexpr Real kObjectiveTol = 1e-6;

constexpr std::array<RestartStrategy, 6> kRestartStrategies = {
    RestartStrategy::Uniform,        RestartStrategy::TournamentCrossover,
    RestartStrategy::Perturbation,   RestartStrategy::PolarityGuided,
    RestartStrategy::ActivityGuided, RestartStrategy::DistanceGuided,
};

/// What one root heuristic call of a concurrent phase found (#793).
struct RootTaskResult {
    std::optional<HeuristicSolution> solution;
    Int lp_iterations = 0;
    double work_units = 0.0;
    Int passes = 0;
    /// It ran: an LP task does not start past the root deadline.
    bool ran = false;
};

/// One root heuristic call of a concurrent phase, with the outcome counters
/// it records. An LP task runs on its own copy of the root LP, so the
/// phase's tasks touch no shared LP state and each one's result depends on
/// nothing the other tasks do; the rest read no LP at all.
struct RootTask {
    const char* source = "";
    Int RootHeuristicOutcome::* calls = nullptr;
    Int RootHeuristicOutcome::* improvements = nullptr;
    bool lp = false;
    std::function<void(DualSimplexSolver&, RootTaskResult&)> run;
};

RootTask lpTask(const char* source, Int RootHeuristicOutcome::* calls,
                Int RootHeuristicOutcome::* improvements,
                std::function<void(DualSimplexSolver&, RootTaskResult&)> run) {
    return {source, calls, improvements, true, std::move(run)};
}

template <typename H>
void finishLpTask(const H& heuristic, RootTaskResult& result,
                  std::optional<HeuristicSolution> solution) {
    result.solution = std::move(solution);
    result.lp_iterations = heuristic.lastLpIterations();
    result.work_units = heuristic.lastWorkUnits();
}

/// A rounding heuristic from `point` that reads no LP.
template <typename H>
RootTask lpFreeTask(const char* source, Int RootHeuristicOutcome::* calls,
                    Int RootHeuristicOutcome::* improvements, const LpProblem& problem,
                    std::span<const Real> point, const Real& cutoff) {
    return {source, calls, improvements, false,
            [&problem, point, &cutoff](DualSimplexSolver& lp, RootTaskResult& result) {
                H heuristic;
                result.solution = heuristic.run(problem, lp, point, cutoff);
            }};
}

/// Run `tasks` on up to `threads` threads, the caller's among them, each LP
/// task on a copy of `root_lp` taken when it starts. Copies are made from
/// `root_lp` while it is read and never written, so they may be made at once.
std::vector<RootTaskResult> runRootTasks(const std::vector<RootTask>& tasks, Int threads,
                                         DualSimplexSolver& root_lp, const Deadline& deadline) {
    std::vector<RootTaskResult> results(tasks.size());
    std::atomic<std::size_t> next{0};
    const std::size_t workers =
        std::min<std::size_t>(static_cast<std::size_t>(std::max<Int>(1, threads)), tasks.size());
    std::vector<std::exception_ptr> errors(std::max<std::size_t>(1, workers));
    auto work = [&](std::size_t worker) {
        try {
            for (std::size_t i = next.fetch_add(1); i < tasks.size(); i = next.fetch_add(1)) {
                const RootTask& task = tasks[i];
                RootTaskResult& result = results[i];
                if (!task.lp) {
                    task.run(root_lp, result);
                    result.ran = true;
                    continue;
                }
                if (deadline.passed()) {
                    continue;
                }
                DualSimplexSolver lp = root_lp;
                task.run(lp, result);
                result.ran = true;
            }
        } catch (...) {
            errors[worker] = std::current_exception();
            next.store(tasks.size());
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (std::size_t w = 1; w < workers; ++w) {
        // A thread that cannot start (refused by the system, or its state
        // not allocated) leaves its share to the others: the caller's own
        // loop below drains every task left, and the started threads are
        // joined before anything leaves this frame.
        try {
            pool.emplace_back(work, w);
        } catch (...) {
            break;
        }
    }
    work(0);
    for (auto& thread : pool) {
        thread.join();
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    return results;
}

}  // namespace

bool SolutionPool::better(Sense sense, Real lhs, Real rhs) {
    if (sense == Sense::Minimize) {
        return lhs < rhs - kObjectiveTol;
    }
    return lhs > rhs + kObjectiveTol;
}

bool SolutionPool::submit(HeuristicSolution solution, const char* source, Int thread_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (observer_) {
        observer_(solution, source != nullptr ? source : "");
    }
    if (!best_ || better(sense_, solution.objective, best_->solution.objective)) {
        best_ = Entry{std::move(solution), source != nullptr ? source : "", thread_id};
        ++update_count_;
        return true;
    }
    return false;
}

std::optional<HeuristicSolution> SolutionPool::bestSolution() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!best_)
        return std::nullopt;
    return best_->solution;
}

bool SolutionPool::hasSolution() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return best_.has_value();
}

Real SolutionPool::bestObjective() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!best_) {
        return (sense_ == Sense::Minimize) ? kInf : -kInf;
    }
    return best_->solution.objective;
}

uint64_t SolutionPool::updateCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return update_count_;
}

uint64_t RestartStrategyEngine::splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

RestartStrategy RestartStrategyEngine::choose(HeuristicRuntimeMode mode, Int epoch,
                                              Int stagnation_epochs) const {
    const uint64_t size = static_cast<uint64_t>(kRestartStrategies.size());
    if (mode == HeuristicRuntimeMode::Deterministic) {
        const uint64_t idx =
            static_cast<uint64_t>(std::max<Int>(0, epoch + stagnation_epochs)) % size;
        return kRestartStrategies[idx];
    }

    const uint64_t h = splitmix64(
        seed_ ^ (static_cast<uint64_t>(std::max<Int>(0, epoch)) * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(std::max<Int>(0, stagnation_epochs)) * 0xbf58476d1ce4e5b9ULL));
    return kRestartStrategies[h % size];
}

const char* RestartStrategyEngine::name(RestartStrategy s) {
    switch (s) {
        case RestartStrategy::Uniform:
            return "uniform";
        case RestartStrategy::TournamentCrossover:
            return "tournament";
        case RestartStrategy::Perturbation:
            return "perturbation";
        case RestartStrategy::PolarityGuided:
            return "polarity";
        case RestartStrategy::ActivityGuided:
            return "activity";
        case RestartStrategy::DistanceGuided:
            return "distance";
        default:
            return "uniform";
    }
}

HeuristicRuntime::HeuristicRuntime(const HeuristicRuntimeConfig& config)
    : config_(config), restart_engine_(config.seed) {
    resetForSolve();
}

void HeuristicRuntime::resetForSolve() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    budget_.setBaseTreeFrequency(config_.rins_node_frequency);
    budget_.setMaxFrequencyScale(config_.budget_max_frequency_scale);
    budget_.setMaxWorkShare(config_.budget_max_work_share);
    restart_engine_.setSeed(config_.seed);
    stats_ = {};
    stagnation_epochs_ = 0;
    emitted_root_header_ = false;
    emitted_worker_header_ = false;
}

void HeuristicRuntime::finish() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (callback_ != nullptr)
        callback_->onFinish(stats_);
}

double HeuristicRuntime::canonicalWorkUnits(double work_units) {
    if (!std::isfinite(work_units))
        return 0.0;
    const double clamped = std::max(0.0, work_units);
    constexpr double kScale = 1e6;
    return std::round(clamped * kScale) / kScale;
}

bool HeuristicRuntime::hasIncumbent(Real incumbent) {
    return std::isfinite(incumbent) && incumbent < kInf;
}

Real HeuristicRuntime::relativeGap(Real incumbent, Real bound) {
    if (!std::isfinite(incumbent) || !std::isfinite(bound))
        return kInf;
    if (std::abs(incumbent) < 1e-10) {
        return std::abs(incumbent - bound);
    }
    return std::abs(incumbent - bound) / std::max(1.0, std::abs(incumbent));
}

bool HeuristicRuntime::isImprovement(Sense sense, Real candidate, Real incumbent) {
    if (!hasIncumbent(incumbent))
        return true;
    if (sense == Sense::Minimize) {
        return candidate < incumbent - kObjectiveTol;
    }
    return candidate > incumbent + kObjectiveTol;
}

bool HeuristicRuntime::allowRootCall(double total_work_units) const {
    // Out of time, in either mode: the LP heuristics' solves would stop at
    // once, and the solve's result is TimeLimit whatever they find.
    if (root_deadline_.passed()) {
        return false;
    }
    total_work_units = canonicalWorkUnits(total_work_units);
    if (config_.mode == HeuristicRuntimeMode::Opportunistic) {
        return true;
    }
    return budget_.allowRootHeuristic(total_work_units);
}

bool HeuristicRuntime::allowTreeCall(Int node_count, double total_work_units) const {
    total_work_units = canonicalWorkUnits(total_work_units);
    if (config_.mode == HeuristicRuntimeMode::Deterministic) {
        return budget_.allowTreeHeuristic(node_count, total_work_units);
    }
    if (!budget_.allowRootHeuristic(total_work_units))
        return false;
    const Int freq = std::max<Int>(1, config_.rins_node_frequency / 2);
    return node_count % freq == 0;
}

void HeuristicRuntime::recordCall(Int node_count, double work_units, bool improved) {
    work_units = canonicalWorkUnits(work_units);
    budget_.recordHeuristicCall(node_count, work_units, improved);
    ++stats_.calls;
    if (improved) {
        ++stats_.improvements;
        stagnation_epochs_ = 0;
    } else {
        ++stagnation_epochs_;
    }
    stats_.work_units += std::max(0.0, work_units);
}

RootHeuristicOutcome HeuristicRuntime::runRootPortfolio(const RootHeuristicContext& ctx,
                                                        Real& incumbent,
                                                        std::vector<Real>& best_solution) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    root_deadline_ = ctx.lp.getOptions().deadline;
    if (!emitted_root_header_ && callback_ != nullptr) {
        callback_->onHeader("root", config_.mode);
        emitted_root_header_ = true;
    }

    RootHeuristicOutcome out;

    auto accept = [&](const char* source, std::optional<HeuristicSolution>& candidate) -> bool {
        return acceptRoot(ctx, source, candidate, incumbent, best_solution, out);
    };

    const bool run_root_lp_heuristics = (ctx.root_int_inf > 0) &&
                                        (ctx.root_int_inf <= config_.root_max_int_inf) &&
                                        (ctx.root_int_vars <= config_.root_max_int_vars);

    {
        ++out.calls;
        ++out.rounding_calls;
        ++stats_.calls;
        RoundingHeuristic rounding;
        auto hsol = rounding.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        if (accept("rounding", hsol)) {
            ++stats_.improvements;
            ++out.rounding_improvements;
        }
    }
    if (callback_ != nullptr)
        callback_->onHeartbeat(ctx.node_count, stats_);

    if (config_.root_concurrent_threads > 1) {
        runRootConcurrent(ctx, run_root_lp_heuristics, incumbent, best_solution, out);
        runRootLocalSearch(ctx, incumbent, best_solution, out);
        return out;
    }

    if (run_root_lp_heuristics && incumbent == kInf &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.auxobj_calls;
        AuxObjectiveHeuristic auxobj;
        auxobj.setSubproblemIterLimit(config_.root_auxobj_subproblem_iter_limit);
        auxobj.setMinActiveIntegerVars(config_.root_auxobj_min_active_integer_vars);
        auto hsol = auxobj.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = out.basis_dirty || auxobj.lastExecutedSolve();
        out.lp_iterations += auxobj.lastLpIterations();
        out.work_units += auxobj.lastWorkUnits();
        stats_.lp_iterations += auxobj.lastLpIterations();
        const bool improved = accept("auxobj", hsol);
        if (improved)
            ++out.auxobj_improvements;
        recordCall(0, auxobj.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    if (run_root_lp_heuristics && incumbent == kInf &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.zeroobj_calls;
        ZeroObjectiveHeuristic zeroobj;
        zeroobj.setSubproblemIterLimit(config_.root_zeroobj_subproblem_iter_limit);
        auto hsol = zeroobj.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = out.basis_dirty || zeroobj.lastExecutedSolve();
        out.lp_iterations += zeroobj.lastLpIterations();
        out.work_units += zeroobj.lastWorkUnits();
        stats_.lp_iterations += zeroobj.lastLpIterations();
        const bool improved = accept("zeroobj", hsol);
        if (improved)
            ++out.zeroobj_improvements;
        recordCall(0, zeroobj.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    if (run_root_lp_heuristics && incumbent == kInf &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.feaspump_calls;
        FeasibilityPumpHeuristic feaspump;
        feaspump.setMaxIterations(config_.root_feaspump_max_iter);
        feaspump.setSubproblemIterLimit(config_.root_feaspump_subproblem_iter_limit);
        auto hsol = feaspump.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = true;
        out.lp_iterations += feaspump.lastLpIterations();
        out.work_units += feaspump.lastWorkUnits();
        stats_.lp_iterations += feaspump.lastLpIterations();
        const bool improved = accept("feaspump", hsol);
        if (improved)
            ++out.feaspump_improvements;
        recordCall(0, feaspump.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    if (run_root_lp_heuristics && incumbent == kInf &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.rens_calls;
        RensHeuristic rens;
        rens.setSubproblemIterLimit(config_.root_rens_subproblem_iter_limit);
        rens.setMinFixedVars(config_.root_rens_min_fixed_vars);
        rens.setMinFixedRate(config_.root_rens_min_fixed_rate);
        auto hsol = rens.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = true;
        out.lp_iterations += rens.lastLpIterations();
        out.work_units += rens.lastWorkUnits();
        stats_.lp_iterations += rens.lastLpIterations();
        const bool improved = accept("rens", hsol);
        if (improved)
            ++out.rens_improvements;
        recordCall(0, rens.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    if (run_root_lp_heuristics && hasIncumbent(incumbent) && !best_solution.empty() &&
        ctx.root_int_inf > 0 && ctx.root_int_inf <= config_.rins_max_int_inf_for_run &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.rins_calls;
        RinsHeuristic rins;
        rins.setSubproblemIterLimit(config_.rins_subproblem_iter_limit);
        rins.setAgreementTol(config_.rins_agreement_tol);
        rins.setMinFixedVars(config_.rins_min_fixed_vars);
        rins.setMinFixedRate(config_.rins_min_fixed_rate);
        auto hsol = rins.run(ctx.problem, ctx.lp, ctx.primals, incumbent, best_solution);
        out.basis_dirty = true;
        out.lp_iterations += rins.lastLpIterations();
        out.work_units += rins.lastWorkUnits();
        stats_.lp_iterations += rins.lastLpIterations();
        const bool improved = accept("rins", hsol);
        if (improved)
            ++out.rins_improvements;
        recordCall(0, rins.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    if (run_root_lp_heuristics && hasIncumbent(incumbent) && !best_solution.empty() &&
        ctx.root_int_inf > 0 && allowRootCall(ctx.total_work_units + out.work_units)) {
        constexpr std::array<Int, 3> kNeighborhoods = {0, 1, 2};
        for (Int k : kNeighborhoods) {
            if (!allowRootCall(ctx.total_work_units + out.work_units))
                break;
            ++out.calls;
            ++out.localbranching_calls;

            Int radius = config_.root_local_branching_neighborhood_small;
            if (k == 1)
                radius = config_.root_local_branching_neighborhood_medium;
            if (k == 2)
                radius = config_.root_local_branching_neighborhood_large;

            LocalBranchingHeuristic local_branching;
            local_branching.setSubproblemIterLimit(
                config_.root_local_branching_subproblem_iter_limit);
            local_branching.setNeighborhoodSize(radius);
            local_branching.setMinBinaryVars(config_.root_local_branching_min_binary_vars);
            auto hsol =
                local_branching.run(ctx.problem, ctx.lp, ctx.primals, incumbent, best_solution);
            out.basis_dirty = true;
            out.lp_iterations += local_branching.lastLpIterations();
            out.work_units += local_branching.lastWorkUnits();
            stats_.lp_iterations += local_branching.lastLpIterations();
            const bool improved = accept("localbranching", hsol);
            if (improved)
                ++out.localbranching_improvements;
            recordCall(0, local_branching.lastWorkUnits(), improved);
            if (callback_ != nullptr)
                callback_->onHeartbeat(ctx.node_count, stats_);
        }
    }

    // --- New heuristics ---

    // The LP-free rounding heuristics, from one LP point. They run without the
    // root_lp_heuristics gate since they don't modify LP state.
    auto roundPoint = [&](std::span<const Real> point) {
        auto attempt = [&](auto heuristic, const char* source, Int& calls, Int& improvements) {
            ++out.calls;
            ++calls;
            ++stats_.calls;
            auto hsol = heuristic.run(ctx.problem, ctx.lp, point, incumbent);
            if (accept(source, hsol)) {
                ++stats_.improvements;
                ++improvements;
            }
        };
        attempt(ZiRoundingHeuristic{}, "zirounding", out.zirounding_calls,
                out.zirounding_improvements);
        attempt(ShiftingHeuristic{}, "shifting", out.shifting_calls, out.shifting_improvements);
        attempt(RandomizedRoundingHeuristic{}, "randrounding", out.randrounding_calls,
                out.randrounding_improvements);
        attempt(PropagationCompletionHeuristic{}, "propcompletion", out.propcompletion_calls,
                out.propcompletion_improvements);
        attempt(CliqueRoundingHeuristic{}, "cliquerounding", out.cliquerounding_calls,
                out.cliquerounding_improvements);
    };
    if (ctx.root_int_inf > 0) {
        auto lpRound = [&](std::span<const Real> point) {
            if (config_.root_lp_rounding_iter_limit <= 0 ||
                !allowRootCall(ctx.total_work_units + out.work_units)) {
                return;
            }
            ++out.calls;
            ++out.lprounding_calls;
            LpRoundingHeuristic rounding;
            rounding.setSeed(config_.seed);
            rounding.setSubproblemIterLimit(config_.root_lp_rounding_iter_limit);
            auto hsol = rounding.run(ctx.problem, ctx.lp, point, incumbent);
            out.basis_dirty = out.basis_dirty || rounding.lastExecutedSolve();
            out.lp_iterations += rounding.lastLpIterations();
            out.work_units += rounding.lastWorkUnits();
            stats_.lp_iterations += rounding.lastLpIterations();
            const bool improved = accept("lprounding", hsol);
            if (improved) {
                ++out.lprounding_improvements;
            }
            recordCall(0, rounding.lastWorkUnits(), improved);
        };
        roundPoint(ctx.primals);
        lpRound(ctx.primals);
        if (!ctx.pre_cut_primals.empty() && !root_deadline_.passed() &&
            !std::ranges::equal(ctx.pre_cut_primals, ctx.primals)) {
            roundPoint(ctx.pre_cut_primals);
            lpRound(ctx.pre_cut_primals);
        }

        // Feasibility jump (no LP needed, but more expensive).
        if (config_.root_feasjump_max_restarts > 0 &&
            allowRootCall(ctx.total_work_units + out.work_units)) {
            ++out.calls;
            ++out.feasjump_calls;
            ++stats_.calls;
            FeasibilityJumpHeuristic feasjump;
            feasjump.setMaxIterations(config_.root_feasjump_max_iterations);
            feasjump.setMaxRestarts(config_.root_feasjump_max_restarts);
            auto hsol = feasjump.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
            out.feasjump_passes = feasjump.lastPassCount();
            if (accept("feasjump", hsol)) {
                ++stats_.improvements;
                ++out.feasjump_improvements;
            }
        }
    }

    // LP-based new heuristics (gated by root LP heuristics flag).

    // Undercover heuristic.
    if (run_root_lp_heuristics && allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.undercover_calls;
        UncoverHeuristic undercover;
        undercover.setSubproblemIterLimit(config_.root_undercover_subproblem_iter_limit);
        undercover.setMinFreeVars(config_.root_undercover_min_free_vars);
        auto hsol = undercover.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = out.basis_dirty || undercover.lastExecutedSolve();
        out.lp_iterations += undercover.lastLpIterations();
        out.work_units += undercover.lastWorkUnits();
        stats_.lp_iterations += undercover.lastLpIterations();
        const bool improved = accept("undercover", hsol);
        if (improved)
            ++out.undercover_improvements;
        recordCall(0, undercover.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    // Reduced-cost heuristic (root only, needs reduced costs).
    if (run_root_lp_heuristics && allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.reducedcost_calls;
        ReducedCostHeuristic reducedcost;
        reducedcost.setSubproblemIterLimit(config_.root_reduced_cost_subproblem_iter_limit);
        reducedcost.setRcThreshold(config_.root_reduced_cost_rc_threshold);
        reducedcost.setMinFixedVars(config_.root_reduced_cost_min_fixed_vars);
        auto hsol = reducedcost.run(ctx.problem, ctx.lp, ctx.primals, incumbent);
        out.basis_dirty = out.basis_dirty || reducedcost.lastExecutedSolve();
        out.lp_iterations += reducedcost.lastLpIterations();
        out.work_units += reducedcost.lastWorkUnits();
        stats_.lp_iterations += reducedcost.lastLpIterations();
        const bool improved = accept("reducedcost", hsol);
        if (improved)
            ++out.reducedcost_improvements;
        recordCall(0, reducedcost.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    // Crossover heuristic (needs incumbent).
    if (run_root_lp_heuristics && hasIncumbent(incumbent) && !best_solution.empty() &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.crossover_calls;
        CrossoverHeuristic crossover;
        crossover.setSubproblemIterLimit(config_.root_crossover_subproblem_iter_limit);
        crossover.setMinFixedVars(config_.root_crossover_min_fixed_vars);
        auto hsol = crossover.run(ctx.problem, ctx.lp, ctx.primals, incumbent, best_solution);
        out.basis_dirty = out.basis_dirty || crossover.lastExecutedSolve();
        out.lp_iterations += crossover.lastLpIterations();
        out.work_units += crossover.lastWorkUnits();
        stats_.lp_iterations += crossover.lastLpIterations();
        const bool improved = accept("crossover", hsol);
        if (improved)
            ++out.crossover_improvements;
        recordCall(0, crossover.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    // LP-based proximity rounding (needs incumbent).
    if (run_root_lp_heuristics && hasIncumbent(incumbent) && !best_solution.empty() &&
        allowRootCall(ctx.total_work_units + out.work_units)) {
        ++out.calls;
        ++out.proximity_calls;
        ProximitySearchHeuristic proximity;
        proximity.setSubproblemIterLimit(config_.root_proximity_subproblem_iter_limit);
        proximity.setMinBinaryVars(config_.root_proximity_min_binary_vars);
        auto hsol = proximity.run(ctx.problem, ctx.lp, ctx.primals, incumbent, best_solution);
        out.basis_dirty = true;
        out.lp_iterations += proximity.lastLpIterations();
        out.work_units += proximity.lastWorkUnits();
        stats_.lp_iterations += proximity.lastLpIterations();
        const bool improved = accept("proximity", hsol);
        if (improved)
            ++out.proximity_improvements;
        recordCall(0, proximity.lastWorkUnits(), improved);
        if (callback_ != nullptr)
            callback_->onHeartbeat(ctx.node_count, stats_);
    }

    runRootLocalSearch(ctx, incumbent, best_solution, out);
    return out;
}

bool HeuristicRuntime::acceptRoot(const RootHeuristicContext& ctx, const char* source,
                                  std::optional<HeuristicSolution>& candidate, Real& incumbent,
                                  std::vector<Real>& best_solution, RootHeuristicOutcome& out) {
    if (!candidate.has_value())
        return false;
    if (!heuristic_detail::isFeasiblePoint(ctx.problem, candidate->values))
        return false;
    if (!isImprovement(ctx.problem.sense, candidate->objective, incumbent))
        return false;
    incumbent = candidate->objective;
    best_solution = std::move(candidate->values);
    ++out.improvements;
    if (ctx.solution_pool != nullptr) {
        ctx.solution_pool->submit({best_solution, incumbent}, source, ctx.thread_id);
    }
    if (callback_ != nullptr) {
        callback_->onIncumbent(source, incumbent, ctx.node_count, ctx.thread_id);
    }
    return true;
}

void HeuristicRuntime::runRootLocalSearch(const RootHeuristicContext& ctx, Real& incumbent,
                                          std::vector<Real>& best_solution,
                                          RootHeuristicOutcome& out) {
    auto accept = [&](const char* source, std::optional<HeuristicSolution>& candidate) -> bool {
        return acceptRoot(ctx, source, candidate, incumbent, best_solution, out);
    };

    // 1-opt local search (needs incumbent, no LP).
    if (hasIncumbent(incumbent) && !best_solution.empty() && !root_deadline_.passed()) {
        ++out.calls;
        ++out.oneopt_calls;
        ++stats_.calls;
        OneOptHeuristic oneopt;
        auto hsol = oneopt.run(ctx.problem, best_solution, incumbent);
        if (accept("oneopt", hsol)) {
            ++stats_.improvements;
            ++out.oneopt_improvements;
        }
    }

    // 2-opt local search (needs incumbent, no LP).
    if (hasIncumbent(incumbent) && !best_solution.empty() && !root_deadline_.passed()) {
        ++out.calls;
        ++out.twoopt_calls;
        ++stats_.calls;
        TwoOptHeuristic twoopt;
        auto hsol = twoopt.run(ctx.problem, best_solution, incumbent);
        if (accept("twoopt", hsol)) {
            ++stats_.improvements;
            ++out.twoopt_improvements;
        }
    }
}

void HeuristicRuntime::runRootConcurrent(const RootHeuristicContext& ctx,
                                         bool run_root_lp_heuristics, Real& incumbent,
                                         std::vector<Real>& best_solution,
                                         RootHeuristicOutcome& out) {
    using O = RootHeuristicOutcome;
    const Int threads = config_.root_concurrent_threads;

    // Commit a phase's results in task order, as the sequential portfolio
    // records its calls: the order, not the threads' timing, decides which
    // of two equal candidates becomes the incumbent.
    auto commit = [&](const std::vector<RootTask>& tasks, std::vector<RootTaskResult>& results) {
        for (std::size_t i = 0; i < tasks.size(); ++i) {
            const RootTask& task = tasks[i];
            RootTaskResult& result = results[i];
            if (!result.ran) {
                continue;
            }
            ++out.calls;
            ++(out.*task.calls);
            if (task.calls == &O::feasjump_calls) {
                out.feasjump_passes = result.passes;
            }
            if (!task.lp) {
                ++stats_.calls;
                if (acceptRoot(ctx, task.source, result.solution, incumbent, best_solution, out)) {
                    ++stats_.improvements;
                    ++(out.*task.improvements);
                }
                continue;
            }
            out.lp_iterations += result.lp_iterations;
            out.work_units += result.work_units;
            stats_.lp_iterations += result.lp_iterations;
            const bool improved =
                acceptRoot(ctx, task.source, result.solution, incumbent, best_solution, out);
            if (improved) {
                ++(out.*task.improvements);
            }
            recordCall(0, result.work_units, improved);
            if (callback_ != nullptr) {
                callback_->onHeartbeat(ctx.node_count, stats_);
            }
        }
    };

    // Phase 1: the heuristics that need no incumbent solution, all from the
    // incumbent value rounding left. The budget is read once, at the start.
    {
        const Real cutoff = incumbent;
        const bool allowed = allowRootCall(ctx.total_work_units + out.work_units);
        std::vector<RootTask> tasks;
        if (run_root_lp_heuristics && incumbent == kInf && allowed) {
            tasks.push_back(
                lpTask("auxobj", &O::auxobj_calls, &O::auxobj_improvements,
                       [&](DualSimplexSolver& lp, RootTaskResult& r) {
                           AuxObjectiveHeuristic h;
                           h.setSubproblemIterLimit(config_.root_auxobj_subproblem_iter_limit);
                           h.setMinActiveIntegerVars(config_.root_auxobj_min_active_integer_vars);
                           finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                       }));
            tasks.push_back(
                lpTask("zeroobj", &O::zeroobj_calls, &O::zeroobj_improvements,
                       [&](DualSimplexSolver& lp, RootTaskResult& r) {
                           ZeroObjectiveHeuristic h;
                           h.setSubproblemIterLimit(config_.root_zeroobj_subproblem_iter_limit);
                           finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                       }));
            tasks.push_back(
                lpTask("feaspump", &O::feaspump_calls, &O::feaspump_improvements,
                       [&](DualSimplexSolver& lp, RootTaskResult& r) {
                           FeasibilityPumpHeuristic h;
                           h.setMaxIterations(config_.root_feaspump_max_iter);
                           h.setSubproblemIterLimit(config_.root_feaspump_subproblem_iter_limit);
                           finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                       }));
            tasks.push_back(
                lpTask("rens", &O::rens_calls, &O::rens_improvements,
                       [&](DualSimplexSolver& lp, RootTaskResult& r) {
                           RensHeuristic h;
                           h.setSubproblemIterLimit(config_.root_rens_subproblem_iter_limit);
                           h.setMinFixedVars(config_.root_rens_min_fixed_vars);
                           h.setMinFixedRate(config_.root_rens_min_fixed_rate);
                           finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                       }));
        }
        if (ctx.root_int_inf > 0) {
            auto roundPoint = [&](std::span<const Real> point) {
                tasks.push_back(lpFreeTask<ZiRoundingHeuristic>("zirounding", &O::zirounding_calls,
                                                                &O::zirounding_improvements,
                                                                ctx.problem, point, cutoff));
                tasks.push_back(lpFreeTask<ShiftingHeuristic>("shifting", &O::shifting_calls,
                                                              &O::shifting_improvements,
                                                              ctx.problem, point, cutoff));
                tasks.push_back(lpFreeTask<RandomizedRoundingHeuristic>(
                    "randrounding", &O::randrounding_calls, &O::randrounding_improvements,
                    ctx.problem, point, cutoff));
                tasks.push_back(lpFreeTask<PropagationCompletionHeuristic>(
                    "propcompletion", &O::propcompletion_calls, &O::propcompletion_improvements,
                    ctx.problem, point, cutoff));
                tasks.push_back(lpFreeTask<CliqueRoundingHeuristic>(
                    "cliquerounding", &O::cliquerounding_calls, &O::cliquerounding_improvements,
                    ctx.problem, point, cutoff));
            };
            auto lpRound = [&](std::span<const Real> point) {
                if (config_.root_lp_rounding_iter_limit <= 0 || !allowed) {
                    return;
                }
                tasks.push_back(
                    lpTask("lprounding", &O::lprounding_calls, &O::lprounding_improvements,
                           [&, point](DualSimplexSolver& lp, RootTaskResult& r) {
                               LpRoundingHeuristic h;
                               h.setSeed(config_.seed);
                               h.setSubproblemIterLimit(config_.root_lp_rounding_iter_limit);
                               finishLpTask(h, r, h.run(ctx.problem, lp, point, cutoff));
                           }));
            };
            roundPoint(ctx.primals);
            lpRound(ctx.primals);
            if (!ctx.pre_cut_primals.empty() && !root_deadline_.passed() &&
                !std::ranges::equal(ctx.pre_cut_primals, ctx.primals)) {
                roundPoint(ctx.pre_cut_primals);
                lpRound(ctx.pre_cut_primals);
            }
            if (config_.root_feasjump_max_restarts > 0 && allowed) {
                // No LP, and like the sequential portfolio's no LP work units.
                tasks.push_back({"feasjump", &O::feasjump_calls, &O::feasjump_improvements, false,
                                 [&](DualSimplexSolver& lp, RootTaskResult& r) {
                                     FeasibilityJumpHeuristic h;
                                     h.setMaxIterations(config_.root_feasjump_max_iterations);
                                     h.setMaxRestarts(config_.root_feasjump_max_restarts);
                                     r.solution = h.run(ctx.problem, lp, ctx.primals, cutoff);
                                     r.passes = h.lastPassCount();
                                 }});
            }
        }
        if (run_root_lp_heuristics && allowed) {
            tasks.push_back(
                lpTask("undercover", &O::undercover_calls, &O::undercover_improvements,
                       [&](DualSimplexSolver& lp, RootTaskResult& r) {
                           UncoverHeuristic h;
                           h.setSubproblemIterLimit(config_.root_undercover_subproblem_iter_limit);
                           h.setMinFreeVars(config_.root_undercover_min_free_vars);
                           finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                       }));
            tasks.push_back(lpTask(
                "reducedcost", &O::reducedcost_calls, &O::reducedcost_improvements,
                [&](DualSimplexSolver& lp, RootTaskResult& r) {
                    ReducedCostHeuristic h;
                    h.setSubproblemIterLimit(config_.root_reduced_cost_subproblem_iter_limit);
                    h.setRcThreshold(config_.root_reduced_cost_rc_threshold);
                    h.setMinFixedVars(config_.root_reduced_cost_min_fixed_vars);
                    finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff));
                }));
        }
        auto results = runRootTasks(tasks, threads, ctx.lp, root_deadline_);
        commit(tasks, results);
    }

    // Phase 2: the neighbourhoods of the incumbent phase 1 left, each on its
    // own LP copy; the three local branching radii run side by side.
    if (!run_root_lp_heuristics || !hasIncumbent(incumbent) || best_solution.empty()) {
        return;
    }
    const Real cutoff = incumbent;
    const std::vector<Real> best = best_solution;
    if (!allowRootCall(ctx.total_work_units + out.work_units)) {
        return;
    }
    std::vector<RootTask> tasks;
    if (ctx.root_int_inf > 0 && ctx.root_int_inf <= config_.rins_max_int_inf_for_run) {
        tasks.push_back(lpTask("rins", &O::rins_calls, &O::rins_improvements,
                               [&](DualSimplexSolver& lp, RootTaskResult& r) {
                                   RinsHeuristic h;
                                   h.setSubproblemIterLimit(config_.rins_subproblem_iter_limit);
                                   h.setAgreementTol(config_.rins_agreement_tol);
                                   h.setMinFixedVars(config_.rins_min_fixed_vars);
                                   h.setMinFixedRate(config_.rins_min_fixed_rate);
                                   finishLpTask(h, r,
                                                h.run(ctx.problem, lp, ctx.primals, cutoff, best));
                               }));
    }
    if (ctx.root_int_inf > 0) {
        for (const Int radius : {config_.root_local_branching_neighborhood_small,
                                 config_.root_local_branching_neighborhood_medium,
                                 config_.root_local_branching_neighborhood_large}) {
            tasks.push_back(lpTask(
                "localbranching", &O::localbranching_calls, &O::localbranching_improvements,
                [&, radius](DualSimplexSolver& lp, RootTaskResult& r) {
                    LocalBranchingHeuristic h;
                    h.setSubproblemIterLimit(config_.root_local_branching_subproblem_iter_limit);
                    h.setNeighborhoodSize(radius);
                    h.setMinBinaryVars(config_.root_local_branching_min_binary_vars);
                    finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff, best));
                }));
        }
    }
    tasks.push_back(
        lpTask("crossover", &O::crossover_calls, &O::crossover_improvements,
               [&](DualSimplexSolver& lp, RootTaskResult& r) {
                   CrossoverHeuristic h;
                   h.setSubproblemIterLimit(config_.root_crossover_subproblem_iter_limit);
                   h.setMinFixedVars(config_.root_crossover_min_fixed_vars);
                   finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff, best));
               }));
    tasks.push_back(
        lpTask("proximity", &O::proximity_calls, &O::proximity_improvements,
               [&](DualSimplexSolver& lp, RootTaskResult& r) {
                   ProximitySearchHeuristic h;
                   h.setSubproblemIterLimit(config_.root_proximity_subproblem_iter_limit);
                   h.setMinBinaryVars(config_.root_proximity_min_binary_vars);
                   finishLpTask(h, r, h.run(ctx.problem, lp, ctx.primals, cutoff, best));
               }));
    auto results = runRootTasks(tasks, threads, ctx.lp, root_deadline_);
    commit(tasks, results);
}

WorkerHeuristicOutcome HeuristicRuntime::runTreeWorker(const WorkerHeuristicContext& ctx) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!emitted_worker_header_ && callback_ != nullptr) {
        callback_->onHeader("worker", config_.mode);
        emitted_worker_header_ = true;
    }

    WorkerHeuristicOutcome out;

    if (ctx.int_inf <= 0 || ctx.int_inf > config_.rins_max_int_inf_for_run) {
        return out;
    }
    if (!hasIncumbent(ctx.incumbent)) {
        return out;
    }
    if (relativeGap(ctx.incumbent, ctx.node_objective) > config_.rins_max_relative_gap_for_run) {
        return out;
    }
    if (static_cast<Index>(ctx.incumbent_values.size()) != ctx.problem.num_cols) {
        out.skipped_no_incumbent = true;
        return out;
    }
    if (!allowTreeCall(ctx.node_count, ctx.total_work_units)) {
        return out;
    }

    out.attempted = true;

    RinsHeuristic rins;
    rins.setSubproblemIterLimit(config_.rins_subproblem_iter_limit);
    rins.setAgreementTol(config_.rins_agreement_tol);
    rins.setMinFixedVars(config_.rins_min_fixed_vars);
    rins.setMinFixedRate(config_.rins_min_fixed_rate);

    if (config_.mode == HeuristicRuntimeMode::Opportunistic) {
        const RestartStrategy strategy =
            restart_engine_.choose(config_.mode, stats_.calls, stagnation_epochs_);
        out.restart_strategy = strategy;
        switch (strategy) {
            case RestartStrategy::Uniform:
                break;
            case RestartStrategy::TournamentCrossover:
                rins.setMinFixedRate(std::min<Real>(0.5, config_.rins_min_fixed_rate * 1.5));
                break;
            case RestartStrategy::Perturbation:
                rins.setAgreementTol(config_.rins_agreement_tol * 2.0);
                break;
            case RestartStrategy::PolarityGuided:
                rins.setMinFixedVars(std::max<Int>(4, config_.rins_min_fixed_vars - 2));
                break;
            case RestartStrategy::ActivityGuided:
                rins.setSubproblemIterLimit(config_.rins_subproblem_iter_limit + 16);
                break;
            case RestartStrategy::DistanceGuided:
                rins.setMinFixedRate(std::min<Real>(0.5, config_.rins_min_fixed_rate * 1.25));
                break;
        }
    }

    auto hsol = rins.run(ctx.problem, ctx.lp, ctx.primals, ctx.incumbent, ctx.incumbent_values);
    out.executed_solve = rins.lastExecutedSolve();
    out.skipped_no_incumbent = rins.lastSkippedNoIncumbent();
    out.skipped_few_fixes = rins.lastSkippedFewFixes();
    out.fixed_count = rins.lastFixedCount();
    out.lp_iterations = rins.lastLpIterations();
    out.work_units = rins.lastWorkUnits();
    stats_.lp_iterations += rins.lastLpIterations();

    bool improved = false;
    if (hsol.has_value() && isImprovement(ctx.problem.sense, hsol->objective, ctx.incumbent)) {
        out.improved = true;
        out.solution = std::move(hsol);
        improved = true;
        if (callback_ != nullptr) {
            callback_->onIncumbent("rins", out.solution->objective, ctx.node_count, ctx.thread_id);
        }
    }

    recordCall(ctx.node_count, out.work_units, improved);
    if (callback_ != nullptr)
        callback_->onHeartbeat(ctx.node_count, stats_);
    return out;
}

}  // namespace mipx
