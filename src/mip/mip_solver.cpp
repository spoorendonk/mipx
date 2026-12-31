#include "mip_solver_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#include "../heuristics/central_rounding.h"
#include "../heuristics/common.h"
#include "../heuristics/gpu_improve_worker.h"
#include "../heuristics/pre_root_feasibility_jump.h"
#include "../heuristics/pre_root_local_mip.h"
#include "../heuristics/set_local_search.h"
#include "../lp/lp_crossover.h"
#include "conflict_watches.h"
#include "dropped_nodes_line.h"
#include "implied_integers.h"
#include "lurking_bounds.h"
#include "mipx/barrier.h"
#include "mipx/heuristics.h"
#include "mipx/lp_folding.h"
#include "mipx/pdlp.h"
#include "mipx/symmetry.h"
#include "mipx/symmetry_detection.h"
#include "mipx/symmetry_fixing.h"
#include "mipx/work_units.h"
#include "node_cuts.h"
#include "slack_cuts.h"

namespace mipx {

namespace {

/// Get physical core count (linux only, falls back to hardware_concurrency).
unsigned getPhysicalCores() {
#ifdef __linux__
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) {
        return static_cast<unsigned>(n);
    }
#endif
    return std::thread::hardware_concurrency();
}

HeuristicRuntimeMode heuristicRuntimeMode(ParallelMode mode) {
    return mode == ParallelMode::Opportunistic ? HeuristicRuntimeMode::Opportunistic
                                               : HeuristicRuntimeMode::Deterministic;
}

bool isDiscreteType(VarType t) {
    return t == VarType::Binary || t == VarType::Integer;
}

}  // namespace

MipSolver::MipSolver()
    : stats_(std::make_unique<MipSolverStats>()),
      restart_overhead_stats_(stats_->restart_overhead),
      lp_stats_(stats_->lp),
      cut_stats_(stats_->cut),
      conflict_stats_(stats_->conflict),
      search_stats_(stats_->search),
      serial_node_policy_stats_(stats_->serial_node_policy),
      tree_presolve_stats_(stats_->tree_presolve),
      symmetry_stats_(stats_->symmetry),
      exact_refinement_stats_(stats_->exact_refinement),
      root_restart_stats_(stats_->root_restart),
      probing_stats_(stats_->probing),
      rapid_learning_stats_(stats_->rapid_learning),
      cutoff_probing_stats_(stats_->cutoff_probing),
      submip_rens_stats_(stats_->submip_rens),
      root_reduced_cost_stats_(stats_->root_reduced_cost),
      submip_rins_stats_(stats_->submip_rins),
      last_submip_rins_stats_(stats_->last_submip_rins),
      submip_rins_effort_(stats_->submip_rins_effort),
      root_lp_lookahead_stats_(stats_->root_lp_lookahead),
      clique_stats_(stats_->clique) {
    // Measured together, on whole solves only (#915): loadSubMip() undoes both,
    // unless it keeps a whole solve's defaults (setSubMipDefaultsShare).
    branching_rule_.setScoreMode(BranchScoreMode::Hybrid);
    branching_rule_.setStrongBranchLpBudgetEnabled(true);
    // Part of #1108's package; loadSubMip() always undoes it.
    branching_rule_.setProbeUntilBestReliable(true);
}
MipSolver::~MipSolver() = default;

MipCliqueStats MipSolver::getCliqueStats() const {
    MipCliqueStats out = clique_stats_;
    out.node_attachments = clique_node_attachments_.load(std::memory_order_relaxed);
    out.node_tightenings = clique_node_tightenings_.load(std::memory_order_relaxed);
    return out;
}

void MipSolver::load(const LpProblem& problem) {
    if (hasAdvancedModelFeatures(problem)) {
        auto formulation = Sos2Formulation::Pairwise;
        if (sos2_native_branching_) {
            formulation = Sos2Formulation::Native;
        } else if (sos2_adjacent_intervals_) {
            formulation = Sos2Formulation::AdjacentIntervals;
        }
        problem_ = linearizeModelFeatures(problem, formulation, sos1_native_branching_);
    } else {
        problem_ = problem;
    }
    loaded_input_columns_ = problem.num_cols;
    loaded_lp_ = !problem_.hasIntegers() && !problem_.hasNativeSos();
    // Every path below (presolve, the search when presolve is off or finds
    // nothing, heuristics reading the bounds) assumes integer columns have
    // integer bounds.
    integer_bounds_ok_ = roundIntegerBounds(problem_);
    refreshTreePresolveProfile();
    loaded_ = true;
}

void MipSolver::buildCliqueTable(std::span<const Clique> known) {
    clique_stats_ = {};
    clique_stats_.enabled = isCliqueTableEnabled();
    conflict_graph_ = ConflictGraph{};
    clique_table_ = CliqueTable{};
    if (!isCliqueTableEnabled()) {
        return;
    }

    // The table is global, so it is built on the model's bounds: a 0/1 column
    // here is one over the whole tree, typed Binary or Integer over [0, 1]
    // (issue #218: MIPLIB declares its 0/1 variables the second way).
    Index num_binaries = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isBinaryColumn(problem_, j)) {
            ++num_binaries;
        }
    }
    clique_stats_.num_binaries = num_binaries;
    if (num_binaries < 2) {
        return;
    }
    if (num_binaries > clique_max_binaries_) {
        clique_stats_.skipped_too_large = true;
        if (verbose_) {
            log_.log("Clique table: skipped, %d binaries exceeds cap %d\n\n", num_binaries,
                     clique_max_binaries_);
        }
        return;
    }

    const auto t0 = SolveClock::now();
    conflict_graph_.build(problem_);
    if (!known.empty()) {
        conflict_graph_.addCliques(known);
    }
    clique_table_.build(problem_, conflict_graph_, known);
    clique_stats_.build_time_seconds =
        std::chrono::duration<double>(SolveClock::now() - t0).count();
    clique_stats_.num_conflict_edges = conflict_graph_.numEdges();
    clique_stats_.num_cliques = clique_table_.numCliques();
    clique_stats_.num_literals = clique_table_.numLiterals();
    clique_stats_.cliques_from_presolve = static_cast<Int>(known.size());
    clique_stats_.truncated = clique_table_.truncated();

    if (verbose_ && clique_stats_.num_cliques > 0) {
        log_.log(
            "Clique table: %d binaries, %d conflict edges, %d cliques, %lld literals, %d cliques "
            "from presolve%s (%.3fs)\n\n",
            clique_stats_.num_binaries, clique_stats_.num_conflict_edges, clique_stats_.num_cliques,
            static_cast<long long>(clique_stats_.num_literals), clique_stats_.cliques_from_presolve,
            clique_stats_.truncated ? ", stopped at its limit" : "",
            clique_stats_.build_time_seconds);
    }
}

void MipSolver::OverheadBudget::setLimit(std::optional<MipOverheadLimit> new_limit) {
    if (new_limit && (!std::isfinite(new_limit->time_fraction) || new_limit->time_fraction < 0.0 ||
                      new_limit->time_fraction > 1.0)) {
        throw std::invalid_argument("An overhead allowance fraction must be in [0, 1]");
    }
    limit = new_limit;
}

void MipSolver::OverheadBudget::reset(double solve_limit) {
    usage = {};
    timed = limit && std::isfinite(solve_limit);
    time_allowance = timed ? limit->time_fraction * std::max(0.0, solve_limit) : kInf;
}

double MipSolver::OverheadBudget::secondsLeft(double global_left) const {
    return std::min(global_left, std::max(0.0, time_allowance - usage.seconds));
}

MipSolver::OverheadBudget::Phase MipSolver::OverheadBudget::start(double global_left,
                                                                  Clock::time_point now) const {
    const double seconds = secondsLeft(global_left);
    const auto work = limit && !timed ? limit->work_limit - std::min(limit->work_limit, usage.work)
                                      : std::numeric_limits<std::uint64_t>::max();
    return {now, Deadline::after(seconds, now), work, timed && seconds < global_left};
}

void MipSolver::OverheadBudget::charge(const Phase& phase, Clock::time_point now,
                                       std::uint64_t work) {
    if (limit) {
        usage.seconds += std::chrono::duration<double>(now - phase.started).count();
        usage.work += std::min(work, std::numeric_limits<std::uint64_t>::max() - usage.work);
    }
}

Int MipSolver::searchThreads(Int requested) {
#ifdef MIPX_HAS_TBB
    return requested;
#else
    return std::min<Int>(requested, 1);
#endif
}

void MipSolver::setNumThreads(Int n) {
    num_threads_ = searchThreads(n);
    if (num_threads_ < n) {
        std::fprintf(stderr,
                     "Warning: the MIP search runs on one thread, not %d: "
                     "this build of mipx has no oneTBB\n",
                     n);
    }
}

void MipSolver::setRootLearningAllowance(std::optional<MipOverheadLimit> limit) {
    root_learning_overhead_.setLimit(limit);
}

void MipSolver::setRestartOverheadAllowance(std::optional<MipOverheadLimit> limit) {
    restart_overhead_.setLimit(limit);
}

double MipSolver::timeLeft(Deadline::Clock::time_point now) const {
    const double spent = std::chrono::duration<double>(now - solve_start_).count();
    return std::max(0.0, time_limit_ - spent);
}

// Cutoff probing's passes over the root LP. Three took neos-860300's root bound
// from 2131 (one pass) to 2214 in 0.7 s (#763).
static constexpr Int kMaxCutoffProbingPasses = 3;

void MipSolver::setRootFeasibilityJumpRestarts(Int restarts) {
    if (restarts < 0 || restarts > HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts) {
        throw std::invalid_argument(
            "Root feasibility-jump passes must be between 0 and " +
            std::to_string(HeuristicRuntimeConfig::kDefaultRootFeasibilityJumpRestarts));
    }
    root_feasjump_max_restarts_ = restarts;
}

HeuristicRuntimeConfig MipSolver::makeHeuristicRuntimeConfig() const {
    HeuristicRuntimeConfig config;
    config.mode = heuristicRuntimeMode(parallel_mode_);
    config.seed = heuristic_seed_;
    config.rins_node_frequency = kRinsNodeFrequency;
    config.rins_subproblem_iter_limit = kRinsSubproblemIterLimit;
    config.rins_agreement_tol = kRinsAgreementTol;
    config.rins_max_int_inf_for_run = kRinsMaxIntInfForRun;
    config.rins_min_fixed_vars = kRinsMinFixedVars;
    config.rins_min_fixed_rate = kRinsMinFixedRate;
    config.rins_max_relative_gap_for_run = kRinsMaxRelativeGapForRun;
    config.root_max_int_inf = root_heuristic_max_int_inf_;
    config.root_max_int_vars = root_heuristic_max_int_vars_;
    config.root_feaspump_max_iter = kRootFeasPumpMaxIter;
    config.root_feaspump_subproblem_iter_limit = kRootFeasPumpSubproblemIterLimit;
    config.root_auxobj_subproblem_iter_limit = kRootAuxObjSubproblemIterLimit;
    config.root_auxobj_min_active_integer_vars = kRootAuxObjMinActiveIntegerVars;
    config.root_zeroobj_subproblem_iter_limit = kRootZeroObjSubproblemIterLimit;
    config.root_rens_subproblem_iter_limit = kRootRensSubproblemIterLimit;
    config.root_rens_min_fixed_vars = kRootRensMinFixedVars;
    config.root_rens_min_fixed_rate = kRootRensMinFixedRate;
    config.root_local_branching_subproblem_iter_limit = kRootLocalBranchingSubproblemIterLimit;
    config.root_local_branching_neighborhood_small = kRootLocalBranchingNeighborhoodSmall;
    config.root_local_branching_neighborhood_medium = kRootLocalBranchingNeighborhoodMedium;
    config.root_local_branching_neighborhood_large = kRootLocalBranchingNeighborhoodLarge;
    config.root_local_branching_min_binary_vars = kRootLocalBranchingMinBinaryVars;
    config.root_feasjump_max_iterations = kRootFeasJumpMaxIterations;
    config.root_feasjump_max_restarts = root_feasjump_max_restarts_;
    config.root_lp_rounding_iter_limit = root_lp_rounding_iter_limit_;
    config.root_crossover_subproblem_iter_limit = kRootCrossoverSubproblemIterLimit;
    config.root_crossover_min_fixed_vars = kRootCrossoverMinFixedVars;
    config.root_proximity_subproblem_iter_limit = kRootProximitySubproblemIterLimit;
    config.root_proximity_min_binary_vars = kRootProximityMinBinaryVars;
    config.root_undercover_subproblem_iter_limit = kRootUncoverSubproblemIterLimit;
    config.root_undercover_min_free_vars = kRootUncoverMinFreeVars;
    config.root_reduced_cost_subproblem_iter_limit = kRootReducedCostSubproblemIterLimit;
    config.root_reduced_cost_rc_threshold = kRootReducedCostRcThreshold;
    config.root_reduced_cost_min_fixed_vars = kRootReducedCostMinFixedVars;
    config.budget_max_work_share = kHeurBudgetMaxWorkShare;
    config.budget_max_frequency_scale = kHeurBudgetMaxFrequencyScale;
    if (concurrent_root_heuristics_) {
        const auto hardware = static_cast<Int>(std::max(1U, std::thread::hardware_concurrency()));
        config.root_concurrent_threads = std::min(num_threads_, hardware);
    }
    return config;
}

bool MipSolver::isFeasibleMip(const std::vector<Real>& primals) const {
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        if (!isIntegral(primals[j], kIntTol)) {
            return false;
        }
    }
    return true;
}

bool MipSolver::isAcceptableIncumbent(std::span<const Real> x) const {
    return pointHoldsModel(problem_, x);
}

// The node LP holds rows and bounds to 1e-7 in its scaled space, which on a
// row of large coefficients or a column of tiny ones is looser than the
// gate's 1e-6 in model units. Fixing the integers at their values and
// solving what is left from scratch takes another path to the same optimum
// and usually lands inside the gate. The cap keeps a model that fails this
// at many nodes from spending its time limit here.
std::optional<HeuristicSolution> MipSolver::integralNodeIncumbent(std::span<const Real> x,
                                                                  Real node_obj, double& work_units,
                                                                  Deadline deadline,
                                                                  Status* completion_status,
                                                                  Int* lp_iterations) const {
    return completeIncumbent(problem_, x, node_obj, work_units, deadline, completion_status,
                             lp_iterations);
}

std::optional<HeuristicSolution> MipSolver::repairPostsolvedPoint(std::span<const Real> x, Real obj,
                                                                  Deadline deadline,
                                                                  double& work_units,
                                                                  Int& lp_iterations,
                                                                  Status& completion_status) const {
    const bool is_mip = problem_.hasIntegers() || problem_.hasNativeSos();
    return integralNodeIncumbent(x, obj, work_units, is_mip ? Deadline{} : deadline,
                                 &completion_status, &lp_iterations);
}

std::optional<HeuristicSolution> MipSolver::completeIncumbent(
    const LpProblem& model, std::span<const Real> x, Real node_obj, double& work_units,
    Deadline deadline, Status* completion_status, Int* lp_iterations) const {
    if (completion_status != nullptr) {
        *completion_status = Status::Optimal;
    }
    const auto acceptable = [&model](std::span<const Real> point) {
        return pointHoldsModel(model, point);
    };
    if (acceptable(x)) {
        return HeuristicSolution{{x.begin(), x.end()}, node_obj};
    }
    if (static_cast<Index>(x.size()) != model.num_cols) {
        return std::nullopt;
    }
    if (deadline.passed()) {
        if (completion_status != nullptr) {
            *completion_status = Status::TimeLimit;
        }
        return std::nullopt;
    }
    LpProblem fixed = model;
    std::vector<Real> point(x.begin(), x.end());
    bool any_continuous = false;
    for (Index j = 0; j < model.num_cols; ++j) {
        if (!heuristic_detail::isIntegerVar(model.col_type[j])) {
            any_continuous = true;
            continue;
        }
        point[j] = std::round(x[j]);
        fixed.col_lower[j] = point[j];
        fixed.col_upper[j] = point[j];
    }
    const auto constrainSupport = [&](const auto& sets, std::size_t max_span) {
        for (const auto& members : sets) {
            const auto [first, last] = sos2Support(model, members, point);
            if (last - first > max_span) {
                return false;
            }
            for (std::size_t p = 0; p < members.size(); ++p) {
                if (p < first || p > last) {
                    fixed.col_lower[members[p]] = fixed.col_upper[members[p]] = 0.0;
                }
            }
        }
        return true;
    };
    if (!constrainSupport(model.native_sos2, 1) || !constrainSupport(model.native_sos1, 0)) {
        return std::nullopt;
    }
    if (any_continuous) {
        DualSimplexSolver completion;
        setLpPricingOptions(completion, lpOptions(), dual_retain_dse_weights_);
        completion.setVerbose(false);
        setLpDeadline(completion, deadline);
        completion.setIterationLimit(std::max<Int>(1000, 2 * (model.num_rows + model.num_cols)));
        completion.load(fixed);
        const auto result = completion.solve();
        work_units += result.work_units;
        if (lp_iterations != nullptr) {
            *lp_iterations += result.iterations;
        }
        if (completion_status != nullptr) {
            *completion_status = result.status;
        }
        if (result.status != Status::Optimal) {
            return std::nullopt;
        }
        auto values = completion.getPrimalValues();
        normalizeSosFixedZeros(fixed, fixed.col_lower, fixed.col_upper, values);
        for (Index j = 0; j < model.num_cols; ++j) {
            if (!heuristic_detail::isIntegerVar(model.col_type[j])) {
                point[j] = values[j];
            }
        }
    }
    if (!acceptable(point)) {
        return std::nullopt;
    }
    const Real obj = heuristic_detail::computeObjective(model, point);
    return HeuristicSolution{std::move(point), obj};
}

bool MipSolver::isFeasibleLp(const std::vector<Real>& primals) const {
    if (static_cast<Index>(primals.size()) != problem_.num_cols) {
        return false;
    }
    const Real tol = 1e-6;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (std::isfinite(problem_.col_lower[j]) && primals[j] < problem_.col_lower[j] - tol) {
            return false;
        }
        if (std::isfinite(problem_.col_upper[j]) && primals[j] > problem_.col_upper[j] + tol) {
            return false;
        }
    }

    if (problem_.num_rows == 0) {
        return true;
    }
    std::vector<Real> activity(static_cast<size_t>(problem_.num_rows), 0.0);
    problem_.matrix.multiply(primals, activity);
    for (Index i = 0; i < problem_.num_rows; ++i) {
        if (std::isfinite(problem_.row_lower[i]) && activity[i] < problem_.row_lower[i] - tol) {
            return false;
        }
        if (std::isfinite(problem_.row_upper[i]) && activity[i] > problem_.row_upper[i] + tol) {
            return false;
        }
    }
    return true;
}

Real MipSolver::computeGap(Real incumbent, Real best_bound) const {
    if (std::abs(incumbent) < 1e-10) {
        return std::abs(incumbent - best_bound);
    }
    return std::abs(incumbent - best_bound) / std::max(1.0, std::abs(incumbent));
}

void MipSolver::setSerialNodePolicyOverride(std::optional<NodePolicy> policy) {
    if (policy && *policy != NodePolicy::BestFirst && *policy != NodePolicy::BestEstimate &&
        *policy != NodePolicy::DepthBiased && *policy != NodePolicy::HybridEstimate) {
        throw std::invalid_argument("Unsupported serial node policy override");
    }
    serial_node_policy_override_ = policy;
}

void MipSolver::loadOnLpDefaults(DualSimplexSolver& fresh, const DualSimplexSolver& lp,
                                 const LpProblem& model) const {
    DualSimplexOptions options;
    options.stop_flag = lp.getOptions().stop_flag;
    options.deadline = lp.getOptions().deadline;
    options.final_primal_tolerance = 0.0;  // as in lpOptions()
    // Before load(), which scales by them.
    setLpPricingOptions(fresh, options, dual_retain_dse_weights_);
    fresh.load(model);
}

namespace {

/// Turns a maximization into the minimization of its negated objective, in
/// place. Negation is exact, so applying it twice restores the model.
void negateObjective(LpProblem& problem) {
    for (auto& c : problem.obj) {
        c = -c;
    }
    problem.obj_offset = -problem.obj_offset;
    problem.sense = (problem.sense == Sense::Maximize) ? Sense::Minimize : Sense::Maximize;
}

}  // namespace

MipResult MipSolver::solve() {
    logged_incumbent_ = kInf;
    incumbent_log_start_ = SolveClock::now();
    serial_branch_events_delivered_ = serial_branch_events_omitted_ = 0;
    branch_inference_stats_.clear();
    branch_subtree_history_.clear();
    branch_inference_coverage_stats_ = {};
    branch_cutoff_stats_.clear();
    branch_cutoff_comparison_stats_ = {};
    branch_dual_degeneracy_stats_ = {};
    serial_node_policy_stats_ = {};
    search_stats_ = {};
    cut_share_seconds_ = time_limit_;
    root_learning_overhead_.reset(time_limit_);
    restart_overhead_.reset(time_limit_);
    restart_overhead_stats_ = {};
    rapid_learning_stats_ = {};
    root_lp_lookahead_stats_ = {};
    branching_stats_ = {};
    root_restart_stats_ = {};
    restart_cuts_.clear();
    restart_point_.clear();
    root_submip_history_ = {};
    if (!loaded_) {
        return {};
    }
    if (problem_.sense == Sense::Minimize) {
        return solveAfterLoadedJump(objective_cutoff_.value_or(kInf));
    }
    // The search solves minimizations only, so a maximization is solved as
    // min -c'x - offset and its objective values are negated back.
    struct RestoreSense {
        MipSolver& solver;
        ~RestoreSense() {
            negateObjective(solver.problem_);
            solver.log_obj_sign_ = 1.0;
        }
    } restore{*this};
    negateObjective(problem_);
    log_obj_sign_ = -1.0;
    MipResult result = solveAfterLoadedJump(objective_cutoff_ ? -*objective_cutoff_ : kInf);
    // 0.0 - x rather than -x, so an objective never set stays 0.0, not -0.0.
    result.objective = 0.0 - result.objective;
    result.best_bound = -result.best_bound;
    return result;
}

MipResult MipSolver::solveAfterLoadedJump(Real cutoff) {
    if (!feasibility_jump_before_presolve_ || !pre_root_feasibility_jump_enabled_ || !presolve_ ||
        !integer_bounds_ok_ || !problem_.hasIntegers() || problem_.hasNativeSos() ||
        node_limit_ <= 0 || time_limit_ <= 0.0) {
        return solveBelowCutoff(cutoff);
    }
    // One search with its own work cap, and no retries: the jump on the
    // reduced model, which is smaller, has those.
    const auto start = Deadline::Clock::now();
    const auto deadline = Deadline::after(std::min(1.0, 0.1 * time_limit_), start);
    auto jump = heuristic_detail::runPreRootFeasibilityJump(problem_, heuristic_seed_, deadline, 0);
    HeuristicSolution point;
    bool accepted = false;
    if (jump.solution) {
        point = std::move(*jump.solution);
        jump.work += static_cast<std::uint64_t>(problem_.matrix.numNonzeros()) + problem_.num_rows +
                     problem_.num_cols;
        point.objective = heuristic_detail::computeObjective(problem_, point.values);
        accepted = std::isfinite(point.objective) && isAcceptableIncumbent(point.values);
    }
    // A point that misses the caller's cutoff is no answer.
    const bool use_point = accepted && point.objective < cutoff;
    if (verbose_) {
        const char* stop = use_point           ? "feasible"
                           : accepted          ? "cutoff"
                           : jump.solution     ? "rejected"
                           : deadline.passed() ? "guard"
                                               : "search";
        log_.log("Pre-root feasibility jump (loaded model): work=%llu stop=%s objective=%.10e\n",
                 static_cast<unsigned long long>(jump.work), stop,
                 log_obj_sign_ * (use_point ? point.objective : kInf));
    }
    const double jump_work = static_cast<double>(jump.work) * 1e-6;

    struct RestoreRun {
        MipSolver& solver;
        double time_limit;
        IncumbentObserver observer;
        ~RestoreRun() {
            solver.time_limit_ = time_limit;
            solver.restart_cutoff_ = kInf;
            solver.loaded_jump_point_ = nullptr;
            solver.incumbent_observer_ = std::move(observer);
        }
    } restore{*this, time_limit_, incumbent_observer_};
    constexpr const char* kSource = "loaded_feasibility_jump";
    if (use_point) {
        logIncumbent(point.objective, kSource);
    }
    if (use_point && incumbent_observer_) {
        incumbent_observer_(point.values, kSource);
        // The solve can find worse points on its way to a better one. The
        // costs are copied: problem_ is the reduced model while it runs.
        incumbent_observer_ = [outer = incumbent_observer_, costs = problem_.obj,
                               offset = problem_.obj_offset, cutoff = point.objective](
                                  const std::vector<Real>& x, const std::string& source) {
            Real objective = offset;
            for (std::size_t j = 0; j < costs.size(); ++j) {
                objective += costs[j] * x[j];
            }
            if (objective < cutoff) {
                outer(x, source);
            }
        };
    }
    const double jump_seconds =
        std::chrono::duration<double>(Deadline::Clock::now() - start).count();
    time_limit_ = std::max(0.0, time_limit_ - jump_seconds);
    MipResult result;
    if (use_point) {
        restart_cutoff_ = point.objective;
        loaded_jump_point_ = &point.values;
        result = solveMinimization();
    } else {
        result = solveBelowCutoff(cutoff);
    }
    result.work_units += jump_work;
    result.time_seconds += jump_seconds;
    if (!use_point || result.status == Status::Unbounded ||
        (!result.solution.empty() && result.objective < point.objective)) {
        return result;
    }
    // Nothing better than the jump's point turned up. That point holds the
    // loaded model, so a withdrawal of the solve's points did not mean it.
    logIncumbent(point.objective, kSource);
    result.solution = std::move(point.values);
    result.objective = point.objective;
    if (result.status == Status::Infeasible) {
        result.status = Status::Optimal;
        result.best_bound = point.objective;
    }
    result.best_bound = std::min(result.best_bound, point.objective);
    result.gap = result.best_bound > -kInf ? computeGap(point.objective, result.best_bound) : kInf;
    const bool at_limit = result.status == Status::NodeLimit || result.status == Status::TimeLimit;
    if (at_limit && result.gap < gap_tol_) {
        result.status = Status::Optimal;
    }
    result.gap_limit_reached = result.status == Status::Optimal && result.gap > 0.0;
    return result;
}

MipResult MipSolver::solveBelowCutoff(Real cutoff) {
    if (cutoff == kInf) {
        return solveMinimization();
    }
    struct RestoreCutoff {
        MipSolver& solver;
        ~RestoreCutoff() { solver.restart_cutoff_ = kInf; }
    } restore{*this};
    // A native SOS model is also solved for its recession rays, under another
    // objective (confirmNativeSosUnbounded), so there the cutoff only filters.
    restart_cutoff_ = problem_.hasNativeSos() ? kInf : cutoff;
    MipResult result = solveMinimization();
    // The point of a model without columns is empty.
    const bool has_point =
        !result.solution.empty() || (problem_.num_cols == 0 && result.status == Status::Optimal);
    if (result.status == Status::Unbounded || (has_point && result.objective < cutoff)) {
        return result;
    }
    const MipResult none;
    result.solution.clear();
    result.objective = none.objective;
    result.gap = none.gap;
    result.gap_limit_reached = false;
    if (result.status == Status::Optimal) {
        result.status = Status::Infeasible;
        result.best_bound = kInf;
    }
    return result;
}

// Presolve's reductions hold to tolerances, and the reduced model's answer
// to the LP's; postsolved, a point that holds both can still miss a row of
// the model as loaded by far more (#244: a row removed as redundant at its
// bounds, with a coefficient of 4e6 on a column 1.3e-8 past one). Check the
// final point there, the gate every incumbent passes. A failing point is
// re-solved with its integers fixed. If that fails too, or moves a MIP's
// optimum off its bound, the model is solved again without presolve in the
// limits left, and that answer stands as it would with presolve off. So is
// an LP whose presolved LP only the final primal tolerance calls
// Infeasible (#695): presolve's rounding can be all of that infeasibility.
MipResult MipSolver::solveMinimization(bool allow_subtree_history) {
    const bool native_sos = problem_.hasNativeSos();
    if (native_sos && (node_limit_ <= 0 || time_limit_ <= 0.0)) {
        lp_stats_ = {};
        probing_stats_ = {};
        implication_graph_ = {};
        vb_store_ = {};
        MipResult stopped;
        stopped.status = time_limit_ <= 0.0 ? Status::TimeLimit : Status::NodeLimit;
        stopped.best_bound = -kInf;
        return stopped;
    }
    const auto t0 = SolveClock::now();
    const auto repair_deadline = Deadline::after(time_limit_);
    MipResult result = solveMinimizationOnce(allow_subtree_history);
    if (result.status == Status::Unbounded && native_sos) {
        return confirmNativeSosUnbounded(std::move(result));
    }
    // Without presolve the answer was never postsolved: every incumbent
    // already passed the gate, and an LP answer holds what the LP holds.
    const bool infeasible_unsure =
        result.status == Status::Infeasible && presolved_infeasible_unsure_;
    if (!infeasible_unsure &&
        (!presolve_ || result.solution.empty() || isAcceptableIncumbent(result.solution))) {
        return result;
    }
    branch_subtree_history_.clear();
    double repair_work = 0.0;
    Int repair_iterations = 0;
    Status repair_status = Status::Optimal;
    std::optional<HeuristicSolution> repaired;
    if (!infeasible_unsure) {
        repaired = repairPostsolvedPoint(result.solution, result.objective, repair_deadline,
                                         repair_work, repair_iterations, repair_status);
    }
    result.work_units += repair_work;
    result.lp_iterations += repair_iterations;
    const double elapsed = std::chrono::duration<double>(SolveClock::now() - t0).count();
    result.time_seconds = std::max(result.time_seconds, elapsed);
    if (repaired.has_value()) {
        const bool is_mip = problem_.hasIntegers() || problem_.hasNativeSos();
        result.solution = std::move(repaired->values);
        result.objective = repaired->objective;
        if (!is_mip && result.status == Status::Optimal) {
            // An LP's repair is a cold solve of the whole model.
            result.best_bound = result.objective;
        }
        result.best_bound = std::min(result.best_bound, result.objective);
        if (result.best_bound > -kInf) {
            result.gap = computeGap(result.objective, result.best_bound);
        }
        // A MIP's repair keeps the integers, which were optimal only for the
        // reduced model: its optimum stands only within the gap of the bound.
        if (result.status != Status::Optimal || result.gap < gap_tol_) {
            // A repair that only rounds leaves the logged values true.
            if (result.objective - logged_incumbent_ >
                1e-6 * std::max(1.0, std::abs(result.objective))) {
                withdrawIncumbentLog();
            }
            if (result.status == Status::Optimal && result.gap > 0.0) {
                result.gap_limit_reached = true;
            }
            return result;
        }
    } else {
        // No point of this run holds: report it as one without an incumbent.
        result.solution.clear();
        result.objective = kInf;
        result.gap = kInf;
        result.gap_limit_reached = false;
    }
    withdrawIncumbentLog();
    // An LP repair the deadline stopped used the time left (#675). It ends
    // as an LP stopped on time does (#336), with no bound: the first run's
    // came from the reduced model, whose answer missed the model as loaded.
    const bool repair_timed_out = repair_status == Status::TimeLimit;
    if (repair_timed_out || infeasible_unsure) {
        result.best_bound = -kInf;
    }
    const double time_left = repair_timed_out ? 0.0 : time_limit_ - elapsed;
    const Int nodes_left = node_limit_ - result.nodes;
    if (time_left <= 0.0 || nodes_left <= 0) {
        result.status = time_left <= 0.0 ? Status::TimeLimit : Status::NodeLimit;
        return result;
    }
    struct RestoreLimits {
        MipSolver& solver;
        double time_limit;
        Int node_limit;
        ~RestoreLimits() {
            solver.presolve_ = true;
            solver.time_limit_ = time_limit;
            solver.node_limit_ = node_limit;
        }
    } restore{*this, time_limit_, node_limit_};
    presolve_ = false;
    time_limit_ = time_left;
    node_limit_ = nodes_left;
    const auto first_gate_openings = search_stats_.det_heur_gate_openings;
    const auto root_sos2_stats = lp_stats_.root_sos2_propagation;
    const auto tree_sos2_stats = lp_stats_.tree_sos2_propagation;
    const auto first_probing_stats = probing_stats_;
    MipResult again = solveMinimizationOnce(false);
    search_stats_.det_heur_gate_openings += first_gate_openings;
    addSos2PropagationStats(lp_stats_.root_sos2_propagation, root_sos2_stats);
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, tree_sos2_stats);
    probing_stats_.tree_implication_fixings += first_probing_stats.tree_implication_fixings;
    probing_stats_.tree_implication_cutoffs += first_probing_stats.tree_implication_cutoffs;
    again.nodes += result.nodes;
    again.lp_iterations += result.lp_iterations;
    again.work_units += result.work_units;
    again.time_seconds += result.time_seconds;
    // The repaired point is feasible for the model as loaded; keep it when
    // the re-solve found none, or a worse one, in the limits left. Its bound
    // is the re-solve's: the first run's came from the reduced model.
    if (!result.solution.empty() &&
        (again.solution.empty() || result.objective < again.objective)) {
        again.solution = std::move(result.solution);
        again.objective = result.objective;
        if (again.status == Status::Infeasible) {
            again.status = Status::Error;
        }
        again.gap = again.best_bound > -kInf ? computeGap(again.objective, again.best_bound) : kInf;
        again.gap_limit_reached = again.status == Status::Optimal && again.gap > 0.0;
    }
    return again;
}

MipResult MipSolver::confirmNativeSosUnbounded(MipResult relaxation) {
    branch_subtree_history_.clear();
    // The unbounded LP ray is zero on every SOS member, since they all have
    // finite lower and upper bounds. An SOS-feasible MIP point can follow it
    // (scaling the rational ray to keep integer columns integral), but the
    // relaxation can also be unbounded when no such point exists.
    const Int nodes_left = node_limit_ - relaxation.nodes;
    const double time_left = time_limit_ - relaxation.time_seconds;
    if (nodes_left <= 0 || time_left <= 0.0) {
        relaxation.status = nodes_left <= 0 ? Status::NodeLimit : Status::TimeLimit;
        relaxation.best_bound = -kInf;
        return relaxation;
    }
    if (std::ranges::all_of(problem_.obj, [](Real c) { return c == 0.0; })) {
        relaxation.status = Status::Error;
        return relaxation;
    }
    struct RestoreObjectiveAndLimits {
        MipSolver& solver;
        std::vector<Real> objective;
        Real offset;
        Int node_limit;
        double time_limit;
        ~RestoreObjectiveAndLimits() {
            solver.problem_.obj = std::move(objective);
            solver.problem_.obj_offset = offset;
            solver.node_limit_ = node_limit;
            solver.time_limit_ = time_limit;
        }
    } restore{*this, problem_.obj, problem_.obj_offset, node_limit_, time_limit_};
    std::ranges::fill(problem_.obj, 0.0);
    problem_.obj_offset = 0.0;
    node_limit_ = nodes_left;
    time_limit_ = time_left;
    const auto root_sos2_stats = lp_stats_.root_sos2_propagation;
    const auto tree_sos2_stats = lp_stats_.tree_sos2_propagation;
    const MipResult feasibility = solveMinimization(false);
    addSos2PropagationStats(lp_stats_.root_sos2_propagation, root_sos2_stats);
    addSos2PropagationStats(lp_stats_.tree_sos2_propagation, tree_sos2_stats);
    relaxation.status = feasibility.solution.empty() ? feasibility.status : Status::Unbounded;
    relaxation.nodes += feasibility.nodes;
    relaxation.lp_iterations += feasibility.lp_iterations;
    relaxation.work_units += feasibility.work_units;
    relaxation.time_seconds += feasibility.time_seconds;
    relaxation.best_bound = feasibility.status == Status::Infeasible ? kInf : -kInf;
    return relaxation;
}

MipResult MipSolver::solveMinimizationOnce(bool allow_subtree_history) {
    lp_stats_ = {};
    cut_stats_ = {};
    root_cut_family_stats_ = {};
    conflict_stats_ = {};
    branch_inference_coverage_stats_ = {};
    branch_cutoff_stats_.clear();
    branch_cutoff_comparison_stats_ = {};
    branch_dual_degeneracy_stats_ = {};
    branching_stats_ = {};
    search_stats_ = {};
    // A retry keeps work counters, but only the last attempt supplies a proof bound.
    serial_node_policy_stats_.proof_bound_improvement = 0.0;
    serial_node_policy_stats_.proof_completed = false;
    tree_presolve_stats_ = {};
    symmetry_stats_ = {};
    orbital_fixing_.clear();
    orbital_fixing_nodes_.store(0, std::memory_order_relaxed);
    orbital_fixing_columns_.store(0, std::memory_order_relaxed);
    orbital_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_.clear();
    orbitopal_fixing_nodes_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_columns_.store(0, std::memory_order_relaxed);
    orbitopal_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    exact_refinement_stats_ = {};
    probing_stats_ = {};
    cutoff_probing_stats_ = {};
    root_learning_clauses_active_ = false;
    implication_graph_ = {};
    vb_store_ = {};
    clique_stats_ = {};
    conflict_graph_ = ConflictGraph{};
    clique_table_ = CliqueTable{};
    clique_node_attachments_.store(0, std::memory_order_relaxed);
    clique_node_tightenings_.store(0, std::memory_order_relaxed);
    rc_fixing_stats_ = {};
    rc_fixer_.reset();
    objective_cutoff_bounds_.reset();
    root_fixings_ = {};
    objective_propagator_.reset();
    // A lattice is detected per solve, and only with the option on: one left
    // from an earlier solve or model would prune on this one.
    objective_lattice_ = {};
    obj_prop_node_tightenings_.store(0, std::memory_order_relaxed);
    obj_prop_node_infeasible_.store(0, std::memory_order_relaxed);
    obj_prop_repropagations_.store(0, std::memory_order_relaxed);
    const bool root_submips = root_submips_enabled_ && root_submip_level_ < kMaxRootSubMipLevel;
    root_lurking_bounds_ = root_submips ? std::make_unique<LurkingBounds>() : nullptr;
    root_lurking_work_ = 0.0;
    root_reduced_cost_stats_ = {};
    submip_rens_stats_ = {};
    submip_rins_stats_ = {};
    submip_rins_effort_ = {};
    conflict_watches_.reset();
    for (auto& clause : conflict_pool_) {
        recycleConflictClause(std::move(clause));
    }
    conflict_pool_.clear();
    if (conflict_watches_enabled_ && conflicts_enabled_ && num_threads_ <= 1) {
        conflict_watches_ = std::make_unique<ConflictWatchIndex>();
    }
    conflict_scores_.assign(problem_.num_cols, 0.0);
    conflict_restart_activity_ = 0.0;
    sibling_branch_cache_.clear();
    lp_stats_.root_policy = root_lp_policy_;
    exact_refinement_stats_.mode = exact_refinement_mode_;
    exact_refinement_stats_.rational_verification_enabled = exact_refinement_rational_check_;

    std::vector<SparseRow> restart_cuts = std::exchange(restart_cuts_, {});
    const std::vector<Real> restart_point = std::exchange(restart_point_, {});
    restart_guide_.clear();

    auto start_time = SolveClock::now();
    solve_start_ = start_time;
    auto elapsed = [&]() -> double {
        auto now = SolveClock::now();
        return std::chrono::duration<double>(now - start_time).count();
    };
    if (rapid_learning_bench_stats_) {
        log_.log("Rapid bench attempt: start\n");
    }
    const auto bench_phase_start = [&] { return rapid_learning_bench_stats_ ? elapsed() : 0.0; };
    const auto bench_phase_end = [&](const char* name, double start) {
        if (rapid_learning_bench_stats_) {
            log_.log("Rapid bench phase: name=%s seconds=%.9g\n", name, elapsed() - start);
        }
    };
    bool bench_incumbent_seen = false;
    // The final result still goes through the loaded-model checks after postsolve.
    const auto record_incumbent = [&](Real objective, const char* source) {
        logIncumbent(objective, source);
        if (rapid_learning_bench_stats_ && !bench_incumbent_seen && restart_cutoff_ == kInf) {
            bench_incumbent_seen = true;
            log_.log("Rapid bench working incumbent: source=%s seconds=%.9g value=%.17g\n", source,
                     elapsed(), log_obj_sign_ * objective);
        }
    };
    const auto observe_bench_incumbents = [&](SolutionPool& pool) {
        if (rapid_learning_bench_stats_) {
            pool.setObserver([&](const HeuristicSolution& point, const std::string& source) {
                record_incumbent(point.objective, source.c_str());
            });
        }
    };
    auto canonicalReportedWork = [&](double work_units) -> double { return work_units; };

    // Print banner before presolve (uses original problem dimensions).
    const bool restarted = restart_cutoff_ < kInf;
    const std::vector<Real>* const loaded_jump_point = std::exchange(loaded_jump_point_, nullptr);
    if (verbose_ && problem_.hasIntegers() && (!restarted || loaded_jump_point != nullptr)) {
        log_.log("mipx v%s\n", MIPX_VERSION);

        // Thread count and platform capabilities.
        unsigned logical = std::thread::hardware_concurrency();
        unsigned physical = getPhysicalCores();
        const char* tbb_str = "";
        const char* simd_str = "";
#ifdef MIPX_HAS_TBB
        tbb_str = ", TBB";
#endif
#ifdef __AVX512F__
        simd_str = ", AVX-512";
#elif defined(__AVX2__)
        simd_str = ", AVX2";
#elif defined(__AVX__)
        simd_str = ", AVX";
#elif defined(__SSE4_2__)
        simd_str = ", SSE4.2";
#elif defined(MIPX_SIMD_NEON)
        simd_str = ", NEON";
#endif
        log_.log(
            "Thread count: %u physical cores, %u logical processors, using up to %d threads%s%s\n",
            physical, logical, num_threads_, tbb_str, simd_str);

        // Build type string.
        char type_buf[128] = "";
        if (model_binary_vars_ > 0 || model_general_integer_vars_ > 0) {
            char* p = type_buf;
            p += std::snprintf(p, sizeof(type_buf), " (");
            bool first = true;
            if (model_binary_vars_ > 0) {
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d binary",
                                   model_binary_vars_);
                first = false;
            }
            if (model_general_integer_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d integer",
                                   model_general_integer_vars_);
                first = false;
            }
            if (model_continuous_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d continuous",
                                   model_continuous_vars_);
            }
            std::snprintf(p, sizeof(type_buf) - (p - type_buf), ")");
        }
        log_.log("Solving MIP with:\n  %d rows, %d cols%s, %d nonzeros\n", problem_.num_rows,
                 problem_.num_cols, type_buf, problem_.matrix.numNonzeros());

        // Settings line: only non-default values.
        char settings[2048] = "";  // room for every entry at once, "%.0f" of any double too
        char* sp = settings;
        if (time_limit_ != kDefaultTimeLimit) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "time=%.0fs ", time_limit_);
        }
        if (SolveClock::usesCpuTime()) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "clock=cpu ");
        }
        if (gap_tol_ != 1e-4) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "gap=%.2f%% ",
                                gap_tol_ * 100.0);
        }
        if (node_limit_ != kDefaultNodeLimit) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "nodes=%d ", node_limit_);
        }
        if (!presolve_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve=off ");
        }
        const PresolveOptions presolve_options = presolveOptions();
        if (presolve_options.enable_forcing_rows) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve_forcing=on ");
        }
        if (presolve_options.enable_dual_fixing) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve_dual_fixing=on ");
        }
        if (presolve_options.enable_coefficient_tightening) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "presolve_coeff_tightening=on ");
        }
        if (presolve_options.aggregator_fill_refusals !=
            PresolveOptions::mip().aggregator_fill_refusals) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "presolve_aggregator_refusals=%d ",
                                presolve_options.aggregator_fill_refusals);
        }
        if (!tree_presolve_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_presolve=off ");
        } else if (tree_presolve_binary_lite_profile_active_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "tree_presolve_profile=binary-lite ");
        }
        if (!tree_cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_cuts=off ");
        }
        if (!cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cuts=off ");
        }
        if (max_cut_rounds_ != 20) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_rounds=%d ",
                                max_cut_rounds_);
        }
        if (cut_effort_mode_ != CutEffortMode::Auto) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_mode=%s ",
                                cutEffortName(cut_effort_mode_));
        }
        if (root_lp_policy_ != RootLpPolicy::DualDefault) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "root_lp=%s ",
                                rootPolicyName(root_lp_policy_));
        }
        if (parallel_mode_ != ParallelMode::Deterministic) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "parallel_mode=opportunistic ");
        }
        if (heuristic_seed_ != 1) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "heur_seed=%llu ",
                                static_cast<unsigned long long>(heuristic_seed_));
        }
        if (search_profile_ != SearchProfile::Default) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "search=%s ",
                                searchProfileName(search_profile_));
        }
        if (sp > settings) {
            // Trim trailing space.
            if (sp > settings && *(sp - 1) == ' ') {
                *(sp - 1) = '\0';
            }
            log_.log("  Settings  : %s\n", settings);
        }
        log_.log("\n");
    }

    // Presolve.
    Presolver presolver;
    const bool native_sos = problem_.hasNativeSos();
    const bool propagate_native_sos2 = sos2_propagation_enabled_ && !problem_.native_sos2.empty();
    if (native_sos) {
        presolver.setDeadline(Deadline::after(timeLeft()));
    }
    {
        // Presolve probing (#336) and the enumeration (#715) run against the
        // solve's deadline too.
        presolver.setPassDeadline(Deadline::after(timeLeft()));
        auto presolve_options = presolveOptions();
        // The dependent equations' factorization too (#609), on HiGHS's
        // formula as PresolveOptions asks: at its own 100 s it could outlive
        // the solve's limit.
        presolve_options.dependent_equations_time_limit =
            std::min({presolve_options.dependent_equations_time_limit,
                      std::max(1.0, std::min(0.01 * time_limit_, 100.0)), timeLeft()});
        // The late rounds (#982) and the aggregator's long pass (#1119) were
        // measured on the loaded model only.
        if (root_restart_stats_.restarts > 0) {
            presolve_options.enable_late_rounds = false;
            presolve_options.enable_aggregator_long_pass = false;
        }
        presolve_options.keep_cliques = clique_table_probing_;
        presolver.setOptions(presolve_options);
        if (loaded_jump_point != nullptr) {
            presolver.setObjectiveCutoff(restart_cutoff_);
        }
    }
    LpProblem working_problem;
    bool did_presolve = false;
    presolved_infeasible_unsure_ = false;
    double symmetry_pre_work = 0.0;
    double restart_cut_work = 0.0;
    Index symmetry_cuts_added = 0;

    if (presolve_) {
        working_problem = presolver.presolve(problem_);
        if (native_sos && timeLeft() <= 0.0) {
            MipResult stopped;
            stopped.status = Status::TimeLimit;
            stopped.best_bound = -kInf;
            stopped.time_seconds = elapsed();
            return stopped;
        }
        const auto& stats = presolver.stats();
        if (stats.vars_removed > 0 || stats.rows_removed > 0 ||
            (native_sos && stats.bounds_tightened > 0)) {
            did_presolve = true;
            if (verbose_) {
                log_.log(
                    "Presolve: %d vars removed, %d rows removed, "
                    "%d bounds tightened, %d rounds (%d changed), %.3fs "
                    "[rules: %s] [examined: %d rows, %d cols]\n\n",
                    stats.vars_removed, stats.rows_removed, stats.bounds_tightened, stats.rounds,
                    stats.rounds_with_changes, stats.time_seconds,
                    formatPresolveRuleChanges(stats).c_str(), stats.rows_examined,
                    stats.cols_examined);
            }
            if (!restart_cuts.empty() && !presolver.isInfeasible()) {
                std::uint64_t visits = 0;
                restart_cuts = presolver.mapRowsForward(restart_cuts, working_problem, visits);
                restart_cut_work = static_cast<double>(visits) * 1e-6;
            }
        } else {
            if (verbose_ && stats.gave_up_emptied_row) {
                log_.log(
                    "Presolve: gave up, a miss is too small to tell from its own rounding "
                    "(#679, #942)\n\n");
            }
            working_problem = problem_;
        }
    } else {
        working_problem = problem_;
    }

    // As HiGHS's getReducedPrimalSolution. Symmetry cuts below add rows only.
    if (const auto& point = loaded_jump_point != nullptr ? *loaded_jump_point : restart_point;
        !point.empty() && !presolver.isInfeasible()) {
        restart_guide_ = did_presolve ? presolver.mapForward(point) : point;
    }

    if (verbose_ && !presolver.isInfeasible()) {
        logSetRows(log_, working_problem);
    }

    // Report-only (#1051): nothing below reads what it finds, and its work is
    // not charged to the solve.
    if (symmetry_detection_report_ && verbose_ && !presolver.isInfeasible()) {
        logSymmetryDetection(log_, working_problem);
    }

    // Fixing by symmetry (#1135) hands on bounds only. What detects below
    // reads the model they leave, so it needs no order of the columns shared
    // with this.
    bool symmetry_infeasible = false;
    if (symmetry_fixing_enabled_ && !presolver.isInfeasible() && integer_bounds_ok_) {
        const auto start = SolveClock::now();
        const SymmetryFixingResult fixing = fixBySymmetry(working_problem);
        symmetry_infeasible = fixing.infeasible;
        symmetry_pre_work += static_cast<double>(fixing.work) * kSymmetryWorkUnit;
        symmetry_stats_.symmetry_fixing_rounds = fixing.rounds;
        symmetry_stats_.symmetry_fixing_columns = fixing.columns_fixed;
        if (verbose_ && fixing.rounds > 0) {
            log_.log(
                "Symmetry fixing: %d integer columns fixed on %d orbits in %d rounds, "
                "%.3fs%s\n",
                fixing.columns_fixed, fixing.orbits, fixing.rounds,
                std::chrono::duration<double>(SolveClock::now() - start).count(),
                fixing.infeasible           ? ", infeasible"
                : fixing.work_limit_reached ? ", stopped at its work limit"
                                            : "");
        }
    }

    // Orbital (#1052) and orbitopal (#1053) fixing read the group of the
    // model the tree solves. The rows added later are cuts valid for it, so
    // the group stays one of the tree's symmetries.
    if ((orbital_fixing_enabled_ || orbitopal_fixing_enabled_) && !working_problem.hasNativeSos() &&
        !presolver.isInfeasible()) {
        SymmetryDetectionResult found = detectSymmetry(working_problem);
        const double detect_work = static_cast<double>(found.work) * kSymmetryWorkUnit;
        symmetry_pre_work += detect_work;
        symmetry_stats_.detect_work_units += detect_work;
        if (orbitopal_fixing_enabled_ && !found.skipped && !found.orbitopes.empty()) {
            orbitopal_fixing_.load(found.orbitopes, working_problem.col_lower,
                                   working_problem.col_upper, working_problem.col_type);
            // An orbitope is a component of the generators: orbital fixing
            // takes the others, so each part of the group is handled once. A
            // generator that moves columns both in and out of the orbitopes
            // would break that product, so then orbitopal fixing stands down.
            const auto handled = [&](const ColumnPermutation& gen) {
                return std::ranges::count_if(gen.cols,
                                             [&](Index j) { return orbitopal_fixing_.handles(j); });
            };
            const bool split = std::ranges::all_of(found.generators, [&](const auto& gen) {
                const auto in = handled(gen);
                return in == 0 || in == std::ssize(gen.cols);
            });
            if (split) {
                std::erase_if(found.generators, [&](const ColumnPermutation& gen) {
                    return !gen.cols.empty() && handled(gen) == std::ssize(gen.cols);
                });
            } else {
                orbitopal_fixing_.clear();
            }
        }
        if (orbital_fixing_enabled_ && !found.skipped && !found.generators.empty()) {
            orbital_fixing_.load(found.generators, working_problem.col_lower,
                                 working_problem.col_upper, working_problem.col_type);
        }
        symmetry_stats_.orbital_fixing_generators = orbital_fixing_.numGenerators();
        symmetry_stats_.orbitopal_fixing_orbitopes = orbitopal_fixing_.numOrbitopes();
        if (verbose_ && !orbital_fixing_.empty()) {
            log_.log("Orbital fixing: %d generators on the presolved model.\n",
                     orbital_fixing_.numGenerators());
        }
        if (verbose_ && !orbitopal_fixing_.empty()) {
            log_.log("Orbitopal fixing: %d orbitopes on the presolved model.\n",
                     orbitopal_fixing_.numOrbitopes());
        }
    }

    // The linear automorphism detector does not include native SOS support.
    if (legacySymmetryActive() && !working_problem.hasNativeSos()) {
        symmetry_manager_.detect(working_problem);
        const double detect_work = symmetry_manager_.detectWorkUnits();
        symmetry_pre_work += detect_work;
        symmetry_stats_.detect_work_units = detect_work;
        const SymmetryManager* ptr = symmetry_manager_.hasSymmetry() ? &symmetry_manager_ : nullptr;
        symmetry_stats_.orbits = static_cast<Int>(symmetry_manager_.orbits().size());
        branching_rule_.setSymmetryManager(ptr);
        if (ptr) {
            symmetry_cuts_added = symmetry_manager_.addSymmetryCuts(working_problem);
            symmetry_stats_.cuts_added = symmetry_cuts_added;
            const double cut_work = symmetry_manager_.cutWorkUnits();
            symmetry_pre_work += cut_work;
            symmetry_stats_.cut_work_units = cut_work;
            if (verbose_) {
                const auto& orbits = symmetry_manager_.orbits();
                log_.log(
                    "Symmetry detected %zu orbit%s ("
                    "%d symmetry cut%s added).\n",
                    orbits.size(), orbits.size() == 1 ? "" : "s", symmetry_cuts_added,
                    symmetry_cuts_added == 1 ? "" : "s");
            }
        }
    } else {
        branching_rule_.setSymmetryManager(nullptr);
    }

    if (presolver.isInfeasible() || symmetry_infeasible || !integer_bounds_ok_) {
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 0;
        result.lp_iterations = 0;
        result.work_units = canonicalReportedWork(symmetry_pre_work);
        result.time_seconds = elapsed();
        if (verbose_) {
            log_.log(!integer_bounds_ok_   ? "An integer column has no integer value in its "
                                             "bounds.\n"
                     : symmetry_infeasible ? "Symmetry fixing detected infeasibility.\n"
                     : loaded_jump_point != nullptr
                         ? "Presolve found nothing better than the jump's point.\n"
                         : "Presolve detected infeasibility.\n");
        }
        return result;
    }

    if (working_problem.num_cols == 0) {
        // Presolve drops or refutes every row it empties, or gives up
        // (#659, #679), so a row here is one it left as it was, e.g. past
        // its deadline; with no columns left, 0 must satisfy it.
        bool rows_hold = true;
        for (Index i = 0; i < working_problem.num_rows; ++i) {
            rows_hold = rows_hold && working_problem.row_lower[i] <= heuristic_detail::kFeasTol &&
                        working_problem.row_upper[i] >= -heuristic_detail::kFeasTol;
        }
        if (!rows_hold) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(symmetry_pre_work);
            result.time_seconds = elapsed();
            return result;
        }
        MipResult result;
        result.status = Status::Optimal;
        result.objective = working_problem.obj_offset;
        result.best_bound = working_problem.obj_offset;
        result.gap = 0.0;
        result.nodes = 0;
        result.lp_iterations = 0;
        result.work_units = canonicalReportedWork(symmetry_pre_work);
        result.time_seconds = elapsed();
        if (did_presolve) {
            result.solution = presolver.postsolve({});
        }
        // problem_ is still the model as loaded here; a point that fails it
        // is repaired, or replaced, by solveMinimization() (#244).
        if (incumbent_observer_ && isAcceptableIncumbent(result.solution)) {
            incumbent_observer_(result.solution, "presolve");
        }
        record_incumbent(result.objective, "presolve");
        return result;
    }

    // Native propagation restricts the root bounds for this solve only.
    const bool using_transformed_problem = did_presolve || symmetry_cuts_added > 0 ||
                                           propagate_native_sos2 ||
                                           symmetry_stats_.symmetry_fixing_columns > 0;
    symmetry_stats_.cuts_applied = (symmetry_cuts_added > 0) && using_transformed_problem;
    LpProblem original_problem;
    // Root cut propagation and root reduced-cost fixing can both tighten
    // problem_ in place. Restore the loaded bounds before a repeated solve.
    std::vector<Real> saved_root_lower;
    std::vector<Real> saved_root_upper;

    bool problem_restored = false;
    auto restoreProblem = [&]() {
        if (problem_restored) {
            return;
        }
        problem_restored = true;
        // The two snapshots can allocate separately. Bounds have not changed
        // if copying the second snapshot fails.
        if (!saved_root_lower.empty() && !saved_root_upper.empty()) {
            problem_.col_lower = std::move(saved_root_lower);
            problem_.col_upper = std::move(saved_root_upper);
        }
        if (!using_transformed_problem) {
            return;
        }
        problem_ = std::move(original_problem);
        refreshTreePresolveProfile();
    };
    struct RestoreProblemOnExit {
        decltype(restoreProblem)& restore;
        ~RestoreProblemOnExit() { restore(); }
    } restore_problem_on_exit{restoreProblem};
    if (using_transformed_problem) {
        original_problem = std::move(problem_);
        problem_ = std::move(working_problem);
        refreshTreePresolveProfile();
    }

    auto applyPostsolve = [&](MipResult& result) {
        if (did_presolve) {
            // LP/MIP subsolvers already report values in the transformed space
            // including transformed obj_offset. Postsolve reconstructs primal
            // variables only; objective/bound offsets must not be added again.
            // A restarted run can end on its cutoff, whose point the caller
            // holds. Only a model presolve emptied has an empty point.
            if (!result.solution.empty() ||
                (result.status == Status::Optimal && (!restarted || problem_.num_cols == 0))) {
                result.solution = presolver.postsolve(result.solution);
            }
        }
    };

    // The GPU's search beside this run (#1105), if there is one. Its thread uses nothing of
    // the run, and ends with it on any way out.
    std::optional<heuristic_detail::GpuImproveWorker> gpu_search;
    const bool gpu_turns = gpu_improve_repeatable_ && parallel_mode_ == ParallelMode::Deterministic;
    auto observeIncumbents = [&](SolutionPool& pool) {
        if (!incumbent_observer_ && !log_incumbents_ && !gpu_search) {
            return;
        }
        // The pool checks its points against the reduced model, and a
        // postsolved point can still miss the model as loaded (#245). Report
        // it checked there, repaired with its integers fixed, or not at all.
        // The repair's work is the observer's, not the search's. It finishes
        // a point already found, so it runs to its iteration cap (#351, #675).
        // The log line has the pool's objective, without that check.
        pool.setObserver([&](const HeuristicSolution& solution, const std::string& source) {
            record_incumbent(solution.objective, source.c_str());
            if (gpu_search) {
                gpu_search->offer(solution);
            }
            if (!incumbent_observer_) {
                return;
            }
            const LpProblem& loaded =
                using_transformed_problem && !problem_restored ? original_problem : problem_;
            std::vector<Real> x =
                did_presolve ? presolver.postsolve(solution.values) : solution.values;
            double observer_work = 0.0;
            auto checked = completeIncumbent(loaded, x, solution.objective, observer_work);
            if (checked.has_value()) {
                incumbent_observer_(checked->values, source);
            }
        });
    };

    // For the root (#999); the tree looks again at what the root leaves.
    updateObjectiveLattice();

    // If no integers, solve as LP directly.
    if (!problem_.hasIntegers() && !problem_.hasNativeSos()) {
        if (verbose_) {
            log_.log("mipx v%s\n", MIPX_VERSION);
            unsigned logical = std::thread::hardware_concurrency();
            const char* tbb_str = "";
#ifdef MIPX_HAS_TBB
            tbb_str = ", TBB";
#endif
            log_.log("Thread count: %u logical processors, using up to 1 thread%s\n", logical,
                     tbb_str);
            log_.log("Solving LP with:\n  %d rows, %d cols, %d nonzeros\n\n", problem_.num_rows,
                     problem_.num_cols, problem_.matrix.numNonzeros());
        }

        std::vector<Real> point;
        auto solveLp = [&](const LpProblem& model) {
            DualSimplexSolver lp;
            setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
            lp.load(model);
            lp.setVerbose(verbose_);
            setLpTimeLimit(lp, timeLeft());
            const auto solved = lp.solve();
            presolved_infeasible_unsure_ = did_presolve && lp.infeasibleAtFinalPrimalTol();
            point = solved.status == Status::Optimal ? lp.getPrimalValues() : std::vector<Real>{};
            return solved;
        };
        // As mipx-solve folds an LP (#612, #826). What a MIP's presolve left
        // without integers is not folded, there as here.
        std::optional<LpFold> fold;
        if (lp_folding_ && loaded_lp_) {
            const auto fold_start = Deadline::Clock::now();
            fold = foldLp(problem_);
            if (verbose_) {
                const double seconds =
                    std::chrono::duration<double>(Deadline::Clock::now() - fold_start).count();
                if (fold) {
                    log_.log("Folding: %d rows, %d cols, %d nonzeros, %.4fs\n\n",
                             fold->problem.num_rows, fold->problem.num_cols,
                             fold->problem.matrix.numNonzeros(), seconds);
                } else {
                    log_.log("Folding: none, %.4fs\n\n", seconds);
                }
            }
        }
        auto lr = solveLp(fold ? fold->problem : problem_);
        if (fold && lr.status != Status::TimeLimit) {
            // The folded LP's verdict is the LP's own, but for tolerances: only
            // a lifted point that holds the unfolded LP is taken, and any other
            // verdict than a time limit comes from the unfolded LP.
            bool holds = false;
            if (lr.status == Status::Optimal) {
                point = fold->lift(point);
                holds = pointHoldsModel(problem_, point);
            }
            if (!holds) {
                if (verbose_) {
                    std::fflush(stdout);
                    log_.log("The folded model %s; solving again without folding\n",
                             lr.status == Status::Optimal
                                 ? "gave a point that misses the unfolded one"
                                 : "has no optimum");
                }
                const auto folded = lr;
                if (timeLeft() > 0.0) {
                    lr = solveLp(problem_);
                    lr.iterations += folded.iterations;
                    lr.work_units += folded.work_units;
                } else {
                    presolved_infeasible_unsure_ = false;
                    lr.status = Status::TimeLimit;
                }
            }
        }

        MipResult result;
        result.status = lr.status;
        result.objective = lr.objective;
        result.best_bound = lr.objective;
        result.gap = 0.0;
        if (lr.status == Status::TimeLimit) {
            // Stopped by the deadline (#336): no point and no bound.
            result.objective = kInf;
            result.best_bound = -kInf;
            result.gap = kInf;
        }
        if (restarted && lr.status != Status::Optimal) {
            result.best_bound = -kInf;  // The caller falls back on its own.
        }
        result.nodes = 0;
        result.lp_iterations = lr.iterations;
        result.work_units = canonicalReportedWork(lr.work_units + symmetry_pre_work);
        result.time_seconds = elapsed();
        if (lr.status == Status::Optimal) {
            result.solution = std::move(point);
            record_incumbent(result.objective, "presolve_lp");
            if (verbose_) {
                std::fflush(stdout);
                log_.log("\nOptimal: %.10e (%d iterations)\n", log_obj_sign_ * result.objective,
                         lr.iterations);
            }
        }
        applyPostsolve(result);
        restoreProblem();
        // After a restart the observer has seen this solve's other incumbents.
        if (restarted && incumbent_observer_ && result.status == Status::Optimal &&
            isAcceptableIncumbent(result.solution)) {
            incumbent_observer_(result.solution, "presolve_lp");
        }
        return result;
    }

    branching_rule_.reset(problem_.num_cols);
    if (conflict_activity_branching_enabled_ && conflicts_enabled_ && num_threads_ <= 1) {
        conflict_scores_.resize(problem_.num_cols, 0.0);
    }
    // Set every solve, so turning strong branching back on takes effect.
    branching_rule_.setStrongBranchProbeBudget(
        strong_branching_enabled_ ? ReliabilityBranching::kDefaultStrongBranchProbeBudget : 0);
    Real incumbent = kInf;
    std::vector<Real> best_solution;
    Int total_lp_iters = 0;
    double total_work = symmetry_pre_work + restart_cut_work;

    std::vector<Index> discrete_vars;
    discrete_vars.reserve(problem_.num_cols);
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (isDiscreteType(problem_.col_type[j])) {
            discrete_vars.push_back(j);
        }
    }

    // Root conflict graph and clique table over the presolved problem. Built
    // before probing so both root separation and node propagation see it.
    // Presolve's cliques hold for its reduced model, so they go with it.
    buildCliqueTable(clique_table_probing_ && did_presolve ? std::span(presolver.cliques())
                                                           : std::span<const Clique>{});
    // Charge what the build produced, not its wall-clock time: total_work is
    // deterministic, and replays compare it exactly.
    // Over the unlimited size the edges are too many to stand for the work.
    const auto clique_reads = conflict_graph_.numBinaries() > ConflictGraph::kUnlimitedBinaries
                                  ? conflict_graph_.numReads() + clique_table_.numReads()
                                  : std::int64_t{clique_stats_.num_conflict_edges};
    total_work += static_cast<double>(clique_reads + clique_stats_.num_cliques) * 1e-6;

    // Root probing: discover implications, variable bounds, and fixings.
    if ((probing_enabled_ || systematic_probing_enabled_) && !discrete_vars.empty()) {
        const double bench_start = bench_phase_start();
        std::optional<OverheadBudget::Phase> phase;
        if (systematic_probing_enabled_ && root_learning_overhead_.limit) {
            const auto now = Deadline::Clock::now();
            phase = root_learning_overhead_.start(timeLeft(now), now);
        }
        const bool can_probe = !phase || phase->canStart();
        if (can_probe && !using_transformed_problem) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const bool probing_infeasible = runRootProbing(phase ? &*phase : nullptr);
        if (phase && can_probe) {
            root_learning_overhead_.charge(*phase, Deadline::Clock::now(),
                                           probing_stats_.variables_probed);
        }
        bench_phase_end("probing", bench_start);
        total_work += systematic_probing_enabled_
                          ? static_cast<double>(probing_stats_.row_visits +
                                                probing_stats_.implication_candidates) *
                                1e-6
                          : static_cast<double>(probing_stats_.work) * kProbingWorkUnit;
        if (probing_infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 0;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    if (propagate_native_sos2) {
        auto& stats = lp_stats_.root_sos2_propagation;
        stats = propagateSos2(problem_, problem_.col_lower, problem_.col_upper);
        total_work += static_cast<double>(stats.member_visits) * 1e-6;
        if (verbose_) {
            log_.log("Root SOS2 propagation: fixings=%llu prunes=%d\n",
                     static_cast<unsigned long long>(stats.fixings), stats.prunes);
        }
        if (stats.prunes > 0) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    SolutionPool solution_pool(problem_.sense);
    observe_bench_incumbents(solution_pool);
    if (root_rapid_learning_enabled_ && !discrete_vars.empty() &&
        rapid_learning_stats_.stop == RapidLearningStop::NotRun) {
        const double bench_start = bench_phase_start();
        const auto now = Deadline::Clock::now();
        const auto phase = root_learning_overhead_.start(timeLeft(now), now);
        const bool can_learn = root_rapid_learning_max_nodes_ > 0 &&
                               root_rapid_learning_row_budget_ > 0 && phase.canStart();
        if (can_learn && !using_transformed_problem && saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const bool infeasible = runRootRapidLearning(
            solution_pool, using_transformed_problem ? &original_problem : nullptr,
            did_presolve ? &presolver : nullptr, phase);
        if (root_learning_overhead_.limit && can_learn) {
            root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                           rapid_learning_stats_.nodes);
        }
        bench_phase_end("rapid_learning", bench_start);
        root_learning_clauses_active_ = rapid_learning_stats_.conflicts_imported > 0;
        total_work +=
            (static_cast<double>(rapid_learning_stats_.row_visits) + rapid_learning_stats_.nodes) *
            1e-6;
        if (infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (auto best = solution_pool.bestSolution()) {
            incumbent = best->objective;
            best_solution = std::move(best->values);
            logIncumbent(incumbent, "root_rapid_learning");
        }
    }
    if (gpu_improve_enabled_ && root_submip_level_ == 0 && !discrete_vars.empty() &&
        !problem_.hasNativeSos()) {
        heuristic_detail::GpuImproveOptions options{.seed = heuristic_seed_};
        if (gpu_improve_test_mode_) {
            options.device = heuristic_detail::JumpDevice::CpuLanes;
            options.searches = 32;
            options.steps_per_call = 200;
            options.calls_per_start = 1;  // A test's solve ends before many calls.
        }
        if (gpu_turns) {
            // Of an M5 Pro's calls, about as long as kGpuTurnWork takes the solve, and as much
            // again for the LPs.
            options.lp_work_per_call = 10.0;
            options.lp_iterations = 2000;
        }
        const Int calls_per_turn = gpu_improve_test_mode_ ? 1 : 5;
        gpu_search.emplace(problem_, options, Deadline::after(timeLeft()),
                           gpu_turns ? calls_per_turn : 0);
        for (const auto* point : {&best_solution, &restart_guide_}) {
            if (!point->empty()) {
                gpu_search->offer({*point, heuristic_detail::computeObjective(problem_, *point)});
            }
        }
    }
    observeIncumbents(solution_pool);

    // Takes a point of a heuristic before the root LP when it beats the incumbent and holds
    // both the reduced and the loaded model. Adds the checks to `work`. A cutoff can stand
    // without a point: with `below_cutoff` the point has to beat that too.
    auto acceptPreRootPoint = [&](HeuristicSolution& candidate, const char* source,
                                  std::uint64_t& work, bool below_cutoff = false) {
        auto validationWork = [](const LpProblem& model) {
            return static_cast<std::uint64_t>(model.matrix.numNonzeros()) + model.num_rows +
                   model.num_cols;
        };
        work += validationWork(problem_);
        bool valid = isAcceptableIncumbent(candidate.values);
        if (valid && using_transformed_problem) {
            const auto checkLoaded = [&](std::span<const Real> point) {
                work += validationWork(original_problem);
                if (!pointHoldsModel(original_problem, point)) {
                    return false;
                }
                work += original_problem.num_cols;
                const Real loaded_objective =
                    heuristic_detail::computeObjective(original_problem, point);
                // Like rapid learning, use the more conservative objective
                // for the cutoff if presolve changed the arithmetic.
                candidate.objective = std::max(candidate.objective, loaded_objective);
                return std::isfinite(loaded_objective);
            };
            // load() has already linearized model features in original_problem.
            // Postsolve restores those columns too. Symmetry cuts only add rows.
            valid = did_presolve ? checkLoaded(presolver.postsolve(candidate.values))
                                 : checkLoaded(candidate.values);
        }
        if (!valid ||
            ((below_cutoff || !best_solution.empty()) && candidate.objective >= incumbent)) {
            return false;
        }
        incumbent = candidate.objective;
        best_solution = candidate.values;
        solution_pool.submit(std::move(candidate), source, 0);
        return true;
    };
    Int gpu_points = 0;
    Int gpu_points_refused = 0;
    Int gpu_test_waits = 0;
    constexpr double kGpuTurnWork = 100.0;
    double next_gpu_turn = -1.0;  // Of total_work; below 0 before the search starts.
    // Called where the run can take a new incumbent, by one thread at a time.
    struct DropGpuPointsOnExit {
        std::function<bool(bool)>& take;
        std::function<void(std::span<const Real>, bool)>& offer_lp;
        ~DropGpuPointsOnExit() {
            take = nullptr;
            offer_lp = nullptr;
        }
    } drop_gpu_points_on_exit{take_gpu_point_, offer_lp_point_};
    if (gpu_search) {
        take_gpu_point_ = [&](bool in_tree) {
            if (gpu_improve_test_mode_) {
                if (gpu_improve_tree_only_ && !in_tree) {
                    return false;
                }
                if (!gpu_turns && gpu_points == 0 && gpu_test_waits < 20) {
                    ++gpu_test_waits;
                    gpu_search->waitForCall();
                }
            }
            std::optional<HeuristicSolution> point;
            if (!gpu_turns) {
                point = gpu_search->take(incumbent);
            } else if (gpu_search->started()) {
                const double turn_work = gpu_improve_test_mode_ ? 0.2 : kGpuTurnWork;
                if (next_gpu_turn < 0.0) {
                    next_gpu_turn = total_work + turn_work;
                }
                if (total_work >= next_gpu_turn) {
                    point = gpu_search->nextTurn(incumbent);
                    next_gpu_turn = total_work + turn_work;
                }
            }
            if (!point) {
                return false;
            }
            std::uint64_t checks = 0;  // Not the solve's work, as the search's own is not.
            const bool taken = acceptPreRootPoint(*point, "gpu_search", checks, true);
            ++(taken ? gpu_points : gpu_points_refused);
            return taken;
        };
        if (gpu_improve_lp_points_enabled_) {
            // The root's last point replaces the one before; a node's waits for its turn.
            offer_lp_point_ = [&](std::span<const Real> point, bool in_tree) {
                gpu_search->offerLpPoint(point, /*replace=*/!in_tree);
            };
        }
    }
    // Ends the search, and takes what it found last.
    const auto finishGpuSearch = [&] {
        if (!gpu_search) {
            return;
        }
        gpu_search->stop();
        if (!gpu_turns) {  // Else the clock has decided how far the last turn came.
            takeGpuPoint();
        }
        take_gpu_point_ = nullptr;
        offer_lp_point_ = nullptr;
        gpu_improve_lp_starts_ += gpu_search->result().lp_starts;
        if (verbose_) {
            const auto& found = gpu_search->result();
            if (!gpu_search->error().empty()) {
                log_.log("GPU search: failed: %s\n", gpu_search->error().c_str());
            } else if (!gpu_search->started()) {
                log_.log("GPU search: no point to start from\n");
            } else if (found.device.empty()) {
                log_.log("GPU search: no device\n");
            } else {
                log_.log(
                    "GPU search: device=%s searches=%d calls=%lld points=%lld lps=%lld "
                    "improvements=%d taken=%d refused=%d\n",
                    found.device.c_str(), found.searches, static_cast<long long>(found.calls),
                    static_cast<long long>(found.points), static_cast<long long>(found.lp_solves),
                    static_cast<Int>(found.improvements.size()), gpu_points, gpu_points_refused);
                if (found.lp_starts > 0) {
                    log_.log(
                        "GPU search: %lld starts from LP points gave %lld improvements\n",
                        static_cast<long long>(found.lp_starts),
                        static_cast<long long>(std::ranges::count_if(
                            found.improvements, [](const auto& i) { return i.from_lp_point; })));
                }
            }
        }
        gpu_search.reset();
    };
    if (pre_root_feasibility_jump_enabled_ && best_solution.empty() && !discrete_vars.empty() &&
        !problem_.hasNativeSos() && (!restarted || loaded_jump_point != nullptr)) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(3.0, 0.25 * timeLeft(now)), now);
        std::vector<Real> start;
        if (loaded_jump_point != nullptr) {
            start = did_presolve ? presolver.mapForward(*loaded_jump_point) : *loaded_jump_point;
        }
        auto jump = heuristic_detail::runPreRootFeasibilityJump(
            problem_, heuristic_seed_, deadline, pre_root_feasibility_jump_fresh_retries_,
            pre_root_feasibility_jump_fresh_work_, start,
            pre_root_feasibility_jump_objective_work_);
        bool accepted = false;
        // The better points sit closer to the rows' tolerances, which postsolve can
        // magnify, so the first one is the fallback when the best is refused (#965).
        for (auto* point : {&jump.solution, &jump.first}) {
            accepted = accepted || (*point && acceptPreRootPoint(
                                                  **point, "pre_root_feasibility_jump", jump.work));
        }
        total_work += static_cast<double>(jump.work) * 1e-6;
        if (verbose_) {
            log_.log("Pre-root feasibility jump: work=%llu stop=%s objective=%.10e%s%s\n",
                     static_cast<unsigned long long>(jump.work),
                     accepted
                         ? "feasible"
                         : (jump.solution ? "rejected" : (deadline.passed() ? "guard" : "search")),
                     log_obj_sign_ * incumbent, start.empty() ? "" : " start=loaded",
                     accepted && jump.timed_out ? " cut_short=guard" : "");
        }
    }
    // LocalMIP (#1083) after the jump: from nothing when there is no point, and when asked
    // to, from the best one.
    if (pre_root_local_mip_enabled_ && !restarted && !discrete_vars.empty() &&
        !problem_.hasNativeSos() && (best_solution.empty() || pre_root_local_mip_improve_) &&
        timeLeft() > 0.0) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(5.0, 0.25 * timeLeft(now)), now);
        const bool improve = !best_solution.empty();
        // So that a tiny model without a point does not take the whole limit, which is
        // seconds: no first point of the #1083 runs took this many visits a nonzero.
        constexpr std::uint64_t kVisitsPerNonzero = 200000;
        const auto nonzeros =
            std::max<std::uint64_t>(1, static_cast<std::uint64_t>(problem_.matrix.numNonzeros()));
        const auto limit = std::min(static_cast<std::uint64_t>(pre_root_local_mip_work_) * 1000000,
                                    kVisitsPerNonzero * nonzeros);
        auto search = heuristic_detail::runPreRootLocalMip(problem_, heuristic_seed_, deadline,
                                                           limit, 256 * nonzeros, best_solution);
        bool accepted = false;
        for (auto* point : {&search.solution, &search.first}) {
            accepted = accepted ||
                       (*point && acceptPreRootPoint(**point, "pre_root_local_mip", search.work));
        }
        total_work += static_cast<double>(search.work) * 1e-6;
        if (verbose_) {
            log_.log(
                "Pre-root LocalMIP: work=%llu first=%llu stop=%s objective=%.10e%s spent=%.2fs "
                "time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<unsigned long long>(search.first_work),
                accepted
                    ? "feasible"
                    : (search.timed_out ? "guard"
                                        : (search.solution && !improve ? "rejected" : "search")),
                log_obj_sign_ * incumbent, improve ? " start=incumbent" : "",
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // A local search of its own for covering and partitioning models (#1142), on the
    // solve's thread before there are others.
    if (pre_root_set_search_enabled_ && !restarted && !discrete_vars.empty() &&
        !problem_.hasNativeSos() && timeLeft() > 0.0 &&
        heuristic_detail::setLocalSearchApplies(problem_, symmetry_cuts_added)) {
        const auto now = Deadline::Clock::now();
        // So that a tiny model does not take the whole limit. Both limits are from #1147.
        constexpr std::uint64_t kVisitsPerNonzero = 30000;
        const auto limit =
            std::min(static_cast<std::uint64_t>(pre_root_set_search_work_) * 1000000,
                     kVisitsPerNonzero * static_cast<std::uint64_t>(problem_.matrix.numNonzeros()));
        auto search = heuristic_detail::runSetLocalSearch(
            problem_, Deadline::after(0.1 * timeLeft(now), now), limit, incumbent);
        const bool accepted =
            search.solution &&
            acceptPreRootPoint(*search.solution, "pre_root_set_search", search.work);
        total_work += static_cast<double>(search.work) * 1e-6;
        if (verbose_) {
            log_.log(
                "Pre-root set search: work=%llu descents=%lld stop=%s point=%s objective=%.10e "
                "spent=%.2fs time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<long long>(search.descents), search.timed_out ? "guard" : "work",
                accepted ? "better" : (search.solution ? "rejected" : "none"),
                log_obj_sign_ * incumbent,
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // HiGHS's central rounding (#1020): the centre alone before the root LP, which
    // can take most of the time limit, and from the LP's vertex to it after that. Not in
    // a restarted run, which has a point already, held back until the cut loop.
    std::vector<Real> centre;
    Real centre_objective = kInf;
    // For the centre and both roundings. The centre's own work limit should bind
    // first; a rounding's propagation can run into this, as on germanrr (#1024).
    double central_seconds = 0.1 * timeLeft();
    auto runCentralRounding = [&](std::span<const Real> vertex) {
        const double started = elapsed();
        auto rounding = heuristic_detail::runCentralRounding(
            problem_, vertex, centre, incumbent,
            Deadline::after(std::min(central_seconds, timeLeft())));
        central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
        total_lp_iters += rounding.lp_iterations;
        total_work += rounding.work_units;
        if (rounding.solution && isAcceptableIncumbent(rounding.solution->values)) {
            incumbent = rounding.solution->objective;
            best_solution = rounding.solution->values;
            solution_pool.submit(std::move(*rounding.solution), "central_rounding", 0);
        }
        if (verbose_) {
            log_.log("Central rounding: from=%s points=%d lp_iters=%d objective=%.10e time=%.2fs\n",
                     vertex.empty() ? "centre" : "root", rounding.points, rounding.lp_iterations,
                     log_obj_sign_ * incumbent, elapsed());
        }
    };
    if (root_central_rounding_enabled_ && !restarted && incumbent == kInf &&
        best_solution.empty() && !discrete_vars.empty() && !problem_.hasNativeSos() &&
        timeLeft() > 0.0) {
        const double started = elapsed();
        auto point = heuristic_detail::computeCentralPoint(problem_, central_seconds);
        total_work += point.work_units;
        centre = std::move(point.values);
        central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
        if (verbose_) {
            log_.log("Analytic centre: %s barrier_iters=%d seconds=%.2f\n",
                     centre.empty() ? "none" : "found", point.iterations, elapsed() - started);
        }
        if (!centre.empty()) {
            runCentralRounding({});
            centre_objective = incumbent;
        }
    }

    // Solve root LP.
    DualSimplexSolver lp;
    setLpPricingOptions(lp, lpOptions(), dual_retain_dse_weights_);
    lp.load(problem_);
    lp.setVerbose(false);

    enum class RootBackend : int {
        Dual = 0,
        Barrier = 1,
        Pdlp = 2,
    };

    struct RootCandidateResult {
        RootBackend backend = RootBackend::Dual;
        LpResult lp_result{};
        std::vector<Real> primals;
        std::vector<BasisStatus> basis;
        std::optional<std::vector<Real>> pdlp_reduced_costs;
        std::string error_message;
        bool used_gpu = false;
        double seconds = 0.0;
    };

    auto backendName = [](RootBackend backend) {
        switch (backend) {
            case RootBackend::Dual:
                return "dual";
            case RootBackend::Barrier:
                return "barrier";
            case RootBackend::Pdlp:
                return "pdlp";
            default:
                return "dual";
        }
    };

    auto backendWarmStartRank = [](RootBackend backend) {
        switch (backend) {
            case RootBackend::Dual:
                return 0;
            case RootBackend::Barrier:
                return 1;
            case RootBackend::Pdlp:
                return 2;
            default:
                return 3;
        }
    };

    auto betterBound = [&](Real candidate, Real incumbent) {
        if (!std::isfinite(incumbent)) {
            return true;
        }
        if (problem_.sense == Sense::Minimize) {
            return candidate < incumbent - 1e-7;
        }
        return candidate > incumbent + 1e-7;
    };

    auto comparableBound = [](Real a, Real b) {
        const Real scale = std::max<Real>({1.0, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= 1e-7 * scale;
    };

    auto runRootBackend = [&](RootBackend backend,
                              const std::atomic<bool>* stop_flag) -> RootCandidateResult {
        RootCandidateResult out;
        out.backend = backend;

        if (stop_flag != nullptr && stop_flag->load(std::memory_order_relaxed)) {
            out.lp_result.status = Status::IterLimit;
            return out;
        }
        // Past the deadline (the race's dual fallback after every arm
        // stopped on it), not even a load().
        if (timeLeft() <= 0.0) {
            out.lp_result.status = Status::TimeLimit;
            return out;
        }

        const auto started = SolveClock::now();
        if (backend == RootBackend::Dual) {
            DualSimplexSolver solver;
            // Before load(), which scales by them.
            solver.setOptions(lpOptions());
            solver.load(problem_);
            solver.setVerbose(false);
            auto opts = solver.getOptions();
            opts.retain_dse_weights =
                dual_retain_dse_weights_.value_or(lp_options_.retain_dse_weights);
            opts.stop_flag = stop_flag;
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
        } else if (backend == RootBackend::Barrier) {
            BarrierSolver solver;
            BarrierOptions opts;
            opts.verbose = false;
            opts.mip_simplex = true;
            opts.algorithm = barrier_algorithm_;
            opts.ordering = barrier_ordering_;
            opts.dualize = barrier_dualize_;
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(problem_);
            // The barrier's clock starts in solve() (#275), so the limit is
            // read after load()'s presolve, which it does not cover.
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
            out.error_message = solver.lastError();
            out.used_gpu = solver.usedGpu();
        } else {
            PdlpSolver solver;
            PdlpOptions opts;
            opts.verbose = false;
            opts.mip_simplex = true;
            opts.use_gpu = (barrier_algorithm_ == BarrierAlgorithm::Auto ||
                            barrier_algorithm_ == BarrierAlgorithm::GpuCholesky ||
                            barrier_algorithm_ == BarrierAlgorithm::GpuAugmented);
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(problem_);
            // As for the barrier: PDLP's clock starts in solve().
            opts.max_solve_seconds = timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            if (out.lp_result.status == Status::Optimal) {
                out.pdlp_reduced_costs = solver.getReducedCosts();
            }
            out.used_gpu = solver.usedGpu();
        }
        if (backend != RootBackend::Dual) {
            out.lp_result.work_units *= kLpOperationWorkUnit;
        }
        out.seconds = std::chrono::duration<double>(SolveClock::now() - started).count();
        return out;
    };

    bool root_used_dual = true;
    std::vector<Real> root_primals;
    std::vector<BasisStatus> root_basis;
    std::optional<std::vector<Real>> root_pdlp_reduced_costs;
    const char* root_backend_used = rootPolicyName(root_lp_policy_);
    // What a second root solve (setRootLpWorkCap) proved before a limit stopped it.
    Real root_resolve_bound = -kInf;

    auto t0 = SolveClock::now();
    LpResult root_result;
    Int root_lp_iters_total = 0;
    double root_lp_work_total = 0.0;
    if (root_lp_policy_ == RootLpPolicy::BarrierRoot) {
        root_used_dual = false;
        const auto result = runRootBackend(RootBackend::Barrier, nullptr);
        root_result = result.lp_result;
        root_primals = result.primals;
        root_basis = result.basis;
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "barrier";
        if (verbose_) {
            log_.log("Root barrier mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
            if (!result.error_message.empty()) {
                log_.log("Root barrier error: %s\n", result.error_message.c_str());
            }
        }
    } else if (root_lp_policy_ == RootLpPolicy::PdlpRoot) {
        root_used_dual = false;
        auto result = runRootBackend(RootBackend::Pdlp, nullptr);
        root_result = result.lp_result;
        root_primals = std::move(result.primals);
        root_pdlp_reduced_costs = std::move(result.pdlp_reduced_costs);
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "pdlp";
        if (verbose_) {
            log_.log("Root PDLP mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
        }
    } else if (root_lp_policy_ == RootLpPolicy::ConcurrentRootExperimental) {
        root_used_dual = false;
        lp_stats_.root_race_runs = 1;
        std::vector<RootCandidateResult> race_results;
        race_results.reserve(3);

        if (parallel_mode_ == ParallelMode::Deterministic) {
            race_results.push_back(runRootBackend(RootBackend::Dual, nullptr));
            race_results.push_back(runRootBackend(RootBackend::Barrier, nullptr));
            race_results.push_back(runRootBackend(RootBackend::Pdlp, nullptr));
        } else {
            // The deadline stops every arm through its own time limit (#336).
            std::atomic<bool> race_stop{false};
            std::mutex race_mutex;
            auto run_and_store = [&](RootBackend backend) {
                auto result = runRootBackend(backend, &race_stop);
                bool mark_stop = false;
                {
                    std::lock_guard<std::mutex> lock(race_mutex);
                    race_results.push_back(result);
                    if (result.lp_result.status == Status::Optimal &&
                        !race_stop.load(std::memory_order_relaxed)) {
                        mark_stop = true;
                    }
                }
                if (mark_stop) {
                    race_stop.store(true, std::memory_order_relaxed);
                }
            };

            std::thread dual_thread(run_and_store, RootBackend::Dual);
            std::thread barrier_thread(run_and_store, RootBackend::Barrier);
            std::thread pdlp_thread(run_and_store, RootBackend::Pdlp);
            dual_thread.join();
            barrier_thread.join();
            pdlp_thread.join();
        }

        lp_stats_.root_race_candidates = static_cast<Int>(race_results.size());
        for (const auto& candidate : race_results) {
            root_lp_iters_total += candidate.lp_result.iterations;
            root_lp_work_total += candidate.lp_result.work_units;
            if (candidate.lp_result.status == Status::IterLimit) {
                ++lp_stats_.root_race_cancelled;
            }
        }

        std::optional<std::size_t> winner;
        Real best_obj = (problem_.sense == Sense::Minimize) ? kInf : -kInf;
        for (std::size_t i = 0; i < race_results.size(); ++i) {
            const auto& c = race_results[i];
            if (c.lp_result.status != Status::Optimal) {
                continue;
            }
            if (!winner.has_value() || betterBound(c.lp_result.objective, best_obj)) {
                winner = i;
                best_obj = c.lp_result.objective;
                continue;
            }
            if (!comparableBound(c.lp_result.objective, best_obj)) {
                continue;
            }
            const auto& w = race_results[*winner];
            // Deterministic tie-break among equal-objective arms: prefer the
            // arm whose result gives the strongest B&B warm-start. Dual yields
            // a simplex basis, Barrier can recover one in its solve, and PDLP
            // can seed crossover after selection. This depends
            // only on the deterministic backend identity, never on wall-clock
            // time (which varies with machine load) nor on the per-backend
            // work_units magnitude (computed on incommensurable scales), so the
            // selected root basis is reproducible regardless of load.
            if (backendWarmStartRank(c.backend) < backendWarmStartRank(w.backend)) {
                winner = i;
            }
        }

        if (!winner.has_value()) {
            for (std::size_t i = 0; i < race_results.size(); ++i) {
                if (race_results[i].lp_result.status == Status::Infeasible ||
                    race_results[i].lp_result.status == Status::Unbounded) {
                    winner = i;
                    break;
                }
            }
        }

        if (!winner.has_value()) {
            // Safety fallback if all race arms terminate without a usable root result.
            auto dual_fallback = runRootBackend(RootBackend::Dual, nullptr);
            race_results.push_back(dual_fallback);
            winner = race_results.size() - 1;
            root_lp_iters_total += dual_fallback.lp_result.iterations;
            root_lp_work_total += dual_fallback.lp_result.work_units;
        }

        const auto& selected = race_results[*winner];
        root_result = selected.lp_result;
        root_primals = selected.primals;
        root_basis = selected.basis;
        root_pdlp_reduced_costs = selected.pdlp_reduced_costs;
        lp_stats_.root_race_winner_seconds = selected.seconds;
        root_backend_used = backendName(selected.backend);
        switch (selected.backend) {
            case RootBackend::Dual:
                ++lp_stats_.root_race_dual_wins;
                break;
            case RootBackend::Barrier:
                ++lp_stats_.root_race_barrier_wins;
                break;
            case RootBackend::Pdlp:
                ++lp_stats_.root_race_pdlp_wins;
                break;
            default:
                break;
        }

        if (verbose_) {
            for (const auto& candidate : race_results) {
                if (!candidate.error_message.empty()) {
                    log_.log(
                        "Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s err=\"%s\"\n",
                        backendName(candidate.backend),
                        static_cast<int>(candidate.lp_result.status),
                        log_obj_sign_ * candidate.lp_result.objective,
                        candidate.lp_result.iterations, candidate.seconds,
                        candidate.used_gpu ? " gpu" : "", candidate.error_message.c_str());
                } else {
                    log_.log("Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s\n",
                             backendName(candidate.backend),
                             static_cast<int>(candidate.lp_result.status),
                             log_obj_sign_ * candidate.lp_result.objective,
                             candidate.lp_result.iterations, candidate.seconds,
                             candidate.used_gpu ? " gpu" : "");
                }
            }
            log_.log("Root race winner=%s time=%.4fs\n", root_backend_used,
                     lp_stats_.root_race_winner_seconds);
        }
    } else {
        // A basis for the second solve, from the folded LP's optimum: folded, the
        // LP can end where it would not unfolded (#1112). Any other verdict is
        // left to that solve, which then starts cold.
        const auto foldedRootBasis = [&]() -> std::optional<std::vector<BasisStatus>> {
            auto seconds = [last = SolveClock::now()]() mutable {
                const auto from = std::exchange(last, SolveClock::now());
                return std::chrono::duration<double>(last - from).count();
            };
            const auto deadline = Deadline::after(timeLeft()).orStop(lp.getOptions().stop_flag);
            // Folding refuses integer columns; the root LP has none.
            LpProblem relaxed = problem_;
            std::ranges::fill(relaxed.col_type, VarType::Continuous);
            const auto fold = foldLp(relaxed);
            const Index nonzeros = relaxed.matrix.numNonzeros();
            const Index left = fold ? fold->problem.matrix.numNonzeros() : nonzeros;
            if (!fold || left > kRootFoldMaxNonzeros * nonzeros) {
                if (verbose_) {
                    log_.log("Root LP folding: not used, %d of %d nonzeros left, %.2fs.\n", left,
                             nonzeros, seconds());
                }
                return std::nullopt;
            }
            const double fold_seconds = seconds();
            DualSimplexSolver folded;
            loadOnLpDefaults(folded, lp, fold->problem);
            folded.setVerbose(verbose_);
            setLpTimeLimit(folded, timeLeft());
            const auto solved = folded.solve();
            root_lp_iters_total += solved.iterations;
            root_lp_work_total += solved.work_units;
            lp_stats_.root_lp_folded_iterations = solved.iterations;
            const double solve_seconds = seconds();
            std::optional<std::vector<BasisStatus>> basis;
            if (solved.status == Status::Optimal) {
                basis = liftedBasis(relaxed, fold->lift(folded.getPrimalValues()),
                                    fold->liftReducedCosts(folded.getReducedCosts()),
                                    fold->liftDuals(folded.getDualValues()), deadline);
            }
            if (solved.status != Status::Infeasible && solved.status != Status::Unbounded) {
                // Its duals lift, so what they prove holds for the root too.
                root_resolve_bound = folded.provenBound();
            }
            lp_stats_.root_lp_folded_basis = basis.has_value();
            if (verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                log_.log(
                    "Root LP folding: %d rows, %d cols, %d of %d nonzeros left, %d iterations, %s; "
                    "fold %.2fs, solve %.2fs, basis %.2fs.\n",
                    fold->problem.num_rows, fold->problem.num_cols, left, nonzeros,
                    solved.iterations, basis ? "a basis" : "no basis", fold_seconds, solve_seconds,
                    seconds());
            }
            return basis;
        };
        lp.setVerbose(verbose_);
        setLpTimeLimit(lp, timeLeft());
        const std::uint64_t cap = loaded_lp_ ? 0 : getRootLpWorkCap();
        lp.setWorkLimit(cap);
        root_result = lp.solve();
        lp.setWorkLimit(0);
        root_lp_iters_total += root_result.iterations;
        root_lp_work_total += root_result.work_units;
        if (cap > 0) {
            lp_stats_.root_lp_capped_work = lp.solveWork();
            if (verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                log_.log("Root LP work: %llu of %llu after %d iterations.\n",
                         static_cast<unsigned long long>(lp.solveWork()),
                         static_cast<unsigned long long>(cap), root_result.iterations);
            }
        }
        if (cap > 0 && root_result.status == Status::IterLimit && lp.solveWork() >= cap &&
            timeLeft() > 0.0) {
            lp_stats_.root_lp_resolved = true;
            if (verbose_) {
                log_.log("Root LP at its work cap: solving it with an LP's defaults.\n");
            }
            const auto folded_basis = root_lp_folding_ ? foldedRootBasis() : std::nullopt;
            std::optional<DualSimplexSolver> fresh(std::in_place);
            loadOnLpDefaults(*fresh, lp, problem_);
            fresh->setVerbose(verbose_);
            // Not from the basis at the cap: that took 2 to 3 times as long (#1022).
            if (folded_basis) {
                fresh->setBasis(*folded_basis);
            }
            setLpTimeLimit(*fresh, timeLeft());
            root_result = fresh->solve();
            lp_stats_.root_lp_second_status = root_result.status;
            lp_stats_.root_lp_second_iterations = root_result.iterations;
            root_lp_iters_total += root_result.iterations;
            root_lp_work_total += root_result.work_units;
            const bool ended =
                root_result.status == Status::Infeasible || root_result.status == Status::Unbounded;
            if (!ended) {
                root_resolve_bound = std::max(root_resolve_bound, fresh->provenBound());
            }
            if (root_result.status == Status::Optimal || (!ended && timeLeft() > 0.0)) {
                // The tree's solver confirms the basis under its own options.
                // If the second solve failed, it goes on from where it stopped.
                if (root_result.status == Status::Optimal) {
                    lp.setBasis(fresh->getBasis());
                }
                fresh.reset();  // its factors can be large
                setLpTimeLimit(lp, timeLeft());
                root_result = lp.solve();
                lp_stats_.root_lp_confirm_iterations = root_result.iterations;
                root_lp_iters_total += root_result.iterations;
                root_lp_work_total += root_result.work_units;
            }
        }
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
        root_backend_used = "dual";
    }
    lp_stats_.root_lp_seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();

    total_lp_iters += root_lp_iters_total;
    total_work += root_lp_work_total;

    if (root_result.status == Status::Infeasible) {
        if (verbose_) {
            log_.log("Root LP infeasible.\n");
        }
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    if (root_result.status == Status::Unbounded) {
        if (verbose_) {
            log_.log("Root LP unbounded.\n");
        }
        MipResult result;
        result.status = Status::Unbounded;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    // The deadline stopped a root LP (#336): the incumbent so far, and the
    // bound that the dual simplex got to (#1022). Barrier and PDLP leave none,
    // so there it is the column bounds'.
    auto rootTimeLimitResult = [&]() {
        finishGpuSearch();
        const Real proven = std::max(lp.provenBound(), root_resolve_bound);
        MipResult result;
        result.status = Status::TimeLimit;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.best_bound = proven > -kInf ? reportedBound(proven, incumbent) : -kInf;
        if (verbose_) {
            std::fflush(stdout);  // the LP solver's printf log comes first
            if (result.best_bound > -kInf) {
                log_.log("Time limit reached in the root LP. Bound: %.10e\n",
                         log_obj_sign_ * result.best_bound);
            } else {
                log_.log("Time limit reached in the root LP.\n");
            }
        }
        if (incumbent < kInf) {
            result.objective = incumbent;
            result.solution = std::move(best_solution);
            if (proven > -kInf) {
                // As at the end of the tree: the bound can prove the incumbent.
                const bool complete = proven >= pruneBound(incumbent);
                if (complete) {
                    result.best_bound = incumbent;
                }
                result.gap = computeGap(incumbent, result.best_bound);
                result.gap_limit_reached = !complete && result.gap < gap_tol_;
                if (complete || result.gap_limit_reached) {
                    result.status = Status::Optimal;
                }
                if (verbose_) {
                    logClosingLine(result);
                }
            }
        }
        result.time_seconds = elapsed();
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    if (root_result.status != Status::Optimal && timeLeft() <= 0.0) {
        return rootTimeLimitResult();
    }

    if (root_result.status != Status::Optimal) {
        if (verbose_) {
            std::fflush(stdout);  // the LP solver's printf log comes first
            log_.log("Root LP failed: status %d\n", static_cast<int>(root_result.status));
        }
        MipResult result;
        result.status = Status::Error;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    Real root_bound = root_result.objective;

    if (verbose_) {
        std::fflush(stdout);  // flush LP solver's printf output before Logger write()
        log_.log("Root LP (%s -> %s): obj = %.10e, %d iters\n", rootPolicyName(root_lp_policy_),
                 root_backend_used, log_obj_sign_ * root_bound, root_result.iterations);
    }

    // Initialize the tree's simplex state. A selected PDLP point seeds
    // crossover directly in this solver, so its cleanup also initializes
    // the cuts and node LPs. Barrier can supply a basis for the sync solve.
    if (!root_used_dual) {
        LpResult sync;
        if (root_pdlp_reduced_costs) {
            const auto deadline = Deadline::after(timeLeft());
            setLpDeadline(lp, deadline);
            const auto candidate =
                crossoverBasis(problem_, root_primals, *root_pdlp_reduced_costs, deadline);
            if (!candidate) {
                return rootTimeLimitResult();
            }
            // On a MIP without the warm box pass and the work trigger, as the
            // other clean-ups (crossoverCleanupOptions() has why). The scaling
            // stays the search's: load() has set it.
            const DualSimplexOptions search_options = lp.getOptions();
            if (!loaded_lp_) {
                DualSimplexOptions options = search_options;
                options.warm_box_phase1 = false;
                options.lu_work_refactor_ratio = 0.0;
                lp.setOptions(options);
            }
            sync = solveCrossoverBasis(lp, *candidate);
            lp.setOptions(search_options);
            if (sync.status == Status::Optimal) {
                const auto starts = lp.basisStartStats();
                lp_stats_.root_pdlp_crossover = !starts.cold_start && !starts.singular_recovery;
                if (verbose_ && lp_stats_.root_pdlp_crossover) {
                    log_.log("Root PDLP crossover: %d simplex iterations.\n", sync.iterations);
                }
            } else {
                // Confirm a contradiction to PDLP's optimum with the same
                // cold solve used when no crossover basis was available.
                total_lp_iters += sync.iterations;
                total_work += sync.work_units;
                if (!lp.loadUntil(problem_, deadline)) {
                    return rootTimeLimitResult();
                }
                sync = lp.solve();
            }
            setLpDeadline(lp, {});
        } else {
            if (!root_basis.empty() &&
                static_cast<Index>(root_basis.size()) == lp.numCols() + lp.numRows()) {
                lp.setBasis(root_basis);
            }
            setLpTimeLimit(lp, timeLeft());
            sync = lp.solve();
        }
        total_lp_iters += sync.iterations;
        total_work += sync.work_units;
        if (sync.status != Status::Optimal && sync.status != Status::Infeasible &&
            sync.status != Status::Unbounded && timeLeft() <= 0.0) {
            // root_bound came from barrier or PDLP, whose "optimal" holds to
            // a relative tolerance only, so it is no proven bound.
            return rootTimeLimitResult();
        }
        if (sync.status == Status::Infeasible) {
            if (verbose_) {
                log_.log("Root sync LP infeasible after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status == Status::Unbounded) {
            if (verbose_) {
                log_.log("Root sync LP unbounded after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Unbounded;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status != Status::Optimal) {
            if (verbose_) {
                log_.log("Root sync LP failed: status %d\n", static_cast<int>(sync.status));
            }
            MipResult result;
            result.status = Status::Error;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = canonicalReportedWork(total_work);
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        root_bound = sync.objective;
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
    }

    // Samples and clauses belong to this working model. A fallback solve in
    // different columns keeps the telemetry and starts with fresh history.
    const bool ran_root_lookahead = root_lp_lookahead_enabled_ && !discrete_vars.empty() &&
                                    root_lp_lookahead_stats_.stop == RootLpLookaheadStop::NotRun;
    if (ran_root_lookahead) {
        const double bench_start = bench_phase_start();
        const auto now = Deadline::Clock::now();
        const auto phase = root_learning_overhead_.start(timeLeft(now), now);
        const bool can_learn = root_lp_lookahead_work_ > 0 && phase.canStart();
        runRootLpLookahead(lp.getOptions(), root_primals, root_basis, root_bound, incumbent, phase);
        const auto& stats = root_lp_lookahead_stats_;
        if (root_learning_overhead_.limit && can_learn) {
            root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                           static_cast<std::uint64_t>(stats.row_visits) +
                                               stats.lp_solves + stats.lp_iterations);
        }
        bench_phase_end("lookahead", bench_start);
        root_learning_clauses_active_ |= stats.conflicts_imported > 0;
        total_lp_iters += stats.lp_iterations;
        total_work +=
            stats.lp_work_units + (static_cast<double>(stats.row_visits) + stats.lp_solves) * 1e-6;
    }

    recordLurkingBounds(lp, root_bound);

    // The result when nothing better than the incumbent is left.
    const auto incumbentOptimalResult = [&]() -> MipResult {
        finishGpuSearch();
        MipResult result;
        result.status = Status::Optimal;
        result.objective = incumbent;
        result.best_bound = incumbent;
        result.gap = 0.0;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        result.solution = std::move(best_solution);
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    // The answer of a run on problem_, whose bounds hold the root's fixings.
    const auto restartOnFixings = [&](Int root_lp_iters) -> MipResult {
        finishGpuSearch();  // The restarted run has a model, and so a search, of its own.
        IncumbentObserver observer;
        if (incumbent_observer_) {
            // The restarted run checks its points against problem_ as it is
            // here. They still go through this run's postsolve.
            observer = [&, outer = incumbent_observer_](const std::vector<Real>& x,
                                                        const std::string& source) {
                if (!did_presolve) {
                    outer(x, source);
                    return;
                }
                const std::vector<Real> loaded_x = presolver.postsolve(x);
                double observer_work = 0.0;
                const auto checked = completeIncumbent(
                    original_problem, loaded_x,
                    heuristic_detail::computeObjective(original_problem, loaded_x), observer_work);
                if (checked.has_value()) {
                    outer(checked->values, source);
                }
            };
        }
        if (restart_cuts_enabled_) {
            // The LP's rows past the model's own are the root's cuts. Without a
            // cut loop yet, the ones from the restart before are still to go in.
            for (Index i = problem_.num_rows; i < lp.numRows(); ++i) {
                SparseRow& cut = restart_cuts_.emplace_back();
                lp.getRowExternal(i, cut.indices, cut.values, cut.lower, cut.upper);
            }
            if (restart_cuts_.empty()) {
                restart_cuts_ = std::move(restart_cuts);
            }
            root_restart_stats_.cuts_offered += static_cast<Int>(restart_cuts_.size());
        }
        // Without a point of its own this run hands on the one it was given.
        restart_point_ = best_solution.empty() ? restart_guide_ : best_solution;
        root_submip_history_.earlier_lp_iterations += static_cast<Real>(total_lp_iters);
        root_submip_history_.earlier_root_lp_iterations += static_cast<Real>(root_lp_iters);
        MipResult result =
            runRootRestart(incumbent, std::move(best_solution), searchWork(total_work),
                           reportedBound(root_bound, incumbent), std::move(observer));
        result.lp_iterations += total_lp_iters;
        result.work_units = canonicalReportedWork(result.work_units + total_work);
        result.time_seconds = elapsed();
        applyPostsolve(result);
        restoreProblem();
        return result;
    };
    // From here on the run looks only for what beats the restart's incumbent.
    // Its point can violate the fixings, so there is none here (RINS takes it
    // from restart_guide_), unless the jump held on to the loaded model's
    // point: its image has the same objective up to rounding.
    const auto takeRestartCutoff = [&]() {
        if (restart_cutoff_ >= incumbent) {
            return false;
        }
        const bool same_point =
            loaded_jump_point != nullptr && !best_solution.empty() &&
            incumbent - restart_cutoff_ <= 1e-9 * std::max(1.0, std::abs(restart_cutoff_));
        incumbent = restart_cutoff_;
        if (!same_point) {
            best_solution.clear();
        }
        return true;
    };

    offerLpPoint(root_primals);
    takeGpuPoint();

    // Early root restart (#918): what the incumbent fixes here, the cut loop
    // need not separate on. Nothing is kept unless the run ends here, as the
    // cuts and the certificates below must hold without an incumbent.
    if (early_root_restart_enabled_ && exact_refinement_mode_ == ExactRefinementMode::Off &&
        lp.getStatus() == Status::Optimal &&
        rootRestartAllowed(std::min(incumbent, restart_cutoff_), root_bound, did_presolve)) {
        if (saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        const std::vector<Real> reduced_costs = lp.getReducedCosts();
        const auto outcome = fixBeforeCuts(std::min(incumbent, restart_cutoff_),
                                           {root_bound, root_primals, reduced_costs}, total_work);
        if (outcome != EarlyFixingOutcome::TooFew) {
            takeRestartCutoff();
            total_work += root_lurking_work_;
            if (outcome == EarlyFixingOutcome::IncumbentOptimal) {
                if (verbose_) {
                    log_.log("Root fixings leave nothing better than the incumbent.\n");
                }
                return incumbentOptimalResult();
            }
            ++root_restart_stats_.before_cuts;
            return restartOnFixings(total_lp_iters);
        }
    }

    // The cut loop, the back-outs and the tree reuse this solver: each solve
    // that runs against the deadline sets its own limit.
    setLpTimeLimit(lp, -1.0);

    // Only while the centre's point, or none, is all there is.
    if (!centre.empty() && incumbent == centre_objective && lp.getStatus() == Status::Optimal &&
        timeLeft() > 0.0) {
        runCentralRounding(root_primals);
    }

    // Run cutting planes at root (suppress LP iteration logs — we log per round).
    // Preserve a replay model before any root cuts or incumbent-dependent
    // reduced-cost fixing. Those deductions cannot certify a global cut.
    std::optional<LpProblem> reconvergence_model;
    if (reconvergenceCutsActive()) {
        reconvergence_model = problem_;
    }
    // Here for the same reason: a fixing that depends on the incumbent makes no
    // column integer in every solution.
    implied_integers_.clear();
    if ((implied_integer_cuts_ && cuts_enabled_) || implied_integer_bounds_ ||
        implied_integer_branching_) {
        implied_integers_ = ImpliedIntegers::byEquations(problem_);
        if (verbose_) {
            log_.log("Implied integers: %d continuous columns\n",
                     static_cast<Int>(implied_integers_.size()));
        }
    }
    if (implied_integer_branching_) {
        branching_rule_.setImpliedIntegers(implied_integers_);
    }
    std::optional<NodeCutSeparator> node_cuts;
    if (nodeCutsActive() && problem_.hasIntegers()) {
        node_cuts.emplace(withIntegerColumns(problem_, cutImpliedIntegers()), vb_store_,
                          row_variable_bounds_, cut_family_config_, node_tableau_cuts_enabled_,
                          cut_strengthening_, Deadline::after(timeLeft()));
        total_work += node_cuts->setupWork();
    }
    LpProblem root_certificate_problem;
    LpProblem* root_certificate_problem_ptr = nullptr;
    // Choose serial or parallel tree search.
    bool use_parallel = false;
#ifdef MIPX_HAS_TBB
    use_parallel = (num_threads_ > 1);
#endif
    // The tree's LP proofs read a copy of the rows its LPs start from, taken
    // before incumbent-dependent fixings (#789). It is this one, which the root
    // cut loop extends, unless parallel workers hold no root cuts (#807).
    const bool serial_tree = num_threads_ <= 1;
    const bool tree_lp_proofs =
        conflictRayShorteningActive() || lpConflictProofsActive() || boundConflictLearningActive();
    const bool workers_have_root_cuts = use_parallel && parallel_root_cuts_;
    if (exact_refinement_mode_ != ExactRefinementMode::Off ||
        (tree_lp_proofs && (serial_tree || workers_have_root_cuts))) {
        root_certificate_problem = problem_;
        root_certificate_problem_ptr = &root_certificate_problem;
    }
    std::optional<LpProblem> model_proof_rows;
    if (tree_lp_proofs && use_parallel && !workers_have_root_cuts) {
        model_proof_rows = problem_;
    }
    lp.setVerbose(false);
    SlackCutPool slack_cuts;
    std::vector<Real> pre_cut_primals;
    if (cuts_enabled_ && problem_.hasIntegers()) {
        pre_cut_primals = root_primals;
        if (root_used_dual || !root_basis.empty()) {
            const Real cutoff = root_cutoff_feedback_enabled_ && std::isfinite(incumbent) &&
                                        isAcceptableIncumbent(best_solution)
                                    ? heuristic_detail::computeObjective(problem_, best_solution)
                                    : kInf;
            const bool propagate_root_cuts = root_cut_propagation_enabled_ ||
                                             root_cut_inference_enabled_ ||
                                             root_inactive_cut_propagation_enabled_;
            if ((propagate_root_cuts || std::isfinite(cutoff)) &&
                cut_effort_mode_ != CutEffortMode::Off && max_cut_rounds_ > 0) {
                if (root_certificate_problem_ptr == nullptr) {
                    root_certificate_problem = problem_;
                    root_certificate_problem_ptr = &root_certificate_problem;
                }
                if (propagate_root_cuts && saved_root_lower.empty()) {
                    saved_root_lower = problem_.col_lower;
                    saved_root_upper = problem_.col_upper;
                }
            }
            t0 = SolveClock::now();
            const bool root_lp_changed = runCuttingPlanes(
                lp, total_lp_iters, total_work, root_certificate_problem_ptr, cutoff, incumbent,
                best_solution, solution_pool, slack_cuts, restart_cuts);
            restart_cuts.clear();
            lp_stats_.root_cut_lp_seconds =
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            // A failed round is backed out (to the LP the cuts started
            // from, if need be), so a non-Optimal LP here holds no cuts and
            // the root solution from before them stands.
            if (root_lp_changed && lp.getStatus() == Status::Optimal) {
                root_bound = lp.getObjective();
                root_primals = lp.getPrimalValues();
                root_basis = lp.getBasis();
            }
        }
    }

    auto objectiveMismatchAllowed = [&](const LpCertificateMetrics& metrics, Real reported_obj,
                                        Real tol) {
        const Real scale =
            std::max<Real>({1.0, std::abs(reported_obj), std::abs(metrics.recomputed_objective)});
        return metrics.objective_mismatch <= tol * scale;
    };
    auto certificatePassed = [&](const LpCertificateMetrics& metrics, Real reported_obj) {
        if (metrics.max_row_violation > exact_refinement_certificate_tol_) {
            return false;
        }
        if (metrics.max_col_violation > exact_refinement_certificate_tol_) {
            return false;
        }
        if (!objectiveMismatchAllowed(metrics, reported_obj, exact_refinement_certificate_tol_)) {
            return false;
        }
        if (exact_refinement_rational_check_ &&
            (!metrics.rational_supported || !metrics.rational_ok)) {
            return false;
        }
        return true;
    };

    if (exact_refinement_mode_ != ExactRefinementMode::Off) {
        const LpProblem& certificate_problem =
            (root_certificate_problem_ptr != nullptr) ? *root_certificate_problem_ptr : problem_;
        double eval_work_units = 0.0;
        auto baseline_metrics = evaluateLpCertificate(
            certificate_problem, root_primals, root_bound, exact_refinement_rational_check_,
            exact_refinement_certificate_tol_, exact_refinement_rational_scale_, &eval_work_units);
        exact_refinement_stats_.max_row_violation_before = baseline_metrics.max_row_violation;
        exact_refinement_stats_.max_col_violation_before = baseline_metrics.max_col_violation;
        exact_refinement_stats_.objective_mismatch_before = baseline_metrics.objective_mismatch;

        const bool warning_trigger =
            baseline_metrics.max_row_violation > exact_refinement_warning_tol_ ||
            baseline_metrics.max_col_violation > exact_refinement_warning_tol_ ||
            !objectiveMismatchAllowed(baseline_metrics, root_bound,
                                      exact_refinement_warning_tol_) ||
            (exact_refinement_rational_check_ &&
             (!baseline_metrics.rational_supported || !baseline_metrics.rational_ok));

        const bool trigger_refinement =
            (exact_refinement_mode_ == ExactRefinementMode::On) ||
            (exact_refinement_mode_ == ExactRefinementMode::Auto && warning_trigger);
        exact_refinement_stats_.triggered = trigger_refinement;

        auto refined_primals = root_primals;
        Real refined_objective = root_bound;
        auto refined_metrics = baseline_metrics;

        if (trigger_refinement) {
            for (Int round = 0; round < exact_refinement_max_rounds_; ++round) {
                if (timeLeft() <= 0.0) {
                    break;
                }
                ++exact_refinement_stats_.rounds;

                iterativePrimalRepair(certificate_problem, refined_primals,
                                      exact_refinement_certificate_tol_,
                                      exact_refinement_repair_passes_, &eval_work_units);
                exact_refinement_stats_.repair_passes += exact_refinement_repair_passes_;

                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    exact_refinement_rational_check_, exact_refinement_certificate_tol_,
                    exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }

                // Unlimited, as the cut back-outs: a warm re-solve, usually
                // of no iterations, and a stopped one would leave `lp`
                // non-optimal for the root basis and branching (#240).
                auto refine_result = lp.solve();
                ++exact_refinement_stats_.resolve_calls;
                exact_refinement_stats_.resolve_iterations += refine_result.iterations;
                exact_refinement_stats_.resolve_work_units += refine_result.work_units;
                total_lp_iters += refine_result.iterations;
                total_work += refine_result.work_units;
                if (refine_result.status != Status::Optimal) {
                    break;
                }

                refined_objective = refine_result.objective;
                refined_primals = lp.getPrimalValues();
                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    exact_refinement_rational_check_, exact_refinement_certificate_tol_,
                    exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }
            }
        }

        if (trigger_refinement &&
            objectiveMismatchAllowed(refined_metrics, refined_objective,
                                     exact_refinement_certificate_tol_) &&
            refined_metrics.max_row_violation <=
                baseline_metrics.max_row_violation + exact_refinement_certificate_tol_ &&
            refined_metrics.max_col_violation <=
                baseline_metrics.max_col_violation + exact_refinement_certificate_tol_) {
            root_primals = refined_primals;
            root_bound = refined_objective;
        }

        exact_refinement_stats_.max_row_violation_after = refined_metrics.max_row_violation;
        exact_refinement_stats_.max_col_violation_after = refined_metrics.max_col_violation;
        exact_refinement_stats_.objective_mismatch_after = refined_metrics.objective_mismatch;
        exact_refinement_stats_.rows_evaluated = refined_metrics.rows_evaluated;
        exact_refinement_stats_.cols_evaluated = refined_metrics.cols_evaluated;
        exact_refinement_stats_.rational_supported = refined_metrics.rational_supported;
        exact_refinement_stats_.rational_certificate_passed =
            (!exact_refinement_rational_check_) ||
            (refined_metrics.rational_supported && refined_metrics.rational_ok);
        exact_refinement_stats_.certificate_passed =
            certificatePassed(refined_metrics, refined_objective);
        exact_refinement_stats_.evaluation_work_units = eval_work_units;
        total_work += eval_work_units;

        if (verbose_) {
            log_.log(
                "Exact refinement: mode=%s triggered=%s rounds=%d resolves=%d "
                "row_violation=%.3e->%.3e col_violation=%.3e->%.3e "
                "obj_mismatch=%.3e->%.3e cert=%s rational=%s\n",
                exactRefinementModeName(exact_refinement_mode_), trigger_refinement ? "yes" : "no",
                exact_refinement_stats_.rounds, exact_refinement_stats_.resolve_calls,
                exact_refinement_stats_.max_row_violation_before,
                exact_refinement_stats_.max_row_violation_after,
                exact_refinement_stats_.max_col_violation_before,
                exact_refinement_stats_.max_col_violation_after,
                exact_refinement_stats_.objective_mismatch_before,
                exact_refinement_stats_.objective_mismatch_after,
                exact_refinement_stats_.certificate_passed ? "ok" : "warn",
                exact_refinement_stats_.rational_certificate_passed ? "ok" : "warn");
        }
    }

    if (conflict_bench_stats_) {
        conflict_stats_.root_bound_before_tree = log_obj_sign_ * root_bound;
    }
    // Check if root solution is integer feasible.
    root_basis = lp.getBasis();
    // Snapshot the root relaxation's reduced costs *here*, next to the basis and
    // while root_bound and root_primals still describe this same LP solution.
    // Reduced-cost fixing is only sound for a (reduced cost, primal point,
    // objective) triple that comes from one optimal basis. The root heuristics
    // below re-solve `lp` with substituted objectives (aux-objective,
    // zero-objective, feasibility pump, proximity) and with fixed column bounds
    // (RENS, RINS, local branching, undercover, ...). They restore the objective
    // vector, the bounds and the basis, but the solver's cached duals are
    // whatever its last simplex solve produced, and setBasis() does not
    // recompute them. Reading lp.getReducedCosts() after the portfolio therefore
    // yields the duals of a heuristic subproblem, which are not dual-feasible
    // for the root relaxation. Pairing those with root_primals/root_bound made
    // global reduced-cost fixing unsound and silently cut off optimal solutions.
    std::vector<Real> root_reduced_costs = lp.getReducedCosts();
    // Without an optimal root LP (a cut back-out that did not re-solve) these
    // reduced costs prove nothing about root_primals and root_bound.
    const bool root_reduced_costs_valid = lp.getStatus() == Status::Optimal;
    total_work += root_lurking_work_;
    HeuristicRuntimeConfig runtime_config = makeHeuristicRuntimeConfig();
    HeuristicRuntime root_runtime(runtime_config);
    if (incumbent < solution_pool.bestObjective() && !best_solution.empty()) {
        solution_pool.submit({best_solution, incumbent}, "pre_root_stage", 0);
    }
    if (takeRestartCutoff()) {
        if ((objective_cutoff_ || loaded_jump_point != nullptr) &&
            root_bound >= pruneBound(incumbent)) {
            root_runtime.finish();
            return incumbentOptimalResult();
        }
    }

    const bool normalized =
        normalizeSosFixedZeros(problem_, problem_.col_lower, problem_.col_upper, root_primals);
    const Real root_candidate_objective =
        normalized ? heuristic_detail::computeObjective(problem_, root_primals) : root_bound;
    const bool root_feasible = !problem_.hasNativeSos()
                                   ? isFeasibleLp(root_primals) && isFeasibleMip(root_primals)
                                   : isAcceptableIncumbent(root_primals);
    // A heuristic can have found the root's optimum already, or a point that rounding puts
    // below it. A run below a cutoff can have no point: its caller holds that one.
    if (root_feasible && root_candidate_objective < incumbent) {
        incumbent = root_candidate_objective;
        best_solution = root_primals;
        solution_pool.submit({best_solution, incumbent}, "root_lp", 0);
    }
    if (root_feasible && (!normalized || root_bound >= pruneBound(incumbent))) {
        if (verbose_) {
            log_.log(!problem_.hasNativeSos() ? "Root solution is integer feasible!\n"
                                              : "Root solution is MIP feasible!\n");
        }
        finishGpuSearch();
        root_runtime.finish();
        MipResult result;
        result.status = Status::Optimal;
        result.objective = incumbent;
        result.best_bound = std::min(root_bound, incumbent);
        result.gap = 0.0;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = canonicalReportedWork(total_work);
        result.time_seconds = elapsed();
        result.solution = std::move(best_solution);
        applyPostsolve(result);
        restoreProblem();
        return result;
    }

    // Root heuristic runtime.
    Int root_int_inf = 0;
    Int root_int_vars = 0;
    for (Index j = 0; j < problem_.num_cols; ++j) {
        if (problem_.col_type[j] == VarType::Continuous) {
            continue;
        }
        ++root_int_vars;
        if (!isIntegral(root_primals[j], kIntTol)) {
            ++root_int_inf;
        }
    }
    // From here on, the root heuristics, the root's branching and the whole
    // tree run on the time left (#351, #355); parallel workers arm their own
    // solvers the same way. A heuristic LP stopped by it is no result: each
    // heuristic takes a candidate only from an Optimal solve and puts back
    // the root basis, and the portfolio's basis_dirty restore below needs no
    // re-solve, so the tree never starts from a stopped LP.
    setLpDeadline(lp, Deadline::after(timeLeft()));
    const RootHeuristicContext root_ctx{
        .problem = problem_,
        .lp = lp,
        .primals = root_primals,
        .root_int_inf = root_int_inf,
        .root_int_vars = root_int_vars,
        .node_count = 0,
        .thread_id = 0,
        .total_work_units = total_work,
        .solution_pool = &solution_pool,
        .pre_cut_primals = pre_cut_primals,
    };
    // Past the deadline the portfolio is skipped (#336); the tree's first
    // check then returns TimeLimit.
    const auto root_heur_outcome =
        timeLeft() > 0.0 ? root_runtime.runRootPortfolio(root_ctx, incumbent, best_solution)
                         : RootHeuristicOutcome{};
    const Int root_lp_iters = total_lp_iters;
    probe_budget_iterations_ = 0;
    countProbeBudgetIterations(root_lp_iters);
    total_lp_iters += root_heur_outcome.lp_iterations;
    total_work += root_heur_outcome.work_units;
    if (verbose_) {
        log_.log(
            "Root heuristics: int_inf=%d/%d int_vars=%d/%d calls=%d wins=%d "
            "round=%d/%d aux=%d/%d zero=%d/%d "
            "fp=%d/%d rens=%d/%d lb=%d/%d "
            "zir=%d/%d shift=%d/%d randround=%d/%d clique=%d/%d "
            "propcomp=%d/%d lpround=%d/%d feasjump=%d/%d undercover=%d/%d rc=%d/%d "
            "crossover=%d/%d proximity=%d/%d oneopt=%d/%d twoopt=%d/%d "
            "work=%.3f feasjump_passes=%d\n",
            root_int_inf, runtime_config.root_max_int_inf, root_int_vars,
            runtime_config.root_max_int_vars, root_heur_outcome.calls,
            root_heur_outcome.improvements, root_heur_outcome.rounding_calls,
            root_heur_outcome.rounding_improvements, root_heur_outcome.auxobj_calls,
            root_heur_outcome.auxobj_improvements, root_heur_outcome.zeroobj_calls,
            root_heur_outcome.zeroobj_improvements, root_heur_outcome.feaspump_calls,
            root_heur_outcome.feaspump_improvements, root_heur_outcome.rens_calls,
            root_heur_outcome.rens_improvements, root_heur_outcome.localbranching_calls,
            root_heur_outcome.localbranching_improvements, root_heur_outcome.zirounding_calls,
            root_heur_outcome.zirounding_improvements, root_heur_outcome.shifting_calls,
            root_heur_outcome.shifting_improvements, root_heur_outcome.randrounding_calls,
            root_heur_outcome.randrounding_improvements, root_heur_outcome.cliquerounding_calls,
            root_heur_outcome.cliquerounding_improvements, root_heur_outcome.propcompletion_calls,
            root_heur_outcome.propcompletion_improvements, root_heur_outcome.lprounding_calls,
            root_heur_outcome.lprounding_improvements, root_heur_outcome.feasjump_calls,
            root_heur_outcome.feasjump_improvements, root_heur_outcome.undercover_calls,
            root_heur_outcome.undercover_improvements, root_heur_outcome.reducedcost_calls,
            root_heur_outcome.reducedcost_improvements, root_heur_outcome.crossover_calls,
            root_heur_outcome.crossover_improvements, root_heur_outcome.proximity_calls,
            root_heur_outcome.proximity_improvements, root_heur_outcome.oneopt_calls,
            root_heur_outcome.oneopt_improvements, root_heur_outcome.twoopt_calls,
            root_heur_outcome.twoopt_improvements, root_heur_outcome.work_units,
            root_heur_outcome.feasjump_passes);
    }

    offerLpPoint(root_primals);
    takeGpuPoint();

    // The root sub-MIPs: HiGHS's schedule (#765), the root reduced-cost
    // heuristic and then RENS. With that off, RENS alone is opt-in (#718), on
    // a root the portfolio left without an incumbent.
    const auto finishRootSubMip = [&](const char* name, const MipRootSubMipStats& s) {
        total_lp_iters += s.lp_iterations;
        total_work += s.work_units;
        if (verbose_) {
            log_.log(
                "%s: ran=%d dive_nodes=%d backtracks=%d sub_mips=%d "
                "stalled=%d sub_mip_nodes=%d plunge_nodes=%d cut_rows=%d fixing_rate=%.3f "
                "incumbents=%d "
                "lp_iters=%d work=%.3f "
                "incumbent=%.10g time=%.2f%s\n",
                name, s.ran ? 1 : 0, s.dive_nodes, s.backtracks, s.sub_mips, s.sub_mips_stalled,
                s.sub_mip_nodes, s.sub_mip_plunge_nodes, s.cut_rows, s.fixing_rate, s.incumbents,
                s.lp_iterations, s.work_units, log_obj_sign_ * incumbent, elapsed(),
                s.stopped_at_lp_allowance ? " (LP allowance)" : "");
            if (s.dive_lps_resolved > 0) {
                log_.log("%s: %d dive LPs at the work cap, solved with an LP's defaults.\n", name,
                         s.dive_lps_resolved);
            }
            if (s.root_lps_resolved > 0) {
                log_.log("%s: %d sub-MIP root LPs at the work cap, solved with an LP's defaults.\n",
                         name, s.root_lps_resolved);
            }
        }
    };
    // rootSubMipLpAllowance(), and without an incumbent no limit.
    //
    // Deviation (#765, the maintainer's choice of 2026-12-14): HiGHS scales a
    // sub-MIP's LP iterations by its unfixed share both in the heuristics'
    // count and in the total that count is held to. Here a solve of its own
    // scales only the count (budgetedSubMipIterations); its total holds every
    // sub-MIP's iterations in full. In a sub-MIP both are scaled since #938.
    // HiGHS's rule stopped them too early for mipx when #765 measured it at
    // every level, before the sub-MIPs took the root's cuts. On 24
    // permuted models each (30 s, one thread, defaults), the mean final gap
    // with this rule against HiGHS's was 7.2% / 27.4% on air05, 11.6% / 66.5%
    // on neos-1112782, 12.8% / 62.9% on neos-1112787, 17.6% / 18.2% on
    // h80x6320d and 9.9% / 10.3% on neos-574665, each a Wilcoxon p < 0.05, for
    // up to 2.2 times the sub-MIPs' LP iterations. On 47 other instances,
    // 3 paths each, the gap was 0.6 points better on average and no incumbent
    // was worse (#765 issuecomment-7666628603).
    const auto rootSubMipAllowed = [&]() {
        // The nodes of its sub-MIPs can use up a sub-MIP's limit at its root.
        return timeLeft() > 0.0 && lpIterationsLeft(total_lp_iters) > 0.0 &&
               (root_submip_level_ == 0 || root_submip_history_.nodes < node_limit_) &&
               (incumbent == kInf ||
                root_submip_history_.lp_iterations < rootSubMipLpAllowance(total_lp_iters));
    };
    // Reduced-cost fixing: load engine and apply global fixings at root. These
    // and cutoff probing's hold for every solution better than the incumbent,
    // so a domain they empty proves the incumbent optimal.
    rc_fixer_.load(problem_);
    rc_fixer_.setImpliedIntegers(boundImpliedIntegers());
    Real fixing_cutoff = kInf;
    const auto fixByReducedCosts = [&]() -> bool {
        if (withinObjectiveStep(root_bound, incumbent)) {
            return false;
        }
        const Real cutoff = objectivePropagationCutoff(incumbent);
        fixing_cutoff = std::min(fixing_cutoff, cutoff);
        std::vector<Index> rc_tightened;
        // root_reduced_costs is the snapshot taken with root_basis, not a fresh
        // lp.getReducedCosts(): the heuristic portfolio above may have left the
        // solver's cached duals belonging to one of its subproblems.
        if (!rc_fixer_.applyGlobalFixing(root_reduced_costs, root_primals, root_bound, cutoff,
                                         problem_.col_lower, problem_.col_upper, rc_tightened)) {
            return false;
        }
        for (Index j : rc_tightened) {
            lp.setColBounds(j, problem_.col_lower[j], problem_.col_upper[j]);
        }
        if (verbose_ && !rc_tightened.empty()) {
            log_.log("Root RC fixing: %d global tightenings, %d fixings\n",
                     rc_fixer_.stats().root_global_tightenings,
                     rc_fixer_.stats().root_global_fixings);
        }
        return true;
    };
    bool incumbent_optimal = false;
    bool root_resolved = false;
    Int probing_passes_logged = 0;
    const auto fixUnderIncumbent = [&] {
        if (incumbent == kInf || !root_reduced_costs_valid) {
            return;
        }
        if (saved_root_lower.empty()) {
            saved_root_lower = problem_.col_lower;
            saved_root_upper = problem_.col_upper;
        }
        // From before the first pass, which the reasons must not rest on.
        if (root_fixings_.lower.empty() &&
            (bound_reasons_enabled_ || tree_lp_proofs || reconvergenceCutsActive())) {
            root_fixings_.lower = problem_.col_lower;
            root_fixings_.upper = problem_.col_upper;
        }
        incumbent_optimal = !fixByReducedCosts();
        // Cutoff probing (#763), while a pass tightens the root LP.
        for (Int pass = 0; cutoff_probing_enabled_ && !incumbent_optimal && timeLeft() > 0.0 &&
                           pass < kMaxCutoffProbingPasses;
             ++pass) {
            const Int iterations_before = cutoff_probing_stats_.lp_iterations;
            const auto outcome = runRootCutoffProbing(
                lp, incumbent, {root_bound, root_primals, root_basis, root_reduced_costs},
                total_work);
            total_lp_iters += cutoff_probing_stats_.lp_iterations - iterations_before;
            incumbent_optimal = outcome == CutoffProbingOutcome::IncumbentOptimal;
            if (outcome != CutoffProbingOutcome::Refreshed) {
                break;
            }
            root_resolved = true;
            incumbent_optimal = !fixByReducedCosts();
            cutoff_probing_stats_.incumbent_optimal = incumbent_optimal;
        }
        if (verbose_ && cutoff_probing_stats_.passes > probing_passes_logged) {
            const auto& s = cutoff_probing_stats_;
            log_.log(
                "Cutoff probing: passes=%d probed=%d infeasible=%d/%d tightened=%d fixed=%d "
                "implications=%d bound=%.6f->%.6f lp_iters=%d %.3fs work=%llu%s%s%s\n",
                s.passes, s.probing.variables_probed, s.probing.infeasible_up,
                s.probing.infeasible_down, s.columns_tightened, s.probing.columns_fixed,
                s.probing.implications, log_obj_sign_ * s.bound_before,
                log_obj_sign_ * s.bound_after, s.lp_iterations, s.time_seconds,
                static_cast<unsigned long long>(s.probing.work),
                s.probing.stopped_at_work_limit ? " (limit)" : "",
                s.incumbent_optimal ? " incumbent optimal" : "",
                probing_passes_logged > 0 ? " (with the passes before the sub-MIPs)" : "");
            probing_passes_logged = s.passes;
        }
    };
    const auto fixingsOptimalResult = [&] {
        if (verbose_) {
            log_.log("Root fixings leave nothing better than the incumbent.\n");
        }
        root_runtime.finish();
        return incumbentOptimalResult();
    };
    // Before the sub-MIPs (#956): what the incumbent fixes here they need not
    // search, and it can end the solve without them.
    bool basis_dirty = root_heur_outcome.basis_dirty;
    const auto restoreRootBasis = [&] {
        if (basis_dirty && !root_basis.empty()) {
            lp.setBasis(root_basis);
        }
        basis_dirty = false;
    };
    if (root_fixing_after_heuristics_ && root_int_inf > 0 && incumbent < kInf) {
        restoreRootBasis();
        lp.setVerbose(false);
        const Int passes_before = cutoff_probing_stats_.passes;
        fixUnderIncumbent();
        cutoff_probing_stats_.passes_before_sub_mips = cutoff_probing_stats_.passes - passes_before;
        if (incumbent_optimal) {
            return fixingsOptimalResult();
        }
    }

    if (root_submips && root_int_inf > 0 && rootSubMipAllowed()) {
        work_before_submip_ = searchWork(total_work);
        runRootReducedCostSubMip(lp, root_bound, total_lp_iters, solution_pool, incumbent,
                                 best_solution);
        finishRootSubMip("Root reduced-cost sub-MIP", root_reduced_cost_stats_);
    }
    if (root_int_inf > 0 &&
        (root_submips_enabled_ ? root_submips && rootSubMipAllowed()
                               : submip_rens_enabled_ && incumbent == kInf && timeLeft() > 0.0)) {
        work_before_submip_ = searchWork(total_work);
        runRootSubMipRens(lp, root_primals, root_lp_iters, total_lp_iters, solution_pool, incumbent,
                          best_solution);
        finishRootSubMip("Sub-MIP RENS", submip_rens_stats_);
    }
    basis_dirty = basis_dirty || submip_rens_stats_.ran;
    restoreRootBasis();

    // Suppress LP iteration logs during tree search.
    lp.setVerbose(false);

    takeGpuPoint();
    fixUnderIncumbent();
    if (incumbent_optimal) {
        return fixingsOptimalResult();
    }

    // Root restart (#764): presolve finds more on the model the fixings left.
    if (wantRootRestart(incumbent, root_bound, did_presolve)) {
        root_runtime.finish();
        return restartOnFixings(root_lp_iters);
    }

    // Objective integrality (#261) on the problem the tree searches: after
    // presolve, with the root's global fixings, which hold for every solution
    // better than the incumbent and so for every one the tree can still find.
    // The one found before the root's work still holds where this finds none,
    // e.g. because a fixing left a continuous column a fractional bound.
    updateObjectiveLattice();
    if (verbose_ && objective_integrality_enabled_ && !objective_lattice_.detected()) {
        log_.log("Objective not integral\n");
    }

    // The tree's reasons must not take a fixing above for a bound of the model:
    // a clause that rests on one holds under this cutoff only (#930).
    if (root_fixings_.lower == problem_.col_lower && root_fixings_.upper == problem_.col_upper) {
        root_fixings_ = {};
    }
    // The lattice can have changed since those fixings, so theirs counts too.
    root_fixings_.cutoff = std::min(fixing_cutoff, objectivePropagationCutoff(incumbent));

    // Objective propagation works on the root domain as the tree sees it,
    // global reduced-cost fixings included. The global cutoff bounds are
    // first computed by the first node that sees an incumbent.
    if (objectivePropagationActive()) {
        objective_propagator_.load(problem_);
        objective_cutoff_bounds_.load(
            problem_, &objective_propagator_,
            implication_graph_.numImplications() > 0 ? &implication_graph_ : nullptr,
            cliquePropagationActive() ? &clique_table_ : nullptr);
    }
    findCliqueSeeds();

    // Branch-and-bound.
    if (verbose_) {
        log_.log("\n%10s  %8s  %6s  %6s  %14s  %14s  %7s  %5s\n", "Nodes", "Active", "LPit/n",
                 "IntInf", "BestBound", "BestSolution", "Gap", "Time");
    }

    NodePolicy initial_policy = NodePolicy::BestFirst;
    if (search_profile_ == SearchProfile::Aggressive) {
        initial_policy = NodePolicy::BestEstimate;
    }
    NodeQueue queue(initial_policy, compact_node_queue_);

    // Create root children.
    BnbNode root_node;
    root_node.id = 0;
    root_node.depth = 0;
    root_node.lp_bound = root_bound;
    root_node.estimate = root_bound;
    if (!use_parallel || parallel_root_cuts_ || lp.numRows() == problem_.num_rows) {
        root_node.basis = root_basis;
        root_node.basis_rows = lp.numRows();
    }  // Else the workers hold no root cuts, and a basis over them fits none.

    BranchSelectionTrace root_trace{BranchDecisionReason::GeneralDisjunction};
    Index root_trace_column = -1;
    bool root_branched = false;
    if (const auto split = selectNativeSosSplit(problem_, root_primals)) {
        for (auto& child :
             createSosChildren(std::move(root_node), split->left_excluded, split->right_excluded,
                               problem_.col_lower, problem_.col_upper)) {
            queue.push(std::move(child));
            root_branched = true;
        }
    } else {
        std::lock_guard<std::mutex> lock(branching_mutex_);
        const ScopedObjectiveCutoff probe_cutoff(lp,
                                                 lp_objective_cutoff_enabled_ && incumbent < kInf
                                                     ? std::optional<Real>(pruneBound(incumbent))
                                                     : std::nullopt);
        const auto selection = branching_rule_.selectWithBranchTrace(
            lp, problem_, root_primals, problem_.col_lower, problem_.col_upper, root_bound, true,
            branching_stats_, {},
            {.dual_degeneracy = !use_parallel && branch_dual_degeneracy_enabled_
                                    ? &branch_dual_degeneracy_stats_
                                    : nullptr},
            wantSerialBranchScores() ? &root_trace : nullptr);
        const Index branch_var = selection.variable;
        if (branch_var >= 0) {
            root_branched = true;
            root_trace_column = branch_var;
            branching_stats_.root_branch_variable = branch_var;
            lp_stats_.implied_integer_branchings +=
                problem_.col_type[branch_var] == VarType::Continuous;
            auto [left, right] =
                createChildren(std::move(root_node), branch_var, root_primals[branch_var]);
            left.lp_bound = right.lp_bound = root_bound;
            if (!tree_lp_proofs) {  // As processNode: those learn from a closed side.
                for (auto* child : {&left, &right}) {
                    const Real closed = selection.closedBound(branch_var, child == &right);
                    lp_stats_.probe_closed_children += closed > -kInf;
                    child->lp_bound = std::max(child->lp_bound, closed);
                }
            }
            left.estimate = right.estimate =
                pseudocostNodeEstimate(branching_rule_, problem_, root_primals, root_bound);
            queue.push(std::move(left));
            queue.push(std::move(right));
        } else if (problem_.hasNativeSos() || root_resolved) {
            // The root point failed the incumbent gate beyond integrality and SOS support,
            // or cutoff probing's re-solve reached an integral point no gate has seen.
            // Let the tree's usual integral-node repair and branching handle it.
            queue.push(std::move(root_node));
        }
    }
    if (root_branched) {
        emitSerialBranch(0, root_trace_column, root_trace,
                         did_presolve ? std::span<const Index>(presolver.colMapping())
                                      : std::span<const Index>{});
    }

    Int nodes_explored = 1;  // root counts

    if (use_parallel) {
        const LpProblem* proof_rows = nullptr;
        if (tree_lp_proofs) {
            proof_rows = workers_have_root_cuts ? root_certificate_problem_ptr : &*model_proof_rows;
        }
        solveParallel(lp, queue, nodes_explored, total_lp_iters, total_work, root_runtime,
                      solution_pool, incumbent, best_solution, root_bound, elapsed, proof_rows);
    } else {
        if (conflict_bench_stats_ && !queue.empty()) {
            conflict_stats_.bound_conflict_learning_in_tree = boundConflictLearningActive();
            conflict_stats_.reconvergence_cuts_in_tree = reconvergence_model.has_value();
        }
        std::span<const Index> history_col_mapping;
        const bool inference_coverage =
            inference_branch_coverage_enabled_ || inference_branch_score_enabled_;
        const bool collect_cutoffs =
            branch_cutoff_stats_enabled_ || branch_cutoff_score_mode_ != BranchCutoffScoreMode::Off;
        const bool collect_subtrees = allow_subtree_history && branch_subtree_history_enabled_ &&
                                      !queue.empty() && !restarts_enabled_ &&
                                      search_profile_ != SearchProfile::Aggressive &&
                                      conflict_restart_threshold_ == 0;
        if ((directional_inference_enabled_ || inference_coverage || collect_cutoffs ||
             collect_subtrees || serial_branch_observer_) &&
            did_presolve) {
            history_col_mapping = presolver.colMapping();
        }
        if (directional_inference_enabled_ && did_presolve) {
            branch_inference_stats_.resize(original_problem.num_cols);
        }
        std::vector<MipBranchInferenceStats> inference_history;
        const Index history_columns = did_presolve ? original_problem.num_cols : problem_.num_cols;
        if (collect_subtrees) {
            branch_subtree_history_.resize(history_columns);
        }
        if (inference_coverage) {
            inference_history.resize(history_columns);
            if (ran_root_lookahead) {
                for (const auto& sample : root_lp_lookahead_stats_.samples) {
                    const Index col = history_col_mapping.empty()
                                          ? sample.branch.variable
                                          : history_col_mapping[sample.branch.variable];
                    auto& history = inference_history[col];
                    auto& direction = sample.branch.is_upper ? history.down : history.up;
                    direction.samples += sample.inference.samples;
                    direction.tightened_columns += sample.inference.tightened_columns;
                }
            }
        }
        if (collect_cutoffs) {
            branch_cutoff_stats_.resize(history_columns);
        }
        solveSerial(lp, queue, nodes_explored, total_lp_iters, total_work, solution_pool, incumbent,
                    best_solution, root_bound, elapsed, history_col_mapping, inference_history,
                    tree_lp_proofs ? root_certificate_problem_ptr : nullptr,
                    reconvergence_model ? &*reconvergence_model : nullptr, root_primals,
                    slack_cuts.empty() && !node_cuts ? nullptr : &slack_cuts,
                    node_cuts ? &*node_cuts : nullptr);
    }

    if (best_solution.empty()) {
        auto pooled = solution_pool.bestSolution();
        if (pooled.has_value() && pooled->objective < incumbent) {
            incumbent = pooled->objective;
            best_solution = std::move(pooled->values);
        }
    }
    finishGpuSearch();

    root_runtime.finish();

    // Build result.
    MipResult result;
    result.lp_iterations = total_lp_iters;
    result.work_units = canonicalReportedWork(total_work);
    result.nodes = nodes_explored;
    result.time_seconds = elapsed();

    // A node dropped for want of an LP verdict is unexplored, not pruned: its
    // bound holds the result's bound down, and an empty queue no longer
    // proves the search complete (#283). One the final incumbent would have
    // pruned by bound anyway leaves the search complete.
    const Real dropped_bound = lp_stats_.dropped_node_bound;
    const bool dropped_open = dropped_bound < kInf && dropped_bound < pruneBound(incumbent);
    if (dropped_open && verbose_) {
        const std::string line = droppedNodesLine(
            lp_stats_.nodes_dropped_no_verdict, lp_stats_.nodes_dropped_time_limit, dropped_bound,
            reportedBound(std::min(dropped_bound, queue.empty() ? kInf : queue.bestBound()),
                          incumbent),
            log_obj_sign_);
        log_.log("%s", line.c_str());
    }
    // An open queue means a limit stopped the tree, or its gap test, which
    // can leave out dropped nodes: with some dropped, the gap may still be open
    // and no limit reached, which is no limit's status. A node the deadline
    // stopped is the time limit's, even when it was the last (#351).
    const bool node_limit_hit = nodes_explored + root_submip_history_.nodes >= node_limit_ ||
                                search_stats_.stall_limit_reached ||
                                search_stats_.lp_iteration_limit_reached;
    const bool limit_hit = (!queue.empty() && (!dropped_open || node_limit_hit ||
                                               result.time_seconds >= time_limit_)) ||
                           (dropped_open && lp_stats_.nodes_dropped_time_limit > 0);
    const Status limit_status = node_limit_hit ? Status::NodeLimit : Status::TimeLimit;
    if (incumbent < kInf) {
        result.objective = incumbent;
        result.solution = std::move(best_solution);
        Real final_bound = queue.empty() ? incumbent : queue.bestBound();
        if (dropped_open) {
            final_bound = std::min(final_bound, dropped_bound);
        }
        // The incumbent prunes all that is left, which a limit can stop the
        // search from doing itself: it is optimal, whatever the gap tolerance.
        const bool complete = final_bound >= pruneBound(incumbent);
        result.best_bound = complete ? incumbent : reportedBound(final_bound, incumbent);
        result.gap = computeGap(incumbent, result.best_bound);
        result.gap_limit_reached = !complete && result.gap < gap_tol_;

        if (complete || result.gap_limit_reached) {
            result.status = Status::Optimal;
        } else if (limit_hit) {
            result.status = limit_status;
        } else {
            // The tree ran out with the gap open on dropped nodes: no limit
            // stopped it, and no proof came of it.
            result.status = Status::Error;
        }
    } else {
        if (limit_hit) {
            result.status = limit_status;
        } else if (dropped_open) {
            result.status = Status::Error;
        } else {
            result.status = Status::Infeasible;
        }
        result.best_bound = queue.empty() ? kInf : queue.bestBound();
        if (dropped_open) {
            result.best_bound = std::min(result.best_bound, dropped_bound);
        }
        result.best_bound = reportedBound(result.best_bound, incumbent);
    }

    applyPostsolve(result);
    restoreProblem();

    // Reduced-cost fixing statistics, by phase. The root/global counters live
    // on the engine (root work is single-threaded); the tree/local counters and
    // the re-propagation trigger count were merged in from the node workers.
    {
        const RcFixingStats& root_rc_stats = rc_fixer_.stats();
        std::lock_guard<std::mutex> rc_lock(rc_fixing_stats_mutex_);
        rc_fixing_stats_.root_global_fixings = root_rc_stats.root_global_fixings;
        rc_fixing_stats_.root_global_tightenings = root_rc_stats.root_global_tightenings;
    }

    if (verbose_ && (pre_lp_propagation_enabled_ || pre_lp_propagation_bounds_enabled_)) {
        log_.log("Pre-LP propagation: calls=%d pruned=%d fixings=%d\n",
                 lp_stats_.pre_lp_propagation_calls, lp_stats_.pre_lp_propagation_pruned,
                 lp_stats_.pre_lp_propagation_fixings);
        log_.log("Tree node LPs: first=%d\n", lp_stats_.warm_starts + lp_stats_.cold_starts);
    }
    if (verbose_) {
        log_.log(
            "LP cutoff: enabled=%s node_lp_it=%d node_lps_cut_off=%d probe_lp_it=%d "
            "probes_cut_off=%d closed_children=%d\n",
            lp_objective_cutoff_enabled_ ? "on" : "off", lp_stats_.node_lp_iterations,
            lp_stats_.node_lp_cutoffs, branching_stats_.strong_branch_probe_iters,
            branching_stats_.strong_branch_cutoffs, lp_stats_.probe_closed_children);
    }
    if (verbose_ && tighten_refuted_sides_) {
        log_.log("Refuted sides: propagation=%d infeasible_lp=%d cutoff=%d\n",
                 lp_stats_.sides_refuted_by_propagation, lp_stats_.sides_refuted_by_lp,
                 lp_stats_.sides_refuted_by_cutoff);
    }
    if (verbose_ && implied_integer_branching_) {
        log_.log("Implied integer branchings: %d\n", lp_stats_.implied_integer_branchings);
    }
    if (const auto cliques = getCliqueStats(); verbose_ && cliques.num_cliques > 0) {
        log_.log(
            "Tree cliques: held=%d literals_held=%lld from_cuts=%d entry_fixings=%llu "
            "entry_cutoffs=%llu explained=%llu literals=%llu "
            "node_tightenings=%llu\n",
            cliques.num_cliques, static_cast<long long>(cliques.num_literals),
            cliques.cliques_from_cuts, static_cast<unsigned long long>(cliques.entry_fixings),
            static_cast<unsigned long long>(cliques.entry_cutoffs),
            static_cast<unsigned long long>(cliques.entry_cutoffs_explained),
            static_cast<unsigned long long>(cliques.entry_literals_read),
            static_cast<unsigned long long>(cliques.node_tightenings));
    }
    if (verbose_ && inherit_bounds_) {
        log_.log("Inherited bounds: nodes=%d columns=%lld\n", lp_stats_.inherited_bound_nodes,
                 static_cast<long long>(lp_stats_.inherited_bound_columns));
    }
    if (verbose_ && propagate_native_sos2) {
        const auto& stats = lp_stats_.tree_sos2_propagation;
        log_.log("Tree SOS2 propagation: fixings=%llu prunes=%d\n",
                 static_cast<unsigned long long>(stats.fixings), stats.prunes);
    }
    symmetry_stats_.orbital_fixing_nodes = orbital_fixing_nodes_.load(std::memory_order_relaxed);
    symmetry_stats_.orbital_fixing_columns =
        orbital_fixing_columns_.load(std::memory_order_relaxed);
    symmetry_stats_.orbital_fixing_cutoffs =
        orbital_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (verbose_ && !orbital_fixing_.empty()) {
        log_.log("Orbital fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                 static_cast<long long>(symmetry_stats_.orbital_fixing_nodes),
                 static_cast<long long>(symmetry_stats_.orbital_fixing_columns),
                 static_cast<long long>(symmetry_stats_.orbital_fixing_cutoffs));
    }
    symmetry_stats_.orbitopal_fixing_nodes =
        orbitopal_fixing_nodes_.load(std::memory_order_relaxed);
    symmetry_stats_.orbitopal_fixing_columns =
        orbitopal_fixing_columns_.load(std::memory_order_relaxed);
    symmetry_stats_.orbitopal_fixing_cutoffs =
        orbitopal_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (verbose_ && !orbitopal_fixing_.empty()) {
        log_.log("Orbitopal fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_nodes),
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_columns),
                 static_cast<long long>(symmetry_stats_.orbitopal_fixing_cutoffs));
    }

    if (verbose_ && objective_propagator_.loaded()) {
        const ObjPropStats obj_stats = getObjPropStats();
        log_.log(
            "Objective propagation: node_tightenings=%d node_infeasible=%d "
            "repropagations=%d global_tightenings=%d\n",
            obj_stats.node_tightenings, obj_stats.node_infeasible, obj_stats.repropagations,
            obj_stats.global_tightenings);
    }

    if (verbose_) {
        if (branching_stats_.selections > 0) {
            const double avg_probe_iters =
                branching_stats_.strong_branch_probes > 0
                    ? static_cast<double>(branching_stats_.strong_branch_probe_iters) /
                          static_cast<double>(branching_stats_.strong_branch_probes)
                    : 0.0;
            const double avg_probe_work =
                branching_stats_.strong_branch_probes > 0
                    ? branching_stats_.strong_branch_probe_work_units /
                          static_cast<double>(branching_stats_.strong_branch_probes)
                    : 0.0;
            const double pseudocost_hit_rate =
                branching_stats_.pseudocost_uses > 0
                    ? 100.0 * static_cast<double>(branching_stats_.pseudocost_hits) /
                          static_cast<double>(branching_stats_.pseudocost_uses)
                    : 0.0;
            log_.log(
                "Branching: strong_calls=%d probes=%d avg_probe_lp_it=%.1f "
                "avg_probe_work=%.2f pseudocost_uses=%d hit_rate=%.1f%% "
                "pc_updates_strong=%d pc_updates_tree=%d pc_tree_skipped=%d "
                "planned_probes=%d\n",
                branching_stats_.strong_branch_calls, branching_stats_.strong_branch_probes,
                avg_probe_iters, avg_probe_work, branching_stats_.pseudocost_uses,
                pseudocost_hit_rate, branching_stats_.pseudocost_updates_strong,
                branching_stats_.pseudocost_updates_tree, branching_stats_.pseudocost_tree_skipped,
                branching_stats_.strong_branch_planned_probes);
            log_.log(
                "Strong branching: probe_lp_it=%d probe_refactors=%d kept_starts=%d "
                "over_budget=%d seconds=%.3f\n",
                branching_stats_.strong_branch_probe_iters,
                branching_stats_.strong_branch_refactors,
                branching_stats_.strong_branch_kept_starts,
                branching_stats_.strong_branch_over_budget, branching_stats_.strong_branch_seconds);
            if (branching_rule_.strongBranchLpBudgetEnabled()) {
                log_.log(
                    "Strong branching budget: search_lp_it=%lld probe_lp_it=%lld budget=%lld\n",
                    static_cast<long long>(branching_rule_.spentSearchIterations()),
                    static_cast<long long>(branching_rule_.spentProbeIterations()),
                    static_cast<long long>(branching_rule_.strongBranchLpBudget()));
            }
        }
        if (cut_stats_.root_rounds > 0 || cut_stats_.tree_rounds > 0) {
            log_.log(
                "Cuts: root_rounds=%d root_added=%d tree_nodes=%d "
                "tree_skipped=%d tree_rounds=%d tree_local=%d tree_global=%d "
                "tree_purged=%d tree_revived=%d tree_lp_delta=%.3e\n",
                cut_stats_.root_rounds, cut_stats_.root_cuts_added, cut_stats_.tree_nodes_with_cuts,
                cut_stats_.tree_nodes_skipped, cut_stats_.tree_rounds, cut_stats_.tree_cuts_local,
                cut_stats_.tree_cuts_global, cut_stats_.tree_cuts_purged,
                cut_stats_.tree_cuts_revived, cut_stats_.tree_lp_delta);
        }
        if (cut_stats_.tree_cut_pool_proposed > 0) {
            log_.log("Tree cut pool: %d proposed, %d admitted, %d rows synced\n",
                     cut_stats_.tree_cut_pool_proposed, cut_stats_.tree_cut_pool_admitted,
                     cut_stats_.tree_cut_pool_rows_synced);
        }
        if (root_cut_cost_perturbation_) {
            log_.log("Root cut re-solves with perturbed costs: %d\n",
                     cut_stats_.root_solves_perturbed);
        }
        if (root_cut_stall_cost_perturbation_) {
            log_.log("Root cut re-solves with costs perturbed after a stall: %d\n",
                     cut_stats_.root_solves_stall_perturbed);
        }
        if (cut_stats_.root_cuts_removed > 0) {
            log_.log("Slack root cuts: %d removed, %d put back in the tree\n",
                     cut_stats_.root_cuts_removed, cut_stats_.tree_cuts_put_back);
        }
        if (node_cuts && cut_stats_.node_cut_calls > 0) {
            log_.log(
                "Node cuts: %d separations, %d pooled, %d added, work %.0f against %.0f of LPs%s; "
                "rows: %d removed, %d added again for a basis, %d as violated\n",
                cut_stats_.node_cut_calls, cut_stats_.node_cuts_pooled, cut_stats_.node_cuts_added,
                node_cuts->separationWork(), node_cuts->lpWork(),
                cut_stats_.node_cut_row_limit_reached ? " (row limit reached)" : "",
                cut_stats_.tree_rows_removed, cut_stats_.tree_rows_restored,
                cut_stats_.tree_rows_violated_again);
        }
        if (propagation_scheduler_enabled_) {
            logPropagationSchedule(log_, "root", cut_stats_.root_propagation_schedule);
            logPropagationSchedule(log_, "tree", cut_stats_.tree_propagation_schedule);
        }
        if (tree_cut_propagation_enabled_) {
            const auto& work = cut_stats_.tree_cut_propagation;
            log_.log(
                "Tree cut propagation: row_visits=%llu clique_visits=%llu "
                "implication_visits=%llu tightenings=%llu resolves=%d backouts=%d "
                "budget_exhaustions=%d\n",
                static_cast<unsigned long long>(work.rows.visits),
                static_cast<unsigned long long>(work.cliques.visits),
                static_cast<unsigned long long>(work.implications.visits),
                static_cast<unsigned long long>(work.rows.tightenings + work.cliques.tightenings +
                                                work.implications.tightenings),
                cut_stats_.tree_cut_propagation_resolves, cut_stats_.tree_cut_propagation_backouts,
                cut_stats_.tree_cut_propagation_budget_exhaustions);
        }
        if (conflict_stats_.learned > 0 || conflict_stats_.reused > 0) {
            log_.log(
                "Conflicts: learned=%d reused=%d pruned=%d purged=%d "
                "min_literals=%d src_lp=%d src_bound=%d branch_overrides=%d literals=%lld "
                "tightenings=%d clause_pc_updates=%d\n",
                conflict_stats_.learned, conflict_stats_.reused, conflict_stats_.pruned,
                conflict_stats_.purged, conflict_stats_.minimized_literals,
                conflict_stats_.lp_infeasible_conflicts, conflict_stats_.bound_infeasible_conflicts,
                conflict_stats_.branch_score_overrides,
                static_cast<long long>(conflict_stats_.learned_literals),
                conflict_stats_.bound_conflict_tightenings,
                conflict_stats_.clause_pseudocost_updates);
        }
        if (conflict_ray_shortening_enabled_) {
            log_.log(
                "Conflict rays: active=%s qualified=%d shortened=%d literals_dropped=%d "
                "reused=%d path_literals=%lld tightenings=%d scoped=%d resolved=%d "
                "after_fixing=%d after_fixing_qualified=%d explained=%d\n",
                conflictRayShorteningActive() ? "yes" : "no", conflict_stats_.ray_qualified,
                conflict_stats_.ray_shortened, conflict_stats_.ray_literals_dropped,
                conflict_stats_.ray_reused,
                static_cast<long long>(conflict_stats_.ray_path_literals),
                conflict_stats_.ray_tightenings, conflict_stats_.ray_scoped,
                conflict_stats_.ray_resolved, conflict_stats_.ray_after_fixing,
                conflict_stats_.ray_after_fixing_qualified, conflict_stats_.ray_explained);
        }
        if (conflict_ray_shortening_enabled_ || bound_conflict_learning_enabled_) {
            log_.log(
                "Conflict reasons: rc_bounds_deferred=%d rc_bounds_explained=%d "
                "rc_bounds_unexplained=%d\n",
                conflict_stats_.rc_bounds_deferred, conflict_stats_.rc_bounds_explained,
                conflict_stats_.rc_bounds_unexplained);
        }
        if (conflict_watches_) {
            log_.log("Conflict watches: candidates=%llu body_scans=%llu literal_checks=%llu\n",
                     static_cast<unsigned long long>(conflict_stats_.watch_candidates),
                     static_cast<unsigned long long>(conflict_stats_.watch_body_scans),
                     static_cast<unsigned long long>(conflict_stats_.watch_literal_checks));
        }
        if (bound_conflict_learning_enabled_) {
            log_.log(
                "Bound conflicts: active=%s learned=%d subsumed=%d tightenings=%d cutoffs=%d "
                "literals=%lld path_literals=%lld fallbacks=%d\n",
                boundConflictLearningActive() ? "yes" : "no",
                conflict_stats_.bound_conflicts_learned, conflict_stats_.bound_conflict_subsumed,
                conflict_stats_.bound_conflict_tightenings, conflict_stats_.bound_conflict_cutoffs,
                static_cast<long long>(conflict_stats_.bound_conflict_literals),
                static_cast<long long>(conflict_stats_.bound_conflict_path_literals),
                conflict_stats_.bound_conflict_fallbacks);
        }
        if (conflict_lp_proofs_enabled_) {
            const auto& bound = conflict_stats_.lp_bound_proofs;
            const auto& ray = conflict_stats_.lp_ray_proofs;
            log_.log(
                "Conflict LP proofs: active=%s cutoff=%d combined=%d bound_tried=%d "
                "bound_skipped=%d bound_work=%.1f ray_tried=%d ray_skipped=%d ray_work=%.1f "
                "node_work=%.1f\n",
                lpConflictProofsActive() ? "yes" : "no", conflict_stats_.lp_cutoff_proofs_learned,
                conflict_stats_.lp_combined_proofs_learned, bound.tried, bound.skipped, bound.work,
                ray.tried, ray.skipped, ray.work, conflict_stats_.lp_proof_node_lp_work);
        }
        if (reconvergence_cuts_enabled_) {
            log_.log("Reconvergence cuts: added=%d\n", conflict_stats_.reconvergence_cuts_added);
        }
        if (search_stats_.incumbent_dives > 0) {
            log_.log("Incumbent dive: dives=%d nodes=%d backtracks=%d\n",
                     search_stats_.incumbent_dives, search_stats_.incumbent_dive_nodes,
                     search_stats_.incumbent_dive_backtracks);
        }
        if (search_stats_.best_bound_picks > 0) {
            log_.log("Best-bound picks: %d\n", search_stats_.best_bound_picks);
        }
        if (search_stats_.plunge_nodes > 0 || search_stats_.plunge_backtracks_bound > 0) {
            log_.log(
                "Plunge: nodes=%d bt_infeasible=%d bt_depth=%d bt_bound=%d "
                "rounding_calls=%d rounding_improvements=%d\n",
                search_stats_.plunge_nodes, search_stats_.plunge_backtracks_infeasible,
                search_stats_.plunge_backtracks_depth, search_stats_.plunge_backtracks_bound,
                search_stats_.plunge_rounding_calls, search_stats_.plunge_rounding_improvements);
        }
        if (search_stats_.policy_switches > 0 || search_stats_.restarts > 0 ||
            search_stats_.sibling_cache_hits > 0) {
            log_.log(
                "Search: profile=%s switches=%d restarts=%d dropped=%d "
                "sibling_hits=%d sibling_misses=%d strong_budget_updates=%d\n",
                searchProfileName(search_profile_), search_stats_.policy_switches,
                search_stats_.restarts, search_stats_.restart_nodes_dropped,
                search_stats_.sibling_cache_hits, search_stats_.sibling_cache_misses,
                search_stats_.strong_budget_updates);
        }
        if (search_stats_.conflict_restarts > 0) {
            log_.log("Conflict restarts: count=%d threshold=%d last_activity=%.6g\n",
                     search_stats_.conflict_restarts, conflict_restart_threshold_,
                     search_stats_.last_conflict_restart_activity);
        }
        if (incumbent_guided_restarts_enabled_) {
            log_.log(
                "Incumbent-guided restarts: selections=%d promotions=%d no_incumbent=%d "
                "no_match=%d\n",
                search_stats_.incumbent_restart_selections,
                search_stats_.incumbent_restart_promotions,
                search_stats_.incumbent_restart_no_incumbent,
                search_stats_.incumbent_restart_no_match);
        }
        if (restart_branch_diversification_enabled_) {
            log_.log(
                "Restart branching: eligible=%d changes=%d last_phase=%d first_phase=%d "
                "node=%d baseline=%d selected=%d\n",
                search_stats_.restart_branch_eligible, search_stats_.restart_branch_changes,
                search_stats_.restart_branch_last_phase, search_stats_.first_restart_branch_phase,
                search_stats_.first_restart_branch_node_id,
                search_stats_.first_restart_branch_baseline,
                search_stats_.first_restart_branch_variable);
        }
        if (tree_presolve_stats_.attempts > 0) {
            log_.log(
                "TreePresolve: attempts=%d runs=%d skipped=%d infeasible=%d "
                "tight_activity=%d tight_rc=%d resolves=%d lp_delta=%.3e\n",
                tree_presolve_stats_.attempts, tree_presolve_stats_.runs,
                tree_presolve_stats_.skipped, tree_presolve_stats_.infeasible,
                tree_presolve_stats_.activity_tightenings,
                tree_presolve_stats_.reduced_cost_tightenings, tree_presolve_stats_.lp_resolves,
                tree_presolve_stats_.lp_delta);
        }
        if (rc_fixing_stats_.root_global_fixings > 0 ||
            rc_fixing_stats_.root_global_tightenings > 0 ||
            rc_fixing_stats_.tree_local_fixings > 0 ||
            rc_fixing_stats_.tree_local_tightenings > 0 ||
            rc_fixing_stats_.propagation_triggers > 0) {
            log_.log(
                "RCFixing: root_global_fix=%d root_global_tight=%d "
                "tree_local_fix=%d tree_local_tight=%d prop_triggers=%d\n",
                rc_fixing_stats_.root_global_fixings, rc_fixing_stats_.root_global_tightenings,
                rc_fixing_stats_.tree_local_fixings, rc_fixing_stats_.tree_local_tightenings,
                rc_fixing_stats_.propagation_triggers);
        }
        char node_buf[16], iter_buf[16];
        Logger::formatCount(result.nodes, node_buf, sizeof(node_buf));
        Logger::formatCount(result.lp_iterations, iter_buf, sizeof(iter_buf));
        if (parallel_mode_ == ParallelMode::Deterministic) {
            log_.log("\nExplored %s nodes, %s LP iterations, %.1f work\n", node_buf, iter_buf,
                     result.work_units);
        } else {
            log_.log("\nExplored %s nodes, %s LP iterations, %.1fs\n", node_buf, iter_buf,
                     result.time_seconds);
        }
        if (result.status == Status::Optimal || incumbent < kInf) {
            logClosingLine(result);
        }
    }

    return result;
}

}  // namespace mipx
