#include "../heuristics/common.h"
#include "../heuristics/pre_root_feasibility_jump.h"
#include "conflict_watches.h"
#include "implied_integers.h"
#include "lurking_bounds.h"
#include "mip_solver_internal.h"
#include "mipx/heuristics.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mipx {

namespace {

HeuristicRuntimeMode heuristicRuntimeMode(ParallelMode mode) {
    return mode == ParallelMode::Opportunistic ? HeuristicRuntimeMode::Opportunistic
                                               : HeuristicRuntimeMode::Deterministic;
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
      submip_rows_stats_(stats_->submip_rows),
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
    reason_work_.reset();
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

}  // namespace mipx
