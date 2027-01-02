#include "mip_solve_run.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#include "../heuristics/central_rounding.h"
#include "../heuristics/common.h"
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

bool isDiscreteType(VarType t) {
    return t == VarType::Binary || t == VarType::Integer;
}

// Cutoff probing's passes over the root LP. Three took neos-860300's root bound
// from 2131 (one pass) to 2214 in 0.7 s (#763).
constexpr Int kMaxCutoffProbingPasses = 3;

}  // namespace

MipResult MipSolver::solveMinimizationOnce(bool allow_subtree_history) {
    return SolveRun(*this, allow_subtree_history).run();
}

MipResult MipSolver::SolveRun::run() {
    reset();
    logBanner();
    const auto charged = [&](MipResult result) {
        result.work_units += unused_detect_work;
        return result;
    };
    for (const auto phase :
         {&SolveRun::presolve, &SolveRun::solveWithoutIntegers, &SolveRun::searchBeforeRoot,
          &SolveRun::solveRootLp, &SolveRun::learnFromRootLp}) {
        if (auto ended = (this->*phase)()) {
            return charged(std::move(*ended));
        }
    }
    separateRoot();
    if (auto ended = searchAtRoot()) {
        return charged(std::move(*ended));
    }
    searchTree();
    return charged(finish());
}

void MipSolver::SolveRun::benchPhaseEnd(const char* name, double start) const {
    if (s.rapid_learning_bench_stats_) {
        s.log_.log("Rapid bench phase: name=%s seconds=%.9g\n", name, elapsed() - start);
    }
}

void MipSolver::SolveRun::recordIncumbent(Real objective, const char* source) {
    s.logIncumbent(objective, source);
    if (s.rapid_learning_bench_stats_ && !bench_incumbent_seen && s.restart_cutoff_ == kInf) {
        bench_incumbent_seen = true;
        s.log_.log("Rapid bench working incumbent: source=%s seconds=%.9g value=%.17g\n", source,
                   elapsed(), s.log_obj_sign_ * objective);
    }
}

void MipSolver::SolveRun::observeBenchIncumbents() {
    if (s.rapid_learning_bench_stats_) {
        solution_pool.setObserver(
            [this](const HeuristicSolution& point, const std::string& source) {
                recordIncumbent(point.objective, source.c_str());
            });
    }
}

void MipSolver::SolveRun::restoreProblem() {
    if (problem_restored) {
        return;
    }
    problem_restored = true;
    // The two snapshots can allocate separately. Bounds have not changed
    // if copying the second snapshot fails.
    if (!saved_root_lower.empty() && !saved_root_upper.empty()) {
        s.problem_.col_lower = std::move(saved_root_lower);
        s.problem_.col_upper = std::move(saved_root_upper);
    }
    if (!using_transformed_problem) {
        return;
    }
    s.problem_ = std::move(original_problem);
    s.refreshTreePresolveProfile();
}

void MipSolver::SolveRun::applyPostsolve(MipResult& result) const {
    if (did_presolve) {
        // LP/MIP subsolvers already report values in the transformed space
        // including transformed obj_offset. Postsolve reconstructs primal
        // variables only; objective/bound offsets must not be added again.
        // A restarted run can end on its cutoff, whose point the caller
        // holds. Only a model presolve emptied has an empty point.
        if (!result.solution.empty() ||
            (result.status == Status::Optimal && (!restarted || s.problem_.num_cols == 0))) {
            result.solution = presolver.postsolve(result.solution);
        }
    }
}

void MipSolver::SolveRun::observeIncumbents() {
    if (!s.incumbent_observer_ && !s.log_incumbents_ && !gpu_search) {
        return;
    }
    // The pool checks its points against the reduced model, and a
    // postsolved point can still miss the model as loaded (#245). Report
    // it checked there, repaired with its integers fixed, or not at all.
    // The repair's work is the observer's, not the search's. It finishes
    // a point already found, so it runs to its iteration cap (#351, #675).
    // The log line has the pool's objective, without that check.
    solution_pool.setObserver([this](const HeuristicSolution& solution, const std::string& source) {
        recordIncumbent(solution.objective, source.c_str());
        if (gpu_search) {
            gpu_search->offer(solution);
        }
        if (!s.incumbent_observer_) {
            return;
        }
        const LpProblem& loaded =
            using_transformed_problem && !problem_restored ? original_problem : s.problem_;
        std::vector<Real> x = did_presolve ? presolver.postsolve(solution.values) : solution.values;
        double observer_work = 0.0;
        auto checked = s.completeIncumbent(loaded, x, solution.objective, observer_work);
        if (checked.has_value()) {
            s.incumbent_observer_(checked->values, source);
        }
    });
}

bool MipSolver::SolveRun::acceptPreRootPoint(HeuristicSolution& candidate, const char* source,
                                             std::uint64_t& work, bool below_cutoff) {
    auto validationWork = [](const LpProblem& model) {
        return static_cast<std::uint64_t>(model.matrix.numNonzeros()) + model.num_rows +
               model.num_cols;
    };
    work += validationWork(s.problem_);
    bool valid = s.isAcceptableIncumbent(candidate.values);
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
    if (!valid || ((below_cutoff || !best_solution.empty()) && candidate.objective >= incumbent)) {
        return false;
    }
    incumbent = candidate.objective;
    best_solution = candidate.values;
    solution_pool.submit(std::move(candidate), source, 0);
    return true;
}

void MipSolver::SolveRun::finishGpuSearch() {
    if (!gpu_search) {
        return;
    }
    gpu_search->stop();
    if (!gpu_turns) {  // Else the clock has decided how far the last turn came.
        s.takeGpuPoint();
    }
    s.take_gpu_point_ = nullptr;
    s.offer_lp_point_ = nullptr;
    s.gpu_improve_lp_starts_ += gpu_search->result().lp_starts;
    if (s.verbose_) {
        const auto& found = gpu_search->result();
        if (!gpu_search->error().empty()) {
            s.log_.log("GPU search: failed: %s\n", gpu_search->error().c_str());
        } else if (!gpu_search->started()) {
            s.log_.log("GPU search: no point to start from\n");
        } else if (found.device.empty()) {
            s.log_.log("GPU search: no device\n");
        } else {
            s.log_.log(
                "GPU search: device=%s searches=%d calls=%lld points=%lld lps=%lld "
                "improvements=%d taken=%d refused=%d\n",
                found.device.c_str(), found.searches, static_cast<long long>(found.calls),
                static_cast<long long>(found.points), static_cast<long long>(found.lp_solves),
                static_cast<Int>(found.improvements.size()), gpu_points, gpu_points_refused);
            if (found.lp_starts > 0) {
                s.log_.log("GPU search: %lld starts from LP points gave %lld improvements\n",
                           static_cast<long long>(found.lp_starts),
                           static_cast<long long>(std::ranges::count_if(
                               found.improvements, [](const auto& i) { return i.from_lp_point; })));
            }
        }
    }
    gpu_search.reset();
}

void MipSolver::SolveRun::runCentralRounding(std::span<const Real> vertex) {
    const double started = elapsed();
    auto rounding = heuristic_detail::runCentralRounding(
        s.problem_, vertex, centre, incumbent,
        Deadline::after(std::min(central_seconds, s.timeLeft())));
    central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
    total_lp_iters += rounding.lp_iterations;
    total_work += rounding.work_units;
    if (rounding.solution && s.isAcceptableIncumbent(rounding.solution->values)) {
        incumbent = rounding.solution->objective;
        best_solution = rounding.solution->values;
        solution_pool.submit(std::move(*rounding.solution), "central_rounding", 0);
    }
    if (s.verbose_) {
        s.log_.log("Central rounding: from=%s points=%d lp_iters=%d objective=%.10e time=%.2fs\n",
                   vertex.empty() ? "centre" : "root", rounding.points, rounding.lp_iterations,
                   s.log_obj_sign_ * incumbent, elapsed());
    }
}

MipResult MipSolver::SolveRun::rootStoppedResult(Status status) {
    finishGpuSearch();
    const Real proven = std::max(lp.provenBound(), root_resolve_bound);
    MipResult result;
    result.status = status;
    result.nodes = 1;
    result.lp_iterations = total_lp_iters;
    result.work_units = total_work;
    result.best_bound = proven > -kInf ? s.reportedBound(proven, incumbent) : -kInf;
    if (s.verbose_) {
        std::fflush(stdout);  // the LP solver's printf log comes first
        const char* what = status == Status::TimeLimit ? "Time limit reached in the root LP"
                                                       : "No root LP optimum";
        if (result.best_bound > -kInf) {
            s.log_.log("%s. Bound: %.10e\n", what, s.log_obj_sign_ * result.best_bound);
        } else {
            s.log_.log("%s.\n", what);
        }
    }
    if (incumbent < kInf) {
        result.objective = incumbent;
        result.solution = std::move(best_solution);
        if (proven > -kInf) {
            // As at the end of the tree: the bound can prove the incumbent.
            const bool complete = proven >= s.pruneBound(incumbent);
            if (complete) {
                result.best_bound = incumbent;
            }
            result.gap = s.computeGap(incumbent, result.best_bound);
            result.gap_limit_reached = !complete && result.gap < s.gap_tol_;
            if (complete || result.gap_limit_reached) {
                result.status = Status::Optimal;
            }
            if (s.verbose_) {
                s.logClosingLine(result);
            }
        }
    }
    result.time_seconds = elapsed();
    applyPostsolve(result);
    restoreProblem();
    return result;
}

MipResult MipSolver::SolveRun::incumbentOptimalResult() {
    finishGpuSearch();
    MipResult result;
    result.status = Status::Optimal;
    result.objective = incumbent;
    result.best_bound = incumbent;
    result.gap = 0.0;
    result.nodes = 1;
    result.lp_iterations = total_lp_iters;
    result.work_units = total_work;
    result.time_seconds = elapsed();
    result.solution = std::move(best_solution);
    applyPostsolve(result);
    restoreProblem();
    return result;
}

MipResult MipSolver::SolveRun::restartOnFixings(Int root_lp_iters) {
    finishGpuSearch();  // The restarted run has a model, and so a search, of its own.
    IncumbentObserver observer;
    if (s.incumbent_observer_) {
        // The restarted run checks its points against problem_ as it is
        // here. They still go through this run's postsolve.
        observer = [this, outer = s.incumbent_observer_](const std::vector<Real>& x,
                                                         const std::string& source) {
            if (!did_presolve) {
                outer(x, source);
                return;
            }
            const std::vector<Real> loaded_x = presolver.postsolve(x);
            double observer_work = 0.0;
            const auto checked = s.completeIncumbent(
                original_problem, loaded_x,
                heuristic_detail::computeObjective(original_problem, loaded_x), observer_work);
            if (checked.has_value()) {
                outer(checked->values, source);
            }
        };
    }
    if (s.restart_cuts_enabled_) {
        // The LP's rows past the model's own are the root's cuts. Without a
        // cut loop yet, the ones from the restart before are still to go in.
        for (Index i = s.problem_.num_rows; i < lp.numRows(); ++i) {
            SparseRow& cut = s.restart_cuts_.emplace_back();
            lp.getRowExternal(i, cut.indices, cut.values, cut.lower, cut.upper);
        }
        if (s.restart_cuts_.empty()) {
            s.restart_cuts_ = std::move(restart_cuts);
        }
        s.root_restart_stats_.cuts_offered += static_cast<Int>(s.restart_cuts_.size());
    }
    // Without a point of its own this run hands on the one it was given.
    s.restart_point_ = best_solution.empty() ? s.restart_guide_ : best_solution;
    s.root_submip_history_.earlier_lp_iterations += static_cast<Real>(total_lp_iters);
    s.root_submip_history_.earlier_root_lp_iterations += static_cast<Real>(root_lp_iters);
    MipResult result =
        s.runRootRestart(incumbent, std::move(best_solution), s.searchWork(total_work),
                         s.reportedBound(root_bound, incumbent), std::move(observer));
    result.lp_iterations += total_lp_iters;
    result.work_units = result.work_units + total_work;
    result.time_seconds = elapsed();
    applyPostsolve(result);
    restoreProblem();
    return result;
}

bool MipSolver::SolveRun::takeRestartCutoff() {
    if (s.restart_cutoff_ >= incumbent) {
        return false;
    }
    const bool same_point =
        loaded_jump_point != nullptr && !best_solution.empty() &&
        incumbent - s.restart_cutoff_ <= 1e-9 * std::max(1.0, std::abs(s.restart_cutoff_));
    incumbent = s.restart_cutoff_;
    if (!same_point) {
        best_solution.clear();
    }
    return true;
}

void MipSolver::SolveRun::reset() {
    s.lp_stats_ = {};
    s.cut_stats_ = {};
    s.root_cut_family_stats_ = {};
    s.conflict_stats_ = {};
    s.conflict_back_off_ = {};
    s.conflict_back_off_.work_mark = s.recordedReasonWork();
    s.branch_inference_coverage_stats_ = {};
    s.branch_cutoff_stats_.clear();
    s.branch_cutoff_comparison_stats_ = {};
    s.branch_dual_degeneracy_stats_ = {};
    s.branching_stats_ = {};
    s.search_stats_ = {};
    // A retry keeps work counters, but only the last attempt supplies a proof bound.
    s.serial_node_policy_stats_.proof_bound_improvement = 0.0;
    s.serial_node_policy_stats_.proof_completed = false;
    s.tree_presolve_stats_ = {};
    s.symmetry_stats_ = {};
    s.orbital_fixing_.clear();
    s.orbital_fixing_nodes_.store(0, std::memory_order_relaxed);
    s.orbital_fixing_columns_.store(0, std::memory_order_relaxed);
    s.orbital_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    s.orbitopal_fixing_.clear();
    s.orbitopal_fixing_nodes_.store(0, std::memory_order_relaxed);
    s.orbitopal_fixing_columns_.store(0, std::memory_order_relaxed);
    s.orbitopal_fixing_cutoffs_.store(0, std::memory_order_relaxed);
    s.exact_refinement_stats_ = {};
    s.probing_stats_ = {};
    s.cutoff_probing_stats_ = {};
    s.root_learning_clauses_active_ = false;
    s.implication_graph_ = {};
    s.vb_store_ = {};
    s.clique_stats_ = {};
    s.conflict_graph_ = ConflictGraph{};
    s.clique_table_ = CliqueTable{};
    s.clique_node_attachments_.store(0, std::memory_order_relaxed);
    s.clique_node_tightenings_.store(0, std::memory_order_relaxed);
    s.rc_fixing_stats_ = {};
    s.rc_fixer_.reset();
    s.objective_cutoff_bounds_.reset();
    s.root_fixings_ = {};
    s.objective_propagator_.reset();
    // A lattice is detected per solve, and only with the option on: one left
    // from an earlier solve or model would prune on this one.
    s.objective_lattice_ = {};
    s.obj_prop_node_tightenings_.store(0, std::memory_order_relaxed);
    s.obj_prop_node_infeasible_.store(0, std::memory_order_relaxed);
    s.obj_prop_repropagations_.store(0, std::memory_order_relaxed);
    root_submips = s.root_submips_enabled_ && s.root_submip_level_ < kMaxRootSubMipLevel;
    s.root_lurking_bounds_ = root_submips ? std::make_unique<LurkingBounds>() : nullptr;
    s.root_lurking_work_ = 0.0;
    s.root_reduced_cost_stats_ = {};
    s.submip_rens_stats_ = {};
    s.submip_rins_stats_ = {};
    s.submip_rins_effort_ = {};
    s.submip_rows_stats_ = {};
    s.path_watches_.reset();
    s.clause_watches_.reset();
    for (auto& clause : s.conflict_pool_) {
        s.recycleConflictClause(std::move(clause));
    }
    s.conflict_pool_.clear();
    if (s.conflict_watches_enabled_ && s.conflicts_enabled_ && s.num_threads_ <= 1) {
        s.path_watches_ = std::make_unique<PathWatchIndex>();
        if (s.node_propagation_loop_enabled_ || s.conflict_replay_enabled_) {
            s.clause_watches_ = std::make_unique<ClauseWatchIndex>();
        }
    }
    s.conflict_scores_.assign(s.problem_.num_cols, 0.0);
    s.conflict_restart_activity_ = 0.0;
    s.sibling_branch_cache_.clear();
    s.lp_stats_.root_policy = s.root_lp_policy_;
    s.exact_refinement_stats_.mode = s.exact_refinement_mode_;
    s.exact_refinement_stats_.rational_verification_enabled = s.exact_refinement_rational_check_;

    restart_cuts = std::exchange(s.restart_cuts_, {});
    restart_point = std::exchange(s.restart_point_, {});
    s.restart_guide_.clear();

    start_time = SolveClock::now();
    s.solve_start_ = start_time;
    if (s.rapid_learning_bench_stats_) {
        s.log_.log("Rapid bench attempt: start\n");
    }
    restarted = s.restart_cutoff_ < kInf;
    loaded_jump_point = std::exchange(s.loaded_jump_point_, nullptr);
}

void MipSolver::SolveRun::logBanner() const {
    if (s.verbose_ && s.problem_.hasIntegers() && (!restarted || loaded_jump_point != nullptr)) {
        s.log_.log("mipx v%s\n", MIPX_VERSION);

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
        s.log_.log(
            "Thread count: %u physical cores, %u logical processors, using up to %d threads%s%s\n",
            physical, logical, s.num_threads_, tbb_str, simd_str);

        // Build type string.
        char type_buf[128] = "";
        if (s.model_binary_vars_ > 0 || s.model_general_integer_vars_ > 0) {
            char* p = type_buf;
            p += std::snprintf(p, sizeof(type_buf), " (");
            bool first = true;
            if (s.model_binary_vars_ > 0) {
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d binary",
                                   s.model_binary_vars_);
                first = false;
            }
            if (s.model_general_integer_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d integer",
                                   s.model_general_integer_vars_);
                first = false;
            }
            if (s.model_continuous_vars_ > 0) {
                if (!first) {
                    p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), ", ");
                }
                p += std::snprintf(p, sizeof(type_buf) - (p - type_buf), "%d continuous",
                                   s.model_continuous_vars_);
            }
            std::snprintf(p, sizeof(type_buf) - (p - type_buf), ")");
        }
        s.log_.log("Solving MIP with:\n  %d rows, %d cols%s, %d nonzeros\n", s.problem_.num_rows,
                   s.problem_.num_cols, type_buf, s.problem_.matrix.numNonzeros());

        // Settings line: only non-default values.
        char settings[2048] = "";  // room for every entry at once, "%.0f" of any double too
        char* sp = settings;
        if (s.time_limit_ != kDefaultTimeLimit) {
            sp +=
                std::snprintf(sp, sizeof(settings) - (sp - settings), "time=%.0fs ", s.time_limit_);
        }
        if (SolveClock::usesCpuTime()) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "clock=cpu ");
        }
        if (s.gap_tol_ != 1e-4) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "gap=%.2f%% ",
                                s.gap_tol_ * 100.0);
        }
        if (s.node_limit_ != kDefaultNodeLimit) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "nodes=%d ", s.node_limit_);
        }
        if (!s.presolve_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "presolve=off ");
        }
        const PresolveOptions presolve_options = s.presolveOptions();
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
        if (!s.tree_presolve_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_presolve=off ");
        } else if (s.tree_presolve_binary_lite_profile_active_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "tree_presolve_profile=binary-lite ");
        }
        if (!s.tree_cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "tree_cuts=off ");
        }
        if (!s.cuts_enabled_) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cuts=off ");
        }
        if (s.max_cut_rounds_ != 20) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_rounds=%d ",
                                s.max_cut_rounds_);
        }
        if (s.cut_effort_mode_ != CutEffortMode::Auto) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "cut_mode=%s ",
                                cutEffortName(s.cut_effort_mode_));
        }
        if (s.root_lp_policy_ != RootLpPolicy::DualDefault) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "root_lp=%s ",
                                rootPolicyName(s.root_lp_policy_));
        }
        if (s.parallel_mode_ != ParallelMode::Deterministic) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings),
                                "parallel_mode=opportunistic ");
        }
        if (s.heuristic_seed_ != 1) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "heur_seed=%llu ",
                                static_cast<unsigned long long>(s.heuristic_seed_));
        }
        if (s.search_profile_ != SearchProfile::Default) {
            sp += std::snprintf(sp, sizeof(settings) - (sp - settings), "search=%s ",
                                searchProfileName(s.search_profile_));
        }
        if (sp > settings) {
            // Trim trailing space.
            if (sp > settings && *(sp - 1) == ' ') {
                *(sp - 1) = '\0';
            }
            s.log_.log("  Settings  : %s\n", settings);
        }
        s.log_.log("\n");
    }
}

std::optional<MipResult> MipSolver::SolveRun::presolve() {
    const bool native_sos = s.problem_.hasNativeSos();
    propagate_native_sos2 = s.sos2_propagation_enabled_ && !s.problem_.native_sos2.empty();
    if (native_sos) {
        presolver.setDeadline(Deadline::after(s.timeLeft()));
    }
    {
        // Presolve probing (#336) and the enumeration (#715) run against the
        // solve's deadline too.
        presolver.setPassDeadline(Deadline::after(s.timeLeft()));
        auto presolve_options = s.presolveOptions();
        // The dependent equations' factorization too (#609), on HiGHS's
        // formula as PresolveOptions asks: at its own 100 s it could outlive
        // the solve's limit.
        presolve_options.dependent_equations_time_limit =
            std::min({presolve_options.dependent_equations_time_limit,
                      std::max(1.0, std::min(0.01 * s.time_limit_, 100.0)), s.timeLeft()});
        // The late rounds (#982) and the aggregator's long pass (#1119) were
        // measured on the loaded model only.
        if (s.root_restart_stats_.restarts > 0) {
            presolve_options.enable_late_rounds = false;
            presolve_options.enable_aggregator_long_pass = false;
        }
        presolve_options.keep_cliques = s.clique_table_probing_;
        presolver.setOptions(presolve_options);
        if (loaded_jump_point != nullptr) {
            presolver.setObjectiveCutoff(s.restart_cutoff_);
        }
    }
    LpProblem working_problem;
    s.presolved_infeasible_unsure_ = false;

    if (s.presolve_) {
        working_problem = presolver.presolve(s.problem_);
        if (native_sos && s.timeLeft() <= 0.0) {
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
            if (s.verbose_) {
                s.log_.log(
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
            if (s.verbose_ && stats.gave_up_emptied_row) {
                s.log_.log(
                    "Presolve: gave up, a miss is too small to tell from its own rounding "
                    "(#679, #942)\n\n");
            }
            working_problem = s.problem_;
        }
    } else {
        working_problem = s.problem_;
    }

    // As HiGHS's getReducedPrimalSolution. Symmetry cuts below add rows only.
    if (const auto& point = loaded_jump_point != nullptr ? *loaded_jump_point : restart_point;
        !point.empty() && !presolver.isInfeasible()) {
        s.restart_guide_ = did_presolve ? presolver.mapForward(point) : point;
    }

    if (s.verbose_ && !presolver.isInfeasible()) {
        logSetRows(s.log_, working_problem);
    }

    // Report-only (#1051): nothing below reads what it finds, and its work is
    // not charged to the solve.
    if (s.symmetry_detection_report_ && s.verbose_ && !presolver.isInfeasible()) {
        logSymmetryDetection(s.log_, working_problem);
    }

    // Fixing by symmetry (#1135) hands on bounds only. What detects below
    // reads the model they leave, so it needs no order of the columns shared
    // with this.
    bool symmetry_infeasible = false;
    if (s.symmetry_fixing_enabled_ && !presolver.isInfeasible() && s.integer_bounds_ok_) {
        const auto start = SolveClock::now();
        const SymmetryFixingResult fixing = fixBySymmetry(working_problem);
        symmetry_infeasible = fixing.infeasible;
        symmetry_pre_work += static_cast<double>(fixing.work) * kSymmetryWorkUnit;
        s.symmetry_stats_.symmetry_fixing_rounds = fixing.rounds;
        s.symmetry_stats_.symmetry_fixing_columns = fixing.columns_fixed;
        if (s.verbose_ && fixing.rounds > 0) {
            s.log_.log(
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
    if ((s.orbital_fixing_enabled_ || s.orbitopal_fixing_enabled_) && !s.armsShareConflicts() &&
        !working_problem.hasNativeSos() && !presolver.isInfeasible()) {
        SymmetryDetectionResult found = detectSymmetry(working_problem);
        const double detect_work = static_cast<double>(found.work) * kSymmetryWorkUnit;
        symmetry_pre_work += detect_work;
        s.symmetry_stats_.detect_work_units += detect_work;
        if (s.orbitopal_fixing_enabled_ && !found.skipped && !found.orbitopes.empty()) {
            s.orbitopal_fixing_.load(found.orbitopes, working_problem.col_lower,
                                     working_problem.col_upper, working_problem.col_type);
            // An orbitope is a component of the generators: orbital fixing
            // takes the others, so each part of the group is handled once. A
            // generator that moves columns both in and out of the orbitopes
            // would break that product, so then orbitopal fixing stands down.
            const auto handled = [&](const ColumnPermutation& gen) {
                return std::ranges::count_if(
                    gen.cols, [&](Index j) { return s.orbitopal_fixing_.handles(j); });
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
                s.orbitopal_fixing_.clear();
            }
        }
        if (s.orbital_fixing_enabled_ && !found.skipped && !found.generators.empty()) {
            s.orbital_fixing_.load(found.generators, working_problem.col_lower,
                                   working_problem.col_upper, working_problem.col_type);
        }
        s.symmetry_stats_.orbital_fixing_generators = s.orbital_fixing_.numGenerators();
        s.symmetry_stats_.orbitopal_fixing_orbitopes = s.orbitopal_fixing_.numOrbitopes();
        if (s.verbose_ && !s.orbital_fixing_.empty()) {
            s.log_.log("Orbital fixing: %d generators on the presolved model.\n",
                       s.orbital_fixing_.numGenerators());
        }
        if (s.verbose_ && !s.orbitopal_fixing_.empty()) {
            s.log_.log("Orbitopal fixing: %d orbitopes on the presolved model.\n",
                       s.orbitopal_fixing_.numOrbitopes());
        }
    }

    // The linear automorphism detector does not include native SOS support.
    if (s.legacySymmetryActive() && !working_problem.hasNativeSos()) {
        s.symmetry_manager_.detect(working_problem);
        const double detect_work = s.symmetry_manager_.detectWorkUnits();
        symmetry_pre_work += detect_work;
        s.symmetry_stats_.detect_work_units = detect_work;
        const SymmetryManager* ptr =
            s.symmetry_manager_.hasSymmetry() ? &s.symmetry_manager_ : nullptr;
        s.symmetry_stats_.orbits = static_cast<Int>(s.symmetry_manager_.orbits().size());
        s.branching_rule_.setSymmetryManager(ptr);
        if (ptr) {
            symmetry_cuts_added = s.symmetry_manager_.addSymmetryCuts(working_problem);
            s.symmetry_stats_.cuts_added = symmetry_cuts_added;
            const double cut_work = s.symmetry_manager_.cutWorkUnits();
            symmetry_pre_work += cut_work;
            s.symmetry_stats_.cut_work_units = cut_work;
            if (s.verbose_) {
                const auto& orbits = s.symmetry_manager_.orbits();
                s.log_.log(
                    "Symmetry detected %zu orbit%s ("
                    "%d symmetry cut%s added).\n",
                    orbits.size(), orbits.size() == 1 ? "" : "s", symmetry_cuts_added,
                    symmetry_cuts_added == 1 ? "" : "s");
            }
        }
        // No cut means that it found no orbit, so it does nothing in the tree
        // either and orbital fixing takes its place (#1216). Decided here, once
        // for the tree. Symmetry that is all full orbitopes was not measured.
        if (s.auto_orbital_fixing_enabled_ && symmetry_cuts_added == 0 && ptr == nullptr &&
            !s.armsShareConflicts() && !presolver.isInfeasible() && !symmetry_infeasible &&
            s.integer_bounds_ok_) {
            const SymmetryDetectionResult found = detectSymmetry(working_problem);
            const double general_work = static_cast<double>(found.work) * kSymmetryWorkUnit;
            s.symmetry_stats_.detect_work_units += general_work;
            Index orbitope_columns = 0;
            for (const Orbitope& orbitope : found.orbitopes) {
                orbitope_columns += static_cast<Index>(orbitope.columns.size());
            }
            if (!found.skipped && found.columns_moved > orbitope_columns) {
                s.orbital_fixing_.load(found.generators, working_problem.col_lower,
                                       working_problem.col_upper, working_problem.col_type);
                s.symmetry_stats_.orbital_fixing_generators = s.orbital_fixing_.numGenerators();
            }
            // Budgets read the work so far, and without a fixing the search
            // must be the one without the rule.
            (s.orbital_fixing_.empty() ? unused_detect_work : symmetry_pre_work) += general_work;
            if (s.verbose_ && !s.orbital_fixing_.empty()) {
                s.log_.log("Orbital fixing: %d generators on the presolved model.\n",
                           s.orbital_fixing_.numGenerators());
            }
        }
    } else {
        s.branching_rule_.setSymmetryManager(nullptr);
    }

    if (presolver.isInfeasible() || symmetry_infeasible || !s.integer_bounds_ok_) {
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 0;
        result.lp_iterations = 0;
        result.work_units = symmetry_pre_work;
        result.time_seconds = elapsed();
        if (s.verbose_) {
            s.log_.log(!s.integer_bounds_ok_ ? "An integer column has no integer value in its "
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
            result.work_units = symmetry_pre_work;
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
        result.work_units = symmetry_pre_work;
        result.time_seconds = elapsed();
        if (did_presolve) {
            result.solution = presolver.postsolve({});
        }
        // problem_ is still the model as loaded here; a point that fails it
        // is repaired, or replaced, by solveMinimization() (#244).
        if (s.incumbent_observer_ && s.isAcceptableIncumbent(result.solution)) {
            s.incumbent_observer_(result.solution, "presolve");
        }
        recordIncumbent(result.objective, "presolve");
        return result;
    }

    // Native propagation restricts the root bounds for this solve only.
    using_transformed_problem = did_presolve || symmetry_cuts_added > 0 || propagate_native_sos2 ||
                                s.symmetry_stats_.symmetry_fixing_columns > 0;
    s.symmetry_stats_.cuts_applied = (symmetry_cuts_added > 0) && using_transformed_problem;
    if (using_transformed_problem) {
        original_problem = std::move(s.problem_);
        s.problem_ = std::move(working_problem);
        s.refreshTreePresolveProfile();
    }

    // For the root (#999); the tree looks again at what the root leaves.
    s.updateObjectiveLattice();
    return std::nullopt;
}

std::optional<MipResult> MipSolver::SolveRun::solveWithoutIntegers() {
    if (!s.problem_.hasIntegers() && !s.problem_.hasNativeSos()) {
        if (s.verbose_) {
            s.log_.log("mipx v%s\n", MIPX_VERSION);
            unsigned logical = std::thread::hardware_concurrency();
            const char* tbb_str = "";
#ifdef MIPX_HAS_TBB
            tbb_str = ", TBB";
#endif
            s.log_.log("Thread count: %u logical processors, using up to 1 thread%s\n", logical,
                       tbb_str);
            s.log_.log("Solving LP with:\n  %d rows, %d cols, %d nonzeros\n\n", s.problem_.num_rows,
                       s.problem_.num_cols, s.problem_.matrix.numNonzeros());
        }

        std::vector<Real> point;
        auto solveLp = [&](const LpProblem& model) {
            DualSimplexSolver lp;
            setLpPricingOptions(lp, s.lpOptions(), s.dual_retain_dse_weights_);
            lp.load(model);
            lp.setVerbose(s.verbose_);
            setLpTimeLimit(lp, s.timeLeft());
            const auto solved = lp.solve();
            s.presolved_infeasible_unsure_ = did_presolve && lp.infeasibleAtFinalPrimalTol();
            point = solved.status == Status::Optimal ? lp.getPrimalValues() : std::vector<Real>{};
            return solved;
        };
        // As mipx-solve folds an LP (#612, #826). What a MIP's presolve left
        // without integers is not folded, there as here.
        std::optional<LpFold> fold;
        if (s.lp_folding_ && s.loaded_lp_) {
            const auto fold_start = Deadline::Clock::now();
            fold = foldLp(s.problem_);
            if (s.verbose_) {
                const double seconds =
                    std::chrono::duration<double>(Deadline::Clock::now() - fold_start).count();
                if (fold) {
                    s.log_.log("Folding: %d rows, %d cols, %d nonzeros, %.4fs\n\n",
                               fold->problem.num_rows, fold->problem.num_cols,
                               fold->problem.matrix.numNonzeros(), seconds);
                } else {
                    s.log_.log("Folding: none, %.4fs\n\n", seconds);
                }
            }
        }
        auto lr = solveLp(fold ? fold->problem : s.problem_);
        if (fold && lr.status != Status::TimeLimit) {
            // The folded LP's verdict is the LP's own, but for tolerances: only
            // a lifted point that holds the unfolded LP is taken, and any other
            // verdict than a time limit comes from the unfolded LP.
            bool holds = false;
            if (lr.status == Status::Optimal) {
                point = fold->lift(point);
                holds = pointHoldsModel(s.problem_, point);
            }
            if (!holds) {
                if (s.verbose_) {
                    std::fflush(stdout);
                    s.log_.log("The folded model %s; solving again without folding\n",
                               lr.status == Status::Optimal
                                   ? "gave a point that misses the unfolded one"
                                   : "has no optimum");
                }
                const auto folded = lr;
                if (s.timeLeft() > 0.0) {
                    lr = solveLp(s.problem_);
                    lr.iterations += folded.iterations;
                    lr.work_units += folded.work_units;
                } else {
                    s.presolved_infeasible_unsure_ = false;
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
        result.work_units = lr.work_units + symmetry_pre_work;
        result.time_seconds = elapsed();
        if (lr.status == Status::Optimal) {
            result.solution = std::move(point);
            recordIncumbent(result.objective, "presolve_lp");
            if (s.verbose_) {
                std::fflush(stdout);
                s.log_.log("\nOptimal: %.10e (%d iterations)\n", s.log_obj_sign_ * result.objective,
                           lr.iterations);
            }
        }
        applyPostsolve(result);
        restoreProblem();
        // After a restart the observer has seen this solve's other incumbents.
        if (restarted && s.incumbent_observer_ && result.status == Status::Optimal &&
            s.isAcceptableIncumbent(result.solution)) {
            s.incumbent_observer_(result.solution, "presolve_lp");
        }
        return result;
    }
    return std::nullopt;
}

std::optional<MipResult> MipSolver::SolveRun::searchBeforeRoot() {
    s.branching_rule_.reset(s.problem_.num_cols);
    if (s.conflict_activity_branching_enabled_ && s.conflicts_enabled_ && s.num_threads_ <= 1) {
        s.conflict_scores_.resize(s.problem_.num_cols, 0.0);
    }
    // Set every solve, so turning strong branching back on takes effect.
    s.branching_rule_.setStrongBranchProbeBudget(
        s.strong_branching_enabled_ ? ReliabilityBranching::kDefaultStrongBranchProbeBudget : 0);
    total_work = symmetry_pre_work + restart_cut_work;

    discrete_vars.reserve(s.problem_.num_cols);
    for (Index j = 0; j < s.problem_.num_cols; ++j) {
        if (isDiscreteType(s.problem_.col_type[j])) {
            discrete_vars.push_back(j);
        }
    }

    // Root conflict graph and clique table over the presolved problem. Built
    // before probing so both root separation and node propagation see it.
    // Presolve's cliques hold for its reduced model, so they go with it.
    s.buildCliqueTable(s.clique_table_probing_ && did_presolve ? std::span(presolver.cliques())
                                                               : std::span<const Clique>{});
    // Charge what the build produced, not its wall-clock time: total_work is
    // deterministic, and replays compare it exactly.
    // Over the unlimited size the edges are too many to stand for the work.
    const auto clique_reads = s.conflict_graph_.numBinaries() > ConflictGraph::kUnlimitedBinaries
                                  ? s.conflict_graph_.numReads() + s.clique_table_.numReads()
                                  : std::int64_t{s.clique_stats_.num_conflict_edges};
    total_work += static_cast<double>(clique_reads + s.clique_stats_.num_cliques) * 1e-6;

    // Root probing: discover implications, variable bounds, and fixings.
    if ((s.probing_enabled_ || s.systematic_probing_enabled_) && !discrete_vars.empty()) {
        const double bench_start = benchPhaseStart();
        std::optional<OverheadBudget::Phase> phase;
        if (s.systematic_probing_enabled_ && s.root_learning_overhead_.limit) {
            const auto now = Deadline::Clock::now();
            phase = s.root_learning_overhead_.start(s.timeLeft(now), now);
        }
        const bool can_probe = !phase || phase->canStart();
        if (can_probe && !using_transformed_problem) {
            saved_root_lower = s.problem_.col_lower;
            saved_root_upper = s.problem_.col_upper;
        }
        const bool probing_infeasible = s.runRootProbing(phase ? &*phase : nullptr);
        if (phase && can_probe) {
            s.root_learning_overhead_.charge(*phase, Deadline::Clock::now(),
                                             s.probing_stats_.variables_probed);
        }
        benchPhaseEnd("probing", bench_start);
        total_work += s.systematic_probing_enabled_
                          ? static_cast<double>(s.probing_stats_.row_visits +
                                                s.probing_stats_.implication_candidates) *
                                1e-6
                          : static_cast<double>(s.probing_stats_.work) * kProbingWorkUnit;
        if (probing_infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 0;
            result.lp_iterations = total_lp_iters;
            result.work_units = total_work;
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    if (propagate_native_sos2) {
        auto& stats = s.lp_stats_.root_sos2_propagation;
        stats = propagateSos2(s.problem_, s.problem_.col_lower, s.problem_.col_upper);
        total_work += static_cast<double>(stats.member_visits) * 1e-6;
        if (s.verbose_) {
            s.log_.log("Root SOS2 propagation: fixings=%llu prunes=%d\n",
                       static_cast<unsigned long long>(stats.fixings), stats.prunes);
        }
        if (stats.prunes > 0) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = total_work;
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
    }

    observeBenchIncumbents();
    if (s.root_rapid_learning_enabled_ && !discrete_vars.empty() &&
        s.rapid_learning_stats_.stop == RapidLearningStop::NotRun) {
        const double bench_start = benchPhaseStart();
        const auto now = Deadline::Clock::now();
        const auto phase = s.root_learning_overhead_.start(s.timeLeft(now), now);
        const bool can_learn = s.root_rapid_learning_max_nodes_ > 0 &&
                               s.root_rapid_learning_row_budget_ > 0 && phase.canStart();
        if (can_learn && !using_transformed_problem && saved_root_lower.empty()) {
            saved_root_lower = s.problem_.col_lower;
            saved_root_upper = s.problem_.col_upper;
        }
        const bool infeasible = s.runRootRapidLearning(
            solution_pool, using_transformed_problem ? &original_problem : nullptr,
            did_presolve ? &presolver : nullptr, phase);
        if (s.root_learning_overhead_.limit && can_learn) {
            s.root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                             s.rapid_learning_stats_.nodes);
        }
        benchPhaseEnd("rapid_learning", bench_start);
        s.root_learning_clauses_active_ = s.rapid_learning_stats_.conflicts_imported > 0;
        total_work += (static_cast<double>(s.rapid_learning_stats_.row_visits) +
                       s.rapid_learning_stats_.nodes) *
                      1e-6;
        if (infeasible) {
            MipResult result;
            result.status = Status::Infeasible;
            result.work_units = total_work;
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (auto best = solution_pool.bestSolution()) {
            incumbent = best->objective;
            best_solution = std::move(best->values);
            s.logIncumbent(incumbent, "root_rapid_learning");
        }
    }
    startGpuSearch();
    if (s.pre_root_feasibility_jump_enabled_ && best_solution.empty() && !discrete_vars.empty() &&
        !s.problem_.hasNativeSos() && (!restarted || loaded_jump_point != nullptr)) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(3.0, 0.25 * s.timeLeft(now)), now);
        std::vector<Real> start;
        if (loaded_jump_point != nullptr) {
            start = did_presolve ? presolver.mapForward(*loaded_jump_point) : *loaded_jump_point;
        }
        auto jump = heuristic_detail::runPreRootFeasibilityJump(
            s.problem_, s.heuristic_seed_, deadline, s.pre_root_feasibility_jump_fresh_retries_,
            s.pre_root_feasibility_jump_fresh_work_, start,
            s.pre_root_feasibility_jump_objective_work_);
        bool accepted = false;
        // The better points sit closer to the rows' tolerances, which postsolve can
        // magnify, so the first one is the fallback when the best is refused (#965).
        for (auto* point : {&jump.solution, &jump.first}) {
            accepted = accepted || (*point && acceptPreRootPoint(
                                                  **point, "pre_root_feasibility_jump", jump.work));
        }
        total_work += static_cast<double>(jump.work) * 1e-6;
        if (s.verbose_) {
            s.log_.log(
                "Pre-root feasibility jump: work=%llu stop=%s objective=%.10e%s%s\n",
                static_cast<unsigned long long>(jump.work),
                accepted ? "feasible"
                         : (jump.solution ? "rejected" : (deadline.passed() ? "guard" : "search")),
                s.log_obj_sign_ * incumbent, start.empty() ? "" : " start=loaded",
                accepted && jump.timed_out ? " cut_short=guard" : "");
        }
    }
    // LocalMIP (#1083) after the jump: from nothing when there is no point, and when asked
    // to, from the best one.
    if (s.pre_root_local_mip_enabled_ && !restarted && !discrete_vars.empty() &&
        !s.problem_.hasNativeSos() && (best_solution.empty() || s.pre_root_local_mip_improve_) &&
        s.timeLeft() > 0.0) {
        const auto now = Deadline::Clock::now();
        const auto deadline = Deadline::after(std::min(5.0, 0.25 * s.timeLeft(now)), now);
        const bool improve = !best_solution.empty();
        // So that a tiny model without a point does not take the whole limit, which is
        // seconds: no first point of the #1083 runs took this many visits a nonzero.
        constexpr std::uint64_t kVisitsPerNonzero = 200000;
        const auto nonzeros =
            std::max<std::uint64_t>(1, static_cast<std::uint64_t>(s.problem_.matrix.numNonzeros()));
        const auto limit =
            std::min(static_cast<std::uint64_t>(s.pre_root_local_mip_work_) * 1000000,
                     kVisitsPerNonzero * nonzeros);
        auto search = heuristic_detail::runPreRootLocalMip(s.problem_, s.heuristic_seed_, deadline,
                                                           limit, 256 * nonzeros, best_solution);
        bool accepted = false;
        for (auto* point : {&search.solution, &search.first}) {
            accepted = accepted ||
                       (*point && acceptPreRootPoint(**point, "pre_root_local_mip", search.work));
        }
        total_work += static_cast<double>(search.work) * 1e-6;
        if (s.verbose_) {
            s.log_.log(
                "Pre-root LocalMIP: work=%llu first=%llu stop=%s objective=%.10e%s spent=%.2fs "
                "time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<unsigned long long>(search.first_work),
                accepted
                    ? "feasible"
                    : (search.timed_out ? "guard"
                                        : (search.solution && !improve ? "rejected" : "search")),
                s.log_obj_sign_ * incumbent, improve ? " start=incumbent" : "",
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // A local search of its own for covering and partitioning models (#1142), on the
    // solve's thread before there are others.
    if (s.pre_root_set_search_enabled_ && !restarted && !discrete_vars.empty() &&
        !s.problem_.hasNativeSos() && s.timeLeft() > 0.0 &&
        heuristic_detail::setLocalSearchApplies(s.problem_, symmetry_cuts_added)) {
        const auto now = Deadline::Clock::now();
        // So that a tiny model does not take the whole limit. Both limits are from #1147.
        constexpr std::uint64_t kVisitsPerNonzero = 30000;
        const auto limit = std::min(
            static_cast<std::uint64_t>(s.pre_root_set_search_work_) * 1000000,
            kVisitsPerNonzero * static_cast<std::uint64_t>(s.problem_.matrix.numNonzeros()));
        auto search = heuristic_detail::runSetLocalSearch(
            s.problem_, Deadline::after(0.1 * s.timeLeft(now), now), limit, incumbent);
        const bool accepted =
            search.solution &&
            acceptPreRootPoint(*search.solution, "pre_root_set_search", search.work);
        total_work += static_cast<double>(search.work) * 1e-6;
        if (s.verbose_) {
            s.log_.log(
                "Pre-root set search: work=%llu descents=%lld stop=%s point=%s objective=%.10e "
                "spent=%.2fs time=%.2fs\n",
                static_cast<unsigned long long>(search.work),
                static_cast<long long>(search.descents), search.timed_out ? "guard" : "work",
                accepted ? "better" : (search.solution ? "rejected" : "none"),
                s.log_obj_sign_ * incumbent,
                std::chrono::duration<double>(Deadline::Clock::now() - now).count(), elapsed());
        }
    }
    // HiGHS's central rounding (#1020): the centre alone before the root LP, which
    // can take most of the time limit, and from the LP's vertex to it after that. Not in
    // a restarted run, which has a point already, held back until the cut loop.
    // For the centre and both roundings. The centre's own work limit should bind
    // first; a rounding's propagation can run into this, as on germanrr (#1024).
    central_seconds = 0.1 * s.timeLeft();
    if (s.root_central_rounding_enabled_ && !restarted && incumbent == kInf &&
        best_solution.empty() && !discrete_vars.empty() && !s.problem_.hasNativeSos() &&
        s.timeLeft() > 0.0) {
        const double started = elapsed();
        auto point = heuristic_detail::computeCentralPoint(s.problem_, central_seconds);
        total_work += point.work_units;
        centre = std::move(point.values);
        central_seconds = std::max(central_seconds - (elapsed() - started), 0.0);
        if (s.verbose_) {
            s.log_.log("Analytic centre: %s barrier_iters=%d seconds=%.2f\n",
                       centre.empty() ? "none" : "found", point.iterations, elapsed() - started);
        }
        if (!centre.empty()) {
            runCentralRounding({});
            centre_objective = incumbent;
        }
    }
    return std::nullopt;
}

void MipSolver::SolveRun::startGpuSearch() {
    gpu_turns = s.gpu_improve_repeatable_ && s.parallel_mode_ == ParallelMode::Deterministic;
    constexpr double kGpuTurnWork = 100.0;
    if (s.gpu_improve_enabled_ && s.root_submip_level_ == 0 && !discrete_vars.empty() &&
        !s.problem_.hasNativeSos()) {
        heuristic_detail::GpuImproveOptions options{.seed = s.heuristic_seed_};
        if (s.gpu_improve_test_mode_) {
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
        const Int calls_per_turn = s.gpu_improve_test_mode_ ? 1 : 5;
        gpu_search.emplace(s.problem_, options, Deadline::after(s.timeLeft()),
                           gpu_turns ? calls_per_turn : 0);
        for (const auto* point : {&best_solution, &s.restart_guide_}) {
            if (!point->empty()) {
                gpu_search->offer({*point, heuristic_detail::computeObjective(s.problem_, *point)});
            }
        }
    }
    observeIncumbents();

    if (gpu_search) {
        s.take_gpu_point_ = [this](bool in_tree) {
            if (s.gpu_improve_test_mode_) {
                if (s.gpu_improve_tree_only_ && !in_tree) {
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
                const double turn_work = s.gpu_improve_test_mode_ ? 0.2 : kGpuTurnWork;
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
        if (s.gpu_improve_lp_points_enabled_) {
            // The root's last point replaces the one before; a node's waits for its turn.
            s.offer_lp_point_ = [this](std::span<const Real> point, bool in_tree) {
                gpu_search->offerLpPoint(point, /*replace=*/!in_tree);
            };
        }
    }
}

PdlpOptions MipSolver::rootPdlpOptions() const {
    PdlpOptions options;
    options.verbose = false;
    options.mip_simplex = true;
    options.use_gpu = barrier_algorithm_ == BarrierAlgorithm::Auto ||
                      barrier_algorithm_ == BarrierAlgorithm::GpuCholesky ||
                      barrier_algorithm_ == BarrierAlgorithm::GpuAugmented;
    options.gpu_min_rows = pdlp_gpu_min_rows_;
    options.gpu_min_nnz = pdlp_gpu_min_nnz_;
    return options;
}

std::optional<MipResult> MipSolver::SolveRun::solveRootLp() {
    setLpPricingOptions(lp, s.lpOptions(), s.dual_retain_dse_weights_);
    lp.load(s.problem_);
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
        if (s.problem_.sense == Sense::Minimize) {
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
        if (s.timeLeft() <= 0.0) {
            out.lp_result.status = Status::TimeLimit;
            return out;
        }

        const auto started = SolveClock::now();
        if (backend == RootBackend::Dual) {
            DualSimplexSolver solver;
            // Before load(), which scales by them.
            solver.setOptions(s.lpOptions());
            solver.load(s.problem_);
            solver.setVerbose(false);
            auto opts = solver.getOptions();
            opts.retain_dse_weights =
                s.dual_retain_dse_weights_.value_or(s.lp_options_.retain_dse_weights);
            opts.stop_flag = stop_flag;
            opts.max_solve_seconds = s.timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
        } else if (backend == RootBackend::Barrier) {
            BarrierSolver solver;
            BarrierOptions opts;
            opts.verbose = false;
            opts.mip_simplex = true;
            opts.algorithm = s.barrier_algorithm_;
            opts.ordering = s.barrier_ordering_;
            opts.dualize = s.barrier_dualize_;
            opts.ne_max_bytes = s.root_barrier_max_bytes_;
            opts.augmented_max_bytes = s.root_barrier_max_bytes_;
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(s.problem_);
            // The barrier's clock starts in solve() (#275), so the limit is
            // read after load()'s presolve, which it does not cover.
            opts.max_solve_seconds = s.timeLeft();
            solver.setOptions(opts);
            out.lp_result = solver.solve();
            out.primals = solver.getPrimalValues();
            out.basis = solver.getBasis();
            out.error_message = solver.lastError();
            out.used_gpu = solver.usedGpu();
        } else {
            PdlpSolver solver;
            PdlpOptions opts = s.rootPdlpOptions();
            opts.stop_flag = stop_flag;
            solver.setOptions(opts);
            solver.load(s.problem_);
            // As for the barrier: PDLP's clock starts in solve().
            opts.max_solve_seconds = s.timeLeft();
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

    const char* root_backend_used = rootPolicyName(s.root_lp_policy_);

    const auto t0 = SolveClock::now();
    LpResult root_result;
    Int root_lp_iters_total = 0;
    double root_lp_work_total = 0.0;
    // Whether a barrier or PDLP root gave a verdict. One that failed with time
    // left hands the LP to the dual simplex below (#1184).
    const auto rootDecided = [&](const char* method) {
        const bool decided = root_result.status == Status::Optimal ||
                             root_result.status == Status::Infeasible ||
                             root_result.status == Status::Unbounded || s.timeLeft() <= 0.0;
        if (!decided && s.verbose_) {
            s.log_.log("Root %s failed: status %d. Going on with the dual simplex.\n", method,
                       static_cast<int>(root_result.status));
        }
        return decided;
    };
    if (s.root_lp_policy_ == RootLpPolicy::BarrierRoot) {
        const auto result = runRootBackend(RootBackend::Barrier, nullptr);
        root_result = result.lp_result;
        root_primals = result.primals;
        root_basis = result.basis;
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "barrier";
        if (s.verbose_) {
            s.log_.log("Root barrier mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
            if (!result.error_message.empty()) {
                s.log_.log("Root barrier error: %s\n", result.error_message.c_str());
            }
        }
        root_used_dual = !rootDecided("barrier");
    } else if (s.root_lp_policy_ == RootLpPolicy::PdlpRoot) {
        auto result = runRootBackend(RootBackend::Pdlp, nullptr);
        root_result = result.lp_result;
        root_primals = std::move(result.primals);
        root_pdlp_reduced_costs = std::move(result.pdlp_reduced_costs);
        root_lp_iters_total = root_result.iterations;
        root_lp_work_total = root_result.work_units;
        root_backend_used = "pdlp";
        if (s.verbose_) {
            s.log_.log("Root PDLP mode%s.\n", result.used_gpu ? " (GPU backend)" : "");
        }
        root_used_dual = !rootDecided("PDLP");
    } else if (s.root_lp_policy_ == RootLpPolicy::ConcurrentRootExperimental) {
        root_used_dual = false;
        s.lp_stats_.root_race_runs = 1;
        std::vector<RootCandidateResult> race_results;
        race_results.reserve(3);

        if (s.parallel_mode_ == ParallelMode::Deterministic) {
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

        s.lp_stats_.root_race_candidates = static_cast<Int>(race_results.size());
        for (const auto& candidate : race_results) {
            root_lp_iters_total += candidate.lp_result.iterations;
            root_lp_work_total += candidate.lp_result.work_units;
            if (candidate.lp_result.status == Status::IterLimit) {
                ++s.lp_stats_.root_race_cancelled;
            }
        }

        std::optional<std::size_t> winner;
        Real best_obj = (s.problem_.sense == Sense::Minimize) ? kInf : -kInf;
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
        s.lp_stats_.root_race_winner_seconds = selected.seconds;
        root_backend_used = backendName(selected.backend);
        switch (selected.backend) {
            case RootBackend::Dual:
                ++s.lp_stats_.root_race_dual_wins;
                break;
            case RootBackend::Barrier:
                ++s.lp_stats_.root_race_barrier_wins;
                break;
            case RootBackend::Pdlp:
                ++s.lp_stats_.root_race_pdlp_wins;
                break;
            default:
                break;
        }

        if (s.verbose_) {
            for (const auto& candidate : race_results) {
                if (!candidate.error_message.empty()) {
                    s.log_.log(
                        "Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s err=\"%s\"\n",
                        backendName(candidate.backend),
                        static_cast<int>(candidate.lp_result.status),
                        s.log_obj_sign_ * candidate.lp_result.objective,
                        candidate.lp_result.iterations, candidate.seconds,
                        candidate.used_gpu ? " gpu" : "", candidate.error_message.c_str());
                } else {
                    s.log_.log("Root race arm=%s status=%d obj=%.10e iters=%d time=%.4fs%s\n",
                               backendName(candidate.backend),
                               static_cast<int>(candidate.lp_result.status),
                               s.log_obj_sign_ * candidate.lp_result.objective,
                               candidate.lp_result.iterations, candidate.seconds,
                               candidate.used_gpu ? " gpu" : "");
                }
            }
            s.log_.log("Root race winner=%s time=%.4fs\n", root_backend_used,
                       s.lp_stats_.root_race_winner_seconds);
        }
    }
    if (root_used_dual) {
        // A basis for the second solve, from the folded LP's optimum: folded, the
        // LP can end where it would not unfolded (#1112). Any other verdict is
        // left to that solve, which then starts cold.
        const auto foldedRootBasis = [&]() -> std::optional<std::vector<BasisStatus>> {
            auto seconds = [last = SolveClock::now()]() mutable {
                const auto from = std::exchange(last, SolveClock::now());
                return std::chrono::duration<double>(last - from).count();
            };
            const auto deadline = Deadline::after(s.timeLeft()).orStop(lp.getOptions().stop_flag);
            // Folding refuses integer columns; the root LP has none.
            LpProblem relaxed = s.problem_;
            std::ranges::fill(relaxed.col_type, VarType::Continuous);
            const auto fold = foldLp(relaxed);
            const Index nonzeros = relaxed.matrix.numNonzeros();
            const Index left = fold ? fold->problem.matrix.numNonzeros() : nonzeros;
            if (!fold || left > kRootFoldMaxNonzeros * nonzeros) {
                if (s.verbose_) {
                    s.log_.log("Root LP folding: not used, %d of %d nonzeros left, %.2fs.\n", left,
                               nonzeros, seconds());
                }
                return std::nullopt;
            }
            const double fold_seconds = seconds();
            DualSimplexSolver folded;
            s.loadOnLpDefaults(folded, lp, fold->problem);
            folded.setVerbose(s.verbose_);
            setLpTimeLimit(folded, s.timeLeft());
            const auto solved = folded.solve();
            root_lp_iters_total += solved.iterations;
            root_lp_work_total += solved.work_units;
            s.lp_stats_.root_lp_folded_iterations = solved.iterations;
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
            s.lp_stats_.root_lp_folded_basis = basis.has_value();
            if (s.verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                s.log_.log(
                    "Root LP folding: %d rows, %d cols, %d of %d nonzeros left, %d iterations, %s; "
                    "fold %.2fs, solve %.2fs, basis %.2fs.\n",
                    fold->problem.num_rows, fold->problem.num_cols, left, nonzeros,
                    solved.iterations, basis ? "a basis" : "no basis", fold_seconds, solve_seconds,
                    seconds());
            }
            return basis;
        };
        lp.setVerbose(s.verbose_);
        setLpTimeLimit(lp, s.timeLeft());
        const std::uint64_t cap = s.loaded_lp_ ? 0 : s.getRootLpWorkCap();
        lp.setWorkLimit(cap);
        root_result = lp.solve();
        lp.setWorkLimit(0);
        root_lp_iters_total += root_result.iterations;
        root_lp_work_total += root_result.work_units;
        if (cap > 0) {
            s.lp_stats_.root_lp_capped_work = lp.solveWork();
            if (s.verbose_) {
                std::fflush(stdout);  // the LP solver's printf log comes first
                s.log_.log("Root LP work: %llu of %llu after %d iterations.\n",
                           static_cast<unsigned long long>(lp.solveWork()),
                           static_cast<unsigned long long>(cap), root_result.iterations);
            }
        }
        if (cap > 0 && root_result.status == Status::IterLimit && lp.solveWork() >= cap &&
            s.timeLeft() > 0.0) {
            s.lp_stats_.root_lp_resolved = true;
            if (s.verbose_) {
                s.log_.log("Root LP at its work cap: solving it with an LP's defaults.\n");
            }
            const auto folded_basis = s.root_lp_folding_ ? foldedRootBasis() : std::nullopt;
            std::optional<DualSimplexSolver> fresh(std::in_place);
            s.loadOnLpDefaults(*fresh, lp, s.problem_);
            fresh->setVerbose(s.verbose_);
            // Not from the basis at the cap: that took 2 to 3 times as long (#1022).
            if (folded_basis) {
                fresh->setBasis(*folded_basis);
            }
            setLpTimeLimit(*fresh, s.timeLeft());
            root_result = fresh->solve();
            s.lp_stats_.root_lp_second_status = root_result.status;
            s.lp_stats_.root_lp_second_iterations = root_result.iterations;
            root_lp_iters_total += root_result.iterations;
            root_lp_work_total += root_result.work_units;
            const bool ended =
                root_result.status == Status::Infeasible || root_result.status == Status::Unbounded;
            if (!ended) {
                root_resolve_bound = std::max(root_resolve_bound, fresh->provenBound());
            }
            if (root_result.status == Status::Optimal || (!ended && s.timeLeft() > 0.0)) {
                // The tree's solver confirms the basis under its own options.
                // If the second solve failed, it goes on from where it stopped.
                if (root_result.status == Status::Optimal) {
                    lp.setBasis(fresh->getBasis());
                }
                fresh.reset();  // its factors can be large
                setLpTimeLimit(lp, s.timeLeft());
                root_result = lp.solve();
                s.lp_stats_.root_lp_confirm_iterations = root_result.iterations;
                root_lp_iters_total += root_result.iterations;
                root_lp_work_total += root_result.work_units;
            }
        }
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
        root_backend_used = "dual";
    }
    s.lp_stats_.root_lp_seconds = std::chrono::duration<double>(SolveClock::now() - t0).count();

    total_lp_iters += root_lp_iters_total;
    total_work += root_lp_work_total;

    if (root_result.status == Status::Infeasible) {
        if (s.verbose_) {
            s.log_.log("Root LP infeasible.\n");
        }
        MipResult result;
        result.status = Status::Infeasible;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = total_work;
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    if (root_result.status == Status::Unbounded) {
        if (s.verbose_) {
            s.log_.log("Root LP unbounded.\n");
        }
        MipResult result;
        result.status = Status::Unbounded;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = total_work;
        result.time_seconds = elapsed();
        restoreProblem();
        return result;
    }

    if (root_result.status != Status::Optimal && s.timeLeft() <= 0.0) {
        return rootTimeLimitResult();
    }

    if (root_result.status != Status::Optimal) {
        if (s.verbose_) {
            std::fflush(stdout);  // the LP solver's printf log comes first
            s.log_.log("Root LP failed: status %d\n", static_cast<int>(root_result.status));
        }
        return rootStoppedResult(Status::Error);
    }

    root_bound = root_result.objective;

    if (s.verbose_) {
        std::fflush(stdout);  // flush LP solver's printf output before Logger write()
        s.log_.log("Root LP (%s -> %s): obj = %.10e, %d iters\n", rootPolicyName(s.root_lp_policy_),
                   root_backend_used, s.log_obj_sign_ * root_bound, root_result.iterations);
    }
    return std::nullopt;
}

std::optional<MipResult> MipSolver::SolveRun::learnFromRootLp() {
    // Initialize the tree's simplex state. A selected PDLP point seeds
    // crossover directly in this solver, so its cleanup also initializes
    // the cuts and node LPs. Barrier can supply a basis for the sync solve.
    if (!root_used_dual) {
        LpResult sync;
        if (root_pdlp_reduced_costs) {
            const auto deadline = Deadline::after(s.timeLeft());
            setLpDeadline(lp, deadline);
            const auto candidate =
                crossoverBasis(s.problem_, root_primals, *root_pdlp_reduced_costs, deadline);
            if (!candidate) {
                return rootTimeLimitResult();
            }
            // On a MIP without the warm box pass and the work trigger, as the
            // other clean-ups (crossoverCleanupOptions() has why). The scaling
            // stays the search's: load() has set it.
            const DualSimplexOptions search_options = lp.getOptions();
            if (!s.loaded_lp_) {
                DualSimplexOptions options = search_options;
                options.warm_box_phase1 = false;
                options.lu_work_refactor_ratio = 0.0;
                lp.setOptions(options);
            }
            sync = solveCrossoverBasis(lp, *candidate);
            lp.setOptions(search_options);
            if (sync.status == Status::Optimal) {
                const auto starts = lp.basisStartStats();
                s.lp_stats_.root_pdlp_crossover = !starts.cold_start && !starts.singular_recovery;
                if (s.verbose_ && s.lp_stats_.root_pdlp_crossover) {
                    s.log_.log("Root PDLP crossover: %d simplex iterations.\n", sync.iterations);
                }
            } else {
                // Confirm a contradiction to PDLP's optimum with the same
                // cold solve used when no crossover basis was available.
                total_lp_iters += sync.iterations;
                total_work += sync.work_units;
                if (!lp.loadUntil(s.problem_, deadline)) {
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
            setLpTimeLimit(lp, s.timeLeft());
            sync = lp.solve();
        }
        total_lp_iters += sync.iterations;
        total_work += sync.work_units;
        if (sync.status != Status::Optimal && sync.status != Status::Infeasible &&
            sync.status != Status::Unbounded && s.timeLeft() <= 0.0) {
            // root_bound came from barrier or PDLP, whose "optimal" holds to
            // a relative tolerance only, so it is no proven bound.
            return rootTimeLimitResult();
        }
        if (sync.status == Status::Infeasible) {
            if (s.verbose_) {
                s.log_.log("Root sync LP infeasible after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Infeasible;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = total_work;
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status == Status::Unbounded) {
            if (s.verbose_) {
                s.log_.log("Root sync LP unbounded after non-dual root solve.\n");
            }
            MipResult result;
            result.status = Status::Unbounded;
            result.nodes = 1;
            result.lp_iterations = total_lp_iters;
            result.work_units = total_work;
            result.time_seconds = elapsed();
            restoreProblem();
            return result;
        }
        if (sync.status != Status::Optimal) {
            if (s.verbose_) {
                s.log_.log("Root sync LP failed: status %d\n", static_cast<int>(sync.status));
            }
            return rootStoppedResult(Status::Error);
        }
        root_bound = sync.objective;
        root_primals = lp.getPrimalValues();
        root_basis = lp.getBasis();
    }

    // Samples and clauses belong to this working model. A fallback solve in
    // different columns keeps the telemetry and starts with fresh history.
    ran_root_lookahead = s.root_lp_lookahead_enabled_ && !discrete_vars.empty() &&
                         s.root_lp_lookahead_stats_.stop == RootLpLookaheadStop::NotRun;
    if (ran_root_lookahead) {
        const double bench_start = benchPhaseStart();
        const auto now = Deadline::Clock::now();
        const auto phase = s.root_learning_overhead_.start(s.timeLeft(now), now);
        const bool can_learn = s.root_lp_lookahead_work_ > 0 && phase.canStart();
        s.runRootLpLookahead(lp.getOptions(), root_primals, root_basis, root_bound, incumbent,
                             phase);
        const auto& stats = s.root_lp_lookahead_stats_;
        if (s.root_learning_overhead_.limit && can_learn) {
            s.root_learning_overhead_.charge(phase, Deadline::Clock::now(),
                                             static_cast<std::uint64_t>(stats.row_visits) +
                                                 stats.lp_solves + stats.lp_iterations);
        }
        benchPhaseEnd("lookahead", bench_start);
        s.root_learning_clauses_active_ |= stats.conflicts_imported > 0;
        total_lp_iters += stats.lp_iterations;
        total_work +=
            stats.lp_work_units + (static_cast<double>(stats.row_visits) + stats.lp_solves) * 1e-6;
    }

    s.recordLurkingBounds(lp, root_bound);

    s.offerLpPoint(root_primals);
    s.takeGpuPoint();

    // Early root restart (#918): what the incumbent fixes here, the cut loop
    // need not separate on. Nothing is kept unless the run ends here, as the
    // cuts and the certificates below must hold without an incumbent.
    if (s.early_root_restart_enabled_ && s.exact_refinement_mode_ == ExactRefinementMode::Off &&
        lp.getStatus() == Status::Optimal && s.fixingRestartLeft() &&
        s.rootRestartAllowed(std::min(incumbent, s.restart_cutoff_), root_bound, did_presolve)) {
        if (saved_root_lower.empty()) {
            saved_root_lower = s.problem_.col_lower;
            saved_root_upper = s.problem_.col_upper;
        }
        const std::vector<Real> reduced_costs = lp.getReducedCosts();
        const auto outcome = s.fixBeforeCuts(std::min(incumbent, s.restart_cutoff_),
                                             {root_bound, root_primals, reduced_costs}, total_work);
        if (outcome != EarlyFixingOutcome::TooFew) {
            takeRestartCutoff();
            total_work += s.root_lurking_work_;
            if (outcome == EarlyFixingOutcome::IncumbentOptimal) {
                if (s.verbose_) {
                    s.log_.log("Root fixings leave nothing better than the incumbent.\n");
                }
                return incumbentOptimalResult();
            }
            ++s.root_restart_stats_.before_cuts;
            return restartOnFixings(total_lp_iters);
        }
    }

    // The cut loop, the back-outs and the tree reuse this solver: each solve
    // that runs against the deadline sets its own limit.
    setLpTimeLimit(lp, -1.0);

    // Only while the centre's point, or none, is all there is.
    if (!centre.empty() && incumbent == centre_objective && lp.getStatus() == Status::Optimal &&
        s.timeLeft() > 0.0) {
        runCentralRounding(root_primals);
    }
    return std::nullopt;
}

void MipSolver::SolveRun::separateRoot() {
    // Run cutting planes at root (suppress LP iteration logs — we log per round).
    // Preserve a replay model before any root cuts or incumbent-dependent
    // reduced-cost fixing. Those deductions cannot certify a global cut.
    if (s.reconvergenceCutsActive()) {
        reconvergence_model = s.problem_;
    }
    // Here for the same reason: a fixing that depends on the incumbent makes no
    // column integer in every solution.
    s.implied_integers_.clear();
    if ((s.implied_integer_cuts_ && s.cuts_enabled_) || s.implied_integer_bounds_ ||
        s.implied_integer_branching_) {
        s.implied_integers_ = ImpliedIntegers::byEquations(s.problem_);
        if (s.verbose_) {
            s.log_.log("Implied integers: %d continuous columns\n",
                       static_cast<Int>(s.implied_integers_.size()));
        }
    }
    if (s.implied_integer_branching_) {
        s.branching_rule_.setImpliedIntegers(s.implied_integers_);
    }
    if (s.nodeCutsActive() && s.problem_.hasIntegers()) {
        node_cuts.emplace(withIntegerColumns(s.problem_, s.cutImpliedIntegers()), s.vb_store_,
                          s.row_variable_bounds_, s.cut_family_config_,
                          s.node_tableau_cuts_enabled_, s.cut_strengthening_,
                          Deadline::after(s.timeLeft()));
        total_work += node_cuts->setupWork();
    }
    // Choose serial or parallel tree search.
#ifdef MIPX_HAS_TBB
    use_parallel = (s.num_threads_ > 1);
#endif
    // The tree's LP proofs read a copy of the rows its LPs start from, taken
    // before incumbent-dependent fixings (#789). It is this one, which the root
    // cut loop extends, unless parallel workers hold no root cuts (#807).
    const bool serial_tree = s.num_threads_ <= 1;
    tree_lp_proofs = s.conflictRayShorteningActive() || s.lpConflictProofsActive() ||
                     s.boundConflictLearningActive();
    workers_have_root_cuts = use_parallel && s.parallel_root_cuts_;
    if (s.exact_refinement_mode_ != ExactRefinementMode::Off ||
        (tree_lp_proofs && (serial_tree || workers_have_root_cuts))) {
        root_certificate_problem = s.problem_;
        root_certificate_problem_ptr = &root_certificate_problem;
    }
    if (tree_lp_proofs && use_parallel && !workers_have_root_cuts) {
        model_proof_rows = s.problem_;
    }
    lp.setVerbose(false);
    if (s.cuts_enabled_ && s.problem_.hasIntegers()) {
        pre_cut_primals = root_primals;
        if (root_used_dual || !root_basis.empty()) {
            const Real cutoff = s.root_cutoff_feedback_enabled_ && std::isfinite(incumbent) &&
                                        s.isAcceptableIncumbent(best_solution)
                                    ? heuristic_detail::computeObjective(s.problem_, best_solution)
                                    : kInf;
            const bool propagate_root_cuts = s.root_cut_propagation_enabled_ ||
                                             s.root_cut_inference_enabled_ ||
                                             s.root_inactive_cut_propagation_enabled_;
            if ((propagate_root_cuts || std::isfinite(cutoff)) &&
                s.cut_effort_mode_ != CutEffortMode::Off && s.max_cut_rounds_ > 0) {
                if (root_certificate_problem_ptr == nullptr) {
                    root_certificate_problem = s.problem_;
                    root_certificate_problem_ptr = &root_certificate_problem;
                }
                if (propagate_root_cuts && saved_root_lower.empty()) {
                    saved_root_lower = s.problem_.col_lower;
                    saved_root_upper = s.problem_.col_upper;
                }
            }
            const auto t0 = SolveClock::now();
            auto cut_root = s.runCuttingPlanes(
                lp, total_lp_iters, total_work, root_certificate_problem_ptr, cutoff, incumbent,
                best_solution, solution_pool, slack_cuts, restart_cuts);
            restart_cuts.clear();
            s.lp_stats_.root_cut_lp_seconds =
                std::chrono::duration<double>(SolveClock::now() - t0).count();
            // A failed round is backed out (to the LP the cuts started
            // from, if need be). Without a new optimum the root solution from
            // before the cuts stands.
            if (cut_root) {
                root_bound = cut_root->objective;
                root_primals = std::move(cut_root->primals);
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
        if (metrics.max_row_violation > s.exact_refinement_certificate_tol_) {
            return false;
        }
        if (metrics.max_col_violation > s.exact_refinement_certificate_tol_) {
            return false;
        }
        if (!objectiveMismatchAllowed(metrics, reported_obj, s.exact_refinement_certificate_tol_)) {
            return false;
        }
        if (s.exact_refinement_rational_check_ &&
            (!metrics.rational_supported || !metrics.rational_ok)) {
            return false;
        }
        return true;
    };

    if (s.exact_refinement_mode_ != ExactRefinementMode::Off) {
        const LpProblem& certificate_problem =
            (root_certificate_problem_ptr != nullptr) ? *root_certificate_problem_ptr : s.problem_;
        double eval_work_units = 0.0;
        auto baseline_metrics = evaluateLpCertificate(
            certificate_problem, root_primals, root_bound, s.exact_refinement_rational_check_,
            s.exact_refinement_certificate_tol_, s.exact_refinement_rational_scale_,
            &eval_work_units);
        s.exact_refinement_stats_.max_row_violation_before = baseline_metrics.max_row_violation;
        s.exact_refinement_stats_.max_col_violation_before = baseline_metrics.max_col_violation;
        s.exact_refinement_stats_.objective_mismatch_before = baseline_metrics.objective_mismatch;

        const bool warning_trigger =
            baseline_metrics.max_row_violation > s.exact_refinement_warning_tol_ ||
            baseline_metrics.max_col_violation > s.exact_refinement_warning_tol_ ||
            !objectiveMismatchAllowed(baseline_metrics, root_bound,
                                      s.exact_refinement_warning_tol_) ||
            (s.exact_refinement_rational_check_ &&
             (!baseline_metrics.rational_supported || !baseline_metrics.rational_ok));

        const bool trigger_refinement =
            (s.exact_refinement_mode_ == ExactRefinementMode::On) ||
            (s.exact_refinement_mode_ == ExactRefinementMode::Auto && warning_trigger);
        s.exact_refinement_stats_.triggered = trigger_refinement;

        auto refined_primals = root_primals;
        Real refined_objective = root_bound;
        auto refined_metrics = baseline_metrics;

        if (trigger_refinement) {
            for (Int round = 0; round < s.exact_refinement_max_rounds_; ++round) {
                if (s.timeLeft() <= 0.0) {
                    break;
                }
                ++s.exact_refinement_stats_.rounds;

                iterativePrimalRepair(certificate_problem, refined_primals,
                                      s.exact_refinement_certificate_tol_,
                                      s.exact_refinement_repair_passes_, &eval_work_units);
                s.exact_refinement_stats_.repair_passes += s.exact_refinement_repair_passes_;

                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    s.exact_refinement_rational_check_, s.exact_refinement_certificate_tol_,
                    s.exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }

                // Unlimited: a warm re-solve, usually of no iterations, and a
                // stopped one would leave `lp` non-optimal for the root basis
                // and branching (#240).
                auto refine_result = lp.solve();
                ++s.exact_refinement_stats_.resolve_calls;
                s.exact_refinement_stats_.resolve_iterations += refine_result.iterations;
                s.exact_refinement_stats_.resolve_work_units += refine_result.work_units;
                total_lp_iters += refine_result.iterations;
                total_work += refine_result.work_units;
                if (refine_result.status != Status::Optimal) {
                    break;
                }

                refined_objective = refine_result.objective;
                refined_primals = lp.getPrimalValues();
                refined_metrics = evaluateLpCertificate(
                    certificate_problem, refined_primals, refined_objective,
                    s.exact_refinement_rational_check_, s.exact_refinement_certificate_tol_,
                    s.exact_refinement_rational_scale_, &eval_work_units);
                if (certificatePassed(refined_metrics, refined_objective)) {
                    break;
                }
            }
        }

        if (trigger_refinement &&
            objectiveMismatchAllowed(refined_metrics, refined_objective,
                                     s.exact_refinement_certificate_tol_) &&
            refined_metrics.max_row_violation <=
                baseline_metrics.max_row_violation + s.exact_refinement_certificate_tol_ &&
            refined_metrics.max_col_violation <=
                baseline_metrics.max_col_violation + s.exact_refinement_certificate_tol_) {
            root_primals = refined_primals;
            root_bound = refined_objective;
        }

        s.exact_refinement_stats_.max_row_violation_after = refined_metrics.max_row_violation;
        s.exact_refinement_stats_.max_col_violation_after = refined_metrics.max_col_violation;
        s.exact_refinement_stats_.objective_mismatch_after = refined_metrics.objective_mismatch;
        s.exact_refinement_stats_.rows_evaluated = refined_metrics.rows_evaluated;
        s.exact_refinement_stats_.cols_evaluated = refined_metrics.cols_evaluated;
        s.exact_refinement_stats_.rational_supported = refined_metrics.rational_supported;
        s.exact_refinement_stats_.rational_certificate_passed =
            (!s.exact_refinement_rational_check_) ||
            (refined_metrics.rational_supported && refined_metrics.rational_ok);
        s.exact_refinement_stats_.certificate_passed =
            certificatePassed(refined_metrics, refined_objective);
        s.exact_refinement_stats_.evaluation_work_units = eval_work_units;
        total_work += eval_work_units;

        if (s.verbose_) {
            s.log_.log(
                "Exact refinement: mode=%s triggered=%s rounds=%d resolves=%d "
                "row_violation=%.3e->%.3e col_violation=%.3e->%.3e "
                "obj_mismatch=%.3e->%.3e cert=%s rational=%s\n",
                exactRefinementModeName(s.exact_refinement_mode_),
                trigger_refinement ? "yes" : "no", s.exact_refinement_stats_.rounds,
                s.exact_refinement_stats_.resolve_calls,
                s.exact_refinement_stats_.max_row_violation_before,
                s.exact_refinement_stats_.max_row_violation_after,
                s.exact_refinement_stats_.max_col_violation_before,
                s.exact_refinement_stats_.max_col_violation_after,
                s.exact_refinement_stats_.objective_mismatch_before,
                s.exact_refinement_stats_.objective_mismatch_after,
                s.exact_refinement_stats_.certificate_passed ? "ok" : "warn",
                s.exact_refinement_stats_.rational_certificate_passed ? "ok" : "warn");
        }
    }

    if (s.conflict_bench_stats_) {
        s.conflict_stats_.root_bound_before_tree = s.log_obj_sign_ * root_bound;
    }
}

std::optional<MipResult> MipSolver::SolveRun::searchAtRoot() {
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
    total_work += s.root_lurking_work_;
    HeuristicRuntimeConfig runtime_config = s.makeHeuristicRuntimeConfig();
    root_runtime.emplace(runtime_config);
    if (incumbent < solution_pool.bestObjective() && !best_solution.empty()) {
        solution_pool.submit({best_solution, incumbent}, "pre_root_stage", 0);
    }
    if (takeRestartCutoff()) {
        if ((s.objective_cutoff_ || loaded_jump_point != nullptr) &&
            root_bound >= s.pruneBound(incumbent)) {
            root_runtime->finish();
            return incumbentOptimalResult();
        }
    }

    const bool normalized = normalizeSosFixedZeros(s.problem_, s.problem_.col_lower,
                                                   s.problem_.col_upper, root_primals);
    const Real root_candidate_objective =
        normalized ? heuristic_detail::computeObjective(s.problem_, root_primals) : root_bound;
    const bool root_feasible = !s.problem_.hasNativeSos()
                                   ? s.isFeasibleLp(root_primals) && s.isFeasibleMip(root_primals)
                                   : s.isAcceptableIncumbent(root_primals);
    // A heuristic can have found the root's optimum already, or a point that rounding puts
    // below it. A run below a cutoff can have no point: its caller holds that one.
    if (root_feasible && root_candidate_objective < incumbent) {
        incumbent = root_candidate_objective;
        best_solution = root_primals;
        solution_pool.submit({best_solution, incumbent}, "root_lp", 0);
    }
    if (root_feasible && (!normalized || root_bound >= s.pruneBound(incumbent))) {
        if (s.verbose_) {
            s.log_.log(!s.problem_.hasNativeSos() ? "Root solution is integer feasible!\n"
                                                  : "Root solution is MIP feasible!\n");
        }
        finishGpuSearch();
        root_runtime->finish();
        MipResult result;
        result.status = Status::Optimal;
        result.objective = incumbent;
        result.best_bound = std::min(root_bound, incumbent);
        result.gap = 0.0;
        result.nodes = 1;
        result.lp_iterations = total_lp_iters;
        result.work_units = total_work;
        result.time_seconds = elapsed();
        result.solution = std::move(best_solution);
        applyPostsolve(result);
        restoreProblem();
        return result;
    }

    // Root heuristic runtime.
    Int root_int_inf = 0;
    Int root_int_vars = 0;
    for (Index j = 0; j < s.problem_.num_cols; ++j) {
        if (s.problem_.col_type[j] == VarType::Continuous) {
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
    setLpDeadline(lp, Deadline::after(s.timeLeft()));
    const RootHeuristicContext root_ctx{
        .problem = s.problem_,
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
        s.timeLeft() > 0.0 ? root_runtime->runRootPortfolio(root_ctx, incumbent, best_solution)
                           : RootHeuristicOutcome{};
    const Int root_lp_iters = total_lp_iters;
    s.probe_budget_iterations_ = 0;
    s.countProbeBudgetIterations(root_lp_iters);
    total_lp_iters += root_heur_outcome.lp_iterations;
    total_work += root_heur_outcome.work_units;
    if (s.verbose_) {
        s.log_.log(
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

    s.offerLpPoint(root_primals);
    s.takeGpuPoint();

    // The root sub-MIPs: HiGHS's schedule (#765), the root reduced-cost
    // heuristic and then RENS. With that off, RENS alone is opt-in (#718), on
    // a root the portfolio left without an incumbent.
    const auto finishRootSubMip = [&](const char* name, const MipRootSubMipStats& stats) {
        total_lp_iters += stats.lp_iterations;
        total_work += stats.work_units;
        if (s.verbose_) {
            s.log_.log(
                "%s: ran=%d dive_nodes=%d backtracks=%d sub_mips=%d "
                "stalled=%d sub_mip_nodes=%d plunge_nodes=%d cut_rows=%d fixing_rate=%.3f "
                "incumbents=%d "
                "lp_iters=%d work=%.3f "
                "incumbent=%.10g time=%.2f%s\n",
                name, stats.ran ? 1 : 0, stats.dive_nodes, stats.backtracks, stats.sub_mips,
                stats.sub_mips_stalled, stats.sub_mip_nodes, stats.sub_mip_plunge_nodes,
                stats.cut_rows, stats.fixing_rate, stats.incumbents, stats.lp_iterations,
                stats.work_units, s.log_obj_sign_ * incumbent, elapsed(),
                stats.stopped_at_lp_allowance ? " (LP allowance)" : "");
            if (stats.dive_lps_resolved > 0) {
                s.log_.log("%s: %d dive LPs at the work cap, solved with an LP's defaults.\n", name,
                           stats.dive_lps_resolved);
            }
            if (stats.root_lps_resolved > 0) {
                s.log_.log(
                    "%s: %d sub-MIP root LPs at the work cap, solved with an LP's defaults.\n",
                    name, stats.root_lps_resolved);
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
        return s.timeLeft() > 0.0 && s.lpIterationsLeft(total_lp_iters) > 0.0 &&
               (s.root_submip_level_ == 0 || s.root_submip_history_.nodes < s.node_limit_) &&
               (incumbent == kInf ||
                s.root_submip_history_.lp_iterations < s.rootSubMipLpAllowance(total_lp_iters));
    };
    // Reduced-cost fixing: load engine and apply global fixings at root. These
    // and cutoff probing's hold for every solution better than the incumbent,
    // so a domain they empty proves the incumbent optimal.
    s.rc_fixer_.load(s.problem_);
    s.rc_fixer_.setImpliedIntegers(s.boundImpliedIntegers());
    Real fixing_cutoff = kInf;
    const auto fixByReducedCosts = [&]() -> bool {
        if (s.withinObjectiveStep(root_bound, incumbent)) {
            return false;
        }
        const Real cutoff = s.objectivePropagationCutoff(incumbent);
        fixing_cutoff = std::min(fixing_cutoff, cutoff);
        std::vector<Index> rc_tightened;
        // root_reduced_costs is the snapshot taken with root_basis, not a fresh
        // lp.getReducedCosts(): the heuristic portfolio above may have left the
        // solver's cached duals belonging to one of its subproblems.
        if (!s.rc_fixer_.applyGlobalFixing(root_reduced_costs, root_primals, root_bound, cutoff,
                                           s.problem_.col_lower, s.problem_.col_upper,
                                           rc_tightened)) {
            return false;
        }
        for (Index j : rc_tightened) {
            lp.setColBounds(j, s.problem_.col_lower[j], s.problem_.col_upper[j]);
        }
        if (s.verbose_ && !rc_tightened.empty()) {
            s.log_.log("Root RC fixing: %d global tightenings, %d fixings\n",
                       s.rc_fixer_.stats().root_global_tightenings,
                       s.rc_fixer_.stats().root_global_fixings);
        }
        return true;
    };
    bool incumbent_optimal = false;
    Int probing_passes_logged = 0;
    const auto fixUnderIncumbent = [&] {
        if (incumbent == kInf || !root_reduced_costs_valid) {
            return;
        }
        if (saved_root_lower.empty()) {
            saved_root_lower = s.problem_.col_lower;
            saved_root_upper = s.problem_.col_upper;
        }
        // From before the first pass, which the reasons must not rest on.
        if (s.root_fixings_.lower.empty() &&
            (s.bound_reasons_enabled_ || tree_lp_proofs || s.reconvergenceCutsActive())) {
            s.root_fixings_.lower = s.problem_.col_lower;
            s.root_fixings_.upper = s.problem_.col_upper;
        }
        incumbent_optimal = !fixByReducedCosts();
        // Cutoff probing (#763), while a pass tightens the root LP.
        for (Int pass = 0; s.cutoff_probing_enabled_ && !incumbent_optimal && s.timeLeft() > 0.0 &&
                           pass < kMaxCutoffProbingPasses;
             ++pass) {
            const Int iterations_before = s.cutoff_probing_stats_.lp_iterations;
            const auto outcome = s.runRootCutoffProbing(
                lp, incumbent, {root_bound, root_primals, root_basis, root_reduced_costs},
                total_work);
            total_lp_iters += s.cutoff_probing_stats_.lp_iterations - iterations_before;
            incumbent_optimal = outcome == CutoffProbingOutcome::IncumbentOptimal;
            if (outcome != CutoffProbingOutcome::Refreshed) {
                break;
            }
            root_resolved = true;
            incumbent_optimal = !fixByReducedCosts();
            s.cutoff_probing_stats_.incumbent_optimal = incumbent_optimal;
        }
        if (s.verbose_ && s.cutoff_probing_stats_.passes > probing_passes_logged) {
            const auto& stats = s.cutoff_probing_stats_;
            s.log_.log(
                "Cutoff probing: passes=%d probed=%d infeasible=%d/%d tightened=%d fixed=%d "
                "implications=%d bound=%.6f->%.6f lp_iters=%d %.3fs work=%llu%s%s%s\n",
                stats.passes, stats.probing.variables_probed, stats.probing.infeasible_up,
                stats.probing.infeasible_down, stats.columns_tightened, stats.probing.columns_fixed,
                stats.probing.implications, s.log_obj_sign_ * stats.bound_before,
                s.log_obj_sign_ * stats.bound_after, stats.lp_iterations, stats.time_seconds,
                static_cast<unsigned long long>(stats.probing.work),
                stats.probing.stopped_at_work_limit ? " (limit)" : "",
                stats.incumbent_optimal ? " incumbent optimal" : "",
                probing_passes_logged > 0 ? " (with the passes before the sub-MIPs)" : "");
            probing_passes_logged = stats.passes;
        }
    };
    const auto fixingsOptimalResult = [&] {
        if (s.verbose_) {
            s.log_.log("Root fixings leave nothing better than the incumbent.\n");
        }
        root_runtime->finish();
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
    if (s.root_fixing_after_heuristics_ && root_int_inf > 0 && incumbent < kInf) {
        restoreRootBasis();
        lp.setVerbose(false);
        const Int passes_before = s.cutoff_probing_stats_.passes;
        fixUnderIncumbent();
        s.cutoff_probing_stats_.passes_before_sub_mips =
            s.cutoff_probing_stats_.passes - passes_before;
        if (incumbent_optimal) {
            return fixingsOptimalResult();
        }
    }

    if (root_submips && root_int_inf > 0 && rootSubMipAllowed()) {
        s.work_before_submip_ = s.searchWork(total_work);
        s.runRootReducedCostSubMip(lp, root_bound, total_lp_iters, solution_pool, incumbent,
                                   best_solution);
        finishRootSubMip("Root reduced-cost sub-MIP", s.root_reduced_cost_stats_);
    }
    if (root_int_inf > 0 &&
        (s.root_submips_enabled_
             ? root_submips && rootSubMipAllowed()
             : s.submip_rens_enabled_ && incumbent == kInf && s.timeLeft() > 0.0)) {
        s.work_before_submip_ = s.searchWork(total_work);
        s.runRootSubMipRens(lp, root_primals, root_lp_iters, total_lp_iters, solution_pool,
                            incumbent, best_solution);
        finishRootSubMip("Sub-MIP RENS", s.submip_rens_stats_);
    }
    basis_dirty = basis_dirty || s.submip_rens_stats_.ran;
    restoreRootBasis();

    // Suppress LP iteration logs during tree search.
    lp.setVerbose(false);

    s.takeGpuPoint();
    fixUnderIncumbent();
    if (incumbent_optimal) {
        return fixingsOptimalResult();
    }

    // Root restart (#764): presolve finds more on the model the fixings left.
    if (s.wantRootRestart(incumbent, root_bound, did_presolve)) {
        root_runtime->finish();
        return restartOnFixings(root_lp_iters);
    }

    // Objective integrality (#261) on the problem the tree searches: after
    // presolve, with the root's global fixings, which hold for every solution
    // better than the incumbent and so for every one the tree can still find.
    // The one found before the root's work still holds where this finds none,
    // e.g. because a fixing left a continuous column a fractional bound.
    s.updateObjectiveLattice();
    if (s.verbose_ && s.objective_integrality_enabled_ && !s.objective_lattice_.detected()) {
        s.log_.log("Objective not integral\n");
    }

    // The tree's reasons must not take a fixing above for a bound of the model:
    // a clause that rests on one holds under this cutoff only (#930).
    if (s.root_fixings_.lower == s.problem_.col_lower &&
        s.root_fixings_.upper == s.problem_.col_upper) {
        s.root_fixings_ = {};
    }
    // The lattice can have changed since those fixings, so theirs counts too.
    s.root_fixings_.cutoff = std::min(fixing_cutoff, s.objectivePropagationCutoff(incumbent));

    // Objective propagation works on the root domain as the tree sees it,
    // global reduced-cost fixings included. The global cutoff bounds are
    // first computed by the first node that sees an incumbent.
    if (s.objectivePropagationActive()) {
        s.objective_propagator_.load(s.problem_);
        s.objective_cutoff_bounds_.load(
            s.problem_, &s.objective_propagator_,
            s.implication_graph_.numImplications() > 0 ? &s.implication_graph_ : nullptr,
            s.cliquePropagationActive() ? &s.clique_table_ : nullptr);
    }
    s.findCliqueSeeds();
    return std::nullopt;
}

void MipSolver::SolveRun::searchTree() {
    // Branch-and-bound.
    if (s.verbose_) {
        s.log_.log("\n%10s  %8s  %6s  %6s  %14s  %14s  %7s  %5s\n", "Nodes", "Active", "LPit/n",
                   "IntInf", "BestBound", "BestSolution", "Gap", "Time");
    }

    NodePolicy initial_policy = NodePolicy::BestFirst;
    if (s.search_profile_ == SearchProfile::Aggressive) {
        initial_policy = NodePolicy::BestEstimate;
    }
    queue.emplace(initial_policy, s.compact_node_queue_);

    // Create root children.
    BnbNode root_node;
    root_node.id = 0;
    root_node.depth = 0;
    root_node.lp_bound = root_bound;
    root_node.estimate = root_bound;
    if (!use_parallel || s.parallel_root_cuts_ || lp.numRows() == s.problem_.num_rows) {
        root_node.basis = StoredBasis(root_basis);
        root_node.basis_rows = lp.numRows();
    }  // Else the workers hold no root cuts, and a basis over them fits none.

    BranchSelectionTrace root_trace{BranchDecisionReason::GeneralDisjunction};
    Index root_trace_column = -1;
    bool root_branched = false;
    if (const auto split = selectNativeSosSplit(s.problem_, root_primals)) {
        for (auto& child :
             createSosChildren(std::move(root_node), split->left_excluded, split->right_excluded,
                               s.problem_.col_lower, s.problem_.col_upper)) {
            queue->push(std::move(child));
            root_branched = true;
        }
    } else {
        std::lock_guard<std::mutex> lock(s.branching_mutex_);
        const ScopedObjectiveCutoff probe_cutoff(lp,
                                                 s.lp_objective_cutoff_enabled_ && incumbent < kInf
                                                     ? std::optional<Real>(s.pruneBound(incumbent))
                                                     : std::nullopt);
        const auto selection = s.branching_rule_.selectWithBranchTrace(
            lp, s.problem_, root_primals, s.problem_.col_lower, s.problem_.col_upper, root_bound,
            true, s.branching_stats_, {},
            {.dual_degeneracy = !use_parallel && s.branch_dual_degeneracy_enabled_
                                    ? &s.branch_dual_degeneracy_stats_
                                    : nullptr},
            s.wantSerialBranchScores() ? &root_trace : nullptr);
        const Index branch_var = selection.variable;
        if (branch_var >= 0) {
            root_branched = true;
            root_trace_column = branch_var;
            s.branching_stats_.root_branch_variable = branch_var;
            s.lp_stats_.implied_integer_branchings +=
                s.problem_.col_type[branch_var] == VarType::Continuous;
            auto [left, right] =
                createChildren(std::move(root_node), branch_var, root_primals[branch_var]);
            left.lp_bound = right.lp_bound = root_bound;
            if (!tree_lp_proofs) {  // As processNode: those learn from a closed side.
                for (auto* child : {&left, &right}) {
                    const Real closed = selection.closedBound(branch_var, child == &right);
                    s.lp_stats_.probe_closed_children += closed > -kInf;
                    child->lp_bound = std::max(child->lp_bound, closed);
                }
            }
            left.estimate = right.estimate =
                pseudocostNodeEstimate(s.branching_rule_, s.problem_, root_primals, root_bound);
            queue->push(std::move(left));
            queue->push(std::move(right));
        } else if (s.problem_.hasNativeSos() || root_resolved) {
            // The root point failed the incumbent gate beyond integrality and SOS support,
            // or cutoff probing's re-solve reached an integral point no gate has seen.
            // Let the tree's usual integral-node repair and branching handle it.
            queue->push(std::move(root_node));
        }
    }
    if (root_branched) {
        s.emitSerialBranch(0, root_trace_column, root_trace,
                           did_presolve ? std::span<const Index>(presolver.colMapping())
                                        : std::span<const Index>{});
    }

    nodes_explored = 1;  // root counts

    if (use_parallel) {
        const LpProblem* proof_rows = nullptr;
        if (tree_lp_proofs) {
            proof_rows = workers_have_root_cuts ? root_certificate_problem_ptr : &*model_proof_rows;
        }
        s.solveParallel(
            lp, *queue, nodes_explored, total_lp_iters, total_work, *root_runtime, solution_pool,
            incumbent, best_solution, root_bound, [this] { return elapsed(); }, proof_rows);
    } else {
        if (s.conflict_bench_stats_ && !queue->empty()) {
            s.conflict_stats_.bound_conflict_learning_in_tree = s.boundConflictLearningActive();
            s.conflict_stats_.reconvergence_cuts_in_tree = reconvergence_model.has_value();
        }
        std::span<const Index> history_col_mapping;
        const bool inference_coverage =
            s.inference_branch_coverage_enabled_ || s.inference_branch_score_enabled_;
        const bool collect_cutoffs = s.branch_cutoff_stats_enabled_ ||
                                     s.branch_cutoff_score_mode_ != BranchCutoffScoreMode::Off;
        const bool collect_subtrees = allow_subtree_history && s.branch_subtree_history_enabled_ &&
                                      !queue->empty() && !s.restarts_enabled_ &&
                                      s.search_profile_ != SearchProfile::Aggressive &&
                                      s.conflict_restart_threshold_ == 0;
        if ((s.directional_inference_enabled_ || inference_coverage || collect_cutoffs ||
             collect_subtrees || s.serial_branch_observer_) &&
            did_presolve) {
            history_col_mapping = presolver.colMapping();
        }
        if (s.directional_inference_enabled_ && did_presolve) {
            s.branch_inference_stats_.resize(original_problem.num_cols);
        }
        std::vector<MipBranchInferenceStats> inference_history;
        const Index history_columns =
            did_presolve ? original_problem.num_cols : s.problem_.num_cols;
        if (collect_subtrees) {
            s.branch_subtree_history_.resize(history_columns);
        }
        if (inference_coverage) {
            inference_history.resize(history_columns);
            if (ran_root_lookahead) {
                for (const auto& sample : s.root_lp_lookahead_stats_.samples) {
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
            s.branch_cutoff_stats_.resize(history_columns);
        }
        s.solveSerial(
            lp, *queue, nodes_explored, total_lp_iters, total_work, solution_pool, incumbent,
            best_solution, root_bound, [this] { return elapsed(); }, history_col_mapping,
            inference_history, tree_lp_proofs ? root_certificate_problem_ptr : nullptr,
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

    root_runtime->finish();
}

MipResult MipSolver::SolveRun::finish() {
    MipResult result;
    result.lp_iterations = total_lp_iters;
    result.work_units = total_work;
    result.nodes = nodes_explored;
    result.time_seconds = elapsed();

    // A node dropped for want of an LP verdict is unexplored, not pruned: its
    // bound holds the result's bound down, and an empty queue no longer
    // proves the search complete (#283). One the final incumbent would have
    // pruned by bound anyway leaves the search complete.
    const Real dropped_bound = s.lp_stats_.dropped_node_bound;
    const bool dropped_open = dropped_bound < kInf && dropped_bound < s.pruneBound(incumbent);
    if (dropped_open && s.verbose_) {
        const std::string line = droppedNodesLine(
            s.lp_stats_.nodes_dropped_no_verdict, s.lp_stats_.nodes_dropped_time_limit,
            dropped_bound,
            s.reportedBound(std::min(dropped_bound, queue->empty() ? kInf : queue->bestBound()),
                            incumbent),
            s.log_obj_sign_);
        s.log_.log("%s", line.c_str());
        s.log_.log("%s", nodeDropReasonsLine(s.lp_stats_.node_drops).c_str());
    }
    // An open queue means a limit stopped the tree, or its gap test, which
    // can leave out dropped nodes: with some dropped, the gap may still be open
    // and no limit reached, which is no limit's status. A node the deadline
    // stopped is the time limit's, even when it was the last (#351).
    const bool node_limit_hit = nodes_explored + s.root_submip_history_.nodes >= s.node_limit_ ||
                                s.search_stats_.stall_limit_reached ||
                                s.search_stats_.lp_iteration_limit_reached;
    const bool limit_hit = (!queue->empty() && (!dropped_open || node_limit_hit ||
                                                result.time_seconds >= s.time_limit_)) ||
                           (dropped_open && s.lp_stats_.nodes_dropped_time_limit > 0);
    const Status limit_status = node_limit_hit ? Status::NodeLimit : Status::TimeLimit;
    if (incumbent < kInf) {
        result.objective = incumbent;
        result.solution = std::move(best_solution);
        Real final_bound = queue->empty() ? incumbent : queue->bestBound();
        if (dropped_open) {
            final_bound = std::min(final_bound, dropped_bound);
        }
        // The incumbent prunes all that is left, which a limit can stop the
        // search from doing itself: it is optimal, whatever the gap tolerance.
        const bool complete = final_bound >= s.pruneBound(incumbent);
        result.best_bound = complete ? incumbent : s.reportedBound(final_bound, incumbent);
        result.gap = s.computeGap(incumbent, result.best_bound);
        result.gap_limit_reached = !complete && result.gap < s.gap_tol_;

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
        result.best_bound = queue->empty() ? kInf : queue->bestBound();
        if (dropped_open) {
            result.best_bound = std::min(result.best_bound, dropped_bound);
        }
        result.best_bound = s.reportedBound(result.best_bound, incumbent);
    }

    applyPostsolve(result);
    restoreProblem();

    // Reduced-cost fixing statistics, by phase. The root/global counters live
    // on the engine (root work is single-threaded); the tree/local counters and
    // the re-propagation trigger count were merged in from the node workers.
    {
        const RcFixingStats& root_rc_stats = s.rc_fixer_.stats();
        std::lock_guard<std::mutex> rc_lock(s.rc_fixing_stats_mutex_);
        s.rc_fixing_stats_.root_global_fixings = root_rc_stats.root_global_fixings;
        s.rc_fixing_stats_.root_global_tightenings = root_rc_stats.root_global_tightenings;
    }

    if (s.verbose_ && (s.pre_lp_propagation_enabled_ || s.pre_lp_propagation_bounds_enabled_)) {
        s.log_.log("Pre-LP propagation: calls=%d pruned=%d fixings=%d\n",
                   s.lp_stats_.pre_lp_propagation_calls, s.lp_stats_.pre_lp_propagation_pruned,
                   s.lp_stats_.pre_lp_propagation_fixings);
        s.log_.log("Tree node LPs: first=%d\n", s.lp_stats_.warm_starts + s.lp_stats_.cold_starts);
    }
    if (s.verbose_) {
        s.log_.log(
            "LP cutoff: enabled=%s node_lp_it=%d node_lps_cut_off=%d probe_lp_it=%d "
            "probes_cut_off=%d closed_children=%d\n",
            s.lp_objective_cutoff_enabled_ ? "on" : "off", s.lp_stats_.node_lp_iterations,
            s.lp_stats_.node_lp_cutoffs, s.branching_stats_.strong_branch_probe_iters,
            s.branching_stats_.strong_branch_cutoffs, s.lp_stats_.probe_closed_children);
    }
    if (s.verbose_ && s.tighten_refuted_sides_) {
        s.log_.log("Refuted sides: propagation=%d infeasible_lp=%d cutoff=%d\n",
                   s.lp_stats_.sides_refuted_by_propagation, s.lp_stats_.sides_refuted_by_lp,
                   s.lp_stats_.sides_refuted_by_cutoff);
    }
    if (s.verbose_ && s.implied_integer_branching_) {
        s.log_.log("Implied integer branchings: %d\n", s.lp_stats_.implied_integer_branchings);
    }
    if (const auto cliques = s.getCliqueStats(); s.verbose_ && cliques.num_cliques > 0) {
        s.log_.log(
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
    if (s.verbose_ && s.inherit_bounds_) {
        s.log_.log("Inherited bounds: nodes=%d columns=%lld\n", s.lp_stats_.inherited_bound_nodes,
                   static_cast<long long>(s.lp_stats_.inherited_bound_columns));
    }
    if (s.verbose_ && propagate_native_sos2) {
        const auto& stats = s.lp_stats_.tree_sos2_propagation;
        s.log_.log("Tree SOS2 propagation: fixings=%llu prunes=%d\n",
                   static_cast<unsigned long long>(stats.fixings), stats.prunes);
    }
    s.symmetry_stats_.orbital_fixing_nodes =
        s.orbital_fixing_nodes_.load(std::memory_order_relaxed);
    s.symmetry_stats_.orbital_fixing_columns =
        s.orbital_fixing_columns_.load(std::memory_order_relaxed);
    s.symmetry_stats_.orbital_fixing_cutoffs =
        s.orbital_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (s.verbose_ && !s.orbital_fixing_.empty()) {
        s.log_.log("Orbital fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                   static_cast<long long>(s.symmetry_stats_.orbital_fixing_nodes),
                   static_cast<long long>(s.symmetry_stats_.orbital_fixing_columns),
                   static_cast<long long>(s.symmetry_stats_.orbital_fixing_cutoffs));
    }
    s.symmetry_stats_.orbitopal_fixing_nodes =
        s.orbitopal_fixing_nodes_.load(std::memory_order_relaxed);
    s.symmetry_stats_.orbitopal_fixing_columns =
        s.orbitopal_fixing_columns_.load(std::memory_order_relaxed);
    s.symmetry_stats_.orbitopal_fixing_cutoffs =
        s.orbitopal_fixing_cutoffs_.load(std::memory_order_relaxed);
    if (s.verbose_ && !s.orbitopal_fixing_.empty()) {
        s.log_.log("Orbitopal fixing: nodes=%lld columns=%lld cutoffs=%lld\n",
                   static_cast<long long>(s.symmetry_stats_.orbitopal_fixing_nodes),
                   static_cast<long long>(s.symmetry_stats_.orbitopal_fixing_columns),
                   static_cast<long long>(s.symmetry_stats_.orbitopal_fixing_cutoffs));
    }

    if (s.verbose_ && s.objective_propagator_.loaded()) {
        const ObjPropStats obj_stats = s.getObjPropStats();
        s.log_.log(
            "Objective propagation: node_tightenings=%d node_infeasible=%d "
            "repropagations=%d global_tightenings=%d\n",
            obj_stats.node_tightenings, obj_stats.node_infeasible, obj_stats.repropagations,
            obj_stats.global_tightenings);
    }

    if (s.verbose_) {
        if (s.branching_stats_.selections > 0) {
            const double avg_probe_iters =
                s.branching_stats_.strong_branch_probes > 0
                    ? static_cast<double>(s.branching_stats_.strong_branch_probe_iters) /
                          static_cast<double>(s.branching_stats_.strong_branch_probes)
                    : 0.0;
            const double avg_probe_work =
                s.branching_stats_.strong_branch_probes > 0
                    ? s.branching_stats_.strong_branch_probe_work_units /
                          static_cast<double>(s.branching_stats_.strong_branch_probes)
                    : 0.0;
            const double pseudocost_hit_rate =
                s.branching_stats_.pseudocost_uses > 0
                    ? 100.0 * static_cast<double>(s.branching_stats_.pseudocost_hits) /
                          static_cast<double>(s.branching_stats_.pseudocost_uses)
                    : 0.0;
            s.log_.log(
                "Branching: strong_calls=%d probes=%d avg_probe_lp_it=%.1f "
                "avg_probe_work=%.2f pseudocost_uses=%d hit_rate=%.1f%% "
                "pc_updates_strong=%d pc_updates_tree=%d pc_tree_skipped=%d "
                "planned_probes=%d\n",
                s.branching_stats_.strong_branch_calls, s.branching_stats_.strong_branch_probes,
                avg_probe_iters, avg_probe_work, s.branching_stats_.pseudocost_uses,
                pseudocost_hit_rate, s.branching_stats_.pseudocost_updates_strong,
                s.branching_stats_.pseudocost_updates_tree,
                s.branching_stats_.pseudocost_tree_skipped,
                s.branching_stats_.strong_branch_planned_probes);
            s.log_.log(
                "Strong branching: probe_lp_it=%d probe_refactors=%d kept_starts=%d "
                "over_budget=%d seconds=%.3f\n",
                s.branching_stats_.strong_branch_probe_iters,
                s.branching_stats_.strong_branch_refactors,
                s.branching_stats_.strong_branch_kept_starts,
                s.branching_stats_.strong_branch_over_budget,
                s.branching_stats_.strong_branch_seconds);
            if (s.branching_rule_.strongBranchLpBudgetEnabled()) {
                s.log_.log(
                    "Strong branching budget: search_lp_it=%lld probe_lp_it=%lld budget=%lld\n",
                    static_cast<long long>(s.branching_rule_.spentSearchIterations()),
                    static_cast<long long>(s.branching_rule_.spentProbeIterations()),
                    static_cast<long long>(s.branching_rule_.strongBranchLpBudget()));
            }
        }
        if (s.cut_stats_.root_rounds > 0 || s.cut_stats_.tree_rounds > 0) {
            s.log_.log(
                "Cuts: root_rounds=%d root_added=%d tree_nodes=%d "
                "tree_skipped=%d tree_rounds=%d tree_local=%d tree_global=%d "
                "tree_purged=%d tree_revived=%d tree_lp_delta=%.3e\n",
                s.cut_stats_.root_rounds, s.cut_stats_.root_cuts_added,
                s.cut_stats_.tree_nodes_with_cuts, s.cut_stats_.tree_nodes_skipped,
                s.cut_stats_.tree_rounds, s.cut_stats_.tree_cuts_local,
                s.cut_stats_.tree_cuts_global, s.cut_stats_.tree_cuts_purged,
                s.cut_stats_.tree_cuts_revived, s.cut_stats_.tree_lp_delta);
        }
        if (s.cut_stats_.tree_cut_pool_proposed > 0) {
            s.log_.log("Tree cut pool: %d proposed, %d admitted, %d rows synced\n",
                       s.cut_stats_.tree_cut_pool_proposed, s.cut_stats_.tree_cut_pool_admitted,
                       s.cut_stats_.tree_cut_pool_rows_synced);
        }
        if (s.root_cut_cost_perturbation_) {
            s.log_.log("Root cut re-solves with perturbed costs: %d\n",
                       s.cut_stats_.root_solves_perturbed);
        }
        if (s.root_cut_stall_cost_perturbation_) {
            s.log_.log("Root cut re-solves with costs perturbed after a stall: %d\n",
                       s.cut_stats_.root_solves_stall_perturbed);
        }
        if (s.cut_stats_.root_cuts_removed > 0) {
            s.log_.log("Slack root cuts: %d removed, %d put back in the tree\n",
                       s.cut_stats_.root_cuts_removed, s.cut_stats_.tree_cuts_put_back);
        }
        if (node_cuts && s.cut_stats_.node_cut_calls > 0) {
            s.log_.log(
                "Node cuts: %d separations, %d pooled, %d added, work %.0f against %.0f of LPs%s; "
                "rows: %d removed, %d added again for a basis, %d as violated\n",
                s.cut_stats_.node_cut_calls, s.cut_stats_.node_cuts_pooled,
                s.cut_stats_.node_cuts_added, node_cuts->separationWork(), node_cuts->lpWork(),
                s.cut_stats_.node_cut_row_limit_reached ? " (row limit reached)" : "",
                s.cut_stats_.tree_rows_removed, s.cut_stats_.tree_rows_restored,
                s.cut_stats_.tree_rows_violated_again);
        }
        if (s.propagation_scheduler_enabled_) {
            logPropagationSchedule(s.log_, "root", s.cut_stats_.root_propagation_schedule);
            logPropagationSchedule(s.log_, "tree", s.cut_stats_.tree_propagation_schedule);
        }
        if (s.tree_cut_propagation_enabled_) {
            const auto& work = s.cut_stats_.tree_cut_propagation;
            s.log_.log(
                "Tree cut propagation: row_visits=%llu clique_visits=%llu "
                "implication_visits=%llu tightenings=%llu resolves=%d backouts=%d "
                "budget_exhaustions=%d\n",
                static_cast<unsigned long long>(work.rows.visits),
                static_cast<unsigned long long>(work.cliques.visits),
                static_cast<unsigned long long>(work.implications.visits),
                static_cast<unsigned long long>(work.rows.tightenings + work.cliques.tightenings +
                                                work.implications.tightenings),
                s.cut_stats_.tree_cut_propagation_resolves,
                s.cut_stats_.tree_cut_propagation_backouts,
                s.cut_stats_.tree_cut_propagation_budget_exhaustions);
        }
        if (s.conflict_stats_.learned > 0 || s.conflict_stats_.reused > 0) {
            s.log_.log(
                "Conflicts: learned=%d reused=%d pruned=%d purged=%d "
                "min_literals=%d src_lp=%d src_bound=%d branch_overrides=%d literals=%lld "
                "tightenings=%d clause_pc_updates=%d\n",
                s.conflict_stats_.learned, s.conflict_stats_.reused, s.conflict_stats_.pruned,
                s.conflict_stats_.purged, s.conflict_stats_.minimized_literals,
                s.conflict_stats_.lp_infeasible_conflicts,
                s.conflict_stats_.bound_infeasible_conflicts,
                s.conflict_stats_.branch_score_overrides,
                static_cast<long long>(s.conflict_stats_.learned_literals),
                s.conflict_stats_.bound_conflict_tightenings,
                s.conflict_stats_.clause_pseudocost_updates);
            s.log_.log("Conflict pool: held=%d late_uses=%lld late_used=%d\n",
                       static_cast<Int>(s.conflict_pool_.size()),
                       static_cast<long long>(s.conflict_stats_.late_uses),
                       s.conflict_stats_.late_used);
        }
        if (s.conflict_ray_shortening_enabled_) {
            s.log_.log(
                "Conflict rays: active=%s qualified=%d shortened=%d literals_dropped=%d "
                "reused=%d path_literals=%lld tightenings=%d scoped=%d resolved=%d "
                "after_fixing=%d after_fixing_qualified=%d explained=%d\n",
                s.conflictRayShorteningActive() ? "yes" : "no", s.conflict_stats_.ray_qualified,
                s.conflict_stats_.ray_shortened, s.conflict_stats_.ray_literals_dropped,
                s.conflict_stats_.ray_reused,
                static_cast<long long>(s.conflict_stats_.ray_path_literals),
                s.conflict_stats_.ray_tightenings, s.conflict_stats_.ray_scoped,
                s.conflict_stats_.ray_resolved, s.conflict_stats_.ray_after_fixing,
                s.conflict_stats_.ray_after_fixing_qualified, s.conflict_stats_.ray_explained);
        }
        if (s.conflict_ray_shortening_enabled_ || s.bound_conflict_learning_enabled_) {
            s.log_.log(
                "Conflict reasons: rc_bounds_deferred=%d rc_bounds_explained=%d "
                "rc_bounds_unexplained=%d\n",
                s.conflict_stats_.rc_bounds_deferred, s.conflict_stats_.rc_bounds_explained,
                s.conflict_stats_.rc_bounds_unexplained);
        }
        if (s.path_watches_) {
            s.log_.log("Conflict watches: candidates=%llu body_scans=%llu literal_checks=%llu\n",
                       static_cast<unsigned long long>(s.conflict_stats_.watch_candidates),
                       static_cast<unsigned long long>(s.conflict_stats_.watch_body_scans),
                       static_cast<unsigned long long>(s.conflict_stats_.watch_literal_checks));
        }
        if (s.bound_conflict_learning_enabled_) {
            s.log_.log(
                "Bound conflicts: active=%s learned=%d subsumed=%d tightenings=%d cutoffs=%d "
                "literals=%lld path_literals=%lld fallbacks=%d\n",
                s.boundConflictLearningActive() ? "yes" : "no",
                s.conflict_stats_.bound_conflicts_learned,
                s.conflict_stats_.bound_conflict_subsumed,
                s.conflict_stats_.bound_conflict_tightenings,
                s.conflict_stats_.bound_conflict_cutoffs,
                static_cast<long long>(s.conflict_stats_.bound_conflict_literals),
                static_cast<long long>(s.conflict_stats_.bound_conflict_path_literals),
                s.conflict_stats_.bound_conflict_fallbacks);
        }
        if (s.conflict_replay_enabled_) {
            const auto& replays = s.conflict_stats_.replays;
            s.log_.log(
                "Conflict replays: tried=%d learned=%d literals=%lld path_literals=%lld "
                "not_repeated=%d limited=%d row_visits=%llu clause_literals=%llu\n",
                replays.tried, replays.learned, static_cast<long long>(replays.literals),
                static_cast<long long>(replays.path_literals), replays.not_repeated,
                replays.limited, static_cast<unsigned long long>(replays.row_visits),
                static_cast<unsigned long long>(replays.clause_literals));
        }
        if (s.node_propagation_loop_enabled_) {
            const auto& loops = s.conflict_stats_.node_loops;
            s.log_.log(
                "Node propagation loops: nodes=%d second_passes=%d failed=%d learned=%d limited=%d "
                "clause_tightenings=%lld row_visits=%llu clause_literals=%llu\n",
                loops.nodes, loops.second_passes, loops.failed, loops.learned, loops.limited,
                static_cast<long long>(loops.clause_tightenings),
                static_cast<unsigned long long>(loops.row_visits),
                static_cast<unsigned long long>(loops.clause_literals));
        }
        if (s.conflict_lp_proofs_enabled_) {
            const auto& bound = s.conflict_stats_.lp_bound_proofs;
            const auto& ray = s.conflict_stats_.lp_ray_proofs;
            s.log_.log(
                "Conflict LP proofs: active=%s cutoff=%d combined=%d bound_tried=%d "
                "bound_skipped=%d bound_work=%.1f ray_tried=%d ray_skipped=%d ray_work=%.1f "
                "node_work=%.1f\n",
                s.lpConflictProofsActive() ? "yes" : "no",
                s.conflict_stats_.lp_cutoff_proofs_learned,
                s.conflict_stats_.lp_combined_proofs_learned, bound.tried, bound.skipped,
                bound.work, ray.tried, ray.skipped, ray.work,
                s.conflict_stats_.lp_proof_node_lp_work);
        }
        if (s.reconvergence_cuts_enabled_) {
            s.log_.log("Reconvergence cuts: added=%d\n",
                       s.conflict_stats_.reconvergence_cuts_added);
        }
        if (s.search_stats_.incumbent_dives > 0) {
            s.log_.log("Incumbent dive: dives=%d nodes=%d backtracks=%d\n",
                       s.search_stats_.incumbent_dives, s.search_stats_.incumbent_dive_nodes,
                       s.search_stats_.incumbent_dive_backtracks);
        }
        if (s.search_stats_.best_bound_picks > 0) {
            s.log_.log("Best-bound picks: %d\n", s.search_stats_.best_bound_picks);
        }
        if (s.search_stats_.plunge_nodes > 0 || s.search_stats_.plunge_backtracks_bound > 0) {
            s.log_.log(
                "Plunge: nodes=%d bt_infeasible=%d bt_depth=%d bt_bound=%d "
                "rounding_calls=%d rounding_improvements=%d\n",
                s.search_stats_.plunge_nodes, s.search_stats_.plunge_backtracks_infeasible,
                s.search_stats_.plunge_backtracks_depth, s.search_stats_.plunge_backtracks_bound,
                s.search_stats_.plunge_rounding_calls,
                s.search_stats_.plunge_rounding_improvements);
        }
        if (s.search_stats_.policy_switches > 0 || s.search_stats_.restarts > 0 ||
            s.search_stats_.sibling_cache_hits > 0) {
            s.log_.log(
                "Search: profile=%s switches=%d restarts=%d dropped=%d "
                "sibling_hits=%d sibling_misses=%d strong_budget_updates=%d\n",
                searchProfileName(s.search_profile_), s.search_stats_.policy_switches,
                s.search_stats_.restarts, s.search_stats_.restart_nodes_dropped,
                s.search_stats_.sibling_cache_hits, s.search_stats_.sibling_cache_misses,
                s.search_stats_.strong_budget_updates);
        }
        if (s.search_stats_.conflict_restarts > 0) {
            s.log_.log("Conflict restarts: count=%d threshold=%d last_activity=%.6g\n",
                       s.search_stats_.conflict_restarts, s.conflict_restart_threshold_,
                       s.search_stats_.last_conflict_restart_activity);
        }
        if (s.incumbent_guided_restarts_enabled_) {
            s.log_.log(
                "Incumbent-guided restarts: selections=%d promotions=%d no_incumbent=%d "
                "no_match=%d\n",
                s.search_stats_.incumbent_restart_selections,
                s.search_stats_.incumbent_restart_promotions,
                s.search_stats_.incumbent_restart_no_incumbent,
                s.search_stats_.incumbent_restart_no_match);
        }
        if (s.restart_branch_diversification_enabled_) {
            s.log_.log(
                "Restart branching: eligible=%d changes=%d last_phase=%d first_phase=%d "
                "node=%d baseline=%d selected=%d\n",
                s.search_stats_.restart_branch_eligible, s.search_stats_.restart_branch_changes,
                s.search_stats_.restart_branch_last_phase,
                s.search_stats_.first_restart_branch_phase,
                s.search_stats_.first_restart_branch_node_id,
                s.search_stats_.first_restart_branch_baseline,
                s.search_stats_.first_restart_branch_variable);
        }
        if (s.tree_presolve_stats_.attempts > 0) {
            s.log_.log(
                "TreePresolve: attempts=%d runs=%d skipped=%d infeasible=%d "
                "tight_activity=%d tight_rc=%d resolves=%d lp_delta=%.3e\n",
                s.tree_presolve_stats_.attempts, s.tree_presolve_stats_.runs,
                s.tree_presolve_stats_.skipped, s.tree_presolve_stats_.infeasible,
                s.tree_presolve_stats_.activity_tightenings,
                s.tree_presolve_stats_.reduced_cost_tightenings, s.tree_presolve_stats_.lp_resolves,
                s.tree_presolve_stats_.lp_delta);
        }
        if (s.rc_fixing_stats_.root_global_fixings > 0 ||
            s.rc_fixing_stats_.root_global_tightenings > 0 ||
            s.rc_fixing_stats_.tree_local_fixings > 0 ||
            s.rc_fixing_stats_.tree_local_tightenings > 0 ||
            s.rc_fixing_stats_.propagation_triggers > 0) {
            s.log_.log(
                "RCFixing: root_global_fix=%d root_global_tight=%d "
                "tree_local_fix=%d tree_local_tight=%d prop_triggers=%d\n",
                s.rc_fixing_stats_.root_global_fixings, s.rc_fixing_stats_.root_global_tightenings,
                s.rc_fixing_stats_.tree_local_fixings, s.rc_fixing_stats_.tree_local_tightenings,
                s.rc_fixing_stats_.propagation_triggers);
        }
        char node_buf[16], iter_buf[16];
        Logger::formatCount(result.nodes, node_buf, sizeof(node_buf));
        Logger::formatCount(result.lp_iterations, iter_buf, sizeof(iter_buf));
        if (s.parallel_mode_ == ParallelMode::Deterministic) {
            s.log_.log("\nExplored %s nodes, %s LP iterations, %.1f work\n", node_buf, iter_buf,
                       result.work_units);
        } else {
            s.log_.log("\nExplored %s nodes, %s LP iterations, %.1fs\n", node_buf, iter_buf,
                       result.time_seconds);
        }
        if (result.status == Status::Optimal || incumbent < kInf) {
            s.logClosingLine(result);
        }
    }

    return result;
}

}  // namespace mipx
