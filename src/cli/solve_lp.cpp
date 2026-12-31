#include "solve_lp.h"

#include "mipx/deadline.h"
#include "mipx/lazy_rows.h"
#include "mipx/lp_folding.h"
#include "mipx/solve_clock.h"
#include "write_solution.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mipx::cli {

namespace {

/// One solve, or several whose counts are summed.
struct LpRun {
    LpResult result;
    std::vector<Real> primals;
    // Under --lp-folding-crossover only.
    std::vector<Real> reduced_costs;
    // The dual simplex's, one per row; empty for the others.
    std::vector<Real> duals;
    bool used_gpu = false;
    std::string error;
    // Set by the dual simplex only: which pivot-row kernel ran.
    std::optional<DualSimplexSolver::RowPriceStats> row_price;
    // The second work counter, filled under --dual-path-stats (#622).
    std::optional<DualSimplexSolver::ActualWorkStats> actual_work;
    std::optional<DualSimplexSolver::DseFallbackStats> dse_fallbacks;
    DualSimplexSolver::ChuzrStats chuzr{};
    std::optional<DualSimplexSolver::DegeneracyStats> degeneracy;
    bool infeasible_at_final_tol = false;
    std::optional<DualSimplexSolver::BasisStartStats> basis_start;
    // Factorizations: all of them, and the scheduled ones by trigger.
    struct Refactors {
        Int total = 0;
        Int update_limit = 0;
        Int update_cost = 0;
        Int update_work = 0;
    };
    std::optional<Refactors> refactors;
    // Every factorization by cause (--dual-path-stats); the last
    // solve's own after a re-solve.
    std::optional<DualSimplexSolver::RefactorStats> refactor_causes;
    // Set by --lazy-rows.
    std::optional<LazyRowsStats> lazy;
    // Set by --sifting.
    std::optional<SiftingStats> sift;
    // Solves made by lazy rows or sifting.
    Int inner_solves = 0;
};

/// Adds the counts of `earlier` to `run`'s.
void addCounts(LpRun& run, const LpRun& earlier) {
    if (run.actual_work && earlier.actual_work) {
        run.actual_work->add(*earlier.actual_work);
    }
    if (run.row_price && earlier.row_price) {
        run.row_price->sparse_assemblies += earlier.row_price->sparse_assemblies;
        run.row_price->dense_assemblies += earlier.row_price->dense_assemblies;
        run.row_price->fill_in_fallbacks += earlier.row_price->fill_in_fallbacks;
        run.row_price->untracked_assemblies += earlier.row_price->untracked_assemblies;
    }
    if (run.dse_fallbacks && earlier.dse_fallbacks) {
        run.dse_fallbacks->cost += earlier.dse_fallbacks->cost;
        run.dse_fallbacks->degenerate += earlier.dse_fallbacks->degenerate;
        run.dse_fallbacks->density += earlier.dse_fallbacks->density;
        run.dse_fallbacks->weight_error += earlier.dse_fallbacks->weight_error;
        run.dse_fallbacks->devex_frameworks += earlier.dse_fallbacks->devex_frameworks;
        run.dse_fallbacks->devex_stall_switches += earlier.dse_fallbacks->devex_stall_switches;
    }
    // Only the fields the Pivots and Box phase 1 lines print are
    // summed; the others hold the re-solve's own counts.
    if (run.degeneracy && earlier.degeneracy) {
        run.degeneracy->dual_pivots += earlier.degeneracy->dual_pivots;
        run.degeneracy->primal_pivots += earlier.degeneracy->primal_pivots;
        run.degeneracy->retry_iterations += earlier.degeneracy->retry_iterations;
        run.degeneracy->cost_shifted_columns += earlier.degeneracy->cost_shifted_columns;
        run.degeneracy->box_phase1_iterations += earlier.degeneracy->box_phase1_iterations;
    }
    if (run.refactors && earlier.refactors) {
        run.refactors->total += earlier.refactors->total;
        run.refactors->update_limit += earlier.refactors->update_limit;
        run.refactors->update_cost += earlier.refactors->update_cost;
        run.refactors->update_work += earlier.refactors->update_work;
    }
}

/// The counters `solver` keeps of its last solve.
void readCounts(LpRun& run, const DualSimplexSolver& solver) {
    run.row_price = solver.getRowPriceStats();
    run.actual_work = solver.getActualWorkStats();
    run.dse_fallbacks = solver.getDseFallbackStats();
    run.chuzr = solver.getChuzrStats();
    run.degeneracy = solver.getDegeneracyStats();
    run.infeasible_at_final_tol = solver.infeasibleAtFinalPrimalTol();
    run.basis_start = solver.basisStartStats();
    const auto& rs = solver.getRefactorStats();
    run.refactor_causes = rs;
    run.refactors = LpRun::Refactors{
        .total = rs.start + rs.update_limit + rs.update_cost + rs.update_work + rs.growth +
                 rs.ft_unstable + rs.pivot_rejected + rs.pivot_mismatch + rs.empty_ratio_test +
                 rs.no_bfrt_group + rs.ray_guard + rs.singular_recovery + rs.singular_backtrack +
                 rs.degenerate_stall + rs.bfrt_high_flip + rs.stall_restart + rs.cold_restore +
                 rs.unscaled_cleanup + rs.edits,
        .update_limit = rs.update_limit,
        .update_cost = rs.update_cost,
        .update_work = rs.update_work};
}

double secondsSince(SolveClock::time_point start) {
    return std::chrono::duration<double>(SolveClock::now() - start).count();
}

/// The solve of one LP: presolve, fold, solve, check the point in each model it
/// is read back into, report.
class LpSolve {
public:
    LpSolve(const CliOptions& options, const LpProblem& lp, const BarrierOptions& barrier,
            Logger& log);

    /// Returns the exit code.
    int run(PresolveOptions presolve);

private:
    [[nodiscard]] Real pdlpResidual(const LpProblem& model, std::span<const Real> point) const;
    [[nodiscard]] DualSimplexOptions dualOptions() const;
    /// The time left of --time-limit since the first solve; negative is none.
    [[nodiscard]] double timeLeft() const;

    void logBanner();
    void presolve(PresolveOptions options);
    void fold();

    /// One solve of `model` on the chosen backend; a negative limit is none.
    LpRun solve(const LpProblem& model, double seconds);
    [[nodiscard]] LpRun solveBarrier(const LpProblem& model, double seconds) const;
    [[nodiscard]] LpRun solvePdlp(const LpProblem& model, double seconds) const;
    LpRun solveDual(const LpProblem& model, double seconds);
    void solveAgain(const LpProblem& model);

    void crossOver();
    void unfold();
    void postsolve();

    void logSplit();
    void logCounts();
    void logPath();
    void logActualWork();
    int report(double solve_seconds);

    const CliOptions& o_;
    const LpProblem& lp_;
    BarrierOptions barrier_options_;
    PdlpOptions pdlp_options_;
    Logger& log_;
    Real loaded_bound_norm_ = 0.0;
    /// Lazy rows or sifting for the first solve only: a solve in its place is
    /// plain.
    bool split_now_ = false;

    Presolver presolver_;
    bool did_presolve_ = false;
    LpProblem working_;           ///< The presolved model, or the loaded one.
    std::optional<LpFold> fold_;  ///< Of working_.
    SolveClock::time_point t0_;   ///< When the first solve began.
    LpRun run_;
    bool resolved_ = false;
    double obj_ = 0.0;
    /// The optimum in the model as loaded, for --write-solution: the
    /// postsolved point when it is taken, else the run's own, which a solve of
    /// lp_ (no presolve, or presolve's miss) leaves there.
    std::vector<Real> loaded_point_;
};

LpSolve::LpSolve(const CliOptions& options, const LpProblem& lp, const BarrierOptions& barrier,
                 Logger& log)
    : o_(options),
      lp_(lp),
      barrier_options_(barrier),
      log_(log),
      split_now_(*options.dual_simplex.lazy_rows || *options.dual_simplex.sifting),
      working_(lp) {
    o_.applyTo(pdlp_options_);
    // PDLP's Optimal holds its tolerance, relative to the sides of the model as
    // loaded, in every model its point is read back into (#813).
    if (o_.method.lp_mode == LpMode::Pdlp) {
        loaded_bound_norm_ = pdlpBoundNorm(lp, pdlp_options_.optimality_norm);
    }
}

Real LpSolve::pdlpResidual(const LpProblem& model, std::span<const Real> point) const {
    return o_.method.lp_mode == LpMode::Pdlp
               ? pdlpRowResidual(model, point, pdlp_options_.optimality_norm, loaded_bound_norm_)
               : 0.0;
}

/// Every option of the dual simplex but those of a single solve.
DualSimplexOptions LpSolve::dualOptions() const {
    DualSimplexOptions dopts;
    o_.applyTo(dopts);
    if (*o_.dual_simplex.lazy_rows || *o_.dual_simplex.sifting) {
        // Warm re-solves after rows are added need kept and exact
        // weights (#630); sifting was measured with them (#615).
        dopts.retain_dse_weights = true;
        dopts.dse_exact_pivot_weight = true;
        if (!o_.dual_simplex.dual_dse_fallback.given()) {
            dopts.dse_fallback_rule = DseFallbackRule::HiGHS;
        }
    }
    o_.dual_simplex.assignTo(dopts);
    return dopts;
}

double LpSolve::timeLeft() const {
    const double limit = *o_.general.time_limit;
    return limit >= 0.0 ? std::max(0.0, limit - secondsSince(t0_)) : -1.0;
}

void LpSolve::logBanner() {
    log_.log("mipx v%s\n", MIPX_VERSION);

    unsigned logical = std::thread::hardware_concurrency();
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
    log_.log("Thread count: %u logical processors, using up to 1 thread%s%s\n", logical, tbb_str,
             simd_str);
}

void LpSolve::presolve(PresolveOptions options) {
    // Activity tightening can box one-sided columns, adding rows to
    // the barrier's standard form or degrading its crossover basis (#444).
    options.enable_activity_bound_tightening = o_.method.lp_mode != LpMode::Barrier;
    // The zero-cost columns these two rules leave one-sided stall the
    // dual simplex (#843).
    options.keep_zero_cost_implied_bounds =
        o_.method.lp_mode == LpMode::Dual &&
        (options.enable_aggregator || options.enable_doubleton_fill_in);
    presolver_.setOptions(options);
    if (*o_.presolve.presolve) {
        working_ = presolver_.presolve(lp_);
        const auto& stats = presolver_.stats();
        // A presolve that stopped on infeasibility leaves a half-reduced
        // model with no postsolve to match. Solve the original instead,
        // so the verdict comes from the LP solver on the real model.
        if (presolver_.isInfeasible()) {
            working_ = lp_;
        } else if (stats.vars_removed > 0 || stats.rows_removed > 0) {
            did_presolve_ = true;
        } else {
            if (stats.gave_up_emptied_row) {
                log_.log(
                    "Presolve: gave up, a miss is too small to tell from its own rounding "
                    "(#679, #942)\n");
            }
            working_ = lp_;
        }
    }

    log_.log("Solving LP with:\n");
    log_.log("  %d rows, %d cols, %d nonzeros\n", working_.num_rows, working_.num_cols,
             working_.matrix.numNonzeros());
    log_.log("\n");

    if (did_presolve_) {
        const auto& stats = presolver_.stats();
        log_.log(
            "Presolve: %d vars removed, %d rows removed, "
            "%d bounds tightened, %d rounds (%d changed), %.3fs "
            "[rules: %s] [examined: %d rows, %d cols]\n\n",
            stats.vars_removed, stats.rows_removed, stats.bounds_tightened, stats.rounds,
            stats.rounds_with_changes, stats.time_seconds, formatPresolveRuleChanges(stats).c_str(),
            stats.rows_examined, stats.cols_examined);
    }
}

LpRun LpSolve::solve(const LpProblem& model, double seconds) {
    switch (o_.method.lp_mode) {
        case LpMode::Barrier:
            return solveBarrier(model, seconds);
        case LpMode::Pdlp:
            return solvePdlp(model, seconds);
        case LpMode::Dual:
        case LpMode::Concurrent:
            break;
    }
    return solveDual(model, seconds);
}

LpRun LpSolve::solveBarrier(const LpProblem& model, double seconds) const {
    LpRun run;
    BarrierSolver solver;
    BarrierOptions bopts = barrier_options_;
    bopts.verbose = *o_.general.verbose;
    bopts.threads = std::max(1, *o_.general.num_threads);
    bopts.max_solve_seconds = seconds;  // #275
    solver.setOptions(bopts);
    solver.load(model);
    run.result = solver.solve();
    run.primals = solver.getPrimalValues();
    if (*o_.dual_simplex.lp_folding_crossover) {
        run.reduced_costs = solver.getReducedCosts();
    }
    run.used_gpu = solver.usedGpu();
    run.error = solver.lastError();
    return run;
}

LpRun LpSolve::solvePdlp(const LpProblem& model, double seconds) const {
    LpRun run;
    PdlpSolver solver;
    auto popts = pdlp_options_;
    popts.verbose = *o_.general.verbose;
    popts.max_solve_seconds = seconds;
    popts.bound_norm_limit = loaded_bound_norm_;
    solver.setOptions(popts);
    solver.load(model);
    run.result = solver.solve();
    run.primals = solver.getPrimalValues();
    if (*o_.dual_simplex.lp_folding_crossover) {
        run.reduced_costs = solver.getReducedCosts();
    }
    run.used_gpu = solver.usedGpu();
    return run;
}

LpRun LpSolve::solveDual(const LpProblem& model, double seconds) {
    LpRun run;
    DualSimplexSolver solver;
    solver.setVerbose(*o_.general.verbose);
    DualSimplexOptions dopts = dualOptions();
    if (seconds >= 0.0) {
        dopts.max_solve_seconds = seconds;
    }
    solver.setOptions(dopts);
    // The counts addCounts covers are summed over lazy rows' or
    // sifting's solves; the rest are the last solve's, the crash's
    // the first's.
    auto afterSolve = [&](const DualSimplexSolver& s) {
        LpRun counts;
        readCounts(counts, s);
        if (run.inner_solves++ > 0) {
            addCounts(counts, run);
        }
        run.row_price = counts.row_price;
        run.actual_work = counts.actual_work;
        run.dse_fallbacks = counts.dse_fallbacks;
        run.chuzr = counts.chuzr;
        run.degeneracy = counts.degeneracy;
        run.infeasible_at_final_tol = counts.infeasible_at_final_tol;
        if (run.inner_solves == 1) {
            run.basis_start = counts.basis_start;
        }
        run.refactor_causes = counts.refactor_causes;
        run.refactors = counts.refactors;
    };
    if (split_now_ && *o_.dual_simplex.lazy_rows) {
        LazyRowsOptions lazy_options;
        lazy_options.after_solve = afterSolve;
        auto lazy = solveLazyRows(model, solver, lazy_options);
        run.result = lazy.result;
        run.primals = std::move(lazy.primals);
        run.lazy = lazy.stats;
        if (*o_.dual_simplex.lp_folding_crossover) {
            // Lazy rows' solver keeps every column, so these are
            // the model's: a row left out has no dual.
            run.reduced_costs = solver.getReducedCosts();
            run.duals = std::move(lazy.duals);
        }
    } else if (split_now_) {
        SiftingOptions sift_options;
        o_.applyTo(sift_options);
        sift_options.after_solve = afterSolve;
        if (*o_.dual_simplex.sifting_trace) {
            sift_options.after_round = [&](const SiftingRound& r) {
                std::fflush(stdout);
                log_.log(
                    "Sifting round %d%s: %d columns, %d price out, %d "
                    "iterations, %.4fs\n",
                    static_cast<int>(r.round), r.phase1 ? " (phase 1)" : "",
                    static_cast<int>(r.set_columns), static_cast<int>(r.priced_out),
                    static_cast<int>(r.iterations), r.seconds);
            };
        }
        auto sift = solveSifting(model, solver, sift_options);
        run.result = sift.result;
        run.primals = std::move(sift.primals);
        // The restricted LP's are not the model's.
        run.reduced_costs = std::move(sift.reduced_costs);
        run.duals = std::move(sift.duals);
        run.sift = sift.stats;
    } else {
        solver.load(model);
        run.result = solver.solve();
        run.primals = solver.getPrimalValues();
        readCounts(run, solver);
        if (*o_.dual_simplex.lp_folding_crossover) {
            run.reduced_costs = solver.getReducedCosts();
            run.duals = solver.getDualValues();
        }
    }
    return run;
}

void LpSolve::fold() {
    fold_ = foldLp(working_);
    const double fold_seconds = secondsSince(t0_);
    if (fold_) {
        log_.log("Folding: %d rows, %d cols, %d nonzeros, %.4fs\n\n", fold_->problem.num_rows,
                 fold_->problem.num_cols, fold_->problem.matrix.numNonzeros(), fold_seconds);
    } else {
        log_.log("Folding: none, %.4fs\n\n", fold_seconds);
    }
}

/// Solve `model` in place of run_ in the time left, adding run_'s counts. Out of
/// time, run_ keeps its counts and is a TimeLimit.
void LpSolve::solveAgain(const LpProblem& model) {
    const double time_left = timeLeft();
    if (time_left == 0.0) {
        run_.result.status = Status::TimeLimit;
        return;
    }
    split_now_ = false;
    const LpRun earlier = std::move(run_);
    run_ = solve(model, time_left);
    resolved_ = true;
    run_.result.iterations += earlier.result.iterations;
    run_.result.work_units += earlier.result.work_units;
    addCounts(run_, earlier);
}

/// From the lifted point and reduced costs to a basis of the unfolded LP in the
/// time left (#654). Its optimum replaces the lifted point; on anything else the
/// lifted point, already checked, stands. The clean-up runs on PDLP's crossover
/// options (the defaults with the warm box pass off and Auto scaling, unrounded),
/// not on the --dual-* flags, and its pivots and work count in the iterations
/// and work units, not in the pivot and refactor lines.
void LpSolve::crossOver() {
    std::fflush(stdout);
    if (run_.reduced_costs.size() != static_cast<std::size_t>(fold_->problem.num_cols)) {
        log_.log("Crossover: no reduced costs; the lifted point stands\n\n");
        return;
    }
    const double time_left = timeLeft();
    DualSimplexSolver simplex;
    DualSimplexOptions simplex_options;
    // As the barrier's and PDLP's crossover: the warm box pass (on
    // since #774) was not measured on a crossover basis, nor was
    // power-of-two Ruiz scaling (#786), nor the final primal
    // tolerance (#695), and the work trigger's longer refactor
    // window lost on the barrier's (#839).
    simplex_options.warm_box_phase1 = false;
    simplex_options.lu_work_refactor_ratio = 0.0;
    simplex_options.final_primal_tolerance = 0.0;
    simplex_options.scaling_strategy = ScalingStrategy::Auto;
    simplex_options.scaling_round_pow2 = false;
    simplex.setOptions(simplex_options);
    simplex.setVerbose(false);
    // Without a dual per row, the simplex does without the pushes.
    const bool has_duals = run_.duals.size() == static_cast<std::size_t>(fold_->problem.num_rows);
    const auto cleanup =
        crossoverLifted(working_, run_.primals, fold_->liftReducedCosts(run_.reduced_costs),
                        has_duals ? fold_->liftDuals(run_.duals) : std::vector<Real>{}, simplex,
                        Deadline::after(time_left));
    run_.result.iterations += cleanup.iterations;
    run_.result.work_units += cleanup.work_units;
    if (cleanup.status == Status::Optimal) {
        run_.primals = simplex.getPrimalValues();
        run_.result.objective = cleanup.objective;
        const auto starts = simplex.basisStartStats();
        log_.log("Crossover: optimal basis in %d iterations%s\n\n",
                 static_cast<int>(cleanup.iterations),
                 starts.cold_start || starts.singular_recovery ? ", from a cold start" : "");
    } else {
        const bool limit =
            cleanup.status == Status::TimeLimit || cleanup.status == Status::IterLimit;
        log_.log("Crossover: %s; the lifted point stands\n\n",
                 limit ? "stopped on a limit" : "no optimal basis");
    }
}

/// How lazy rows or sifting went, before any other solve replaces run_.
void LpSolve::logSplit() {
    if (run_.lazy) {
        const auto& ls = *run_.lazy;
        const bool cut =
            run_.result.status == Status::TimeLimit || run_.result.status == Status::IterLimit;
        const char* outcome = cut                                            ? "stopped on a limit"
                              : ls.outcome == LazyRowsStats::Outcome::Rounds ? "rounds"
                              : ls.outcome == LazyRowsStats::Outcome::TooFewOmitted
                                  ? "too few rows left out, solved in full"
                                  : "solved in full";
        std::fflush(stdout);
        log_.log(
            "Lazy rows: %d of %d rows at first, %d added in %d rounds (%d unbounded); "
            "%s; %.4fs to choose them\n\n",
            static_cast<int>(ls.initial_rows), fold_ ? fold_->problem.num_rows : working_.num_rows,
            static_cast<int>(ls.rows_added), static_cast<int>(ls.rounds),
            static_cast<int>(ls.unbounded_rounds), outcome, ls.detect_seconds);
    }
    if (run_.sift) {
        const auto& ss = *run_.sift;
        const bool cut =
            run_.result.status == Status::TimeLimit || run_.result.status == Status::IterLimit;
        const char* outcome = cut                                           ? "stopped on a limit"
                              : ss.outcome == SiftingStats::Outcome::Rounds ? "rounds"
                              : ss.outcome == SiftingStats::Outcome::GaveUp
                                  ? "gave up, solved in full"
                                  : "solved in full";
        std::fflush(stdout);
        log_.log(
            "Sifting: %d of %d columns at first, %d added, %d dropped, at most %d, %d at "
            "the end; %d rounds (%d in phase 1), %d upper bounds put back; %s\n\n",
            static_cast<int>(ss.initial_columns),
            fold_ ? fold_->problem.num_cols : working_.num_cols, static_cast<int>(ss.columns_added),
            static_cast<int>(ss.columns_dropped), static_cast<int>(ss.max_columns),
            static_cast<int>(ss.final_columns), static_cast<int>(ss.rounds),
            static_cast<int>(ss.phase1_rounds), static_cast<int>(ss.upper_bounds_restored),
            outcome);
    }
}

/// The folded LP's verdict is the LP's own, but for tolerances: only a lifted
/// point that holds the unfolded LP is taken (PDLP's, whose tolerance is
/// relative, may miss by what it misses the folded LP by, within its tolerance:
/// a folded row counts once in the L2 norm, the rows it stands for once each,
/// #813), and any other verdict than a time limit comes from the unfolded LP.
/// The lifted point has no basis, which nothing after needs (#612).
void LpSolve::unfold() {
    if (fold_ && run_.result.status == Status::Optimal) {
        auto lifted = fold_->lift(run_.primals);
        const Real lifted_miss =
            pointHoldsModel(working_, lifted) ? 0.0 : pointViolation(working_, lifted);
        const Real folded_miss =
            lifted_miss > 0.0 ? pointViolation(fold_->problem, run_.primals) : 0.0;
        const bool point_holds = lifted_miss == 0.0 || (o_.method.lp_mode == LpMode::Pdlp &&
                                                        lifted_miss <= folded_miss + 1e-6);
        const Real residual = pdlpResidual(working_, lifted);
        if (point_holds && residual <= pdlp_options_.primal_tol) {
            run_.primals = std::move(lifted);
            if (*o_.dual_simplex.lp_folding_crossover) {
                crossOver();
            }
        } else {
            std::fflush(stdout);
            if (!point_holds) {
                log_.log(
                    "Lifted point misses the unfolded model by %.3g (the folded point its "
                    "model by %.3g); solving again without folding\n",
                    lifted_miss, folded_miss);
            } else {
                log_.log(
                    "Lifted point's row residual in the unfolded model is %.3g, over "
                    "PDLP's tolerance of %.3g; solving again without folding\n",
                    residual, pdlp_options_.primal_tol);
            }
            solveAgain(working_);
        }
    } else if (fold_ && run_.result.status != Status::TimeLimit) {
        std::fflush(stdout);
        log_.log("The folded model has no optimum; solving again without folding\n");
        solveAgain(working_);
    }
}

/// Presolve holds its reductions to its own tolerances, so the postsolved point
/// can miss the model as loaded (#244). Check it there, as the MIP path does
/// (#257). A backend's Optimal holds rows only to its own tolerance, which can be
/// looser than the check's 1e-6 (PDLP's is relative), and solving again without
/// presolve would give a point no better. So only a miss presolve added, past the
/// reduced point's own by more than 1e-6, sends the model to be solved again
/// without presolve in the time left; that answer stands as it would with
/// --no-presolve.
void LpSolve::postsolve() {
    obj_ = run_.result.objective;
    bool point_postsolved = false;
    if (did_presolve_ && run_.result.status == Status::Optimal) {
        auto postsolved = presolver_.postsolve(run_.primals);
        const Real loaded_miss =
            pointHoldsModel(lp_, postsolved) ? 0.0 : pointViolation(lp_, postsolved);
        const Real reduced_miss = loaded_miss > 0.0 ? pointViolation(working_, run_.primals) : 0.0;
        // The reduced point holds PDLP's tolerance, lifted or not, but
        // the residual can still fail here: the rows presolve dropped
        // count in its norm too, and postsolve adds its own rounding
        // (#813).
        const bool point_holds = loaded_miss <= reduced_miss + 1e-6;
        const Real residual = pdlpResidual(lp_, postsolved);
        if (point_holds && residual <= pdlp_options_.primal_tol) {
            obj_ = lp_.obj_offset;
            for (Index j = 0; j < lp_.num_cols; ++j) {
                obj_ += lp_.obj[j] * postsolved[j];
            }
            loaded_point_ = std::move(postsolved);
            point_postsolved = true;
        } else {
            std::fflush(stdout);
            if (!point_holds) {
                log_.log(
                    "Postsolved point misses the model as loaded by %.3g (the presolved "
                    "point its model by %.3g); solving again without presolve\n",
                    loaded_miss, reduced_miss);
            } else {
                log_.log(
                    "Postsolved point's row residual in the model as loaded is %.3g, over "
                    "PDLP's tolerance of %.3g; solving again without presolve\n",
                    residual, pdlp_options_.primal_tol);
            }
            solveAgain(lp_);
            obj_ = run_.result.objective;
        }
    } else if (did_presolve_ && run_.result.status == Status::Infeasible &&
               run_.infeasible_at_final_tol) {
        // Only the final primal tolerance refutes the presolved LP
        // (#695), by about 1e-7 or less, which presolve's rounding of
        // its sides can be all of: the model as loaded decides.
        std::fflush(stdout);
        log_.log(
            "The presolved model is infeasible only past the primal tolerance; solving "
            "again without presolve\n");
        solveAgain(lp_);
        obj_ = run_.result.objective;
    }
    if (!point_postsolved && run_.result.status == Status::Optimal) {
        loaded_point_ = run_.primals;
    }
}

/// The backend and the counts of the dual simplex, summed over every solve.
void LpSolve::logCounts() {
    if (o_.method.lp_mode == LpMode::Barrier &&
        (*o_.general.verbose || *o_.statistics.print_backend)) {
        log_.log("Barrier backend: %s\n", run_.used_gpu ? "GPU" : "CPU");
    }
    if (o_.method.lp_mode == LpMode::Pdlp &&
        (*o_.general.verbose || *o_.statistics.print_backend)) {
        log_.log("PDLP backend: %s\n", run_.used_gpu ? "GPU" : "CPU");
    }
    if (run_.row_price && *o_.general.verbose) {
        // Which pivot-row kernel ran, over every solve above, so a
        // --dual-dense-row-price benchmark can confirm it got the
        // dense one (#178). Fill-in fallbacks are among the dense.
        const auto& rps = *run_.row_price;
        std::fflush(stdout);  // the solver's printf log comes first
        log_.log("Row price: %d sparse, %d dense (%d after a fill-in fallback)\n",
                 static_cast<int>(rps.sparse_assemblies), static_cast<int>(rps.dense_assemblies),
                 static_cast<int>(rps.fill_in_fallbacks));
    }
    if (run_.dse_fallbacks && *o_.general.verbose) {
        log_.log(
            "DSE fallbacks: %d on cost, %d on degeneracy, %d on density, %d on "
            "weight error; %d back to DSE on a Devex stall\n",
            static_cast<int>(run_.dse_fallbacks->cost),
            static_cast<int>(run_.dse_fallbacks->degenerate),
            static_cast<int>(run_.dse_fallbacks->density),
            static_cast<int>(run_.dse_fallbacks->weight_error),
            static_cast<int>(run_.dse_fallbacks->devex_stall_switches));
        if (const auto named = dualOptions();
            named.devex_highs_update || named.devex_highs_framework) {
            log_.log("Devex frameworks: %d\n",
                     static_cast<int>(run_.dse_fallbacks->devex_frameworks));
        }
    }
    if (run_.degeneracy && *o_.general.verbose) {
        // How much of the solve the primal clean-up after the dual
        // phase took, and how many columns the phase-1 cost shifts
        // moved to get there (#535).
        const auto& ds = *run_.degeneracy;
        log_.log("Pivots: %d dual, %d primal, %d retry; %d cost-shifted columns\n",
                 static_cast<int>(ds.dual_pivots), static_cast<int>(ds.primal_pivots),
                 static_cast<int>(ds.retry_iterations), static_cast<int>(ds.cost_shifted_columns));
        if (ds.box_phase1_iterations > 0) {
            log_.log("Box phase 1: %d iterations\n", static_cast<int>(ds.box_phase1_iterations));
        }
    }
    if (run_.basis_start && *o_.general.verbose &&
        dualOptions().triangular_crash != TriangularCrash::Off) {
        const auto& bs = *run_.basis_start;
        log_.log(
            "Triangular crash: %d rows, %d infeasible, %d blocked, %d pivots; dual "
            "infeasible columns %d, slack basis %d\n",
            static_cast<int>(bs.crash_set_rows), static_cast<int>(bs.crash_infeasible_rows),
            static_cast<int>(bs.crash_blocked_rows), static_cast<int>(bs.crash_pivots),
            static_cast<int>(bs.crash_dual_infeasible),
            static_cast<int>(bs.crash_slack_dual_infeasible));
    }
    if (run_.refactors && *o_.general.verbose) {
        // How the update window ended (#556).
        const auto& rf = *run_.refactors;
        log_.log("Refactors: %d; scheduled %d on the update limit, %d on cost, %d on work\n",
                 static_cast<int>(rf.total), static_cast<int>(rf.update_limit),
                 static_cast<int>(rf.update_cost), static_cast<int>(rf.update_work));
    }
}

/// Every path counter, for comparing with HiGHS's analysis (#589). After a
/// re-solve these are the re-solve's own but for the fields logCounts() sums.
void LpSolve::logPath() {
    if (!*o_.dual_simplex.dual_path_stats || !run_.degeneracy || !run_.refactor_causes ||
        !run_.dse_fallbacks) {
        return;
    }
    const auto& ds = *run_.degeneracy;
    const auto& rc = *run_.refactor_causes;
    std::fflush(stdout);
    if (resolved_) {
        log_.log(
            "Path: after a re-solve; dual, primal and retry pivots and shifted "
            "columns are summed, the rest are the re-solve's own\n");
    }
    log_.log(
        "Path dual: pivots %d, primal-degenerate %d, zero dual steps %d (longest "
        "run %d, %d moved a cost), bound flips %d on %d pivots, longest degenerate "
        "run (either phase) %d\n",
        static_cast<int>(ds.dual_pivots), static_cast<int>(ds.dual_degenerate_pivots),
        static_cast<int>(ds.dual_zero_steps), static_cast<int>(ds.max_dual_zero_step_streak),
        static_cast<int>(ds.zero_step_cost_shifts), static_cast<int>(ds.bound_flips),
        static_cast<int>(ds.flip_pivots), static_cast<int>(ds.max_degenerate_streak));
    log_.log(
        "Path CHUZR: full scans %lld, short list scans %lld, lists built %lld, "
        "rows scanned %lld\n",
        static_cast<long long>(run_.chuzr.full_scans),
        static_cast<long long>(run_.chuzr.short_scans),
        static_cast<long long>(run_.chuzr.list_builds),
        static_cast<long long>(run_.chuzr.rows_scanned));
    log_.log("Path primal: pivots %d, degenerate %d; retries %d\n",
             static_cast<int>(ds.primal_pivots), static_cast<int>(ds.primal_degenerate_pivots),
             static_cast<int>(ds.retry_iterations));
    log_.log(
        "Path costs: cold-start perturbation %s (last base %.3g, max shift %.3g); "
        "a cost perturbation first off at iteration %d; removals %d, stall "
        "perturbations %d, phase-1 shifted columns %d\n",
        ds.cost_perturbed ? "applied" : "not applied", ds.cost_perturbation_base,
        ds.max_cost_perturbation, static_cast<int>(ds.first_cost_perturbation_removal),
        static_cast<int>(ds.cost_perturbation_removals),
        static_cast<int>(ds.stall_cost_perturbations), static_cast<int>(ds.cost_shifted_columns));
    if (ds.cost_perturbation_degenerate_starts > 0 || ds.cost_perturbation_leave_removals > 0 ||
        ds.cost_perturbation_leave_kept > 0) {
        log_.log(
            "Path costs (#859): degenerate starts %d; leaving columns' perturbation "
            "off %d, kept %d\n",
            static_cast<int>(ds.cost_perturbation_degenerate_starts),
            static_cast<int>(ds.cost_perturbation_leave_removals),
            static_cast<int>(ds.cost_perturbation_leave_kept));
    }
    log_.log(
        "Path bounds: perturbation activations %d, escalations %d, a priori %d, "
        "primal stall %d; cleanups %d (budget out %d, rejected %d)\n",
        static_cast<int>(ds.bound_perturbation_activations),
        static_cast<int>(ds.bound_perturbation_escalations),
        static_cast<int>(ds.primal_bound_perturbation_activations),
        static_cast<int>(ds.primal_stall_perturbation_activations),
        static_cast<int>(ds.cleanup_phases), static_cast<int>(ds.cleanup_budget_exhausted),
        static_cast<int>(ds.cleanup_budget_rejected));
    if (ds.final_dual_pricings > 0) {
        log_.log(
            "Path clean-up: final dual tolerance applied %d times, first at "
            "iteration %d; budget spent %d times; picked by reach %d\n",
            static_cast<int>(ds.final_dual_pricings), static_cast<int>(ds.first_final_dual_pricing),
            static_cast<int>(ds.final_dual_budget_exhausted),
            static_cast<int>(ds.final_dual_reach_entries));
    }
    if (ds.final_primal_pricings > 0) {
        log_.log(
            "Path clean-up: final primal tolerance applied %d times; budget spent "
            "%d times; given up %d times; optimum restored %d times\n",
            static_cast<int>(ds.final_primal_pricings),
            static_cast<int>(ds.final_primal_budget_exhausted),
            static_cast<int>(ds.final_primal_given_up), static_cast<int>(ds.final_primal_restored));
    }
    log_.log("Path pricing: first DSE fallback at iteration %d\n",
             static_cast<int>(run_.dse_fallbacks->first_fallback_iteration));
    log_.log(
        "Path refactors: start %d, update limit %d, update cost %d, update work %d, "
        "growth %d, FT unstable %d, pivot rejected %d, pivot mismatch %d, empty "
        "ratio test %d, no BFRT group %d, ray guard %d, singular %d, singular "
        "backtrack %d, degenerate stall %d, BFRT high flip %d, stall restart %d, cold "
        "restore %d, unscaled cleanup %d, edits %d\n",
        static_cast<int>(rc.start), static_cast<int>(rc.update_limit),
        static_cast<int>(rc.update_cost), static_cast<int>(rc.update_work),
        static_cast<int>(rc.growth), static_cast<int>(rc.ft_unstable),
        static_cast<int>(rc.pivot_rejected), static_cast<int>(rc.pivot_mismatch),
        static_cast<int>(rc.empty_ratio_test), static_cast<int>(rc.no_bfrt_group),
        static_cast<int>(rc.ray_guard), static_cast<int>(rc.singular_recovery),
        static_cast<int>(rc.singular_backtrack), static_cast<int>(rc.degenerate_stall),
        static_cast<int>(rc.bfrt_high_flip), static_cast<int>(rc.stall_restart),
        static_cast<int>(rc.cold_restore), static_cast<int>(rc.unscaled_cleanup),
        static_cast<int>(rc.edits));
}

/// The second work counter (#622), re-solve included: beside Work units, which
/// the solver's rules read. A unit is 1e6 ticks in either; here a tick is an
/// entry visited.
void LpSolve::logActualWork() {
    if (!*o_.dual_simplex.dual_path_stats || !run_.actual_work) {
        return;
    }
    const auto& aw = *run_.actual_work;
    std::fflush(stdout);
    log_.log("Actual work: %.6f units\n", aw.units());
    for (std::size_t p = 0; p < aw.phase.size(); ++p) {
        const auto& e = aw.phase[p];
        log_.log("Actual work %s: loops %.6f, LU %.6f, seconds %.6f\n",
                 DualSimplexSolver::ActualWorkStats::name(p), static_cast<double>(e.loops) * 1e-6,
                 static_cast<double>(e.lu) * 1e-6, e.seconds);
    }
}

int LpSolve::report(double solve_seconds) {
    const LpResult& result = run_.result;
    std::fflush(stdout);  // flush LP solver's printf output before Logger write()
    log_.log("\n");
    const char* status_text = "Error";
    switch (result.status) {
        case Status::Optimal:
            status_text = "Optimal";
            log_.log("Optimal: %.10e (%d iterations)\n", obj_, result.iterations);
            break;
        case Status::Infeasible:
            status_text = "Infeasible";
            log_.log("Status: Infeasible\n");
            break;
        case Status::Unbounded:
            status_text = "Unbounded";
            log_.log("Status: Unbounded\n");
            break;
        case Status::IterLimit:
            status_text = "Iteration limit";
            log_.log("Status: Iteration limit\n");
            break;
        case Status::TimeLimit:
            status_text = "Time limit";
            log_.log("Status: Time limit\n");
            break;
        default:
            status_text = "Error";
            log_.log("Status: Error\n");
            if (!run_.error.empty()) {
                log_.log("Error detail: %s\n", run_.error.c_str());
            }
            break;
    }
    // Stable summary lines consumed by benchmark scripts.
    log_.log("Status: %s\n", status_text);
    // Only an optimal result carries a primal point to report. On any
    // other exit result.objective is the solver's working value (for
    // the dual simplex, a dual objective in presolved space), which
    // reads like a result and is not one (#206).
    if (result.status == Status::Optimal) {
        log_.log("Objective: %.10e\n", obj_);
    } else {
        log_.log("Objective: none\n");
    }
    log_.log("Iterations: %d\n", result.iterations);
    log_.log("Work units: %.2f\n", result.work_units);
    log_.log("Time: %.2fs\n", solve_seconds);
    if (!(*o_.general.solution_file).empty()) {
        const bool optimal = result.status == Status::Optimal;
        const bool has_point =
            optimal && loaded_point_.size() == static_cast<std::size_t>(lp_.num_cols);
        if (optimal && !has_point) {
            // An optimum always carries a point of the loaded model;
            // a file saying Optimal with no columns would mislead.
            std::fprintf(stderr,
                         "Error: the optimum has %zu values for %d columns; no "
                         "solution written\n",
                         loaded_point_.size(), static_cast<int>(lp_.num_cols));
            return 1;
        }
        if (!writeSolution(*o_.general.solution_file, status_text,
                           optimal ? std::optional<double>(obj_) : std::nullopt, lp_,
                           has_point ? &loaded_point_ : nullptr)) {
            std::fprintf(stderr, "Error: cannot write the solution to %s\n",
                         (*o_.general.solution_file).c_str());
            return 1;
        }
    }
    return 0;
}

int LpSolve::run(PresolveOptions presolve_options) {
    logBanner();
    presolve(presolve_options);
    t0_ = SolveClock::now();
    const bool fold_lp = o_.dual_simplex.lp_folding.given() ? *o_.dual_simplex.lp_folding
                                                            : o_.method.lp_mode == LpMode::Dual;
    if (fold_lp) {
        fold();
    }
    run_ = solve(fold_ ? fold_->problem : working_, fold_lp ? timeLeft() : *o_.general.time_limit);
    resolved_ = run_.inner_solves > 1;
    logSplit();
    unfold();
    postsolve();
    const double solve_seconds = secondsSince(t0_);
    logCounts();
    logPath();
    logActualWork();
    return report(solve_seconds);
}

}  // namespace

int solveLp(const CliOptions& options, const LpProblem& lp, const PresolveOptions& presolve,
            const BarrierOptions& barrier, Logger& log) {
    return LpSolve(options, lp, barrier, log).run(presolve);
}

}  // namespace mipx::cli
