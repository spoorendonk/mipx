#pragma once

// One solve of a minimization, from the model to its result: the state and the
// phases of MipSolver::solveMinimizationOnce. Internal to src/mip.

#include "../heuristics/gpu_improve_worker.h"
#include "mip_solver_internal.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/presolve.h"
#include "node_cuts.h"
#include "slack_cuts.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mipx {

// Lives for one call of solveMinimizationOnce(). `s` is the solver, whose
// members the run reads and writes; what is declared here ends with the run.
// The members stand under the phase that sets them first, in the order in which
// the phases run, and are destroyed in the reverse order.
struct MipSolver::SolveRun {
    MipSolver& s;
    const bool allow_subtree_history;

    SolveRun(MipSolver& solver, bool subtree_history)
        : s(solver), allow_subtree_history(subtree_history) {}
    SolveRun(const SolveRun&) = delete;
    SolveRun& operator=(const SolveRun&) = delete;

    MipResult run();

    // ---- The phases, in order. One that returns a result ends the solve. ----
    void reset();
    void logBanner() const;
    std::optional<MipResult> presolve();
    // The whole solve of a model without integers and native SOS.
    std::optional<MipResult> solveWithoutIntegers();
    // Cliques, probing, rapid learning and the heuristics that need no LP.
    std::optional<MipResult> searchBeforeRoot();
    std::optional<MipResult> solveRootLp();
    // The LP that the root works on, lookahead, and the restart before the cuts.
    std::optional<MipResult> learnFromRootLp();
    // The root's cuts and its exact refinement.
    void separateRoot();
    // Heuristics, fixings and sub-MIPs at the root, and the restart after them.
    std::optional<MipResult> searchAtRoot();
    void searchTree();
    MipResult finish();

    // ---- reset() ----
    bool root_submips{};
    std::vector<SparseRow> restart_cuts;
    std::vector<Real> restart_point;
    SolveClock::time_point start_time;
    bool restarted{};
    const std::vector<Real>* loaded_jump_point{};
    double elapsed() const {
        return std::chrono::duration<double>(SolveClock::now() - start_time).count();
    }

    // For the rapid learning bench.
    bool bench_incumbent_seen = false;
    double benchPhaseStart() const { return s.rapid_learning_bench_stats_ ? elapsed() : 0.0; }
    void benchPhaseEnd(const char* name, double start) const;
    // The final result still goes through the loaded-model checks after postsolve.
    void recordIncumbent(Real objective, const char* source);
    void observeBenchIncumbents();

    // ---- presolve() ----
    Presolver presolver;
    bool propagate_native_sos2{};
    bool did_presolve = false;
    double symmetry_pre_work = 0.0;
    /// Of a detection that led to no fixing: only the result counts it.
    double unused_detect_work = 0.0;
    double restart_cut_work = 0.0;
    Index symmetry_cuts_added = 0;
    // The solver's problem_ is not the loaded model, which original_problem holds.
    bool using_transformed_problem{};
    LpProblem original_problem;
    // Root cut propagation and root reduced-cost fixing can both tighten
    // problem_ in place. Restore the loaded bounds before a repeated solve.
    // Saved by the first phase that tightens them.
    std::vector<Real> saved_root_lower;
    std::vector<Real> saved_root_upper;
    bool problem_restored = false;
    void restoreProblem();
    struct RestoreProblemOnExit {
        SolveRun& run;
        ~RestoreProblemOnExit() { run.restoreProblem(); }
    } restore_problem_on_exit{*this};
    void applyPostsolve(MipResult& result) const;

    // ---- searchBeforeRoot() ----
    // The GPU's search beside this run (#1105), if there is one. Its thread uses nothing of
    // the run, and ends with it on any way out.
    std::optional<heuristic_detail::GpuImproveWorker> gpu_search;
    bool gpu_turns{};
    Real incumbent = kInf;
    std::vector<Real> best_solution;
    Int total_lp_iters = 0;
    double total_work = 0.0;
    std::vector<Index> discrete_vars;
    SolutionPool solution_pool{s.problem_.sense};
    void observeIncumbents();
    // Takes a point of a heuristic before the root LP when it beats the incumbent and holds
    // both the reduced and the loaded model. Adds the checks to `work`. A cutoff can stand
    // without a point: with `below_cutoff` the point has to beat that too.
    bool acceptPreRootPoint(HeuristicSolution& candidate, const char* source, std::uint64_t& work,
                            bool below_cutoff = false);

    Int gpu_points = 0;
    Int gpu_points_refused = 0;
    Int gpu_test_waits = 0;
    double next_gpu_turn = -1.0;  // Of total_work; below 0 before the search starts.
    // The solver's two hooks hold this run. take_gpu_point_ is called where the
    // run can take a new incumbent, by one thread at a time.
    struct DropGpuPointsOnExit {
        MipSolver& solver;
        ~DropGpuPointsOnExit() {
            solver.take_gpu_point_ = nullptr;
            solver.offer_lp_point_ = nullptr;
        }
    } drop_gpu_points_on_exit{s};
    void startGpuSearch();
    // Ends the search, and takes what it found last.
    void finishGpuSearch();

    std::vector<Real> centre;
    Real centre_objective = kInf;
    double central_seconds{};
    void runCentralRounding(std::span<const Real> vertex);

    // ---- solveRootLp() ----
    DualSimplexSolver lp;
    bool root_used_dual = true;
    // The root's point, basis and bound; the phases after it renew them.
    std::vector<Real> root_primals;
    std::vector<BasisStatus> root_basis;
    std::optional<std::vector<Real>> root_pdlp_reduced_costs;
    // What a second root solve (setRootLpWorkCap) proved before a limit stopped it.
    Real root_resolve_bound = -kInf;
    Real root_bound{};
    // No optimum of a root LP, as the deadline stopped it (TimeLimit, #336) or
    // it failed (Error, #1184): the incumbent so far, and the bound that the
    // dual simplex got to (#1022). Barrier and PDLP leave none, so there it is
    // the column bounds'.
    MipResult rootStoppedResult(Status status);
    MipResult rootTimeLimitResult() { return rootStoppedResult(Status::TimeLimit); }

    // ---- learnFromRootLp() ----
    bool ran_root_lookahead{};
    // The result when nothing better than the incumbent is left.
    MipResult incumbentOptimalResult();
    // The answer of a run on problem_, whose bounds hold the root's fixings.
    MipResult restartOnFixings(Int root_lp_iters);
    // From here on the run looks only for what beats the restart's incumbent.
    // Its point can violate the fixings, so there is none here (RINS takes it
    // from restart_guide_), unless the jump held on to the loaded model's
    // point: its image has the same objective up to rounding.
    bool takeRestartCutoff();

    // ---- separateRoot() ----
    std::optional<LpProblem> reconvergence_model;
    std::optional<NodeCutSeparator> node_cuts;
    LpProblem root_certificate_problem;
    LpProblem* root_certificate_problem_ptr = nullptr;
    bool use_parallel = false;
    bool tree_lp_proofs{};
    bool workers_have_root_cuts{};
    std::optional<LpProblem> model_proof_rows;
    SlackCutPool slack_cuts;
    std::vector<Real> pre_cut_primals;

    // ---- searchAtRoot() ----
    std::optional<HeuristicRuntime> root_runtime;
    bool root_resolved = false;

    // ---- searchTree() ----
    std::optional<NodeQueue> queue;
    Int nodes_explored = 0;
};

}  // namespace mipx
