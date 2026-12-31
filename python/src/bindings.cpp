#include "mipx/basis_store.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/io.h"
#include "mipx/lp_problem.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

/// Raises ValueError unless every array of `lp` has the length its counts
/// give: the solvers index them by num_cols and num_rows without a check, and
/// Python can assign a list of any length to each.
void checkSizes(const mipx::LpProblem& lp) {
    const auto check = [](std::size_t got, mipx::Index want, const char* name) {
        if (got != static_cast<std::size_t>(want)) {
            throw std::invalid_argument(std::string("LpProblem.") + name + " has " +
                                        std::to_string(got) + " entries, want " +
                                        std::to_string(want));
        }
    };
    if (lp.num_cols < 0 || lp.num_rows < 0) {
        throw std::invalid_argument("LpProblem: num_cols and num_rows must be 0 or more");
    }
    check(lp.obj.size(), lp.num_cols, "obj");
    check(lp.col_lower.size(), lp.num_cols, "col_lower");
    check(lp.col_upper.size(), lp.num_cols, "col_upper");
    check(lp.col_type.size(), lp.num_cols, "col_type");
    check(lp.row_lower.size(), lp.num_rows, "row_lower");
    check(lp.row_upper.size(), lp.num_rows, "row_upper");
    if (lp.matrix.numRows() != lp.num_rows || lp.matrix.numCols() != lp.num_cols) {
        throw std::invalid_argument("LpProblem: the matrix is not num_rows by num_cols");
    }
}

/// The dual simplex as Python's DualSimplexSolver. The C++ solver reads its
/// solution arrays unchecked: after a load and before a solve they are empty
/// or the previous model's, and its getBasis() returns statuses left from
/// before a load or clearBasis(). So this keeps whether there is a solution
/// and a basis of the loaded model, and the model's dimensions, so that
/// set_basis can raise on a basis setBasis would ignore without a word (the
/// wrong length, or not one Basic per row).
class PyDualSimplex {
public:
    PyDualSimplex() {
        solver_.setVerbose(false);
        // solve_work() counts every solve, limited or not (#651); the
        // counter only adds, so the path is unchanged.
        mipx::DualSimplexOptions options = solver_.getOptions();
        options.actual_work_counter = true;
        solver_.setOptions(options);
    }

    void load(const mipx::LpProblem& problem) {
        checkSizes(problem);
        solved_ = false;
        has_basis_ = false;
        solver_.load(problem);  // copies the model; nothing refers to ``problem`` after
        // Sizes the solution arrays and statuses to this model, so that no
        // getter reads past them, even after a solve stopped before its setup.
        // The next solve starts cold from the crash basis, as after load().
        solver_.clearBasis();
        num_cols_ = problem.num_cols;
        num_rows_ = problem.num_rows;
        loaded_ = true;
    }

    mipx::LpResult solve() {
        if (!loaded_) {
            throw std::runtime_error("solve: load a problem first");
        }
        // The GIL stays held, as in MipSolver.solve: released, another thread
        // could call into this solver mid-solve.
        const mipx::LpResult result = solver_.solve();
        solved_ = true;
        const auto basis = solver_.getBasis();
        has_basis_ = std::count(basis.begin(), basis.end(), mipx::BasisStatus::Basic) == num_rows_;
        return result;
    }

    void setBasis(const std::vector<mipx::BasisStatus>& basis) {
        if (!loaded_) {
            throw std::runtime_error("set_basis: load a problem first");
        }
        const auto want = static_cast<std::size_t>(num_cols_) + static_cast<std::size_t>(num_rows_);
        if (basis.size() != want) {
            throw std::invalid_argument("set_basis: got " + std::to_string(basis.size()) +
                                        " statuses, want " + std::to_string(want) +
                                        " (one per column, then one per row)");
        }
        const auto basics = std::count(basis.begin(), basis.end(), mipx::BasisStatus::Basic);
        if (basics != num_rows_) {
            throw std::invalid_argument("set_basis: got " + std::to_string(basics) +
                                        " Basic statuses, want one per row (" +
                                        std::to_string(num_rows_) + ")");
        }
        solver_.setBasis(basis);
        solved_ = false;  // the values are no longer those of a solve
        has_basis_ = true;
    }

    void clearBasis() {
        solver_.clearBasis();
        solved_ = false;
        has_basis_ = false;
    }

    [[nodiscard]] std::vector<mipx::BasisStatus> getBasis() const {
        return has_basis_ ? solver_.getBasis() : std::vector<mipx::BasisStatus>{};
    }

    [[nodiscard]] mipx::Real getObjective() const {
        requireSolve("get_objective");
        return solver_.getObjective();
    }
    [[nodiscard]] std::vector<mipx::Real> getPrimalValues() const {
        requireSolve("get_primal_values");
        return solver_.getPrimalValues();
    }
    [[nodiscard]] std::vector<mipx::Real> getDualValues() const {
        requireSolve("get_dual_values");
        return solver_.getDualValues();
    }
    [[nodiscard]] std::vector<mipx::Real> getReducedCosts() const {
        requireSolve("get_reduced_costs");
        return solver_.getReducedCosts();
    }

    void setTimeLimit(double seconds) {
        mipx::DualSimplexOptions options = solver_.getOptions();
        options.max_solve_seconds = seconds;
        solver_.setOptions(options);
    }

    mipx::DualSimplexSolver& solver() { return solver_; }
    [[nodiscard]] const mipx::DualSimplexSolver& solver() const { return solver_; }

private:
    void requireSolve(const char* what) const {
        if (!solved_) {
            throw std::runtime_error(std::string(what) +
                                     ": no solve since the last load, set_basis or clear_basis");
        }
    }

    mipx::DualSimplexSolver solver_;
    mipx::Index num_cols_ = 0;
    mipx::Index num_rows_ = 0;
    bool loaded_ = false;
    bool solved_ = false;     // the solution arrays are of a solve of the loaded model
    bool has_basis_ = false;  // getBasis() is of the loaded model
};

/// MipSolver with mipx-solve's defaults (#1014). The C++ class keeps its own
/// for the three that depend on the model or the threads: the time limit, the
/// search profile and LP folding. They are set at each solve, unless the caller
/// has set them.
class PyMipSolver : public mipx::MipSolver {
public:
    void load(const mipx::LpProblem& problem) {
        MipSolver::load(problem);
        is_lp_ = !mipx::isMip(problem);
    }

    mipx::MipResult solve() {
        applyDefaults();
        return MipSolver::solve();
    }

    void setTimeLimit(std::optional<double> seconds) { time_limit_ = seconds; }
    void setSearchProfile(mipx::SearchProfile profile) { search_profile_ = profile; }
    void setLpFolding(bool enabled) { lp_folding_ = enabled; }

    /// What the next solve runs with, by the option of mipx-solve that sets
    /// it, for the test that compares Python's defaults with `--help`.
    nb::dict settings() {
        using mipx::RootLpPolicy;
        using mipx::SearchProfile;
        applyDefaults();
        nb::dict out;
        out["--time-limit"] = getTimeLimit();
        out["--threads"] = getNumThreads();
        out["--gap-tol"] = getGapTolerance();
        out["--node-limit"] = getNodeLimit();
        out["--seed"] = getHeuristicSeed();
        out["--verbose"] = getVerbose();
        out["--dual"] = getRootLpPolicy() == RootLpPolicy::DualDefault;
        out["--barrier"] = getRootLpPolicy() == RootLpPolicy::BarrierRoot;
        out["--pdlp"] = getRootLpPolicy() == RootLpPolicy::PdlpRoot;
        out["--concurrent-root"] = getRootLpPolicy() == RootLpPolicy::ConcurrentRootExperimental;
        out["--presolve"] = getPresolve();
        out["--lp-folding"] = getLpFolding();
        out["--cuts"] = getCutsEnabled();
        out["--tree-cuts"] = getTreeCutsEnabled();
        out["--tree-cut-propagation"] = getTreeCutPropagationEnabled();
        out["--root-cut-recheck"] = getRootCutRecheck();
        out["--root-cut-orthogonal-selection"] = getRootCutOrthogonalSelection();
        out["--root-cut-retry-backoff"] = getRootCutRetryBackoff();
        out["--root-cut-propagation"] = getRootCutPropagationEnabled();
        out["--root-cut-inference"] = getRootCutInferenceEnabled();
        out["--root-inactive-cut-propagation"] = getRootInactiveCutPropagationEnabled();
        out["--root-cutoff-feedback"] = getRootCutoffFeedbackEnabled();
        out["--propagation-scheduler"] = getPropagationSchedulerEnabled();
        out["--root-cut-propagation-row-budget"] = getRootCutPropagationRowBudget();
        out["--root-flow-cover"] = getRootFlowCoverEnabled();
        out["--root-aggregate-cuts"] = getRootAggregateCuts();
        out["--parallel-mode"] = getParallelMode() == mipx::ParallelMode::Deterministic
                                     ? "deterministic"
                                     : "opportunistic";
        out["--root-feasjump-restarts"] = getRootFeasibilityJumpRestarts();
        out["--root-lp-rounding-iterations"] = getRootLpRoundingIterLimit();
        out["--pre-root-fj"] = getPreRootFeasibilityJumpEnabled();
        out["--pre-root-fj-fresh-retries"] = getPreRootFeasibilityJumpFreshRetries();
        out["--pre-root-fj-fresh-work"] = getPreRootFeasibilityJumpFreshWork();
        out["--pre-root-fj-objective-work"] = getPreRootFeasibilityJumpObjectiveWork();
        out["--pre-root-local-mip"] = getPreRootLocalMipEnabled();
        out["--pre-root-local-mip-work"] = getPreRootLocalMipWork();
        out["--pre-root-local-mip-improve"] = getPreRootLocalMipImprove();
        out["--pre-root-set-search"] = getPreRootSetSearchEnabled();
        out["--pre-root-set-search-work"] = getPreRootSetSearchWork();
        out["--gpu-improve"] = getGpuImproveEnabled();
        out["--gpu-improve-lp-points"] = getGpuImproveLpPointsEnabled();
        out["--gpu-improve-repeatable"] = getGpuImproveRepeatable();
        out["--loaded-fj"] = getFeasibilityJumpBeforePresolve();
        out["--pre-root-lpfree"] = getPreRootLpFreeEnabled();
        out["--pre-root-lplight"] = getPreRootLpLightEnabled();
        out["--pre-root-portfolio"] = getPreRootPortfolioEnabled();
        out["--search-stable"] = getSearchProfile() == SearchProfile::Stable;
        out["--search-default"] = getSearchProfile() == SearchProfile::Default;
        out["--search-aggressive"] = getSearchProfile() == SearchProfile::Aggressive;
        out["--sos1-native-branching"] = getSos1NativeBranching();
        out["--sos2-native-branching"] = getSos2NativeBranching();
        out["--sos2-adjacent-intervals"] = getSos2AdjacentIntervals();
        out["--sos2-propagation"] = getSos2Propagation();
        return out;
    }

private:
    void applyDefaults() {
        MipSolver::setTimeLimit(time_limit_.value_or(
            is_lp_ ? std::numeric_limits<double>::infinity() : kDefaultTimeLimit));
        MipSolver::setSearchProfile(
            search_profile_.value_or(defaultSearchProfile(getNumThreads())));
        MipSolver::setLpFolding(is_lp_ && lp_folding_);
    }

    std::optional<double> time_limit_;
    std::optional<mipx::SearchProfile> search_profile_;
    bool lp_folding_ = true;
    bool is_lp_ = false;  // the loaded model is an LP, by mipx-solve's rule
};

}  // namespace

NB_MODULE(_core, m) {
    using mipx::HeuristicRuntimeMode;
    using mipx::LpProblem;
    using mipx::MipPreRootStats;
    using mipx::MipResult;
    using mipx::MipSolver;
    using mipx::ParallelMode;
    using mipx::RootLpPolicy;
    using mipx::SearchProfile;
    using mipx::Sense;
    using mipx::Status;
    using mipx::VarType;

    m.doc() = "Python bindings for the mipx branch-and-cut solver";

    nb::enum_<Status>(m, "Status", "How a solve ended.")
        .value("Optimal", Status::Optimal,
               "Solved: to the tolerances, and for a MIP to the gap tolerance.")
        .value("Infeasible", Status::Infeasible, "No point satisfies the model.")
        .value("Unbounded", Status::Unbounded, "The objective improves without limit.")
        .value("IterLimit", Status::IterLimit,
               "Stopped at the iteration or the work limit of an LP.")
        .value("TimeLimit", Status::TimeLimit, "Stopped at the time limit.")
        .value("NodeLimit", Status::NodeLimit, "Stopped at the node limit.")
        .value("Error", Status::Error, "The solve failed, for instance numerically.")
        .value("ObjectiveCutoff", Status::ObjectiveCutoff,
               "The dual simplex passed an objective cutoff, which only C++ can set.");

    nb::enum_<Sense>(m, "Sense", "The direction of the objective.")
        .value("Minimize", Sense::Minimize)
        .value("Maximize", Sense::Maximize);

    nb::enum_<VarType>(m, "VarType", "The type of a column.")
        .value("Continuous", VarType::Continuous)
        .value("Integer", VarType::Integer)
        .value("Binary", VarType::Binary)
        .value("SemiContinuous", VarType::SemiContinuous,
               "Zero, or between its semi-continuous lower bound and its upper bound.")
        .value("SemiInteger", VarType::SemiInteger, "As SemiContinuous, and integer.");

    nb::enum_<RootLpPolicy>(m, "RootLpPolicy", "The method that solves the root LP.")
        .value("DualDefault", RootLpPolicy::DualDefault, "The dual simplex.")
        .value("BarrierRoot", RootLpPolicy::BarrierRoot, "The barrier, with crossover.")
        .value("PdlpRoot", RootLpPolicy::PdlpRoot, "PDLP.")
        .value("ConcurrentRootExperimental", RootLpPolicy::ConcurrentRootExperimental,
               "A race of the methods.");

    nb::enum_<SearchProfile>(
        m, "SearchProfile", "How far the search leans on strong branching, estimates and restarts.")
        .value("Stable", SearchProfile::Stable)
        .value("Default", SearchProfile::Default)
        .value("Aggressive", SearchProfile::Aggressive);

    nb::enum_<ParallelMode>(m, "ParallelMode", "How several threads share the search.")
        .value("Deterministic", ParallelMode::Deterministic,
               "The search repeats run to run, unless a time limit ends it or one of its stages.")
        .value("Opportunistic", ParallelMode::Opportunistic,
               "Threads go on as soon as they can; runs may differ.");

    nb::enum_<HeuristicRuntimeMode>(m, "HeuristicRuntimeMode",
                                    "As ParallelMode, under an older name.")
        .value("Deterministic", HeuristicRuntimeMode::Deterministic)
        .value("Opportunistic", HeuristicRuntimeMode::Opportunistic);

    nb::class_<LpProblem>(m, "LpProblem",
                          "A model: columns with bounds, costs and types, and rows between two "
                          "sides. Its lists are copied when read, so assign a whole list to change "
                          "one. The coefficients come from the file it was read from.")
        .def(nb::init<>())
        .def_rw("name", &LpProblem::name, "The model's name.")
        .def_rw("sense", &LpProblem::sense, "Minimize or maximize.")
        .def_rw("num_cols", &LpProblem::num_cols, "The number of columns.")
        .def_rw("obj", &LpProblem::obj, "The cost of each column.")
        .def_rw("col_lower", &LpProblem::col_lower,
                "The lower bound of each column; -inf for none.")
        .def_rw("col_upper", &LpProblem::col_upper, "The upper bound of each column; inf for none.")
        .def_rw("col_type", &LpProblem::col_type, "The type of each column.")
        .def_rw("col_names", &LpProblem::col_names, "The name of each column.")
        .def_rw("num_rows", &LpProblem::num_rows, "The number of rows.")
        .def_rw("row_lower", &LpProblem::row_lower, "The lower side of each row; -inf for none.")
        .def_rw("row_upper", &LpProblem::row_upper, "The upper side of each row; inf for none.")
        .def_rw("row_names", &LpProblem::row_names, "The name of each row.")
        .def_rw("obj_offset", &LpProblem::obj_offset, "A constant added to the objective.")
        .def("has_integers", &LpProblem::hasIntegers,
             "Whether any column is integer, binary or semi-integer.");

    // LP solves and warm starts (#639, #649). Nothing here changes a default:
    // the basis store solves only what is passed to its own solve().
    using mipx::BasisStatus;
    using mipx::BasisStore;
    using mipx::BasisStoreOptions;
    using mipx::BasisStoreResult;
    using mipx::LpResult;

    nb::enum_<BasisStatus>(m, "BasisStatus", "Where a column or a row stands in a basis.")
        .value("Basic", BasisStatus::Basic)
        .value("AtLower", BasisStatus::AtLower)
        .value("AtUpper", BasisStatus::AtUpper)
        .value("Fixed", BasisStatus::Fixed, "Nonbasic, with equal bounds.")
        .value("Free", BasisStatus::Free, "Nonbasic at zero, without a finite bound.");

    nb::class_<LpResult>(m, "LpResult", "The outcome of an LP solve.")
        .def_ro("status", &LpResult::status, "How the solve ended.")
        .def_ro("objective", &LpResult::objective, "The objective value, in the model's own sense.")
        .def_ro("iterations", &LpResult::iterations, "Iterations of the simplex.")
        .def_ro("work_units", &LpResult::work_units,
                "The work done, a measure that does not depend on the machine's speed.");

    // Every getter returns a copy (a list), so no Python object refers into
    // the solver.
    nb::class_<PyDualSimplex>(m, "DualSimplexSolver",
                              "The dual simplex LP solver alone, with warm starts and duals. It "
                              "solves the model as given, without the presolve and the LP folding "
                              "of MipSolver and mipx-solve, which leave no basis of the model. "
                              "Integer columns are taken as continuous. Quiet unless "
                              "set_verbose(True).")
        .def(nb::init<>())
        .def("load", &PyDualSimplex::load, "problem"_a,
             "Load a copy of ``problem``, dropping any basis and solution. Raises ValueError "
             "when an array's length does not match num_cols or num_rows.")
        .def("solve", &PyDualSimplex::solve,
             "Solve from the current basis, or cold from a crash basis when there is none.")
        .def(
            "get_status", [](const PyDualSimplex& self) { return self.solver().getStatus(); },
            "How the last solve ended.")
        .def("get_objective", &PyDualSimplex::getObjective,
             "The objective value of the last solve. Raises RuntimeError until a solve since the "
             "last load, set_basis or clear_basis.")
        .def("get_primal_values", &PyDualSimplex::getPrimalValues,
             "The value of each column. Raises as get_objective does.")
        .def("get_dual_values", &PyDualSimplex::getDualValues,
             "The dual value of each row. Raises as get_objective does.")
        .def("get_reduced_costs", &PyDualSimplex::getReducedCosts,
             "The reduced cost of each column. Raises as get_objective does.")
        .def("get_basis", &PyDualSimplex::getBasis,
             "One BasisStatus per column, then one per row, of the loaded model; empty "
             "until a solve or set_basis since the last load or clear_basis.")
        .def("set_basis", &PyDualSimplex::setBasis, "basis"_a,
             "Start the next solve from ``basis``: one BasisStatus per column, then one per "
             "row, with exactly one Basic per row. Raises ValueError otherwise, RuntimeError "
             "before a load.")
        .def("clear_basis", &PyDualSimplex::clearBasis,
             "Forget the basis, so the next solve starts cold.")
        .def(
            "set_iteration_limit",
            [](PyDualSimplex& self, mipx::Int limit) { self.solver().setIterationLimit(limit); },
            "limit"_a, "Most iterations of one solve.")
        .def(
            "get_iteration_limit",
            [](const PyDualSimplex& self) { return self.solver().getIterationLimit(); },
            "The limit set, or the default.")
        .def(
            "set_work_limit",
            [](PyDualSimplex& self, std::uint64_t limit) { self.solver().setWorkLimit(limit); },
            "limit"_a,
            "Cap on one solve's work count (deterministic: ticks plus factorization work), "
            "0 for none (the default); reaching it ends the solve as IterLimit.")
        .def(
            "get_work_limit", [](const PyDualSimplex& self) { return self.solver().workLimit(); },
            "The limit set, 0 for none.")
        .def(
            "solve_work", [](const PyDualSimplex& self) { return self.solver().solveWork(); },
            "The work count of the last solve.")
        .def(
            "setup_work", [](const PyDualSimplex& self) { return self.solver().setupWork(); },
            "The last solve's work count before its first iteration's limit check.")
        .def("set_time_limit", &PyDualSimplex::setTimeLimit, "seconds"_a,
             "Wall-clock limit per solve; negative for none (the default).")
        .def(
            "set_verbose",
            [](PyDualSimplex& self, bool verbose) { self.solver().setVerbose(verbose); },
            "verbose"_a, "Print the log; off by default.");

    nb::enum_<BasisStoreOptions::Pick>(m, "BasisStorePick", "Which stored basis starts a solve.")
        .value("Latest", BasisStoreOptions::Pick::Latest, "The last one stored.")
        .value("Nearest", BasisStoreOptions::Pick::Nearest,
               "The one whose model is closest in costs, sides and bounds.");

    nb::class_<BasisStoreOptions>(m, "BasisStoreOptions", "Options of a BasisStore.")
        .def(nb::init<>())
        .def_rw("capacity", &BasisStoreOptions::capacity,
                "Optimal bases kept per structure, the oldest evicted first.")
        .def_rw("pick", &BasisStoreOptions::pick,
                "Which stored basis starts the next member: Latest or Nearest.")
        .def_rw("guard_share", &BasisStoreOptions::guard_share,
                "A warm solve is capped at max(guard_floor, ceil(share * E)) iterations, E "
                "the family's mean cold iterations, and at max(guard_floor * W / E, "
                "ceil(share * W)) work, W their mean work; at either cap it is solved cold. "
                "share is guard_share, times guard_proven_factor where that applies. Must be 0 "
                "or more.")
        .def_rw("guard_floor", &BasisStoreOptions::guard_floor,
                "The least cap on a warm solve, in iterations; see guard_share.")
        .def_rw("guard_proven_factor", &BasisStoreOptions::guard_proven_factor,
                "Multiplies guard_share for a family's first warm solve, while its warm solves "
                "end within their cap, and for one member after every guard_retry in a row "
                "that did not. Must be finite and 1 or more.")
        .def_rw("guard_retry", &BasisStoreOptions::guard_retry,
                "With 0, misses alone never bring the larger share back, only a warm solve "
                "that ends within its cap. Must be 0 or more.")
        .def_rw("guard_presolve_growth", &BasisStoreOptions::guard_presolve_growth,
                "A dropped start's member is presolved again for its cold solve when its LP has "
                "more than this factor times the rows or columns of the family's last one "
                "presolved without a start, for a member that ended Optimal, and the time limit "
                "has not passed. Must be 1 or more; infinity never does.");

    // `result` is a view into the BasisStoreResult (def_ro's reference_internal),
    // which it keeps alive; the vectors are copied into lists.
    nb::class_<BasisStoreResult>(m, "BasisStoreResult", "The outcome of one BasisStore.solve call.")
        .def_ro("result", &BasisStoreResult::result,
                "The status, the iterations of every solve, and the objective: on the model as "
                "given when Optimal, else on the LP that was solved.")
        .def_ro("primals", &BasisStoreResult::primals, "The optimal point, else empty.")
        .def_ro("violation", &BasisStoreResult::violation,
                "The largest violation of the model by ``primals``.")
        .def_ro("key_matched", &BasisStoreResult::key_matched,
                "The store held a basis of this structure.")
        .def_ro("warm_started", &BasisStoreResult::warm_started,
                "The solve started from a stored basis.")
        .def_ro("guard_fired", &BasisStoreResult::guard_fired,
                "The warm solve reached its cap, and the LP was solved cold.")
        .def_ro("presolved", &BasisStoreResult::presolved, "The LP was solved after presolve.")
        .def_ro("presolved_again", &BasisStoreResult::presolved_again,
                "The LP was presolved again for the cold solve.")
        .def_ro("resolved_without_presolve", &BasisStoreResult::resolved_without_presolve,
                "The LP was solved again without presolve.")
        .def_ro("picked_age", &BasisStoreResult::picked_age,
                "The age of the picked basis: 0 for the latest, -1 for none.")
        .def_ro("pick_distance", &BasisStoreResult::pick_distance,
                "The distance of the picked basis's model.")
        .def_ro("warm_iterations", &BasisStoreResult::warm_iterations,
                "Iterations of the warm solve.")
        .def_ro("cap", &BasisStoreResult::cap, "The cap on the iterations of the warm solve.")
        .def_ro("work", &BasisStoreResult::work, "The work count of every solve.")
        .def_ro("warm_work", &BasisStoreResult::warm_work, "The work count of the warm solve.")
        .def_ro("work_cap", &BasisStoreResult::work_cap,
                "The cap on the work of the warm solve, 0 for none.")
        .def_ro("work_cap_fired", &BasisStoreResult::work_cap_fired,
                "The warm solve reached its work cap before its iteration cap.")
        .def_ro("warm_setup_work", &BasisStoreResult::warm_setup_work,
                "The work of the warm solve before its first iteration.")
        .def_ro("warm_skipped", &BasisStoreResult::warm_skipped,
                "A basis was there but not tried, as its setup alone takes the cap.")
        .def_ro("start_basics_kept", &BasisStoreResult::start_basics_kept,
                "Basic entries of the stored basis that were used.")
        .def_ro("start_basics_dropped", &BasisStoreResult::start_basics_dropped,
                "Basic entries of the stored basis that were not used.");

    nb::class_<BasisStore>(m, "BasisStore",
                           "An opt-in store of optimal bases for repeated solves of LPs of one "
                           "structure: same dimensions, sparsity pattern, and bound and side "
                           "types, with costs, sides and finite bounds that move.")
        .def(nb::init<BasisStoreOptions>(), "options"_a = BasisStoreOptions{},
             "Raises ValueError when options.guard_share or guard_retry is negative, or "
             "guard_proven_factor is below 1 or not finite, or guard_presolve_growth is below "
             "1 or NaN.")
        .def(
            "solve",
            [](BasisStore& self, const LpProblem& problem, mipx::Int iteration_limit,
               double time_limit) {
                checkSizes(problem);
                mipx::DualSimplexOptions options;
                options.max_solve_seconds = time_limit;
                return self.solve(problem, options, iteration_limit);
            },
            "problem"_a, "iteration_limit"_a = std::numeric_limits<mipx::Int>::max(),
            "time_limit"_a = -1.0,
            "Solve the LP relaxation of ``problem`` with the dual simplex, warm from a stored "
            "basis of its structure if there is one, and store its optimal basis. "
            "iteration_limit holds per solve, time_limit (negative for none) for the call. "
            "Raises ValueError on mismatched array lengths, semi-continuous columns, SOS or "
            "indicators.")
        .def_static("structure_key", &BasisStore::structureKey, "problem"_a,
                    "The key under which the bases of models like ``problem`` are stored.")
        .def("size", &BasisStore::size, "key"_a, "Bases stored under ``key``.")
        .def("num_keys", &BasisStore::numKeys, "The number of structures in the store.")
        .def("clear", &BasisStore::clear, "Forget every basis.")
        .def(
            "options", [](const BasisStore& self) { return self.options(); },
            "A copy of the store's options; changing it changes nothing in the store.");

    nb::enum_<mipx::ModelFormat>(m, "ModelFormat", "The format of a model file.")
        .value("Auto", mipx::ModelFormat::Auto,
               "By the name: LP if it ends in .lp, before any .gz or .bz2, else MPS.")
        .value("Mps", mipx::ModelFormat::Mps)
        .value("Lp", mipx::ModelFormat::Lp);

    // A ValueError: the file was readable, its content is not the format it
    // was read as. Plain I/O failures stay RuntimeError.
    nb::exception<mipx::ModelFormatError>(m, "ModelFormatError", PyExc_ValueError).attr("__doc__") =
        "The file is not in the format it was read as.";

    // Every reader goes through readModel(), which refuses a file that is not
    // in the format it is read as. The bare readers would parse such a file to
    // an empty or nonsense model without complaint (issues #198, #214).
    m.def(
        "read_model",
        [](const std::string& filename, mipx::ModelFormat format) {
            return mipx::readModel(filename, format);
        },
        "filename"_a, "format"_a = mipx::ModelFormat::Auto,
        "Read a model from disk. With format=Auto the reader is chosen from the file "
        "extension (.lp is CPLEX LP, anything else MPS, past any .gz/.bz2 suffix). "
        "Raises ModelFormatError when the file is not in that format.");
    m.def(
        "read_mps",
        [](const std::string& filename) {
            return mipx::readModel(filename, mipx::ModelFormat::Mps);
        },
        "filename"_a,
        "Read an MPS model from disk. Raises ModelFormatError when the file is not MPS.");
    m.def(
        "read_lp",
        [](const std::string& filename) {
            return mipx::readModel(filename, mipx::ModelFormat::Lp);
        },
        "filename"_a,
        "Read a CPLEX LP model from disk. Raises ModelFormatError when the file is not LP.");
    m.def("write_mps", &mipx::writeMps, "filename"_a, "problem"_a, "Write a model to MPS format.");

    nb::class_<MipPreRootStats>(m, "MipPreRootStats",
                                "Counters of the heuristics that run before the root LP: "
                                "feasibility jump (fj), fix-propagate-repair (fpr), local search "
                                "(local_mip) and those that use a few LP iterations (lp_light).")
        .def_ro("enabled", &MipPreRootStats::enabled)
        .def_ro("lp_light_enabled", &MipPreRootStats::lp_light_enabled)
        .def_ro("lp_light_available", &MipPreRootStats::lp_light_available)
        .def_ro("portfolio_enabled", &MipPreRootStats::portfolio_enabled)
        .def_ro("rounds", &MipPreRootStats::rounds)
        .def_ro("calls", &MipPreRootStats::calls)
        .def_ro("improvements", &MipPreRootStats::improvements)
        .def_ro("feasible_found", &MipPreRootStats::feasible_found)
        .def_ro("early_stops", &MipPreRootStats::early_stops)
        .def_ro("portfolio_epochs", &MipPreRootStats::portfolio_epochs)
        .def_ro("portfolio_wins", &MipPreRootStats::portfolio_wins)
        .def_ro("portfolio_stagnant", &MipPreRootStats::portfolio_stagnant)
        .def_ro("fj_calls", &MipPreRootStats::fj_calls)
        .def_ro("fpr_calls", &MipPreRootStats::fpr_calls)
        .def_ro("local_mip_calls", &MipPreRootStats::local_mip_calls)
        .def_ro("lp_light_calls", &MipPreRootStats::lp_light_calls)
        .def_ro("lp_light_fpr_calls", &MipPreRootStats::lp_light_fpr_calls)
        .def_ro("lp_light_diving_calls", &MipPreRootStats::lp_light_diving_calls)
        .def_ro("fj_improvements", &MipPreRootStats::fj_improvements)
        .def_ro("fpr_improvements", &MipPreRootStats::fpr_improvements)
        .def_ro("local_mip_improvements", &MipPreRootStats::local_mip_improvements)
        .def_ro("lp_light_fpr_improvements", &MipPreRootStats::lp_light_fpr_improvements)
        .def_ro("lp_light_diving_improvements", &MipPreRootStats::lp_light_diving_improvements)
        .def_ro("lp_light_lp_solves", &MipPreRootStats::lp_light_lp_solves)
        .def_ro("lp_light_lp_iterations", &MipPreRootStats::lp_light_lp_iterations)
        .def_ro("work_units", &MipPreRootStats::work_units)
        .def_ro("lp_light_lp_work", &MipPreRootStats::lp_light_lp_work)
        .def_ro("fj_reward", &MipPreRootStats::fj_reward)
        .def_ro("fpr_reward", &MipPreRootStats::fpr_reward)
        .def_ro("local_mip_reward", &MipPreRootStats::local_mip_reward)
        .def_ro("lp_light_fpr_reward", &MipPreRootStats::lp_light_fpr_reward)
        .def_ro("lp_light_diving_reward", &MipPreRootStats::lp_light_diving_reward)
        .def_ro("effort_scale_final", &MipPreRootStats::effort_scale_final)
        .def_ro("time_seconds", &MipPreRootStats::time_seconds)
        .def_ro("time_to_first_feasible", &MipPreRootStats::time_to_first_feasible)
        .def_ro("incumbent_at_root", &MipPreRootStats::incumbent_at_root);

    nb::class_<MipResult>(m, "MipResult", "The outcome of a MIP solve.")
        .def_ro("status", &MipResult::status, "How the solve ended.")
        .def_ro("objective", &MipResult::objective,
                "The objective value of the best point, in the model's own sense.")
        .def_ro("best_bound", &MipResult::best_bound, "The bound proven on the optimum.")
        .def_ro("gap", &MipResult::gap,
                "The relative gap between ``objective`` and ``best_bound``.")
        .def_ro("nodes", &MipResult::nodes, "Nodes of the search tree.")
        .def_ro("lp_iterations", &MipResult::lp_iterations, "Iterations of every LP.")
        .def_ro("work_units", &MipResult::work_units,
                "The work done, a measure that does not depend on the machine's speed.")
        .def_ro("time_seconds", &MipResult::time_seconds, "Wall-clock seconds.")
        .def_ro("solution", &MipResult::solution,
                "The value of each column in the best point; empty without one.");

    nb::class_<PyMipSolver>(m, "MipSolver",
                            "The branch-and-cut solver. A setter does what the option of "
                            "mipx-solve it names does, with the same default; the options page "
                            "has them all.")
        .def(nb::init<>())
        .def("set_sos1_native_branching", &MipSolver::setSos1NativeBranching, "enabled"_a,
             "The option ``--sos1-native-branching``, for the next load.")
        .def("set_sos2_adjacent_intervals", &MipSolver::setSos2AdjacentIntervals, "enabled"_a,
             "The option ``--sos2-adjacent-intervals``, for the next load.")
        .def("set_sos2_native_branching", &MipSolver::setSos2NativeBranching, "enabled"_a,
             "The option ``--sos2-native-branching``, for the next load. Overrides "
             "set_sos2_adjacent_intervals.")
        .def("set_sos2_propagation", &MipSolver::setSos2Propagation, "enabled"_a,
             "The option ``--sos2-propagation``.")
        .def("load", &PyMipSolver::load, "problem"_a, "Load a copy of ``problem``.")
        .def("solve", &PyMipSolver::solve, "Solve the loaded model.")
        .def("set_node_limit", &MipSolver::setNodeLimit, "limit"_a,
             "The option ``--node-limit``: most nodes of the search tree; 10000000 by default.")
        .def("set_time_limit", &PyMipSolver::setTimeLimit, "seconds"_a.none(),
             "The option ``--time-limit``: wall-clock limit in seconds. None, the default, is 3600 "
             "on a MIP and no limit on an LP.")
        .def("set_gap_tolerance", &MipSolver::setGapTolerance, "tol"_a,
             "The option ``--gap-tol``: the relative gap at which the search stops; 1e-4 by "
             "default.")
        .def("set_verbose", &MipSolver::setVerbose, "verbose"_a,
             "The option ``--verbose``: print the log; on by default.")
        .def("set_presolve", &MipSolver::setPresolve, "enabled"_a, "The option ``--presolve``.")
        .def("set_lp_folding", &PyMipSolver::setLpFolding, "enabled"_a,
             "The option ``--lp-folding``; on by default. No effect on a MIP.")
        .def("set_cuts_enabled", &MipSolver::setCutsEnabled, "enabled"_a, "The option ``--cuts``.")
        .def("set_tree_cuts_enabled", &MipSolver::setTreeCutsEnabled, "enabled"_a,
             "The option ``--tree-cuts``.")
        .def("set_tree_cut_propagation_enabled", &MipSolver::setTreeCutPropagationEnabled,
             "enabled"_a, "The option ``--tree-cut-propagation``.")
        .def("set_root_cut_recheck", &MipSolver::setRootCutRecheck, "enabled"_a,
             "The option ``--root-cut-recheck``.")
        .def("set_root_cut_orthogonal_selection", &MipSolver::setRootCutOrthogonalSelection,
             "enabled"_a, "The option ``--root-cut-orthogonal-selection``.")
        .def("set_root_cut_retry_backoff", &MipSolver::setRootCutRetryBackoff, "enabled"_a,
             "The option ``--root-cut-retry-backoff``.")
        .def("set_root_cut_propagation_enabled", &MipSolver::setRootCutPropagationEnabled,
             "enabled"_a, "The option ``--root-cut-propagation``.")
        .def("set_root_cut_inference_enabled", &MipSolver::setRootCutInferenceEnabled, "enabled"_a,
             "The option ``--root-cut-inference``.")
        .def("set_root_inactive_cut_propagation_enabled",
             &MipSolver::setRootInactiveCutPropagationEnabled, "enabled"_a,
             "The option ``--root-inactive-cut-propagation``.")
        .def("set_root_cutoff_feedback_enabled", &MipSolver::setRootCutoffFeedbackEnabled,
             "enabled"_a, "The option ``--root-cutoff-feedback``.")
        .def("set_propagation_scheduler_enabled", &MipSolver::setPropagationSchedulerEnabled,
             "enabled"_a, "The option ``--propagation-scheduler``.")
        .def("set_root_cut_propagation_row_budget", &MipSolver::setRootCutPropagationRowBudget,
             "visits"_a, "The option ``--root-cut-propagation-row-budget``.")
        .def("set_root_flow_cover_enabled", &MipSolver::setRootFlowCoverEnabled, "enabled"_a,
             "The option ``--root-flow-cover``.")
        .def("set_root_aggregate_cuts", &MipSolver::setRootAggregateCuts, "enabled"_a,
             "The option ``--root-aggregate-cuts``.")
        .def("set_num_threads", &MipSolver::setNumThreads, "threads"_a,
             "The option ``--threads``: threads of the search; 1 by default. The package is built "
             "without parallel search, "
             "so leave it at 1.")
        .def("set_root_lp_policy", &MipSolver::setRootLpPolicy, "policy"_a,
             "The method that solves a MIP's root LP: the options ``--dual``, the default, "
             "``--barrier``, ``--pdlp`` and ``--concurrent-root``. An LP is solved by the dual "
             "simplex.")
        .def("set_parallel_mode", &MipSolver::setParallelMode, "mode"_a,
             "The option ``--parallel-mode``.")
        .def("set_heuristic_mode", &MipSolver::setHeuristicMode, "mode"_a,
             "As set_parallel_mode, under an older name.")
        .def("set_heuristic_seed", &MipSolver::setHeuristicSeed, "seed"_a,
             "The option ``--seed``: the random seed of the heuristics; 1 by default.")
        .def("set_root_feasibility_jump_restarts", &MipSolver::setRootFeasibilityJumpRestarts,
             "restarts"_a, "The option ``--root-feasjump-restarts``.")
        .def("set_root_lp_rounding_iter_limit", &MipSolver::setRootLpRoundingIterLimit,
             "iterations"_a, "The option ``--root-lp-rounding-iterations``.")
        .def("set_pre_root_feasibility_jump_enabled", &MipSolver::setPreRootFeasibilityJumpEnabled,
             "enabled"_a, "The option ``--pre-root-fj``.")
        .def("set_pre_root_feasibility_jump_fresh_retries",
             &MipSolver::setPreRootFeasibilityJumpFreshRetries, "retries"_a,
             "The option ``--pre-root-fj-fresh-retries``.")
        .def("set_pre_root_feasibility_jump_fresh_work",
             &MipSolver::setPreRootFeasibilityJumpFreshWork, "per_nonzero"_a,
             "The option ``--pre-root-fj-fresh-work``.")
        .def("set_pre_root_feasibility_jump_objective_work",
             &MipSolver::setPreRootFeasibilityJumpObjectiveWork, "per_nonzero"_a,
             "The option ``--pre-root-fj-objective-work``.")
        .def("set_pre_root_local_mip_enabled", &MipSolver::setPreRootLocalMipEnabled, "enabled"_a,
             "The option ``--pre-root-local-mip``.")
        .def("set_pre_root_local_mip_work", &MipSolver::setPreRootLocalMipWork, "millions"_a,
             "The option ``--pre-root-local-mip-work``.")
        .def("set_pre_root_local_mip_improve", &MipSolver::setPreRootLocalMipImprove, "enabled"_a,
             "The option ``--pre-root-local-mip-improve``.")
        .def("set_pre_root_set_search_enabled", &MipSolver::setPreRootSetSearchEnabled, "enabled"_a,
             "The option ``--pre-root-set-search``.")
        .def("set_pre_root_set_search_work", &MipSolver::setPreRootSetSearchWork, "millions"_a,
             "The option ``--pre-root-set-search-work``.")
        .def("set_gpu_improve_enabled", &MipSolver::setGpuImproveEnabled, "enabled"_a,
             "The option ``--gpu-improve``.")
        .def("set_gpu_improve_lp_points_enabled", &MipSolver::setGpuImproveLpPointsEnabled,
             "enabled"_a, "The option ``--gpu-improve-lp-points``.")
        .def("set_gpu_improve_repeatable", &MipSolver::setGpuImproveRepeatable, "enabled"_a,
             "The option ``--gpu-improve-repeatable``.")
        .def("set_feasibility_jump_before_presolve", &MipSolver::setFeasibilityJumpBeforePresolve,
             "enabled"_a, "The option ``--loaded-fj``.")
        .def("set_pre_root_lpfree_enabled", &MipSolver::setPreRootLpFreeEnabled, "enabled"_a,
             "The option ``--pre-root-lpfree``.")
        .def("set_pre_root_lplight_enabled", &MipSolver::setPreRootLpLightEnabled, "enabled"_a,
             "The option ``--pre-root-lplight``.")
        .def("set_pre_root_portfolio_enabled", &MipSolver::setPreRootPortfolioEnabled, "enabled"_a,
             "The option ``--pre-root-portfolio``.")
        .def("set_search_profile", &PyMipSolver::setSearchProfile, "profile"_a,
             "The options ``--search-stable``, ``--search-default`` and ``--search-aggressive``. "
             "By default Default on one thread, else Aggressive.")
        .def("has_lplight_capability", &MipSolver::hasLpLightCapability,
             "Whether this build has the heuristics of set_pre_root_lplight_enabled.")
        .def(
            "get_pre_root_stats",
            [](const PyMipSolver& solver) { return solver.getPreRootStats(); },
            "Counters of the last solve's heuristics before the root LP.")
        .def("_settings", &PyMipSolver::settings,
             "The settings of the next solve, by the option of mipx-solve; for the tests.");

    const auto solve_file =
        [](const std::string& filename, mipx::Int node_limit, std::optional<double> time_limit,
           double gap_tolerance, bool verbose, bool presolve, bool cuts, mipx::Int threads,
           HeuristicRuntimeMode heuristic_mode, std::uint64_t heuristic_seed,
           mipx::ModelFormat format, bool sos2_adjacent_intervals, bool sos2_native_branching,
           bool sos2_propagation, bool sos1_native_branching) {
            auto model = mipx::readModel(filename, format);
            PyMipSolver solver;
            solver.setNodeLimit(node_limit);
            solver.setTimeLimit(time_limit);
            solver.setGapTolerance(gap_tolerance);
            solver.setVerbose(verbose);
            solver.setPresolve(presolve);
            solver.setCutsEnabled(cuts);
            solver.setNumThreads(threads);
            solver.setHeuristicMode(heuristic_mode);
            solver.setHeuristicSeed(heuristic_seed);
            solver.setSos1NativeBranching(sos1_native_branching);
            solver.setSos2AdjacentIntervals(sos2_adjacent_intervals);
            solver.setSos2NativeBranching(sos2_native_branching);
            solver.setSos2Propagation(sos2_propagation);
            solver.load(model);
            return solver.solve();
        };

    const MipSolver defaults;
    const auto default_mode = defaults.getParallelMode() == ParallelMode::Opportunistic
                                  ? HeuristicRuntimeMode::Opportunistic
                                  : HeuristicRuntimeMode::Deterministic;
    m.def(
        "solve_file", solve_file, "filename"_a, "node_limit"_a = defaults.getNodeLimit(),
        "time_limit"_a = nb::none(), "gap_tolerance"_a = defaults.getGapTolerance(),
        "verbose"_a = false, "presolve"_a = defaults.getPresolve(),
        "cuts"_a = defaults.getCutsEnabled(), "threads"_a = defaults.getNumThreads(),
        "heuristic_mode"_a = default_mode, "heuristic_seed"_a = defaults.getHeuristicSeed(),
        "format"_a = mipx::ModelFormat::Auto,
        "sos2_adjacent_intervals"_a = defaults.getSos2AdjacentIntervals(),
        "sos2_native_branching"_a = defaults.getSos2NativeBranching(),
        "sos2_propagation"_a = defaults.getSos2Propagation(),
        "sos1_native_branching"_a = defaults.getSos1NativeBranching(),
        "Read a model file (see read_model) and solve it as mipx-solve does, without the log. The "
        "arguments are as the setters of MipSolver; time_limit=None is 3600 seconds on a MIP and "
        "no limit on an LP.");

    // The historical name. It never implied MPS-only in practice -- it now
    // reads like solve_file, so an .lp path is solved as LP rather than parsed
    // as MPS into an empty model -- and is kept so existing scripts keep
    // working.
    m.def("solve_mps", solve_file, "filename"_a, "node_limit"_a = defaults.getNodeLimit(),
          "time_limit"_a = nb::none(), "gap_tolerance"_a = defaults.getGapTolerance(),
          "verbose"_a = false, "presolve"_a = defaults.getPresolve(),
          "cuts"_a = defaults.getCutsEnabled(), "threads"_a = defaults.getNumThreads(),
          "heuristic_mode"_a = default_mode, "heuristic_seed"_a = defaults.getHeuristicSeed(),
          "format"_a = mipx::ModelFormat::Auto,
          "sos2_adjacent_intervals"_a = defaults.getSos2AdjacentIntervals(),
          "sos2_native_branching"_a = defaults.getSos2NativeBranching(),
          "sos2_propagation"_a = defaults.getSos2Propagation(),
          "sos1_native_branching"_a = defaults.getSos1NativeBranching(),
          "Alias of solve_file, kept for compatibility.");
}
