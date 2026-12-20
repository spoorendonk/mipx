#include "mipx/basis_store.h"
#include "mipx/dual_simplex.h"
#include "mipx/heuristic_runtime.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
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
        solver_.load(problem);  // copies the model; nothing refers to `problem` after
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

    nb::enum_<Status>(m, "Status")
        .value("Optimal", Status::Optimal)
        .value("Infeasible", Status::Infeasible)
        .value("Unbounded", Status::Unbounded)
        .value("IterLimit", Status::IterLimit)
        .value("TimeLimit", Status::TimeLimit)
        .value("NodeLimit", Status::NodeLimit)
        .value("Error", Status::Error)
        .value("ObjectiveCutoff", Status::ObjectiveCutoff);

    nb::enum_<Sense>(m, "Sense")
        .value("Minimize", Sense::Minimize)
        .value("Maximize", Sense::Maximize);

    nb::enum_<VarType>(m, "VarType")
        .value("Continuous", VarType::Continuous)
        .value("Integer", VarType::Integer)
        .value("Binary", VarType::Binary)
        .value("SemiContinuous", VarType::SemiContinuous)
        .value("SemiInteger", VarType::SemiInteger);

    nb::enum_<RootLpPolicy>(m, "RootLpPolicy")
        .value("DualDefault", RootLpPolicy::DualDefault)
        .value("BarrierRoot", RootLpPolicy::BarrierRoot)
        .value("PdlpRoot", RootLpPolicy::PdlpRoot)
        .value("ConcurrentRootExperimental", RootLpPolicy::ConcurrentRootExperimental);

    nb::enum_<SearchProfile>(m, "SearchProfile")
        .value("Stable", SearchProfile::Stable)
        .value("Default", SearchProfile::Default)
        .value("Aggressive", SearchProfile::Aggressive);

    nb::enum_<ParallelMode>(m, "ParallelMode")
        .value("Deterministic", ParallelMode::Deterministic)
        .value("Opportunistic", ParallelMode::Opportunistic);

    nb::enum_<HeuristicRuntimeMode>(m, "HeuristicRuntimeMode")
        .value("Deterministic", HeuristicRuntimeMode::Deterministic)
        .value("Opportunistic", HeuristicRuntimeMode::Opportunistic);

    nb::class_<LpProblem>(m, "LpProblem")
        .def(nb::init<>())
        .def_rw("name", &LpProblem::name)
        .def_rw("sense", &LpProblem::sense)
        .def_rw("num_cols", &LpProblem::num_cols)
        .def_rw("obj", &LpProblem::obj)
        .def_rw("col_lower", &LpProblem::col_lower)
        .def_rw("col_upper", &LpProblem::col_upper)
        .def_rw("col_type", &LpProblem::col_type)
        .def_rw("col_names", &LpProblem::col_names)
        .def_rw("num_rows", &LpProblem::num_rows)
        .def_rw("row_lower", &LpProblem::row_lower)
        .def_rw("row_upper", &LpProblem::row_upper)
        .def_rw("row_names", &LpProblem::row_names)
        .def_rw("obj_offset", &LpProblem::obj_offset)
        .def("has_integers", &LpProblem::hasIntegers);

    // LP solves and warm starts (#639, #649). Nothing here changes a default:
    // the basis store solves only what is passed to its own solve().
    using mipx::BasisStatus;
    using mipx::BasisStore;
    using mipx::BasisStoreOptions;
    using mipx::BasisStoreResult;
    using mipx::LpResult;

    nb::enum_<BasisStatus>(m, "BasisStatus")
        .value("Basic", BasisStatus::Basic)
        .value("AtLower", BasisStatus::AtLower)
        .value("AtUpper", BasisStatus::AtUpper)
        .value("Fixed", BasisStatus::Fixed)
        .value("Free", BasisStatus::Free);

    nb::class_<LpResult>(m, "LpResult")
        .def_ro("status", &LpResult::status)
        .def_ro("objective", &LpResult::objective)
        .def_ro("iterations", &LpResult::iterations)
        .def_ro("work_units", &LpResult::work_units);

    // Every getter returns a copy (a list), so no Python object refers into
    // the solver.
    nb::class_<PyDualSimplex>(m, "DualSimplexSolver",
                              "The dual simplex LP solver. Integer columns are taken as "
                              "continuous. Quiet unless set_verbose(True).")
        .def(nb::init<>())
        .def("load", &PyDualSimplex::load, "problem"_a,
             "Load a copy of `problem`, dropping any basis and solution. Raises ValueError "
             "when an array's length does not match num_cols or num_rows.")
        .def("solve", &PyDualSimplex::solve,
             "Solve from the current basis, or cold from a crash basis when there is none.")
        .def("get_status", [](const PyDualSimplex& self) { return self.solver().getStatus(); })
        // The value getters raise RuntimeError until a solve since the last
        // load, set_basis or clear_basis.
        .def("get_objective", &PyDualSimplex::getObjective)
        .def("get_primal_values", &PyDualSimplex::getPrimalValues)
        .def("get_dual_values", &PyDualSimplex::getDualValues)
        .def("get_reduced_costs", &PyDualSimplex::getReducedCosts)
        .def("get_basis", &PyDualSimplex::getBasis,
             "One BasisStatus per column, then one per row, of the loaded model; empty "
             "until a solve or set_basis since the last load or clear_basis.")
        .def("set_basis", &PyDualSimplex::setBasis, "basis"_a,
             "Start the next solve from `basis`: one BasisStatus per column, then one per "
             "row, with exactly one Basic per row. Raises ValueError otherwise, RuntimeError "
             "before a load.")
        .def("clear_basis", &PyDualSimplex::clearBasis,
             "Forget the basis, so the next solve starts cold.")
        .def(
            "set_iteration_limit",
            [](PyDualSimplex& self, mipx::Int limit) { self.solver().setIterationLimit(limit); },
            "limit"_a)
        .def("get_iteration_limit",
             [](const PyDualSimplex& self) { return self.solver().getIterationLimit(); })
        .def(
            "set_work_limit",
            [](PyDualSimplex& self, std::uint64_t limit) { self.solver().setWorkLimit(limit); },
            "limit"_a,
            "Cap on one solve's work count (deterministic: ticks plus factorization work), "
            "0 for none (the default); reaching it ends the solve as IterLimit.")
        .def("get_work_limit", [](const PyDualSimplex& self) { return self.solver().workLimit(); })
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
            "verbose"_a);

    nb::enum_<BasisStoreOptions::Pick>(m, "BasisStorePick")
        .value("Latest", BasisStoreOptions::Pick::Latest)
        .value("Nearest", BasisStoreOptions::Pick::Nearest);

    nb::class_<BasisStoreOptions>(m, "BasisStoreOptions")
        .def(nb::init<>())
        .def_rw("capacity", &BasisStoreOptions::capacity,
                "K: optimal bases kept per structure, the oldest evicted first.")
        .def_rw("pick", &BasisStoreOptions::pick,
                "Which stored basis starts the next member: Latest or Nearest.")
        .def_rw("guard_share", &BasisStoreOptions::guard_share,
                "A warm solve is capped at max(guard_floor, ceil(share * E)) iterations, E "
                "the family's mean cold iterations, and at max(guard_floor * W / E, "
                "ceil(share * W)) work, W their mean work; at either cap it is solved cold. "
                "share is guard_share, times guard_proven_factor where that applies. Must be 0 "
                "or more.")
        .def_rw("guard_floor", &BasisStoreOptions::guard_floor)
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
    nb::class_<BasisStoreResult>(m, "BasisStoreResult")
        .def_ro("result", &BasisStoreResult::result)
        .def_ro("primals", &BasisStoreResult::primals)
        .def_ro("violation", &BasisStoreResult::violation)
        .def_ro("key_matched", &BasisStoreResult::key_matched)
        .def_ro("warm_started", &BasisStoreResult::warm_started)
        .def_ro("guard_fired", &BasisStoreResult::guard_fired)
        .def_ro("presolved", &BasisStoreResult::presolved)
        .def_ro("presolved_again", &BasisStoreResult::presolved_again)
        .def_ro("resolved_without_presolve", &BasisStoreResult::resolved_without_presolve)
        .def_ro("picked_age", &BasisStoreResult::picked_age)
        .def_ro("pick_distance", &BasisStoreResult::pick_distance)
        .def_ro("warm_iterations", &BasisStoreResult::warm_iterations)
        .def_ro("cap", &BasisStoreResult::cap)
        .def_ro("work", &BasisStoreResult::work)
        .def_ro("warm_work", &BasisStoreResult::warm_work)
        .def_ro("work_cap", &BasisStoreResult::work_cap)
        .def_ro("work_cap_fired", &BasisStoreResult::work_cap_fired)
        .def_ro("warm_setup_work", &BasisStoreResult::warm_setup_work)
        .def_ro("warm_skipped", &BasisStoreResult::warm_skipped)
        .def_ro("start_basics_kept", &BasisStoreResult::start_basics_kept)
        .def_ro("start_basics_dropped", &BasisStoreResult::start_basics_dropped);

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
            "Solve the LP relaxation of `problem` with the dual simplex, warm from a stored "
            "basis of its structure if there is one, and store its optimal basis. "
            "iteration_limit holds per solve, time_limit (negative for none) for the call. "
            "Raises ValueError on mismatched array lengths, semi-continuous columns, SOS or "
            "indicators.")
        .def_static("structure_key", &BasisStore::structureKey, "problem"_a)
        .def("size", &BasisStore::size, "key"_a, "Bases stored under `key`.")
        .def("num_keys", &BasisStore::numKeys)
        .def("clear", &BasisStore::clear)
        .def(
            "options", [](const BasisStore& self) { return self.options(); },
            "A copy of the store's options; changing it changes nothing in the store.");

    nb::enum_<mipx::ModelFormat>(m, "ModelFormat")
        .value("Auto", mipx::ModelFormat::Auto)
        .value("Mps", mipx::ModelFormat::Mps)
        .value("Lp", mipx::ModelFormat::Lp);

    // A ValueError: the file was readable, its content is not the format it
    // was read as. Plain I/O failures stay RuntimeError.
    nb::exception<mipx::ModelFormatError>(m, "ModelFormatError", PyExc_ValueError);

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

    nb::class_<MipPreRootStats>(m, "MipPreRootStats")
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

    nb::class_<MipResult>(m, "MipResult")
        .def_ro("status", &MipResult::status)
        .def_ro("objective", &MipResult::objective)
        .def_ro("best_bound", &MipResult::best_bound)
        .def_ro("gap", &MipResult::gap)
        .def_ro("nodes", &MipResult::nodes)
        .def_ro("lp_iterations", &MipResult::lp_iterations)
        .def_ro("work_units", &MipResult::work_units)
        .def_ro("time_seconds", &MipResult::time_seconds)
        .def_ro("solution", &MipResult::solution);

    nb::class_<MipSolver>(m, "MipSolver")
        .def(nb::init<>())
        .def("set_sos1_native_branching", &MipSolver::setSos1NativeBranching, "enabled"_a,
             "Branch directly on eligible SOS1 sets on subsequent loads.")
        .def("set_sos2_adjacent_intervals", &MipSolver::setSos2AdjacentIntervals, "enabled"_a,
             "Use adjacent interval selectors for SOS2 sets on subsequent loads.")
        .def("set_sos2_native_branching", &MipSolver::setSos2NativeBranching, "enabled"_a,
             "Branch directly on SOS2 sets on subsequent loads. Overrides interval selectors.")
        .def("set_sos2_propagation", &MipSolver::setSos2Propagation, "enabled"_a,
             "Apply forced-support fixings when solving models with native SOS2 sets.")
        .def("load", &MipSolver::load, "problem"_a)
        .def("solve", &MipSolver::solve)
        .def("set_node_limit", &MipSolver::setNodeLimit, "limit"_a)
        .def("set_time_limit", &MipSolver::setTimeLimit, "seconds"_a)
        .def("set_gap_tolerance", &MipSolver::setGapTolerance, "tol"_a)
        .def("set_verbose", &MipSolver::setVerbose, "verbose"_a)
        .def("set_presolve", &MipSolver::setPresolve, "enabled"_a)
        .def("set_cuts_enabled", &MipSolver::setCutsEnabled, "enabled"_a)
        .def("set_tree_cuts_enabled", &MipSolver::setTreeCutsEnabled, "enabled"_a)
        .def("set_tree_cut_propagation_enabled", &MipSolver::setTreeCutPropagationEnabled,
             "enabled"_a)
        .def("set_root_cut_recheck", &MipSolver::setRootCutRecheck, "enabled"_a)
        .def("set_root_cut_orthogonal_selection", &MipSolver::setRootCutOrthogonalSelection,
             "enabled"_a)
        .def("set_root_cut_retry_backoff", &MipSolver::setRootCutRetryBackoff, "enabled"_a)
        .def("set_root_cut_propagation_enabled", &MipSolver::setRootCutPropagationEnabled,
             "enabled"_a)
        .def("set_root_cut_inference_enabled", &MipSolver::setRootCutInferenceEnabled, "enabled"_a)
        .def("set_root_inactive_cut_propagation_enabled",
             &MipSolver::setRootInactiveCutPropagationEnabled, "enabled"_a)
        .def("set_root_cutoff_feedback_enabled", &MipSolver::setRootCutoffFeedbackEnabled,
             "enabled"_a)
        .def("set_propagation_scheduler_enabled", &MipSolver::setPropagationSchedulerEnabled,
             "enabled"_a)
        .def("set_root_cut_propagation_row_budget", &MipSolver::setRootCutPropagationRowBudget,
             "visits"_a,
             "Limit total root propagation visits, including enabled inference producers. Zero "
             "keeps only the per-round limit.")
        .def("set_root_flow_cover_enabled", &MipSolver::setRootFlowCoverEnabled, "enabled"_a)
        .def("set_root_aggregate_cuts", &MipSolver::setRootAggregateCuts, "enabled"_a)
        .def("set_num_threads", &MipSolver::setNumThreads, "threads"_a)
        .def("set_root_lp_policy", &MipSolver::setRootLpPolicy, "policy"_a)
        .def("set_parallel_mode", &MipSolver::setParallelMode, "mode"_a)
        .def("set_heuristic_mode", &MipSolver::setHeuristicMode, "mode"_a)
        .def("set_heuristic_seed", &MipSolver::setHeuristicSeed, "seed"_a)
        .def("set_root_feasibility_jump_restarts", &MipSolver::setRootFeasibilityJumpRestarts,
             "restarts"_a)
        .def("set_root_lp_rounding_iter_limit", &MipSolver::setRootLpRoundingIterLimit,
             "iterations"_a)
        .def("set_pre_root_feasibility_jump_enabled", &MipSolver::setPreRootFeasibilityJumpEnabled,
             "enabled"_a)
        .def("set_pre_root_feasibility_jump_fresh_retries",
             &MipSolver::setPreRootFeasibilityJumpFreshRetries, "retries"_a)
        .def("set_pre_root_feasibility_jump_fresh_work",
             &MipSolver::setPreRootFeasibilityJumpFreshWork, "per_nonzero"_a)
        .def("set_pre_root_feasibility_jump_objective_work",
             &MipSolver::setPreRootFeasibilityJumpObjectiveWork, "per_nonzero"_a)
        .def("set_feasibility_jump_before_presolve", &MipSolver::setFeasibilityJumpBeforePresolve,
             "enabled"_a)
        .def("set_pre_root_lpfree_enabled", &MipSolver::setPreRootLpFreeEnabled, "enabled"_a)
        .def("set_pre_root_lplight_enabled", &MipSolver::setPreRootLpLightEnabled, "enabled"_a)
        .def("set_pre_root_portfolio_enabled", &MipSolver::setPreRootPortfolioEnabled, "enabled"_a)
        .def("set_search_profile", &MipSolver::setSearchProfile, "profile"_a)
        .def("has_lplight_capability", &MipSolver::hasLpLightCapability)
        .def("get_pre_root_stats",
             [](const MipSolver& solver) { return solver.getPreRootStats(); });

    const auto solve_file = [](const std::string& filename, mipx::Int node_limit, double time_limit,
                               double gap_tolerance, bool verbose, bool presolve, bool cuts,
                               mipx::Int threads, HeuristicRuntimeMode heuristic_mode,
                               std::uint64_t heuristic_seed, mipx::ModelFormat format,
                               bool sos2_adjacent_intervals, bool sos2_native_branching,
                               bool sos2_propagation, bool sos1_native_branching) {
        auto model = mipx::readModel(filename, format);
        MipSolver solver;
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

    m.def("solve_file", solve_file, "filename"_a, "node_limit"_a = MipSolver::kDefaultNodeLimit,
          "time_limit"_a = 3600.0, "gap_tolerance"_a = 1e-4, "verbose"_a = false,
          "presolve"_a = true, "cuts"_a = true, "threads"_a = 1,
          "heuristic_mode"_a = HeuristicRuntimeMode::Deterministic, "heuristic_seed"_a = 1,
          "format"_a = mipx::ModelFormat::Auto, "sos2_adjacent_intervals"_a = false,
          "sos2_native_branching"_a = false, "sos2_propagation"_a = false,
          "sos1_native_branching"_a = false,
          "Read a model file (see read_model) and solve it with default MIP settings.");

    // The historical name. It never implied MPS-only in practice -- it now
    // reads like solve_file, so an .lp path is solved as LP rather than parsed
    // as MPS into an empty model -- and is kept so existing scripts keep
    // working.
    m.def("solve_mps", solve_file, "filename"_a, "node_limit"_a = MipSolver::kDefaultNodeLimit,
          "time_limit"_a = 3600.0, "gap_tolerance"_a = 1e-4, "verbose"_a = false,
          "presolve"_a = true, "cuts"_a = true, "threads"_a = 1,
          "heuristic_mode"_a = HeuristicRuntimeMode::Deterministic, "heuristic_seed"_a = 1,
          "format"_a = mipx::ModelFormat::Auto, "sos2_adjacent_intervals"_a = false,
          "sos2_native_branching"_a = false, "sos2_propagation"_a = false,
          "sos1_native_branching"_a = false, "Alias of solve_file, kept for compatibility.");
}
