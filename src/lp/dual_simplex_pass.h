#pragma once

// One run of the simplex from a starting basis to a verdict: the state and the
// parts of DualSimplexSolver::solveFromCurrentBasis. Internal to src/lp.

#include "mipx/dual_simplex.h"
#include "mipx/sparse_work_vector.h"
#include "nonbasic_row_matrix.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

// The status of a solve that its deadline stopped.
inline Status stoppedStatus(const Deadline& deadline) {
    return deadline.remainingSeconds() == 0.0 ? Status::TimeLimit : Status::IterLimit;
}

// The packed row entries that the ratio test leaves for the dual update. They
// outlive the pass, one set a thread, so that a short solve allocates nothing.
struct RowUpdateScratch {
    std::vector<Index> rc_upd_var;
    std::vector<Real> rc_upd_alpha;

    static RowUpdateScratch& ofThread() {
        static thread_local RowUpdateScratch buffers;
        return buffers;
    }
};

// The vectors that outlive a pass (DualSimplexSolver::pass_buffers_). A pass
// takes them over when it begins and hands them back when it ends, and
// prepare() undoes what the last one wrote, by its lists of written entries.
// So each list has to cover its vector's entries whenever a pass returns; a
// pass that an exception ends hands nothing back.
struct DualSimplexSolver::PassBuffers {
    // All vectors as a pass finds them at its start, for this many rows and
    // structurals. The costs' and the bounds' are filled where they are used.
    void prepare(Index rows, Index cols);

    // Columns the primal path's ray guard priced out (#241, #319) stay out of
    // pricing until the basis changes: guard_priced[k] == basis_epoch. Their
    // reduced costs are kept as priced, not zeroed, so the reported ones stay
    // c - A^T y of the reported duals.
    // -1 says that the guard never did so in this pass; guard_marked lists
    // the other columns.
    std::vector<Int> guard_priced;
    std::vector<Index> guard_marked;
    std::vector<Index> pivot_taboo_vars;
    // By row, see Pass::row_bounds_valid, row_x_valid and row_m_gen.
    std::vector<Real> row_lb;
    std::vector<Real> row_ub;
    std::vector<Real> row_x;
    std::vector<Real> row_m;
    // HiGHS's backtracking basis (HEkk::putBacktrackingBasis and
    // getNonsingularInverse, #860): the basis of the last
    // factorization that succeeded, with its nonbasic values and pricing
    // weights. A basis that then factors singular goes back to it, and the LU
    // takes half the updates it had until the next factorization succeeds.
    // Without it, the crash basis below starts the pass over: on pilot87 a
    // singular basis 340 primal pivots past the optimum of the perturbed
    // costs cost 14000 more iterations. The positions in both lists follow
    // from them and are not saved.
    struct BacktrackBasis {
        bool saved = false;
        bool weights_valid = false;
        bool dse_active = false;
        std::vector<Index> basis;
        std::vector<Index> nonbasic;
        std::vector<BasisStatus> var_status;
        std::vector<Real> primal;
        std::vector<Real> weights;
        std::vector<std::uint8_t> row_exact;
    } backtrack;
    // CHUZR's short list, see Pass::short_live.
    std::vector<Index> short_rows;
    std::vector<Real> short_scores;
    std::vector<Index> short_slot;
    std::vector<Real> short_nth;  // scratch of the build
    // See Pass::has_cost_perturb, costs_moved and has_cost_shift.
    std::vector<Real> cost_perturb;
    std::vector<Real> obj_at_entry;
    std::vector<Real> cost_shift;
    // Work vectors for the iteration.
    std::vector<Real> base_var_lower;
    std::vector<Real> base_var_upper;
    SparseWorkVector pivot_row_alpha;
    // See Pass::nonbasic_rows_built.
    NonbasicRowMatrix nonbasic_rows;
    std::vector<char> nonbasic_rows_mask;
    std::vector<Real> pivot_col;
    // Sparse index list of nonzero entries in pivot_col, populated after FTRAN.
    // Used by incremental infeasibility updates to avoid O(m) scans.
    std::vector<Index> pivot_col_nz;
    // Every exactly nonzero entry of pivot_col (a superset of pivot_col_nz),
    // for the primal and Devex updates, which must see the same entries a
    // dense loop does to give the same values.
    std::vector<Index> pivot_col_support;
    // The entries of pivot_col_support not in pivot_col_nz: moved by the
    // dual phase's primal update but not reclassified, so their merit is
    // refreshed on its own (#561).
    std::vector<Index> pivot_col_tiny;
    // pivot_col's pattern from its last FTRAN (pivot_col is zero elsewhere),
    // so the next column clears and is built by it, not over all rows.
    std::vector<Index> pivot_col_pattern;
    IndexSorter pivot_col_sorter;
    LuWorkVector btran_work;
    SparseWorkVector pricing_reduced_cost;
    // Columns the bound-flipping ratio test moved this iteration. A flip is
    // dual feasible only with the dual step that follows it, so a pivot
    // abandoned after the flips puts them back.
    std::vector<Index> bfrt_flipped;
    // Each flip's move, new value less old, beside bfrt_flipped.
    std::vector<Real> bfrt_flip_delta;
    // bfrt_sparse_flip_update: B^{-1} of the flipped columns' combined move
    // and its pattern (zero elsewhere), and a mark per row for building it.
    std::vector<Real> flip_col;
    std::vector<Index> flip_pattern;
    std::vector<char> flip_mark;
    // Column 2-norms for pivot quality scoring in ratio tests.
    // col_norms[k] = ||a_k||_2 for structural columns, 1.0 for slacks.
    std::vector<Real> col_norms;
    // What col_norms was made from: the sums of squares over the first
    // norm_rows rows of the matrix with this serial (0 is none's, as a load
    // bumps it). Appended rows add to the sums in the order of a fresh sum.
    std::vector<Real> col_norm_sums;
    Index norm_rows = 0;
    std::uint64_t norm_serial = 0;
    Real max_col_norm{};
    // See Pass::use_primal_devex.
    std::vector<Real> primal_devex_w;
    std::vector<char> primal_devex_ref;
    // Maintained sparse infeasible-row tracking for CHUZR.
    // infeasible_rows holds indices of rows currently primal-infeasible.
    // infeasible_pos[i] is the position of row i in infeasible_rows (-1 if absent).
    // This enables O(1) swap-erase removal in updateRowsInfeasibility.
    std::vector<Index> infeasible_rows;
    std::vector<Index> infeasible_pos;
};

// Lives for one call of solveFromCurrentBasis(). `s` is the solver, whose
// members the pass reads and writes; what is declared here ends with the pass,
// what PassBuffers declares goes back to the solver.
struct DualSimplexSolver::Pass : DualSimplexSolver::PassBuffers {
    DualSimplexSolver& s;
    const Deadline& deadline;

    Pass(DualSimplexSolver& solver, const Deadline& limit)
        : PassBuffers(takeBuffers(solver)), s(solver), deadline(limit) {}
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    // A pass that ends on a lowered limit leaves the LU its own limit.
    ~Pass() {
        if (backtrack_limit_lowered) {
            s.lu_.setMaxUpdates(lu_update_limit);
        }
        if (std::uncaught_exceptions() == exceptions_at_start) {
            *s.pass_buffers_.buffers = std::move(static_cast<PassBuffers&>(*this));
        }
    }
    // The solver's buffers, which it is left without until the pass ends.
    static PassBuffers takeBuffers(DualSimplexSolver& solver);
    int exceptions_at_start = std::uncaught_exceptions();

    LpResult run();

    // What the main loop does after a phase.
    enum class Flow : std::uint8_t {
        Go,     // on to the next phase
        Again,  // the next iteration
        Stop,   // leave the loop, status_ is set
    };

    // What one iteration's phases hand on. A phase copies what it reads into
    // locals: the compiler could not tell a member from an entry of the arrays
    // that the loops write, and would load it again each time.
    struct Pivot {
        double iter_lu_work_start{};       // from beginIteration()
        double iter_work_start{};          // from beginIteration()
        Int current_pinf_count{};          // from chooseLeavingRow()
        Index leaving_row{};               // from chooseLeavingRow()
        bool rechecking{};                 // from chooseLeavingRow()
        Index entering_p{};                // from choosePrimalEntering()
        Real td{};                         // from choosePrimalEntering()
        Real worst_rc{};                   // from choosePrimalEntering()
        Real delta_dir{};                  // from choosePrimalLeaving()
        Real entering_bound_step{};        // from choosePrimalLeaving()
        Index leaving_row_p{};             // from choosePrimalLeaving()
        Real min_step{};                   // from choosePrimalLeaving()
        bool repair_pivot_p{};             // from choosePrimalLeaving()
        Index leaving_var_p{};             // from takePrimalStep()
        Real pivot_elem{};                 // from takePrimalStep()
        bool primal_step_degenerate{};     // from takePrimalStep()
        Real leaving_lb{};                 // from solvePivotRow()
        Real leaving_ub{};                 // from solvePivotRow()
        Real leaving_val{};                // from solvePivotRow()
        Index leaving_var{};               // from solvePivotRow()
        Real sigma{};                      // from solvePivotRow()
        Real alpha_entering{};             // from chooseEnteringColumn()
        Index entering_var{};              // from chooseEnteringColumn()
        bool has_flips{};                  // from chooseEnteringColumn()
        Index rc_upd_count{};              // from chooseEnteringColumn()
        bool rc_upd_packed{};              // from chooseEnteringColumn()
        bool repair_pivot{};               // from chooseEnteringColumn()
        Real target{};                     // from chooseEnteringColumn()
        bool use_sparse_candidate_scan{};  // from chooseEnteringColumn()
        bool zero_dual_step{};             // from chooseEnteringColumn()
        Real pivot_element{};              // from solvePivotColumn()
        Real theta_p{};                    // from updatePrimals()
        Index clamped_row{};               // from updateWeights()
    } pivot;

    RowUpdateScratch& scratch = RowUpdateScratch::ofThread();

    // ---- start() ----
    bool kept_start{};
    // Snapshot work at start of solve to compute delta.
    double work_at_start{};
    Real rowViolation(Real activity, Real lower, Real upper);
    void runStructuralCrash();
    void runIdiotCrash();
    void setupCrashBasis();
    bool triangular_crash{};
    bool runTriangularCrash();
    Int lu_update_limit{};
    bool cold_start{};
    // The basis changes in this pass, for guard_priced and the taboo below.
    Int basis_epoch = 0;
    bool guard_fired_since_duals = false;
    bool guardPriced(Index k);
    // The row whose repair pivot was rejected as numerically zero on fresh
    // factors, or -1. Cleared by the next basis change.
    Index repair_rejected_row = -1;
    // The same for an ordinary pivot (#634), after HiGHS's taboo of a bad
    // basis change: the entering columns whose pivot in row
    // pivot_taboo_row, read by column from fresh factors, was numerically
    // zero, though the pivot row (BTRAN, then the row of B^-1 N) offered it
    // above kPivotTol. Fresh factors give the same row and column again, so
    // without the taboo the ratio test picked the same column, the pivot was
    // rejected and the basis refactorized, forever (scsd8 from a
    // perturbed-dual basis: a row entry of -2.4e-7, round-off of large terms,
    // against an exact zero by column). The ratio test skips them for that
    // row, with its leaving variable, while the basis epoch they were
    // rejected at lasts.
    Index pivot_taboo_row = -1;
    Index pivot_taboo_leaving = -1;
    Int pivot_taboo_epoch = -1;
    bool pivotTabooApplies(Index row);
    bool isPivotTaboo(Index k);
    // The basic variables' effective bounds by row, each the base bound with
    // its perturbation shift applied exactly as lowerBoundFast and
    // upperBoundFast compute it. updateRowsInfeasibility and CHUZR's
    // scoreRow then read them by row instead of gathering four arrays
    // through basis_ (#558, #559).
    // A factorization (whose repair may change basis_) and a perturbation
    // change mark them stale. A stale copy is rebuilt before its next use.
    // The basis swaps update their own row.
    bool row_bounds_valid = false;
    // The shift arrays the copy was built with. The loop samples them once
    // per iteration, so a perturbation switched on or off mid-iteration
    // shows up as a mismatch at the next iteration.
    const Real* row_bounds_lo_shift = nullptr;
    const Real* row_bounds_up_shift = nullptr;
    // The basic values by row, row_x[i] == primal_[basis_[i]] while live, so
    // that CHUZR and the infeasibility update stream them instead of
    // gathering through basis_ (#564). The pivot column's and the flips'
    // primal updates write both. computePrimals (which bumps primal_epoch_)
    // and a factorization (whose repair may change basis_) make the copy
    // stale; it is rebuilt before its next use. The basis swaps refresh their
    // row. No other write in the loop touches a basic value.
    bool row_x_valid = false;
    std::uint64_t row_x_epoch = 0;
    // CHUZR's merit by row (#561): for each row of the infeasible set,
    // row_m[i] is viol * viol as rowMerit computes it from row_x and the
    // row bounds, the numerator of scoreRow's score, so the scan streams it
    // and the weight. Rows outside the set hold stale values. Every
    // reclassification writes the rows it classifies infeasible, and a
    // pivot column's tiny entries (moved, not reclassified) are refreshed.
    // A rebuild of row_x or of the row bounds, or a primal-phase update,
    // bumps merit_inputs_gen; CHUZR then refreshes the set's merits first.
    std::uint64_t merit_inputs_gen = 0;
    std::uint64_t row_m_gen = ~std::uint64_t{0};
    bool backtrack_limit_lowered = false;
    void putBacktrackingBasis();
    void getBacktrackingBasis();
    bool factorBasis(Int RefactorStats::* trigger);
    std::optional<LpResult> start();

    // ---- startPricing() ----
    // CHUZR's short candidate list (#841). While short_live, short_rows holds
    // exactly the infeasible rows whose score is at least short_cutoff,
    // short_scores their scores, and short_slot[i] row i's place in both (-1
    // if absent), so that the scan reads one array in order. A score changes
    // where its row's value, bounds or weight do. A pivot changes those of its
    // column's and its flips' rows, and clamps the weight of devex_clamp_row_,
    // and each is then scored again (noteShortRows); anything that rewrites
    // more of them clears short_live.
    Real short_cutoff = 0.0;
    bool short_live = false;
    bool short_built = false;  // a list was built and its service not yet judged
    // A list longer than this is dropped, as one that ran out.
    std::size_t short_max_rows = 0;
    // Scans the live list has settled. One that settled few did not repay its
    // build, so the next build waits short_wait full scans, twice as long
    // each time in a row.
    Int short_served = 0;
    Int short_wait = 0;
    Int short_wait_next = 0;
    // Running average of the rows a pivot scores again, or would with a list.
    Real short_touched_rows = 0.0;
    void exactDseWeights();
    void exactDseWeightsOfStaleRows();
    void initDseWeights();
    bool highs_devex{};
    void fallbackToDevex();
    void startPricing();

    // ---- startCosts() ----
    // Cost perturbation against dual degeneracy (#278). With many zero costs
    // every dual ratio is zero, the dual objective never moves and the bound
    // flipping ratio test can cycle forever (woodw after presolve keeps 4
    // nonzero costs of 2297). This follows HiGHS's HEkk::initialiseCost: the
    // scale C is max |c_j|, damped to C^(1/4) above 100 and capped at 1 when
    // under 1% of the variables are boxed; each structural with a finite
    // bound moves by (1 + |c_j|) * 5e-7 * C * (1 + u_j), u_j in [0, 1), the
    // way that keeps it dual feasible at that bound. HiGHS also gives the
    // logicals a +-5e-13 jitter; logicals here have no cost slot, so that
    // goes through the rows (cost_perturbation_logical_jitter, #428), on by
    // default under pure DSE only (#642), and the other shapes of #428 are
    // opt-in. The perturbation comes off once the perturbed LP is optimal.
    bool has_cost_perturb = false;
    // Whether the start-of-pass perturbation below was made, as opposed to
    // only stall shifts; the box pass stops at its optimum only with that one.
    bool initial_cost_perturb = false;
    // The costs as this solve found them. Shifts and the perturbation come
    // off by subtraction mid-solve, which leaves a few ulps behind; at exit,
    // with all of them off, the costs are put back exactly from this copy so
    // the drift does not build up over warm re-solves.
    bool costs_moved = false;
    // Cost shifting for dual feasibility (Phase 1), applied further down.
    bool has_cost_shift = false;
    // Charge (#651): the copy of the costs and the shifts' zeroing.
    std::uint64_t num_cols_u{};
    std::uint64_t num_vars_u{};
    std::uint64_t nnz_u{};
    void restoreCostsWhenClear();
    void clearCostPerturbation();
    void addCostShift(Index j, Real shift);
    // cuOpt's remove_leaving_perturbation (cost_perturbation_remove_on_leave,
    // #859), for a column k that a dual pivot has just made nonbasic: its
    // cost moves its own reduced cost alone, so the true cost comes back
    // wherever that keeps k dual feasible at its new bound. A boxed column
    // keeps all of its perturbation otherwise; a one-sided one keeps the part
    // that puts its reduced cost at zero. cuOpt's tight tolerance (1e-10)
    // allows a wrong side that small. A fixed column takes any reduced cost.
    // A free one, which cuOpt clears too, keeps its: off the basis it is dual
    // feasible only at a zero reduced cost.
    bool remove_on_leave{};
    void removeLeavingPerturbation(Index k);
    bool correctDualInfeasibilities(bool* shifted = nullptr);
    bool by_the_book{};
    Real max_abs_cost_at_entry = 0.0;
    Real costPerturbationRandom(Index k);
    // With every cost zero the HiGHS shape's C, so its base, is 0: nothing
    // moves at entry. A stall takes C as 1 (#805), or it would move nothing
    // either and the zero dual steps could go on without end.
    bool zero_cost_base{};
    Real costPerturbationBase(bool stalled);
    Real costPerturbationSize(Index k, Real base);
    void clearCostShifts();
    void applyCostShifts();
    bool flipWrongSignedNonbasics();
    std::optional<LpResult> startCosts();

    // ---- startLoop() ----
    // pivot_row_alpha's entries on structurals, from its last assembly.
    std::size_t pivot_row_structurals = 0;
    // The row price's nonbasic-first row copy (row_price_nonbasic_only,
    // #549). The two pivot sites move their columns' entries. Every other
    // basis this loop installs (a crash, a restart, a restore) comes with a
    // factorization, so the first use after one checks the copy's nonbasic
    // set, its mask, and rebuilds only if it is not the basis's: a
    // factorization alone leaves the copy valid (#816).
    // The first build waits until the copy would have saved what a build costs
    // (#1145), as a node LP of a few pivots never earns one back: a full row
    // counts the basic columns' share of its entries, and a pivot takes off
    // the copy's upkeep. All in entries passed over, as the work is charged.
    std::uint64_t nonbasic_rows_build_work{};
    Real nonbasic_rows_saving = 0.0;
    // The basic columns' entries: counted once a factorization, as one can put
    // in another basis, and moved by the pivots in between.
    std::int64_t basic_entries = 0;
    uint64_t basic_entries_serial = 0;
    std::int64_t columnEntries(Index var);
    void creditFullRows(std::uint64_t entries);
    Real nonbasicRowsUpkeep(Index var);
    // Whether pivot_row_alpha was last assembled over the nonbasics only.
    bool pivot_row_nonbasic_only = false;
    bool nonbasic_rows_built = false;
    uint64_t nonbasic_rows_serial = 0;
    bool nonbasicRowsCurrent();
    const NonbasicRowMatrix& nonbasicRows();
    void pivotNonbasicRows(Index entering, Index leaving);
    void updateRowDuals(Real theta_d);
    void ftranPivotColumn(Index entering);
    void undoBoundFlips();
    bool use_dual_phase_norm_weight{};
    // Static entering-score normalization for primal-feasible/dual-infeasible phase:
    // score(k) = rc(k)^2 / col_norm(k), where slacks have norm 1.
    // Reuse col_norms which stores ||a_k||_2 (same data dual_phase_col_norm_sq used).
    std::vector<Real>& dual_phase_col_norm_sq = col_norms;
    // Primal Devex (#266, opt-in) for the primal pivots of the
    // primal-feasible phase, which re-solves after addCols spend their
    // pivots on (Harris 1973; Forrest & Goldfarb 1992, sec. 3). A reference
    // framework R, the nonbasics at a reset, carries weights w_k ~ the norm
    // of column k's tableau entries on R (plus 1 when k is in R); a column is
    // priced by rc^2 / w_k (squared norms throughout). The entering column's
    // weight is recomputed exactly from its FTRAN, and R restarts when the
    // kept one is off by more than kPrimalDevexErrorRatio either way. Only
    // the entering column is checked: a stale or inflated weight elsewhere,
    // e.g. one the dual phase's pivots left, is caught when that column
    // enters, as in the reference.
    bool use_primal_devex{};
    std::size_t devex_size{};
    void resetPrimalDevex();
    Real primalEnteringScore(Index k, Real rc);
    // Flag: when true, the infeasible set must be fully rebuilt using current
    // perturbed bounds before the next CHUZR scan. Set by any code path that
    // changes bounds or primals globally but cannot call rebuildInfeasibleSet
    // because the per-iteration bound lambdas are not yet defined.
    bool need_infeasible_rebuild = false;
    Int degenerate_pivot_streak = 0;
    double last_quiet_log = 0.0;  // seconds into the solve, 0 before the first line
    // The outward mode's stall count (#426), after SoPlex's m_numCycle: one
    // up per degenerate pivot, halved by a non-degenerate one; refactors and
    // retries leave it alone. It goes back to 0 when the perturbation comes
    // off at an optimum and at a stall restart.
    Int stall_cycle_count = 0;
    // The same decaying count over the primal phase's pivots only (#546):
    // once it reaches primal_stall_perturbation_pivots, the outward
    // perturbation goes on (see the primal phase). Dual pivots leave it
    // alone; it goes back to 0 where stall_cycle_count does.
    Int primal_stall_cycle_count = 0;
    // Consecutive zero dual steps, for DegeneracyStats only (#422).
    Int dual_zero_step_streak = 0;
    // The stall-triggered cost perturbation (#427): zero dual steps since the
    // last nonzero one or activation, and the activations so far.
    Int stall_cost_streak = 0;
    Int stall_cost_activations = 0;
    // The row, and its basic variable, of an empty ratio test being rechecked
    // on fresh factors (#545); -1 when none is. Set by the retry and cleared
    // by the next row selection, so only the pass right after a retry, on
    // the factors it refreshed, may declare Infeasible.
    Index recheck_row = -1;
    Index recheck_var = -1;
    // Passes of the main loop, and the pass on which the dual ratio test last
    // restored dual feasibility before pivoting. The pass right after a
    // repair does not repair again, so round-off cannot loop it; any pass
    // in between (a rejected pivot's refactor, the shifts coming off)
    // re-arms it, since those recompute the duals.
    std::int64_t loop_pass = 0;
    std::int64_t dual_repair_pass = -2;
    // The pass on which no Harris group formed, and its row (#676).
    std::int64_t no_group_pass = -2;
    Index no_group_row = -1;
    // Whether the last large-step prefilter needed more than its first pass,
    // so the ratio test's scan had better store every candidate (#838).
    bool prefilter_widened = false;
    // Whether the last dual step was zero, so the next likely is too (#838).
    bool last_dual_step_zero = false;
    Int stall_restart_count = 0;
    Int best_pinf_count = std::numeric_limits<Int>::max();
    Int iters_since_pinf_improve = 0;
    // Cleanup phase: bounded iteration budget after removing perturbation.
    bool in_cleanup_phase = false;
    Int cleanup_iters_remaining = 0;
    Int primal_feasible_stall_pivots{};
    Int primal_feasible_min_updates{};
    Int primal_feasible_progress_window{};
    Int primal_feasible_refactor_cooldown{};
    Real primal_feasible_progress_rel_tol{};
    bool auto_bfrt_wide{};
    bool primal_progress_gate_enabled{};
    Real primal_feasible_dual_progress_reference = kInf;
    Int primal_feasible_dual_stall_pivots = 0;
    Int primal_feasible_pivots_since_refactor = 0;
    // The entering scan's dual tolerance: kDualTol, until the final clean-up
    // applies final_dual_tolerance (#608), at most once per pass.
    bool final_dual_tol_on{};
    bool final_dual_tol_applied = false;
    Real entering_dual_tol = kDualTol;
    // iterations_ when it was applied: final_dual_tolerance_iter_limit
    // counts from here (#685).
    Int final_dual_tol_start = 0;
    // The objective change past which a column under entering_dual_tol still
    // enters by its reach (kReachGainRelTol, #693): finite only while the
    // final dual tolerance is in force in an unscaled clean-up of a refuted
    // optimum.
    Real reach_gain_tol = kInf;
    // The rows' primal tolerance: kPrimalTol, until the final clean-up applies
    // final_primal_tolerance (#695), at most once per pass and for at most
    // final_primal_tolerance_iter_limit iterations from final_primal_tol_start.
    bool final_primal_tol_on{};
    bool final_primal_tol_applied = false;
    Real leaving_primal_tol = kPrimalTol;
    Int final_primal_tol_start = 0;
    // The basis optimal to kPrimalTol that the tolerance was applied to. Its
    // pivots can carry a miss past kPrimalTol before the tolerance is given
    // up, so from then on an Infeasible without a proof goes back to it.
    struct LoosePoint {
        std::vector<Real> primal, dual, reduced_cost;
        std::vector<BasisStatus> var_status;
        std::vector<Index> basis, nonbasic, basis_pos, nonbasic_pos;
    };
    std::optional<LoosePoint> loose_optimum;
    static bool violatedByRoundOff(Real viol, Real xk);
    bool basicsMissFinalTol();
    static void saturatingIncrement(Int& value);
    void buildPivotRowAlphaFromWork();
    void resetPrimalFeasibleProgress();
    // The degenerate streak at the last activation or escalation, so each
    // escalation waits another bound_perturbation_stall_pivots.
    Int bound_perturb_streak_mark = 0;
    // While perturbed, pivots park nonbasic variables on the perturbed bounds
    // (lb - eps, ub + eps), and they stay there after the perturbation comes
    // off mid-solve, at a stall restart: moving them back at once would undo
    // the progress the perturbation bought. snapNonbasicToBounds() moves each back onto its
    // true bound, so the basis is a vertex of the model again, before the
    // solve accepts an optimum and when it stops; the caller then recomputes
    // the basic primals (it returns true when it moved anything).
    bool nonbasic_off_bounds = false;
    // The outward perturbation (#425) goes on at most once per call of this
    // function (one solve() may make up to three: warm, cold fallback,
    // unscaled clean-up), so a cleanup that returns to the primal phase does
    // not perturb again.
    bool outward_perturbation_applied = false;
    bool stall_outward{};
    void countStallPivot(bool degenerate);
    void countPrimalStallPivot(bool degenerate);
    void clearBoundPerturbation();
    bool snapNonbasicToBounds();
    bool activateOutwardBoundPerturbation(Int level);
    bool basicsWithinBaseBounds();
    bool nonbasicsDualFeasible();
    bool basisOptimalForBaseBounds();
    bool activateStallBoundPerturbation();
    bool escalateBoundPerturbation();
    // The objective cutoff (#889), in internal units: minimizing, no offset.
    // The proof costs a BTRAN and a pass over the matrix, so it waits for an
    // estimate, the objective of the basic solution at the working costs: kept
    // up by the dual pivots, and taken afresh every kCutoffSyncPivots
    // iterations (shifts, primal pivots and drift move it) and before a proof.
    struct ObjectiveCutoffCheck {
        Real cutoff = kInf;   // kInf: off
        Real trigger = kInf;  // the estimate a proof waits for
        Real estimate = -kInf;
        Real bound = -kInf;  // what the last proof proved
        Int synced_at = -1;  // the iteration of the last fresh estimate
        Int next_proof = 0;  // and the first one that may try a proof
        Int wait = kCutoffProofWait;
    } cutoff_check;
    bool cutoff_on{};
    void syncCutoffEstimate();
    bool cutoffProved();
    void updateColumnNorms();
    void startLoop();

    // ---- each iteration ----
    bool use_dual_perturbation{};
    Real reducedCostForPricing(Index k);
    const Real* lower_perturb{};
    const Real* upper_perturb{};
    Real lowerBoundFast(Index k);
    Real upperBoundFast(Index k);
    bool reachEnters(Index k, Real rc);
    void rebuildRowBounds();
    bool rowBoundsLive();
    void refreshRowBounds(Index r);
    Real* liveRowX();
    // The numerator of CHUZR's score: the squared violation, or 0 for a
    // row within its tolerance, by the same branches scoreRow used (#561).
    // Selected by bit masks, not branches: the infeasibility update
    // stores it for every row it visits, where a branch on the row's
    // status mispredicts, and GCC turns ?: on doubles back into branches
    // (fit2p: +13% cycles). A masked-out operand, an infinite bound's
    // included, contributes +0.0, as the branches' 0.0 did.
    Real row_tol{};
    void refreshRowX(Index r);
    void rebuildInfeasibleSet();
    void updateRowsInfeasibility(std::span<const Index> rows);
    void noteShortRows(std::span<const Index> rows);
    Flow beginIteration();
    void logHeader() const;
    void logProgress() const;
    void samplePerturbations();
    void chooseLeavingRow();
    Flow choosePrimalEntering();
    Flow guardPrimalStall();
    Flow choosePrimalLeaving();
    Flow takePrimalStep();
    Flow pivotPrimal();
    Flow solvePivotRow();
    Flow chooseEnteringColumn();
    Flow solvePivotColumn();
    void updatePrimals();
    void updateDuals();
    void updateWeights();
    Flow updateFactors();
    Flow iterate();
    Flow iteratePrimal();

    // ---- the pass ----
    LpResult finish();
};

}  // namespace mipx
