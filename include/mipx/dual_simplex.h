#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"
#include "mipx/lp_problem.h"
#include "mipx/lp_solver.h"
#include "mipx/lu.h"
#include "mipx/sparse_matrix.h"
#include "mipx/work_units.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mipx {

struct LpDualDegeneracy {
    Int eligible = 0;
    Int zero_reduced_cost = 0;
};

/// Nonbasic reduced costs of the wrong sign for their status, beyond the dual
/// feasibility tolerance: how many, and the sum of their magnitudes.
struct LpDualInfeasibility {
    Int count = 0;
    Real sum = 0.0;
};

namespace test {
struct DualSimplexPricingAccess;
}

/// How the dual simplex prices the leaving row.
enum class PricingStrategy : int {
    Devex = 0,         ///< Devex.
    SteepestEdge = 1,  ///< Dual steepest edge.
    Auto = 2,          ///< Dual steepest edge, with a fallback to Devex.
};

/// The rule by which PricingStrategy::Auto falls back from DSE to Devex.
enum class DseFallbackRule : int {
    Cost = 0,   // DSE's share of the work, or a degenerate streak (default)
    HiGHS = 1,  // HiGHS's density and weight-error rule (HEkk::switchToDevex)
};

/// The rows the triangular crash starts from (#614).
enum class TriangularCrash : int {
    Off = 0,      // the slack basis (default)
    Gub = 1,      // disjoint rows
    Network = 2,  // rows that scale and reflect to a network
};

/// How the LP is scaled.
enum class ScalingStrategy {
    Auto,           ///< Chosen by the range of the coefficients.
    Equilibration,  ///< One pass by the largest entry.
    GeometricMean,  ///< Alternating passes by the geometric mean.
    Ruiz,           ///< Iterated passes by the largest entry.
    // HiGHS's simplex scaling (equilibrationScaleMatrix, #540): six alternating
    // column/row passes of 1/sqrt(min*max), costs joining the column pass when
    // the smallest nonzero |c| is under 0.1, factors capped at
    // 2^±scaling_max_pow2 and rounded to powers of two. Skipped when every
    // |a| is in [0.2, 5], and dropped unless it improves the equilibration.
    // A model it declines to scale also skips the bad-row rescale after
    // addRows (#241), which runs only on a scaled model; HiGHS has none.
    // Factors are powers of two at load only: added rows and columns get
    // the existing rules' factors.
    /// Alternating passes by the geometric mean of the smallest and largest entry.
    Pow2Equilibration,
};

/// Options of the dual simplex.
struct DualSimplexOptions {
    /// The pricing of the leaving row.
    PricingStrategy pricing = PricingStrategy::Auto;

    // DSE fallback controls.
    // Short warmup window: evaluate DSE cost after this many initial pivots.
    // If DSE is expensive in this early window, fall back immediately.
    Int dse_warmup_window = 30;
    // Number of pivots over which to measure DSE cost/benefit ratio.
    Int dse_fallback_window = 50;
    // If DSE BTRAN time exceeds this fraction of total iteration time,
    // fall back to Devex.
    Real dse_fallback_cost_ratio = 0.20;
    // Which rule moves Auto from DSE to Devex. Cost: the three controls above
    // plus a degenerate streak of dse_fallback_window pivots (legacy()'s).
    // HiGHS (the default since #666, with retain_dse_weights and
    // dse_exact_pivot_weight): HEkk::switchToDevex. An iteration is costly when the DSE FTRAN's
    // running density over the largest of the BTRAN's, the FTRAN's and the
    // pivot row's, squared, passes 1000 with the DSE density over 0.01, and
    // DSE gives way once over 5% of at least 0.1(m + n) iterations were
    // costly, or once the running log errors of the updated pivot weights
    // against the exact ones sum past dse_weight_log_error_threshold (#536);
    // it reads the exact pivot weight whether or not
    // dse_exact_pivot_weight stores it. Pair it with retain_dse_weights: HiGHS
    // keeps its weights across a refactorization, and weights reset to 1
    // there count as weight error. Unlike HiGHS, the error is sampled once
    // per BTRAN (mipx has no 0.25 re-choose loop), the densities join their
    // averages on completed DSE pivots only, and the state restarts at each
    // pass (box pass, main pass, retry, unscaled clean-up), not once a solve.
    DseFallbackRule dse_fallback_rule = DseFallbackRule::HiGHS;
    // HiGHS's dual_steepest_edge_weight_log_error_threshold.
    Real dse_weight_log_error_threshold = 10.0;
    // Under Auto, a solve() that has priced this many dual pivots on Devex
    // since falling back from DSE goes back to DSE, with exact weights
    // (m BTRANs) kept across refactorizations as retain_dse_weights keeps
    // them, and no fallback to Devex for the rest of the call (#712). Devex
    // can crawl where DSE does not: neos-787933's root LP hit the 1M-pivot
    // cap on it, takes 6k pivots on DSE with kept weights from the slack
    // basis (stalling too when weights reset to 1 at each refactorization),
    // and 88k in all with this switch (50k of them Devex). Negative:
    // max(50000, 25 m), m the rows; 0: off.
    Int devex_stall_dse_switch_pivots = -1;
    // Under Auto, each warm solve() starts on DSE, and a fallback to Devex
    // (or #712's switch back) lasts only for that call (#775), as HiGHS
    // re-reads its edge-weight strategy at each solve
    // (HEkkDual::initialiseSolve). Without this, a fallback holds for every
    // later solve on the solver until a cold start. After a fallback the DSE
    // weights are gone, so, with retain_dse_weights, the first weight
    // initialization of the call computes them exactly (m BTRANs), as HiGHS
    // does at a basis that is not all slack (computeDualSteepestEdgeWeights);
    // without it, weights start at 1 as at any refactorization. Unlike
    // HiGHS, a near-optimal start still begins on DSE. On by default (#775:
    // on #471's seven sequences, the same pivots on the default warm path
    // but for planar150's carried fallback, -0.7% there; with warm_box_phase1
    // and keep_basis_on_row_removal, 57.3 s to 50.0 s). legacy() has it off.
    bool auto_dse_each_solve = true;

    // DSE weight initialization.
    // Exact init (w_i = ||B^{-T} e_i||^2) requires m BTRANs and by default
    // is repeated after every refactorization. Each exact init costs O(m^2) work,
    // which dominates total work on small/medium bases that solve in a few
    // hundred pivots. Default is approximate init (w_i = 1.0) — Goldfarb-Forrest
    // converges within O(m) pivots from this starting point, matching HiGHS/CLP.
    bool dse_exact_init = false;
    // Upper bound on basis dimension for exact init; above this, exact init
    // is too expensive even when enabled.
    Int dse_exact_init_max_dim = 1000;

    // HiGHS's dual Devex (#568), in two parts, each opt-in and off by
    // default. Both read the pivotal row's exact weight in the reference
    // framework: the sum of its squares over the nonbasic variables that were
    // basic when the framework began, at least 1 (HEkkDualRow::
    // computeDevexWeight). A framework begins with unit weights and the basis
    // of the moment as its reference set: at a solve() that starts on Devex
    // (kept across its internal passes but the unscaled clean-up, which
    // begins its own), at the switch from DSE, at a crash basis set up
    // mid-solve, and at each reset below.
    // devex_highs_update: HEkk::updateDualDevexWeights. With w_p the exact
    // weight, the leaving row takes w'_p = max(1, w_p / alpha_p^2) and every
    // other row max(w_i, w'_p alpha_i^2), in place of w_i + (alpha_i /
    // alpha_p)^2 w_p and 1 / alpha_p^2.
    bool devex_highs_update = false;
    // devex_highs_framework: HEkkDual::newDevexFramework. A new framework
    // follows a pivot whose updated weight is off its exact one by more than
    // 9x either way, or that comes after max(25, 100m) pivots in the
    // framework, in place of a reset every 200 pivots.
    bool devex_highs_framework = false;

    // Pricing controls.
    // Devex pricing for the primal pivots taken once the basis is primal
    // feasible (re-solves after addCols spend their pivots there), in place
    // of |rc| or the static column-norm score. On by default (#609); #534 has
    // the cold Netlib and grid1 A/B.
    bool enable_primal_devex = true;
    // Box dual phase 1 (#539): when a cold start's crash basis is dual
    // infeasible on a column bounded on one side only, or a free one, first
    // solve the LP with every bound replaced by a box (free [-1000, 1000],
    // lower-only [0, 1], upper-only [-1, 0], boxed and fixed [0, 0]) and start
    // the main pass from its basis, so cost shifts cover only the residue.
    // On by default (#609); #535 has the A/B.
    bool box_phase1 = true;
    // The box pass's cost perturbation, as a multiple of the main pass's
    // (cost_perturbation_multiplier), for the box pass only. On the #539
    // panel, 10 took greenbea's box pass from 9098 to 5542 iterations, and
    // anything from 10 to 30 kept greenbea's total under 2x HiGHS's.
    Real box_phase1_cost_perturbation_scale = 10.0;
    // The box dual phase 1 on a warm start (#664). A warm solve first prices
    // its starting basis; when a nonbasic variable's reduced cost asks for a
    // bound it lacks (a lower-only one with d_j < 0, an upper-only one with
    // d_j > 0, a free one with d_j != 0), it runs the box pass warm from that
    // basis, with box_phase1's boxes and its scaled cost perturbation, and
    // then the main pass from the box pass's basis, as a cold start does.
    // Boxed variables never trigger it: bound flips settle them. Without it
    // such a start, primal feasible after addCols, spends its pivots in the
    // primal phase. Independent of box_phase1, which covers cold starts
    // only. On by default (#774): with
    // warm_exact_dse_init it took the CommaLAB replays (#471) from 78.5 s to
    // 55.8 s in a paired, interleaved smoke, best or tied on all seven
    // sequences (#774 has the table). Off in legacy(), which the MIP starts
    // from, and in the crossover clean-ups (barrier, PDLP, mipx-solve's
    // folded LPs): that smoke measured neither.
    bool warm_box_phase1 = true;
    // Exact DSE weights (m BTRANs, any m) at a warm start after the rows or
    // columns changed (#774). HiGHS clears its weights at every such edit and
    // computes them exactly at the next solve from a basis that is not
    // logical (HEkk::clear, HEkkDual::solve), after new columns too. Here
    // addRows gives new rows unit weights and removeRows resets all of them,
    // which underestimates them and can trip the Devex fallback. addCols
    // leaves the basis matrix as it was, so its weights are a refresh: the
    // kept ones are Goldfarb-Forrest updates, or units after a primal pivot
    // dropped them. The smoke cited at warm_box_phase1 measured the four
    // edits together.
    // Bound and cost changes keep the weights.
    // On the CommaLAB recordings (#471) with warm_box_phase1, grid9's warm
    // iterations went from 1.29x HiGHS's to 1.12x, planar150's from 1.46x to
    // 1.10x. On by default with warm_box_phase1 (see there); off in legacy().
    bool warm_exact_dse_init = true;
    // Under warm_exact_dse_init, recompute only the rows whose weight is not
    // known to be exact (#829), not all m. An edit leaves most rows
    // B^{-T} e_i as they were: addCols and the removal of nonbasic columns
    // all of them, addRows the old rows, removeRows the rows kept once the
    // removed rows' logicals are basic. A primal pivot or a basis swap made
    // by an edit changes only the rows in its column's support. The kept
    // weights are Goldfarb-Forrest updates of exact ones, so near exact.
    // Needs retain_dse_weights and dse_exact_pivot_weight, without which
    // every row is recomputed. Opt-in.
    bool warm_exact_dse_reuse = false;
    // Bound flips in the dual ratio test on every LP, and the gate that holds
    // them back until the primal infeasibility is high or stalled. Unset, the
    // pricing strategy decides (#609): Auto has flips always on and no gate,
    // forced DSE and Devex have flips only on wide LPs (enable_auto_bfrt_wide)
    // behind the gate, since grow22 and greenbeb got slower under forced DSE.
    // So enable_bfrt = false under Auto leaves the gate off; the flips the old
    // defaults had on wide LPs also need enable_adaptive_bfrt = true. Both
    // optionals are read through bfrtEnabled() and adaptiveBfrtEnabled(), as
    // `if (enable_bfrt)` only tests that it was set.
    std::optional<bool> enable_bfrt;
    std::optional<bool> enable_adaptive_bfrt;
    Int adaptive_bfrt_max_pinf = 128;
    Int adaptive_bfrt_progress_window = 512;
    // Auto-enable BFRT on very wide LPs where it consistently reduces
    // stalling/degenerate pivot tails.
    bool enable_auto_bfrt_wide = true;
    Int auto_bfrt_min_cols = 5000;
    Real auto_bfrt_min_col_row_ratio = 4.0;
    // After a bound-flipping iteration, update the basic primals by one
    // hyper-sparse FTRAN of the flipped columns' combined move, as HiGHS's
    // updateFlip, instead of recomputing them all and rebuilding the
    // infeasible set. On by default (#609); #537 has the A/B.
    bool bfrt_sparse_flip_update = true;

    // Adaptive Harris ratio test controls.
    bool enable_adaptive_harris = true;
    Real harris_tight_tol = 1e-10;
    Real harris_expand_factor = 10.0;
    Real harris_max_tol = 1e-5;
    // Minimum relative pivot size |alpha|/||column|| for pivot quality.
    Real harris_min_relative_pivot = 1e-8;

    // BFRT numerical hygiene controls.
    // Maximum accumulated primal change from bound flips before stopping.
    Real bfrt_max_accumulated_change = 1e6;
    // Maximum number of bound flips per iteration before stopping.
    Int bfrt_max_flips = 1000;
    // Trigger early refactorization after iterations with many flips.
    Int bfrt_high_flip_refactor_threshold = 50;

    // Refactorization controls.
    bool enable_adaptive_refactorization = true;
    // Maximum basis updates before mandatory reinversion. Non-positive is
    // auto: 75 below 2000 rows and 150 above for the product form. Under
    // lu_forrest_tomlin it is 5000, HiGHS's cap, while the work trigger
    // below ends the window (#839), and 300 without that trigger (#544).
    Int lu_update_limit = 0;
    // Basis update: a true Forrest-Tomlin update (the spike in U, one row
    // eta per update; #543) instead of the product form (a column eta of
    // the whole B^-1 a_q). On by default (#609); the CLI's --dual-lu-update pf
    // is the product form.
    /// Update the basis factorization by Forrest and Tomlin, else in product form.
    bool lu_forrest_tomlin = true;
    // Drop tolerance for a product-form eta's non-pivot entries (absolute
    // magnitude; the Forrest-Tomlin update keeps all of them, #544).
    // Non-positive uses 1e-12.
    Real lu_ft_drop_tolerance = 0.0;
    // Dense tail of the factorization (SparseLU::setDenseSwitchDensity,
    // #551): finish with a dense kernel once the active submatrix reaches
    // this density. 0 keeps the sparse steps to the end; 0.7 is the default
    // (#609). The CLI's --dual-lu-dense-switch D.
    Real lu_dense_switch_density = 0.7;
    // Singleton pre-pass of the factorization (SparseLU::setSingletonPrepass,
    // #556): peel column and row singletons before the Markowitz structures
    // are built. On by default (#609); the CLI's --dual-lu-prepass off.
    bool lu_singleton_prepass = true;
    // Peel its row singletons before its column singletons
    // (SparseLU::setRowSingletonsFirst, #852): shorter Forrest-Tomlin row etas.
    // On by default; off under legacy().
    bool lu_row_singletons_first = true;
    // A basis that factors singular goes back to the basis of the last
    // factorization that succeeded, and the LU takes half the updates it had
    // until the next one succeeds, as HiGHS's HEkk::getNonsingularInverse
    // does (#860). Off: a crash basis, which starts the pass over; it stays
    // the fallback. On by default (#860); off under legacy(), so the MIP's
    // dual simplex keeps the crash basis.
    bool singular_backtrack = true;
    // Batched count-bucket moves in the factorization's Markowitz steps
    // (SparseLU::setBatchedBucketMoves, #570). No effect since #864: the
    // kernel always batches them, with the same factors.
    bool lu_batched_bucket_moves = true;
    // Cut the factorization's setup around its kernel, same pivots
    // (SparseLU::setFastSetup, #576). On by default (#609); the CLI's
    // --dual-lu-fast-setup off.
    bool lu_fast_setup = true;
    // The factorization's pivot search jumps over empty column count
    // buckets, same pivots (SparseLU::setSkipEmptyBuckets, #578). On by
    // default (#609); the CLI's --dual-lu-skip-empty-buckets off.
    bool lu_skip_empty_buckets = true;
    // The factorization's pivot search on bases of dimension 500 and up is
    // HiGHS's thresholded row and column search, other pivots
    // (SparseLU::setThresholdPivotSearch, #577). On by default (#609); the
    // CLI's --dual-lu-threshold-search off.
    bool lu_threshold_pivot_search = true;
    // The factorization pivots the basis's unit columns (its logicals among
    // them) first, as HiGHS's buildSimple does; pivots move
    // (SparseLU::setLogicalFirst, #582). Needs lu_fast_setup and the
    // singleton pre-pass. On by default (#609); the CLI's
    // --dual-lu-logical-first off.
    bool lu_logical_first = true;
    // BTRAN's L^-T stage scatters over a row-wise copy of L, as HiGHS's does,
    // instead of taking each reached step's dot product
    // (SparseLU::setLTransposeByRow, #842). On by default.
    bool lu_ltranspose_by_row = true;
    // Entries of at most this magnitude are zero in the FTRAN and BTRAN
    // solves (SparseLU::setSolveDropTolerance, #842). The default is HiGHS's
    // 1e-14; 0 keeps every nonzero.
    Real lu_solve_drop_tolerance = 1e-14;
    // Work-based refactor trigger (SparseLU::setWorkRefactorRatio, #556):
    // refactor once the update etas' solve work since the last
    // factorization reaches this ratio times that factorization's work, its
    // recompute of the primal and dual values included (two passes over
    // [A | -I]). 0 turns it off. Negative, the default, is auto: 4 under
    // lu_forrest_tomlin (#839), off for the product form. The CLI's
    // --dual-lu-work-refactor R.
    Real lu_work_refactor_ratio = -1.0;
    Int adaptive_refactor_min_updates = 32;
    Int adaptive_refactor_stall_pivots = 64;
    Real adaptive_refactor_degenerate_pivot_tol = 1e-10;
    // Extra guardrails for primal-feasible/dual-infeasible pivot phase.
    Int primal_feasible_adaptive_refactor_stall_pivots = 24;
    Int primal_feasible_adaptive_refactor_min_updates = 16;
    // Non-positive disables the dual-progress stall gate.
    Int primal_feasible_dual_progress_window = 8;
    Int primal_feasible_refactor_cooldown = 32;
    Real primal_feasible_dual_progress_improve_rel_tol = 1e-3;

    // Runtime controls for the hand-written AXPY (AVX2, NEON). When
    // MIPX_FP_CONTRACT_OFF is active, the kernel uses the scalar loop.
    bool enable_simd_kernels = true;
    Int simd_min_length = 64;

    // Matrix/bound scaling.
    bool enable_scaling = true;
    // Ruiz with power-of-two factors by default (#786: faster on Netlib and a
    // MIPLIB root sample, with every answer correct). Auto picks by
    // coefficient range, as before #786; legacy() keeps it, unrounded, so the
    // MIP's search does too. Equilibration stays opt-in: newly wrong verdicts
    // on #609's random sweeps.
    /// The scaling of the LP.
    ScalingStrategy scaling_strategy = ScalingStrategy::Ruiz;
    // Round every row and column factor to the nearest power of two (#780),
    // those chosen at load and each column's that addCols chooses, so that
    // scaling and unscaling are exact: a bound set is read back as set, and
    // a scaled point maps to the model's units without rounding. Each factor
    // moves by at most a factor of sqrt(2). Pow2Equilibration's load factors
    // already are powers of two. On by default since #786, whatever the
    // strategy: setting only scaling_strategy (Auto, say) keeps the rounding,
    // a pairing #786 did not time. The default before #786 is Auto with this
    // off, as legacy() has it.
    bool scaling_round_pow2 = true;
    Int scaling_max_passes = 10;
    // Pow2Equilibration's cap: every factor lies in [2^-s, 2^s] (HiGHS's
    // allowed_matrix_scale_factor, default 20; s is clamped to [0, 30]).
    Int scaling_max_pow2 = 20;

    /// Wall-clock limit in seconds; negative for none.
    double max_solve_seconds = -1.0;
    // A wall-clock point every solve stops by, whichever of it and
    // max_solve_seconds comes first, with Status::TimeLimit (#351). Set once
    // on a solver whose solves share one budget (a MIP tree's); none by
    // default. Its stop flag, if any, is not read: stop_flag is.
    Deadline deadline;

    // Cost perturbation against dual degeneracy (#278), after HiGHS's
    // HEkk::initialiseCost: each bounded structural's cost moves by
    // (1 + |c_j|) * base * (1 + u_j) toward its dual-feasible side, base =
    // multiplier * 5e-7 * C with C from max |c_j|. Taken off when the
    // perturbed LP is optimal; the primal-feasible phase then repairs the
    // dual infeasibilities that leaves. Applied on a cold start only.
    // With every cost zero C, so the base, is 0 and no cost moves here, as in
    // HiGHS (its "perturb as if max cost was 1" is set only when it reports
    // the perturbation); the stall guard below covers that LP (#805).
    bool enable_cost_perturbation = true;
    Real cost_perturbation_multiplier = 1.0;

    // Variants of the perturbation's shape (#428), each opt-in (the logical
    // jitter's default follows the pricing, #642); the defaults are the shape
    // above. The shape and the stream change the stall-triggered one below
    // too; the jitter does not, as that one moves only structurals.
    //
    // ByTheBook sizes column j's move as multiplier * (1e-5 |c_j| +
    // 1e-7 max|c| + 10 * the dual tolerance) * (1 + u_j), after the account of
    // HiGHS's perturbation in Bach, Black, Huiberts and Kafer, "Beyond
    // Smoothed Analysis: Analyzing the Simplex Method by the Book"
    // (arXiv:2510.21613): max |c| undamped, no boxed-rate cap, and an
    // absolute term that moves zero costs at any cost scale.
    enum class CostPerturbationShape { HiGHS, ByTheBook };
    CostPerturbationShape cost_perturbation_shape = CostPerturbationShape::HiGHS;
    // u_j from a splitmix64 stream seeded with cost_perturbation_seed at each
    // solve, column j taking the j-th draw and logical i the (n + i)-th, in
    // place of the per-index multiplicative hash. Deterministic either way.
    bool cost_perturbation_seeded_random = false;
    uint64_t cost_perturbation_seed = 0;
    // HiGHS's jitter on the logicals' zero costs: logical i's cost moves by
    // (0.5 - u_{n+i}) * multiplier * 1e-12, either sign. Logicals have no
    // cost slot here, so the move goes on the structurals of row i (c_j +=
    // delta * a_ij), the same LP on the feasible set. Cold-start perturbation
    // only, and it comes off with it. A move under an ulp of c_j (|c_j|
    // around 1e4 and up) rounds away, so on large costs it is weaker than
    // HiGHS's; with the HiGHS shape and every cost zero there is none.
    // Unset, it is on under pure DSE (pricing SteepestEdge) and off under the
    // other pricings, as logicalJitterEnabled() reads it (#642): pure DSE has
    // no Devex fallback, and at a dual-feasible y = 0 its deterministic row
    // choices can swap zero-cost logicals, every step zero, forever
    // (supportcase42's LP relaxation, a 600-pivot cycle). Off elsewhere, as
    // #428 timed it neutral and kept it off (#644).
    std::optional<bool> cost_perturbation_logical_jitter;

    // Two changes from cuOpt's dual phase 2 (NVIDIA/cuopt#1889, released in
    // v26.10.00; #859), both off by default.
    //
    // A stronger start on a dual degenerate basis: when more than 1 in 20 of
    // all variables (columns and logicals) are nonbasic, boxed (both bounds
    // finite and apart) and have a reduced cost under the dual tolerance
    // before the perturbation, the start-of-pass perturbation's base is
    // multiplied by this factor. cuOpt's is 20 (its base goes from 5e-7 to
    // 1e-5 times the damped max cost). 1 (or less) leaves it as it is. The
    // stall-triggered perturbation and warm_cost_perturbation's are not scaled.
    Real cost_perturbation_degenerate_factor = 1.0;
    // Take a variable's cost perturbation off when it leaves the basis in a
    // dual pivot (cuOpt's remove_leaving_perturbation). Being nonbasic, its
    // cost moves its own reduced cost alone. A boxed one keeps the whole of it
    // if taking it off would leave its reduced cost on the wrong side of its
    // new bound; a one-sided one keeps only the part that puts the reduced
    // cost at zero. Only columns carry a perturbation (a logical's jitter and
    // shifts are on the columns of its row), so only a leaving column's comes
    // off. Shifts held with the perturbation (zero steps, dual correction,
    // stall) come off the same way. Not in a box phase 1 pass, whose
    // perturbation is meant for the pass after it.
    bool cost_perturbation_remove_on_leave = false;
    // Perturb the costs at a warm start too (#988), by the cold start's size
    // without cost_perturbation_degenerate_factor, each nonbasic column at a
    // bound toward its dual-feasible side. HiGHS moves the basic columns'
    // costs too, and jitters the logicals'; here those stay, so that the
    // start's duals do. Not when the start is nearly optimal by HiGHS's test
    // (HEkkDual::solve): fewer than 1,000 primal infeasibilities, none of 1e-3
    // or more. HiGHS also asks for dual feasibility there; here the flips and
    // cost shifts before it have made the start dual feasible. It comes off
    // with the cold-start one, and the hard-stall guard below does not fire in
    // a pass it perturbed. It needs cost_perturbation_multiplier > 0, not
    // enable_cost_perturbation.
    bool warm_cost_perturbation = false;

    // Stall-triggered cost perturbation (#427), for the warm starts the one
    // above skips. Off by default. A run of cost_perturbation_stall_pivots
    // consecutive zero dual steps (refactors do not end it, a nonzero dual
    // step does; zero steps in a cleanup phase are not counted) moves the
    // cost of every nonbasic structural at a bound toward its dual-feasible
    // side, up at its lower bound, down at its upper, by the cold-start
    // perturbation's size from the costs at the solve's entry; fixed and free
    // columns stay. The basic costs, so the duals, do not move, and the basis
    // stays dual feasible. Each further run of that length in the same
    // simplex pass (one solve() can make up to three: warm, cold fallback,
    // unscaled clean-up) moves them again by 10 times the previous
    // activation's size, up to cost_perturbation_stall_max_activations
    // activations per pass (below 1: none; keep it small, the size grows
    // tenfold each time). It comes off with the cold-start one, at primal
    // feasibility. It fires on any start and needs
    // cost_perturbation_multiplier > 0, not enable_cost_perturbation.
    bool enable_stall_cost_perturbation = false;
    // Once the stall perturbation, opt-in or guard, has used up its
    // activations, each further run of max(cost_perturbation_hard_stall_pivots,
    // rows + columns) zero dual steps fires it again (#1078), at the last
    // activation's size, and then it moves the nonbasic logicals too, as
    // zero-cost columns, each through its row. Without it nothing ends a stall
    // on the logicals: they keep a zero reduced cost where they have one, and
    // as the variable that leaves on a zero step gets one as well, the ratio
    // test finds a zero step without end. Two LPs of a sub-MIP of
    // neos-4532248-waihi took 259,280 and 1,000,000 iterations so. The wait is
    // long because moving logicals sooner costs more than it saves: at the
    // last activation it did 2.4 times the work on cbs-cta (geomean of six
    // seeds), where the runs that end by themselves after it take at most 0.03
    // (rows + columns) steps. Measured for the guard only, not for the opt-in.
    bool stall_cost_perturbation_logicals = true;
    Int cost_perturbation_stall_pivots = 8;
    Int cost_perturbation_stall_max_activations = 3;
    // The same stall perturbation as a guard that is on by default (#640):
    // in a pass that got no cost perturbation at entry (a warm start, or a
    // cold one with enable_cost_perturbation off), a run of
    // cost_perturbation_hard_stall_pivots zero dual steps fires it whatever
    // enable_stall_cost_perturbation is, sharing its streak, its activation
    // count and limit, its tenfold growth and its removal (so with the opt-in
    // on at a threshold above this one, or at 0, this one still fires). A
    // warm start on an LP with almost every cost zero can otherwise take
    // zero dual steps without end (#640: neos-5195221-niemur restarted from
    // the solver's own intermediate basis). 128 is above the longest runs
    // #427 saw on warm solves (30 on MIP node LPs, 60 on column-generation
    // sequences), so those take the same path. 0 or less: off.
    // With every cost zero and the HiGHS shape (#805) no pass is perturbed at
    // entry and every dual step is zero, so the guard covers cold starts too
    // and sizes the move with C = 1 (as the opt-in does). fhnw-sq2's root LP
    // otherwise takes 1M zero steps to its cap. A cold start waits for
    // max(this, rows + columns) zero steps there: perturbing such LPs at entry
    // instead more than doubled the work of cryptanalysiskb128n5obj14's
    // relaxation, which does not stall. A warm start waits for this many, as
    // on other costs (#1096).
    Int cost_perturbation_hard_stall_pivots = 128;

    // Deterministic anti-degeneracy reduced-cost perturbation.
    bool enable_dual_perturbation = false;
    Int dual_perturbation_stall_pivots = 64;
    Real dual_perturbation_magnitude = 1e-8;

    // Stall-triggered primal bound perturbation (deterministic): after
    // bound_perturbation_stall_pivots degenerate pivots in a row every box
    // shrinks to (lb + eps, ub - eps) until a non-degenerate pivot. Off by
    // default since #843, on in legacy(), which a MIP's search starts from. A
    // primal phase's degenerate basics sit on their bounds, so shrinking the
    // box makes them infeasible and sends the solve back to the dual phase:
    // on satellites2-40's root LP with presolve's aggregator about 9800 rows
    // at once, and the objective from -29.9997, the optimum being -30, to
    // -1196. A stalled primal phase has primal_stall_perturbation_pivots,
    // which widens the box instead.
    bool enable_bound_perturbation = false;
    Int bound_perturbation_stall_pivots = 512;
    Real bound_perturbation_magnitude = 1e-8;
    Int bound_perturbation_max_activations = 4;

    // Expanding perturbation: start at initial_scale * base, escalate by
    // expand_factor each time degeneracy persists, up to max_level levels.
    Real bound_perturbation_initial_scale = 0.1;
    Real bound_perturbation_expand_factor = 10.0;
    Int bound_perturbation_max_level = 3;

    // Outward mode of the stall-triggered perturbation (#426), after SoPlex
    // and Bach, Black, Huiberts, Kafer, arXiv:2510.21613. Off by default.
    // Instead of shrinking the box (lb + eps, ub - eps) and coming off at the
    // first non-degenerate pivot, a stall widens it with the a priori
    // perturbation's shape (see enable_primal_bound_perturbation, sized by
    // primal_bound_perturbation_base), keeps it until the apparent optimum
    // and removes it through the same cleanup. The stall is counted the
    // SoPlex way: one up per degenerate pivot, halved by a non-degenerate one
    // (not reset by it or by a refactor; it starts again from zero when the
    // perturbation comes off at an optimum). The perturbation comes on
    // when the count reaches bound_perturbation_stall_pivots and escalates
    // each time it gains that many again; bound_perturbation_max_activations
    // and bound_perturbation_max_level bound it as in the inward mode, and
    // it needs enable_bound_perturbation.
    bool bound_perturbation_outward = false;

    // Cleanup phase: bounded iterations to resolve infeasibilities after
    // removing perturbation at optimality. A cleanup that runs out of them is
    // accepted as Optimal only if the basis is primal and dual feasible for
    // the unperturbed LP; otherwise the solve goes on without the budget.
    Int bound_perturbation_cleanup_iter_limit = 500;

    // A tighter dual tolerance at the final clean-up (#608). 1e-9 by default
    // since #685 (0, as in legacy(), turns it off); it takes effect when
    // positive and below the dual feasibility tolerance (1e-7). Without it,
    // reduced costs left just under 1e-7 summed to 2.96e-6 of supportcase42's
    // root LP objective (relative), against 6.7e-9 at 1e-9.
    // A pass that would stop Optimal for the true costs (no
    // cost perturbation or shift on, the bound perturbation off and the
    // nonbasics on their bounds) prices once more from fresh duals and goes
    // on with its entering scan holding reduced costs to this tolerance: the
    // primal-feasible phase pivots on any nonbasic beyond it, and the pass
    // stops Optimal only when none is left, apart from columns the ray guard
    // has priced out. It stays in force for the rest of the pass (or until
    // final_dual_tolerance_iter_limit runs out), and each
    // pass (cold retry, unscaled clean-up) applies it once of its own; a
    // cleanup whose budget runs out does not stop Optimal before it has been
    // applied. The box dual phase 1 pass is left as it is. When this tolerance
    // is in effect and the cleanup budget is positive, the verdict on a
    // scaled solve also screens nonbasic reduced costs with an infinite
    // improving side for reach pricing (#697). The extra pivots spend the
    // same iteration, time and work limits: one that runs out during them
    // ends the pass on that limit, not Optimal, and an improving ray found
    // among them is reported Unbounded.
    /// The last pivots hold reduced costs to this; 0 leaves them at 1e-7.
    Real final_dual_tolerance = 1e-9;

    // Iterations a pass may take with final_dual_tolerance in force (#685).
    // Once they are spent, the entering scan goes back to the dual
    // feasibility tolerance and the pass stops Optimal at the first basis
    // optimal to it, so the clean-up cannot spend a whole iteration or time
    // limit chasing reduced costs below 1e-7 (they are absolute, and the
    // costs are not scaled). supportcase42 takes 64. A time limit reached
    // within the budget still ends the pass on that limit.
    Int final_dual_tolerance_iter_limit = 500;

    // A tighter primal tolerance at the final clean-up (#695), the primal
    // side of final_dual_tolerance: 0 (as in legacy()) turns it off, and it
    // takes effect when positive and below the primal feasibility tolerance
    // (1e-7). A pass that would stop Optimal, final_dual_tolerance applied,
    // and whose fresh basic values miss a bound by more than this (and by
    // more than round-off on the value) goes on with its rows held to it: the
    // dual phase pivots on them. A miss under 1e-7 can cost far more than
    // 1e-6 of the objective where large entries or costs amplify it, and can
    // hide that the LP is infeasible. An empty ratio test then ends
    // Infeasible only with a ray that proves it beyond round-off; without
    // one, or where only entries too small to pivot on could repair the row,
    // the rows go back to 1e-7, and a pass that still ends Infeasible without
    // a proof returns the optimum it had. The proof is of the LP as
    // loaded here: where that LP is itself rounded (a presolved one), the
    // model behind it can be feasible, and infeasibleAtFinalPrimalTol() says
    // when to check it. Applied at most once per pass, not in the box dual phase 1 pass; its
    // pivots spend the solve's own limits.
    /// The last pivots hold rows and bounds to this; 0 leaves them at 1e-7.
    Real final_primal_tolerance = 1e-9;

    // Iterations a pass may take with final_primal_tolerance in force. Once
    // they are spent, the rows go back to the primal feasibility tolerance
    // and the pass stops at the first basis optimal to it.
    Int final_primal_tolerance_iter_limit = 500;

    // A priori outward bound perturbation for the primal phase (#425), after
    // HiGHS's HEkk::initialiseBound for its primal simplex and Bach, Black,
    // Huiberts, Kafer, arXiv:2510.21613 (outward, random, kept until an
    // apparent optimum). Off by default. The first time a simplex pass (the
    // warm solve, a cold fallback, the unscaled clean-up) reaches the
    // primal-feasible, dual-infeasible phase, every finite bound but a
    // nonbasic fixed variable's moves outward by base * r_k * max(1, |bound|),
    // r_k in [0, 1) from a fixed seed. Unlike HiGHS, which moves nonbasics
    // onto the perturbed bounds, nonbasics stay where they are, inside the
    // wider box: the basis stays feasible and no value moves. It replaces the
    // stall-triggered perturbation while it is on: a stall of
    // bound_perturbation_stall_pivots escalates it by
    // bound_perturbation_expand_factor, up to bound_perturbation_max_level.
    // It comes off at the apparent optimum, through the same cleanup.
    bool enable_primal_bound_perturbation = false;
    Real primal_bound_perturbation_base = 5e-7;
    // The same outward perturbation, put on by a stalled primal phase
    // (#546): once that phase's own decaying count (counted as in the
    // outward mode above, over its pivots only) reaches this many, at most
    // once per call, replacing an inward perturbation that is on (an outward
    // one already on, from the outward stall mode, is left as it is). 0 turns
    // it off. On the 22-LP Netlib panel no LP's count passes 2048 under either
    // update scheme, while cycle's grows past 65536 (#546), so 4096 leaves
    // every LP that does not stall on its own path.
    Int primal_stall_perturbation_pivots = 4096;

    // Stall-triggered deterministic restart/re-crash.
    bool enable_stall_restart = false;
    Int stall_restart_pivots = 2000;
    Int stall_restart_max_restarts = 2;

    // Optional "idiot crash" style bound-flip heuristic before first factorization.
    bool enable_idiot_crash = false;
    Int idiot_crash_passes = 2;
    Int idiot_crash_max_flips = 10000;
    Real idiot_crash_min_gain = 1e-9;
    bool enable_structural_crash = false;
    Int structural_crash_max_swaps = 64;
    Real structural_crash_min_pivot = 1e-7;
    // A dual feasible crash from the slack basis (#614): one dual simplex
    // pivot, bound flips included, on each row of a GUB or network set that
    // holds no column an earlier of these pivots made basic, so its pivot row
    // is the row itself. Runs on a cold start, in the box pass too, after the
    // cost perturbation, and on a stall restart; not with the other two
    // crashes, which move the start it reads. Its pivots count in no iteration
    // count or limit. An Infeasible from a crash start whose ray does not
    // hold is solved again without it.
    TriangularCrash triangular_crash = TriangularCrash::Off;
    Real triangular_crash_min_pivot = 1e-3;

    // SIP-style parallel candidate scan (CHUZC), guarded and off by default.
    bool enable_sip_parallel_candidates = false;
    bool enable_sip_parallel_dual_scan = false;
    Int sip_parallel_min_nonbasic = 4096;
    Int sip_parallel_grain = 512;
    Int sip_parallel_min_threads = 2;
    bool sip_parallel_disable_on_stall = true;
    Int sip_parallel_stall_pivots = 32;
    bool enable_sip_parallel_candidate_sort = false;
    Int sip_parallel_sort_min_candidates = 4096;

    // SIP-style parallel leaving-row scan (CHUZR), guarded and off by default.
    bool enable_sip_parallel_chuzr = false;
    Int sip_parallel_min_rows = 2048;
    Int sip_parallel_row_grain = 256;

    // Hyper-sparse pivot-row ("row price") assembly (#131).
    // Forces the dense assembly kernel unconditionally, bypassing both the
    // BTRAN-density gate and the EMA history. Provided so the sparse and dense
    // kernels can be compared directly; the adaptive path is the default.
    bool force_dense_pivot_row = false;
    // Charge each pivot-row assembly the work it does (one unit per row
    // scanned, plus the nonzeros and slack entry of each row with a nonzero
    // BTRAN entry) instead of the whole matrix's nonzero count (#379, decided
    // in #378).
    // Off by default: work units pace the DSE fallback and the MIP's
    // heuristics, so the default waits on an LP and MIP benchmark.
    bool row_price_actual_work = false;
    // Fill ActualWorkStats (#622): a second work counter, by phase, that
    // charges the loops for the entries they visit. Off by default; a work
    // limit (setWorkLimit, #651) opens it too. It is a report: workUnits(),
    // LpResult::work_units and every rule that reads them (the DSE
    // fallback, the MIP's limits) are unchanged by it, so the path is too.
    bool actual_work_counter = false;
    // Also time each phase of it (a clock read a lap), for calibrating
    // the charges. Needs actual_work_counter. Off by default.
    bool actual_work_times = false;
    // Price the row over the nonbasic columns only (#549), as HiGHS's
    // HMatrix does: a row-wise copy of A keeps each row's nonbasic entries
    // first, in the matrix's own order, and moves the entering and leaving
    // columns' entries at each basis change. The nonbasic alpha_j and the
    // order of the row's support among them are those of the full scan; the
    // support's size, which the sparse candidate scan and the row price's
    // own kernel switch read, is not, so the path can differ; so can the work
    // units under row_price_actual_work, which skip the basic structural
    // entries too.
    // On by default (#609).
    bool row_price_nonbasic_only = true;
    // Add up the pivot row four entries at a time where the build has AVX2
    // (#857) or, with MIPX_SIMD_ISA=neon, NEON (#933); elsewhere it changes
    // nothing. The row and its support order are
    // the scalar loop's bit for bit, so the path is too. On by default (#894):
    // on the 15 CommaLAB recordings, six paired repeats, it took 0.97 of the
    // scalar loop's total time (0.94 on grid9, 0.97 on planar150, at most 1.012
    // on any). Off in legacy(), on in mip(). NEON's is not shown faster on an
    // Apple M5 Pro: 0.98 over five paired repeats, 0.95 to 1.01.
    bool row_price_simd = true;
    // Where the last rows were dense (kRowPriceUntrackedMinDensity), add the
    // row up without listing the entries touched and find them by one scan at
    // the end (#894). The row's values are the same bit for bit, but the list
    // is ascending and leaves out entries that cancelled to zero. So the path
    // can differ: a tie in the ratio test can fall another way on a row that
    // comes out less than half full, and the row's count, which
    // DseFallbackRule::HiGHS averages, is smaller by the cancelled entries.
    // On by default: on the 15 CommaLAB recordings, five paired
    // repeats, the iterations were the same and the total time 0.92 (planar150
    // 0.90, grid9 0.93, at most 1.007 on any). On an Apple M5 Pro 0.93, read on
    // the NEON build only (#933). Off in legacy().
    bool row_price_untracked = true;

    /// Set to true by the caller to stop the solve.
    const std::atomic<bool>* stop_flag = nullptr;

    // Keep DSE weights for the current basis across reinversions and warm
    // solves. On by default (#666); legacy() has it off.
    bool retain_dse_weights = true;

    // Under DSE, replace the leaving row's updated weight with its exact
    // value ||B^{-T} e_p||^2 from the pivot row's BTRAN before the weights
    // are updated, as HiGHS does. The update reads that weight for every
    // row, so a stale one (the 1.0 reset, say) drives the others down to the
    // clamp. #536 has the forced-DSE A/B. On by default with
    // retain_dse_weights and DseFallbackRule::HiGHS (#666); legacy() has it
    // off.
    bool dse_exact_pivot_weight = true;

    // Cheaper passes around the pivot column, same results (#587). Under DSE
    // the update vector's FTRAN runs in place on the pivot row's BTRAN result
    // instead of on a cleared copy of it, and the weight update makes one
    // pass with no branch per row: a dense, vectorizable one over all rows
    // when the pivot column is dense (a row with d_i == 0 keeps w_i exactly),
    // else the indexed one. The next BTRAN clears a dense v with one fill.
    // The pivot column's ascending pattern, past the dense switch, comes from
    // a branch-free scan. On by default (#609).
    bool fused_update_passes = true;

    // CHUZR compares a row's merit against the best score times the row's
    // weight (merit > best * w) and divides only on a new best, as HiGHS's
    // chooseNormal, instead of dividing every row's merit by its weight. The
    // two compares round differently, so a near-tie can pick another row.
    // Off by default; #562 has the A/B.
    bool chuzr_division_free = false;

    // CHUZR scans a short list of candidates instead of every infeasible row
    // while there are many of them and a pivot moves few rows (#841),
    // after HiGHS's HEkkDualRHS::createInfeasList. The list holds every
    // infeasible row whose score is at least a cutoff, the scores' 500th
    // largest (or 0.1% of them) when it was built. Only the rows of a pivot's
    // column and flips change score, and they are checked against the cutoff
    // as they do, so the list stays complete; once no score in it reaches the
    // cutoff, the next full scan builds another. Unlike HiGHS's, the row
    // chosen is always the full scan's, ties included, so the path is
    // bit-identical. Not used with chuzr_division_free, nor at the final
    // primal tolerance.
    bool chuzr_short_list = true;

    // CHUZC computes each candidate's dual slack, |alpha|, the Harris bound
    // and the row's finiteness and dual-infeasibility checks as it collects
    // the candidate (#586), as HiGHS's choosePossible does, instead of in
    // four passes over the candidates afterwards; it skips the candidate's
    // unused ratio, divides for the relative-pivot test only when a
    // multiply cannot settle it, and reads the bound gap only for the
    // candidates the large-step prefilter takes. After the sparse scan the
    // reduced-cost update walks the nonbasic row entries it packed, which it
    // does unless the last dual step was zero.
    // The scan goes block by block, branch-free where no candidate of the
    // block lowers the Harris bound, and stores only the candidates the
    // prefilter's first pass can take; when that pass is not enough, it
    // collects them all (#838).
    // Each value and the order of every pass are those of the passes it
    // replaces, so the path is bit-identical. A TBB build's parallel
    // candidate scan is not used with it, so enable_sip_parallel_candidates
    // needs this off.
    // On by default (#609). On an Apple M5 Pro it took 0.88 of the time on the
    // 15 CommaLAB recordings, read on the NEON build only (#933).
    bool fused_chuzc = true;

    // removeRows keeps the basis by first pivoting each deleted row's
    // nonbasic logical into it (#519). Without this, the basis is kept only
    // when every deleted row's basis position goes with that row; after
    // pivots, a deleted row's logical usually sits basic elsewhere, and the
    // next solve starts cold. On by default (#776): on the CommaLAB
    // recordings (#471) with #774's and #775's defaults, a paired,
    // interleaved smoke took the seven sequences from 37.1 s to 36.3 s
    // (geomean 0.944), fewer iterations on six of them and +1.4% on grid9.
    // Off in legacy(), which the MIP starts from: its cut loop removes rows,
    // and that path was not measured.
    bool keep_basis_on_row_removal = true;

    // removeCols keeps the basis by swapping each deleted basic column for a
    // nonbasic variable. By default that is the logical with the largest
    // entry of the column's row of B^-1, whatever it does to the reduced
    // costs: on the CommaLAB recordings (#471) it left about 11k dual
    // infeasibilities per round on grid9 (#784). With this, a two-sided dual
    // ratio test (Harris, with a relative |alpha| floor) along that row picks
    // the variable, structural or logical, whose pivot keeps every dual
    // feasible reduced cost feasible; the deleted column's own sign does not
    // bind, as it leaves the model. The old rule remains when no candidate
    // passes the floor. On by default (#785): on those recordings it takes
    // the repairs' added infeasibilities to 0, and a paired, interleaved
    // smoke took the seven sequences from 348.6k iterations to 330.8k
    // (grid9 -12%, at most +1.1% on three) and 45.7 s to 42.6 s. Off in
    // legacy(), which the MIP starts from: its column removals were not
    // measured.
    bool column_removal_dual_ratio = true;

    // Hold a warm Optimal whose point holds in the model's units
    // (primalHoldsUnscaled()) to what a cold one is held to (#645): solve()'s
    // clean-up on the unscaled model from its basis when its multipliers are
    // refuted, and no more; on a model left unscaled, nothing, as a cold
    // verdict. Without this, a warm verdict must pass the multiplier check
    // itself or goes to a cold start from the slack basis (#241, #249). The
    // check is knowingly stricter than the tolerances (#282): pilot87's own
    // optimal basis, loaded with setBasis, is refuted by a reduced cost of
    // -7e-8 on a nonbasic column with a range of 7.5e5, and was solved again
    // in 9828 iterations against 9618 cold. Every other warm verdict that
    // fails its check (an Optimal whose point misses, an Infeasible whose ray
    // fails) still gets the cold start. Meant for a fresh LP warm started
    // from the basis of a similar one (#639), not for a basis reached
    // through pivots after addRows, which the check is for. Off by default.
    bool warm_verdict_as_cold = false;

    // Start a solve() from the factors in memory, their updates included,
    // when they are of its basis over the same rows and columns, instead of
    // factorizing it anew (#935): after bound changes alone, or a setBasis
    // with the same basic variables. Only a call's first pass does; a later
    // one can follow a verdict the factors spoiled. It factorizes as before
    // where an LU trigger asks for it. Off, in mip() too: over 8 copies of 8
    // of #869's instances (one thread, 60 s) the search did 1.05 times the LP
    // iterations a second, but its time was level (0.998, geomean) and
    // roll3000 ended with a wider gap on 7 of its 8 copies.
    bool keep_start_factors = false;

    /// enable_bfrt and enable_adaptive_bfrt, the unset ones as `pricing` has
    /// them.
    [[nodiscard]] bool bfrtEnabled() const {
        return enable_bfrt.value_or(pricing == PricingStrategy::Auto);
    }
    [[nodiscard]] bool adaptiveBfrtEnabled() const {
        return enable_adaptive_bfrt.value_or(pricing != PricingStrategy::Auto);
    }
    /// cost_perturbation_logical_jitter, unset as `pricing` has it (#642).
    [[nodiscard]] bool logicalJitterEnabled() const {
        return cost_perturbation_logical_jitter.value_or(pricing == PricingStrategy::SteepestEdge);
    }

    /// The defaults before #609, all of them, final_dual_tolerance off (on
    /// since #685) and final_primal_tolerance off (on since #695), the DSE
    /// bundle off (on since #666): the Cost rule,
    /// no kept or exact pivot weights, and Auto's fallback kept across
    /// solves (auto_dse_each_solve, on since #775), and no warm box pass or
    /// exact warm DSE weights (warm_box_phase1, warm_exact_dse_init, on since
    /// #774), and no kept basis on row removal (keep_basis_on_row_removal, on
    /// since #776) or ratio test in the column-removal repair
    /// (column_removal_dual_ratio, on since #785), and Auto scaling with
    /// unrounded factors (Ruiz with scaling_round_pow2 since #786); the CLI's
    /// --legacy-lp-defaults. The hard-stall guard (#640) and its backstop
    /// (stall_cost_perturbation_logicals, #1078) stay on here.
    [[nodiscard]] static DualSimplexOptions legacy();

    /// What MipSolver's LPs start from (#894): legacy() with the faster passes
    /// that keep its path: fused_chuzc, fused_update_passes and row_price_simd
    /// bit for bit, row_price_untracked but for what its comment says. On
    /// #869's panel, one thread, 2000 nodes and two repeats, every finished
    /// search was legacy()'s, at 0.93 of its CPU time (geomean).
    [[nodiscard]] static DualSimplexOptions mip();
};

inline DualSimplexOptions DualSimplexOptions::legacy() {
    DualSimplexOptions o;
    o.dse_fallback_rule = DseFallbackRule::Cost;
    o.retain_dse_weights = false;
    o.dse_exact_pivot_weight = false;
    o.scaling_strategy = ScalingStrategy::Auto;
    o.scaling_round_pow2 = false;
    o.enable_primal_devex = false;
    o.box_phase1 = false;
    o.warm_box_phase1 = false;
    o.warm_exact_dse_init = false;
    o.enable_bfrt = false;
    o.enable_adaptive_bfrt = true;
    o.bfrt_sparse_flip_update = false;
    o.lu_forrest_tomlin = false;
    o.lu_dense_switch_density = 0.0;
    o.lu_singleton_prepass = false;
    o.lu_row_singletons_first = false;
    o.singular_backtrack = false;
    o.lu_batched_bucket_moves = false;
    o.lu_fast_setup = false;
    o.lu_skip_empty_buckets = false;
    o.lu_threshold_pivot_search = false;
    o.lu_logical_first = false;
    o.lu_work_refactor_ratio = 0.0;
    o.lu_ltranspose_by_row = false;
    o.lu_solve_drop_tolerance = 0.0;
    o.enable_bound_perturbation = true;
    o.row_price_nonbasic_only = false;
    o.row_price_simd = false;
    o.row_price_untracked = false;
    o.fused_update_passes = false;
    o.fused_chuzc = false;
    o.chuzr_short_list = false;
    o.final_dual_tolerance = 0.0;
    o.final_primal_tolerance = 0.0;
    o.auto_dse_each_solve = false;
    o.keep_basis_on_row_removal = false;
    o.column_removal_dual_ratio = false;
    return o;
}

inline DualSimplexOptions DualSimplexOptions::mip() {
    DualSimplexOptions o = legacy();
    o.row_price_simd = true;
    o.row_price_untracked = true;
    o.fused_update_passes = true;
    o.fused_chuzc = true;
    return o;
}

/// The dual simplex, warm-started from the last basis.
class DualSimplexSolver : public LpSolver {
public:
    DualSimplexSolver() = default;

    void load(const LpProblem& problem) override;
    LpResult solve() override;

    Status getStatus() const override { return status_; }
    Real getObjective() const override;

    std::vector<Real> getPrimalValues() const override;
    std::vector<Real> getDualValues() const override;
    /// After Optimal: c - A^T y of getDualValues(), to round-off. On an
    /// ill-conditioned basis a column can show a wrong-signed d_j below what
    /// the basis resolves (about |c_B|^T |B^-1 a_j| eps): the primal path
    /// prices out a ray whose gain is round-off of its terms (#241, #319).
    std::vector<Real> getReducedCosts() const override;

    /// Nonbasic structural columns at one active bound in the current optimum.
    /// Applies the dual feasibility tolerance in the units of the accepted solve.
    std::optional<LpDualDegeneracy> measureDualDegeneracy() const;
    /// Dual infeasibility of the current basis as the next warm solve finds
    /// it, e.g. after an edit (#784): reduced costs from a fresh factorization,
    /// in the units the solver holds (minimizing; scaled while isScaled()),
    /// against kDualTol. Wrong-signed boxed variables count, though a solve
    /// would flip them to their other bound. A diagnostic: it factorizes and
    /// prices a copy of the solver, which leaves this one as it was.
    /// Unavailable without a consistent basis or when the basis is singular.
    std::optional<LpDualInfeasibility> measureDualInfeasibility() const;
    /// Current Optimal objective after checking primal feasibility and the dual
    /// gap in model units. Unavailable after an LP edit or if the check fails.
    [[nodiscard]] std::optional<Real> checkedOptimalObjective() const;
    /// See LpSolver::getDualRay(). The ray is the row of B^{-1} for the basic
    /// variable that the dual ratio test proved cannot reach its bound.
    std::vector<Real> getDualRay() const override;
    /// See LpSolver::getPrimalRay(). The ray is the entering column's
    /// direction (B^{-1} a_q, signed by the entering move) from the primal
    /// ratio test that found nothing blocking.
    std::vector<Real> getPrimalRay() const override;

    /// Empty before the first solve or setBasis after a load().
    std::vector<BasisStatus> getBasis() const override;
    /// Ignored, keeping the current basis, unless it has one entry per
    /// column and row and exactly one Basic entry per row.
    void setBasis(std::span<const BasisStatus> basis) override;

    /// A basis to come back to with its factorization (#890): from keepBasis(),
    /// for returnToBasis() on the same solver, which no copy of it is.
    class KeptBasis {
        friend class DualSimplexSolver;
        std::vector<Index> basis_;
        std::vector<Index> nonbasic_;
        std::vector<Index> basis_pos_;
        std::vector<Index> nonbasic_pos_;
        std::vector<BasisStatus> var_status_;
        std::vector<Real> weights_;
        std::vector<std::uint8_t> row_exact_;
        Int weight_resets_ = 0;
        bool weights_dse_ = false;
        SparseLU::UpdateMark lu_mark_{};
        std::uint64_t structure_serial_ = 0;
    };
    /// Keeps the current basis, its pricing weights and the point its
    /// factorization is at, factorizing if an edit dropped the factors.
    /// Nothing without a basis, or if it cannot be factorized.
    [[nodiscard]] std::optional<KeptBasis> keepBasis();
    /// Installs `kept` again, as setBasis() would, and starts the next solve()
    /// from its factors rather than factorizing: the product-form updates made
    /// since are rolled back. Where the LU cannot go back (a factorization or a
    /// Forrest-Tomlin update since), it factorizes `kept` once, and `kept` then
    /// marks those factors. With `keep_weights` that solve also starts from the
    /// kept pricing weights, else from 1. False, changing nothing, if the
    /// model was loaded or had rows or columns added or removed since.
    bool returnToBasis(KeptBasis& kept, bool keep_weights);
    /// Hands over the count of factorizations that keepBasis(), returnToBasis()
    /// and the edit calls made since the last solve(), which would else be in
    /// the next one's RefactorStats::edits: before a copy, so that only one
    /// solver reports them.
    [[nodiscard]] Int takePendingRefactors() { return std::exchange(pending_edit_refactors_, 0); }

    void addRows(std::span<const Index> starts, std::span<const Index> indices,
                 std::span<const Real> values, std::span<const Real> lower,
                 std::span<const Real> upper) override;
    /// Remove rows, keeping the basis when every remaining basic variable
    /// survives the removal. With keep_basis_on_row_removal, each deleted
    /// row's logical is first pivoted into the basis (on the largest entry of
    /// B^{-1} of its column, one Forrest-Tomlin update each), so the basis
    /// survives whenever it can be factorized; the variable that leaves goes
    /// to its bound nearest its current value.
    ///
    /// Postcondition: re-solve before reading a solution. When the basis is
    /// kept, primal and reduced-cost values of the surviving variables carry
    /// over and the duals are zero. When it cannot be kept, there is no basis
    /// and getPrimalValues(), the reduced costs and the duals read zero, and
    /// getObjective() the objective offset, rather than stale values from the
    /// old problem.
    void removeRows(std::span<const Index> rows) override;

    /// See LpSolver::addCols(). Each new column is scaled on its own, to a
    /// largest entry of 1 against the current row scaling; the rest of the
    /// model keeps its scaling. The factors stay valid (the basis matrix does
    /// not change), and the next solve() starts from the kept basis.
    void addCols(std::span<const Index> starts, std::span<const Index> indices,
                 std::span<const Real> values, std::span<const Real> obj,
                 std::span<const Real> lower, std::span<const Real> upper) override;
    /// See LpSolver::removeCols(). Each removed basic column is swapped, one
    /// Forrest-Tomlin update at a time, so the basis stays nonsingular: for
    /// the variable a dual ratio test along its basis row of B^{-1} picks
    /// (column_removal_dual_ratio), else for the logical of a row on which
    /// that row is largest. When
    /// the current basis cannot be factorized there is no basis afterwards,
    /// as after removeRows().
    ///
    /// Postcondition: re-solve before reading a solution.
    void removeCols(std::span<const Index> cols) override;

    void setColBounds(Index col, Real lower, Real upper) override;
    void setRowBounds(Index row, Real lower, Real upper) override;
    void setObjective(std::span<const Real> obj) override;
    void setColObjective(Index col, Real cost) override;

    /// Most iterations of one solve.
    void setIterationLimit(Int limit) { iter_limit_ = limit; }
    /// Forget the current basis, so the next solve() starts cold from the
    /// crash basis, as a first solve does.
    void clearBasis() { dropBasis(); }
    [[nodiscard]] Int getIterationLimit() const { return iter_limit_; }
    /// Stop a solve() with Status::ObjectiveCutoff once the dual proves that
    /// no feasible point is better than @p cutoff: the objective,
    /// offset included, is at least it when minimizing and at most it when
    /// maximizing. An infinite or NaN cutoff, or none, is off (the default),
    /// and the solve is then the one without this option. It stays set until
    /// it is changed, and a copy of the solver carries it.
    ///
    /// Only the dual phase looks for it, before each pivot. The proof is made
    /// from the multipliers of the true costs and the true bounds, so cost
    /// shifts and perturbations cannot fake it. A reduced cost of the wrong
    /// sign on an infinite bound is charged at the bound the rows imply for
    /// its column, and there is no proof without one, however small it is,
    /// unless it is the round-off of its own sum. An LP that is infeasible
    /// may stop here too: the dual passes every cutoff on its way to that
    /// verdict.
    ///
    /// After such a stop LpResult::objective is the proven bound, between the
    /// cutoff and the optimum, and getDualValues() holds the multipliers that
    /// prove it. The point is not feasible: getObjective() is its objective,
    /// no bound. The basis is kept, and the next solve() starts from it.
    void setObjectiveCutoff(std::optional<Real> cutoff) {
        objective_cutoff_ = cutoff && std::isfinite(*cutoff) ? cutoff : std::nullopt;
    }
    [[nodiscard]] std::optional<Real> objectiveCutoff() const { return objective_cutoff_; }
    /// A cap on the work count W of one solve(), 0 for none (the
    /// default). W is counted from the start of solve(): the actual work
    /// counter's ticks (getActualWorkStats(), entries visited, the LU's own
    /// ticks included) plus, for each factorization,
    /// SparseLU::lastRefactorWork() and the refactor overhead (2 nnz of
    /// [A | -I]). A solve() opens that counter under a limit or under
    /// DualSimplexOptions::actual_work_counter; it only adds, so the path
    /// is the same either way. W is checked at the head of each dual
    /// iteration, beside the iteration limit, and reaching it ends the solve
    /// as the iteration limit does, with Status::IterLimit. Unlike
    /// iterations, W tracks what the iterations cost: a stalled warm start
    /// whose iterations each refactor runs out of W long before it runs out
    /// of iterations.
    void setWorkLimit(std::uint64_t limit) { work_limit_ = limit; }
    [[nodiscard]] std::uint64_t workLimit() const { return work_limit_; }
    /// W of the last solve(); 0 when it ran with the counter closed (no
    /// limit and no actual_work_counter).
    [[nodiscard]] std::uint64_t solveWork() const { return last_solve_work_; }
    /// W of the last solve() up to its first dual iteration's limit check:
    /// loading the basis, the start factorization, the perturbations and
    /// the other passes before the loop. 0 with the counter closed, and
    /// equal to solveWork() when no iteration's check was reached.
    [[nodiscard]] std::uint64_t setupWork() const { return setup_work_; }
    void getColBounds(Index col, Real& lower, Real& upper) const;
    /// Print the log.
    void setVerbose(bool v) { verbose_ = v; }
    /// Replace every option; change a copy of getOptions() to set one.
    void setOptions(const DualSimplexOptions& options);
    /// The options in use.
    [[nodiscard]] const DualSimplexOptions& getOptions() const { return options_; }
    /// The scaling the loaded model carries: A' = R A C with R = diag of the
    /// row factors and C of the column ones. The factors mean something only
    /// while isScaled(); otherwise they are not kept in step with row edits.
    [[nodiscard]] bool isScaled() const { return scaled_; }
    [[nodiscard]] std::span<const Real> rowScaleFactors() const { return row_scale_; }
    [[nodiscard]] std::span<const Real> colScaleFactors() const { return col_scale_; }

    /// Access work unit counter (includes LU work).
    [[nodiscard]] const WorkUnits& workUnits() const { return work_; }
    void resetWorkUnits() {
        work_.reset();
        lu_.resetWorkUnits();
    }

    /// A bound on the optimal objective, in the model's own sense: what the
    /// duals of the last solve prove, or the column bounds alone if that is
    /// better. It holds up to round-off, also after a solve that a limit
    /// stopped. Infinite when neither proves anything.
    [[nodiscard]] Real provenBound();

    /// Get a tableau row for basis position `basis_pos` in external (unscaled) space.
    /// Returns a dense vector of size num_cols + num_rows (structural + slacks).
    /// If no factored basis is available, the vector is all zeros.
    /// The tableau row satisfies: x_i + sum_{j nonbasic} alpha_j * x_j = 0
    /// where the sum includes both structural and slack variables.
    /// Returns the entries visited, the BTRAN's left out: the LU's counter
    /// has those, and the next solve's work units take them in.
    std::uint64_t getTableauRow(Index basis_pos, std::vector<Real>& tableau_row);

    /// The row of the basis inverse behind getTableauRow(basis_pos), in
    /// external space and by its nonzeros: weights w_i, rows ascending, for
    /// which sum_i w_i (a_i x - s_i) has coefficient 1 on the basic variable
    /// there and 0 on every other basic one. Empty without a factored basis.
    /// Returns the entries found; the LU's counter has the BTRAN.
    std::uint64_t getBasisInverseRow(Index basis_pos, std::vector<Index>& rows,
                                     std::vector<Real>& weights);

    /// HiGHS's computeBasicDegenerateDuals: for each of `cols` that is basic
    /// at one of its bounds after an Optimal solve, set its entry of
    /// `reduced_costs` (external, as getReducedCosts() gives them) to the
    /// largest reduced cost some optimal dual solution has there, if that is
    /// at least `threshold` in magnitude. Infinite when the rows alone hold the
    /// column at the bound. Each entry holds on its own, not together with the
    /// others. Returns the work ticks, one BTRAN and at most one tableau row a
    /// column; 0 and no change without a current optimal basis.
    std::uint64_t addBasicDegenerateReducedCosts(std::span<const Index> cols, Real threshold,
                                                 std::span<Real> reduced_costs);

    /// Get row `row` of the constraint matrix in external (unscaled) space,
    /// together with its external row bounds.
    ///
    /// The logical of row i is the row activity s_i = a_i^T x bounded by
    /// [lower, upper], so this is what a cut generator needs to substitute a
    /// nonbasic logical back into structural columns. Rows added after load()
    /// are included, which is the point: their coefficients are not in the
    /// LpProblem the solver was loaded from.
    void getRowExternal(Index row, std::vector<Index>& indices, std::vector<Real>& values,
                        Real& lower, Real& upper) const;

    /// Get the basis position of a variable, or -1 if nonbasic.
    [[nodiscard]] Index basisPosition(Index var) const {
        if (var < 0 || var >= static_cast<Index>(basis_pos_.size())) {
            return -1;
        }
        return basis_pos_[var];
    }

    /// Get the number of rows in the current problem.
    [[nodiscard]] Index numRows() const { return num_rows_; }

    /// Get the number of structural columns in the current problem.
    [[nodiscard]] Index numCols() const { return num_cols_; }

    /// Diagnostics for the adaptive Harris ratio test (#159), accumulated over
    /// the most recent solve(). Exposed for observability and testing.
    struct AdaptiveHarrisStats {
        Int primal_expansion_pivots = 0;   // primal pivots needing tolerance expansion
        Int rejected_pivots = 0;           // candidates rejected for poor relative pivot quality
        Int bfrt_high_flip_refactors = 0;  // refactorizations forced by high BFRT flip counts
        // Primal pivots that step past a repair row declined below
        // kRepairRelPivotTol of its column, rather than pivot on it (#539).
        Int overshot_repairs = 0;
        // Accepted dual pivots whose ratio test flipped bounds (#537).
        Int bfrt_flip_iterations = 0;
        // Ratio tests whose fused scan ran again for the candidates it had
        // left out, as the prefilter's first pass was not enough (#838).
        Int candidate_rescans = 0;
    };
    [[nodiscard]] const AdaptiveHarrisStats& getAdaptiveHarrisStats() const {
        return adaptive_harris_stats_;
    }

    /// Diagnostics for the hyper-sparse pivot-row ("row price") kernel (#131),
    /// accumulated over the most recent solve(), all of its internal passes
    /// (cold retry, unscaled clean-up) included. Exposed for observability and
    /// testing, so the path actually taken can be asserted.
    struct RowPriceStats {
        Int sparse_assemblies = 0;     // assemblies completed by the sparse kernel
        Int dense_assemblies = 0;      // assemblies completed by the dense kernel
        Int fill_in_fallbacks = 0;     // sparse assemblies abandoned mid-way for fill-in
        Int untracked_assemblies = 0;  // dense assemblies under row_price_untracked's scan (#894)
        Real ema_alpha_density = 0.0;  // EMA of assembled alpha-row density (live state)
        Int nonbasic_row_builds = 0;   // builds of row_price_nonbasic_only's row copy (#816)
    };
    [[nodiscard]] const RowPriceStats& getRowPriceStats() const { return row_price_stats_; }

    /// Work of the most recent solve(), all of its internal passes included,
    /// by phase (#622), under actual_work_counter or a work limit; zero
    /// without either.
    /// A unit is one entry, row or candidate visited, with no weights. `loops`
    /// is what the simplex loops do, charged next to each loop; `lu` is the
    /// LU's own ticks (the same charges workUnits() takes) spent in the phase.
    /// Factorization is charged as the LU charges it, its fill only, so
    /// Rebuild's units understate the elimination's time (the work limit's W
    /// adds the elimination's own count). The passes before the loop, the
    /// dual infeasibility repair and the cost and bound perturbations are
    /// charged to Other (#651). LU work from before the call is not in.
    struct ActualWorkStats {
        enum Phase : std::uint8_t {
            Rebuild,       // factorization, x_B and duals from scratch
            Pricing,       // leaving row scan; primal entering scan
            RowSolve,      // BTRAN of the pivot row
            RowPrice,      // pivot row assembly, upkeep of its row copy
            RatioTest,     // candidate collection and groups; primal ratio test
            ColumnSolve,   // FTRAN of the entering column, its patterns
            FlipUpdate,    // bound flips' move of x_B, its FTRAN included
                           // (a full recompute of x_B is Rebuild)
            PrimalUpdate,  // x_B step and the infeasible set
            DualUpdate,    // reduced costs and y; primal Devex weights
            WeightUpdate,  // DSE (its FTRAN included) or dual Devex weights,
                           // but not the exact weight's squares (RowSolve)
            WeightInit,    // DSE weights from scratch (exact: a BTRAN a row)
            LuUpdate,      // the factors' update
            Other,         // the rest: LU ticks and time outside the above
            kNumPhases
        };
        struct Entry {
            std::uint64_t loops = 0;
            std::uint64_t lu = 0;
            double seconds = 0.0;  // under actual_work_times
        };
        std::array<Entry, kNumPhases> phase{};
        [[nodiscard]] static const char* name(std::size_t p);
        [[nodiscard]] std::uint64_t ticks() const {
            std::uint64_t t = 0;
            for (const Entry& e : phase) {
                t += e.loops + e.lu;
            }
            return t;
        }
        [[nodiscard]] double units() const { return static_cast<double>(ticks()) * 1e-6; }
        void add(const ActualWorkStats& other) {
            for (std::size_t p = 0; p < phase.size(); ++p) {
                phase[p].loops += other.phase[p].loops;
                phase[p].lu += other.phase[p].lu;
                phase[p].seconds += other.phase[p].seconds;
            }
        }
    };
    [[nodiscard]] const ActualWorkStats& getActualWorkStats() const { return actual_work_; }

    /// DSE-to-Devex fallbacks of the most recent solve(), all of its internal
    /// passes included, by cause. The cost check reads work units, so a
    /// change to how work is charged can move it (#379).
    struct DseFallbackStats {
        Int cost = 0;        // DSE's extra BTRAN work over its share of the total
        Int degenerate = 0;  // a degenerate pivot streak under DSE
        // Under DseFallbackRule::HiGHS: too many costly DSE iterations, or
        // too large a running log error of the updated pivot weights.
        Int density = 0;
        Int weight_error = 0;
        // Not a fallback: the Devex frameworks begun under devex_highs_update
        // or devex_highs_framework (#568), the first one included.
        Int devex_frameworks = 0;
        // Not a fallback: the switches back to DSE after a Devex stall,
        // devex_stall_dse_switch_pivots (#712), at most one a call.
        Int devex_stall_switches = 0;
        // Not a fallback: 1 when auto_dse_each_solve started this call on
        // DSE where an earlier call's fallback would have kept Devex (#775).
        Int dse_solve_restarts = 0;
        // Diagnostic (#589): the iteration of the solve (its pivots and
        // retries, as DegeneracyStats sums them, the switching pivot
        // included) at the first fallback to Devex, -1 when DSE was never
        // dropped.
        Int first_fallback_iteration = -1;
    };
    [[nodiscard]] const DseFallbackStats& getDseFallbackStats() const {
        return dse_fallback_stats_;
    }

    /// Exact DSE weight initializations of the most recent solve(), all passes.
    struct DseInitStats {
        Int exact_inits = 0;
        std::int64_t computed_rows = 0;  // a BTRAN each
        std::int64_t kept_rows = 0;      // warm_exact_dse_reuse (#829)
    };
    [[nodiscard]] const DseInitStats& getDseInitStats() const { return dse_init_stats_; }

    /// CHUZR's scans in the most recent solve(), all passes (#841).
    struct ChuzrStats {
        std::int64_t full_scans = 0;    // of the whole infeasible set
        std::int64_t short_scans = 0;   // settled by the short candidate list
        std::int64_t list_builds = 0;   // short lists built
        std::int64_t rows_scanned = 0;  // by both kinds of scan
    };
    [[nodiscard]] const ChuzrStats& getChuzrStats() const { return chuzr_stats_; }

    /// Basis starts and recoveries across all passes of the most recent solve().
    struct BasisStartStats {
        bool cold_start = false;
        bool kept_factors = false;       // started from returnToBasis()'s factors
        bool factors_in_memory = false;  // from the last ones (keep_start_factors)
        bool singular_recovery = false;
        // The triangular crash (#614), summed over its runs but for the
        // dual infeasible columns, which are the last run's: structurals only,
        // with the slack basis and with the crash basis, against the bounds the
        // pass works on (a box pass's are all finite, so it counts none).
        Int crash_set_rows = 0;
        Int crash_infeasible_rows = 0;
        Int crash_blocked_rows = 0;
        Int crash_pivots = 0;
        Int crash_slack_dual_infeasible = 0;
        Int crash_dual_infeasible = 0;
        // A warm verdict's way to the cold retry (#804). reach_only_cleanup:
        // a warm Optimal whose point held, refuted only by reach pricing
        // (UnscaledOptimality::ReachOnly), went to the unscaled clean-up.
        // cold_fallback: the warm verdict was given to the cold retry, after
        // fallback_warm_iterations iterations (the clean-up's included).
        bool reach_only_cleanup = false;
        bool cold_fallback = false;
        Int fallback_warm_iterations = 0;
    };
    [[nodiscard]] BasisStartStats basisStartStats() const { return basis_start_stats_; }

    /// Degeneracy and perturbation counters of the most recent solve() (#422),
    /// summed over all of its passes (cold retry, unscaled clean-up included).
    /// A pivot is degenerate when its primal step is within
    /// adaptive_refactor_degenerate_pivot_tol of zero, the test the stall
    /// streak behind the bound perturbation counts (a primal-phase bound flip
    /// counts as a pivot). A dual pivot stalls the dual objective on a zero
    /// dual step instead, which dual_zero_steps counts. dual_pivots +
    /// primal_pivots + retry_iterations == LpResult::iterations, but for a
    /// solve that ends in Error.
    struct DegeneracyStats {
        Int dual_pivots = 0;
        Int dual_degenerate_pivots = 0;  // dual pivots with a zero primal step
        Int dual_zero_steps = 0;         // dual pivots with a zero dual step (dual degeneracy)
        Int max_dual_zero_step_streak = 0;
        // Zero dual steps that moved the entering cost (a nonzero shift).
        Int zero_step_cost_shifts = 0;
        Int primal_pivots = 0;
        Int primal_degenerate_pivots = 0;
        // The longest run of degenerate_pivot_streak, the stall streak itself:
        // in the dual phase every refactor ends it, the primal phase carries
        // it over its routine refactors. max_dual_zero_step_streak only ends on a nonzero
        // dual step.
        Int max_degenerate_streak = 0;
        // Iterations without a pivot: a refactor and retry, a ray guard's
        // price-out, a stall restart.
        Int retry_iterations = 0;
        bool cost_perturbed = false;  // the cold-start cost perturbation was applied
        // Nonbasic structural columns whose cost the phase-1 cost shifts
        // moved (a wrong-sign reduced cost, or any nonzero one on a free
        // column), summed over each time they are applied (the start of
        // each pass and each stall restart, #535).
        Int cost_shifted_columns = 0;
        // Iterations of the box dual phase 1 (box_phase1, #539), included in
        // the pivot counts above; 0 when it did not run.
        Int box_phase1_iterations = 0;
        // Times the stall-triggered cost perturbation was applied (#427).
        Int stall_cost_perturbations = 0;
        // Times the cold-start or stall-triggered perturbation, with the
        // zero-step and dual correction shifts held with it, came off at
        // primal feasibility. The phase-1 cost shifts coming off are not
        // counted.
        Int cost_perturbation_removals = 0;
        Int bound_perturbation_activations = 0;
        Int bound_perturbation_escalations = 0;
        // Times the a priori outward perturbation (#425) was applied; its
        // escalations count in bound_perturbation_escalations.
        Int primal_bound_perturbation_activations = 0;
        // Times a primal-phase stall put it on (#546).
        Int primal_stall_perturbation_activations = 0;
        // Cleanups entered at an apparent optimum after the bound
        // perturbation came off or nonbasics were put back on their bounds.
        Int cleanup_phases = 0;
        Int cleanup_budget_exhausted = 0;  // cleanups declared Optimal on an exhausted budget
        // Cleanups whose budget ran out on a basis infeasible for the
        // unperturbed LP, so the solve went on (#426).
        Int cleanup_budget_rejected = 0;
        // Diagnostic (#589), for comparing the pivot path with HiGHS's.
        // Columns the dual ratio test (BFRT) flipped to their other bound,
        // and the dual pivots that flipped at least one.
        Int bound_flips = 0;
        Int flip_pivots = 0;
        // The cold-start cost perturbation: the base of the last one applied
        // (a box phase 1 pass applies its own first) and the largest shift
        // that one put on a column's cost, the logical jitter aside (0 when
        // none).
        Real cost_perturbation_base = 0.0;
        Real max_cost_perturbation = 0.0;
        // cost_perturbation_degenerate_factor (#859): passes whose start was
        // found dual degenerate and whose base it scaled.
        Int cost_perturbation_degenerate_starts = 0;
        // cost_perturbation_remove_on_leave (#859): leaving columns whose
        // perturbation came off in full, and those that kept some of it.
        Int cost_perturbation_leave_removals = 0;
        Int cost_perturbation_leave_kept = 0;
        // The solve's iteration count (dual_pivots + primal_pivots +
        // retry_iterations) when any cost perturbation (cold-start, stall or
        // zero-step shifts) first came off at an optimum, -1 when none did.
        Int first_cost_perturbation_removal = -1;
        // The final dual tolerance (final_dual_tolerance, #608): passes that
        // applied it, and the solve's iteration count when one first did,
        // -1 when none did.
        Int final_dual_pricings = 0;
        Int first_final_dual_pricing = -1;
        // Passes whose final_dual_tolerance_iter_limit ran out (#685).
        Int final_dual_budget_exhausted = 0;
        // Times the entering scan of an unscaled clean-up's final dual
        // tolerance phase picked a column by its reach alone
        // (kReachGainRelTol, #693). A pick need not end in a pivot: the
        // first primal pivot of a pass can turn the bound perturbation on
        // and price again.
        Int final_dual_reach_entries = 0;
        // The final primal tolerance (final_primal_tolerance, #695): passes
        // that applied it, those whose iteration limit ran out, and those
        // that gave it up on a row it could neither repair nor prove
        // infeasible, and those that then went back to the optimum it was
        // applied to.
        Int final_primal_pricings = 0;
        Int final_primal_budget_exhausted = 0;
        Int final_primal_given_up = 0;
        Int final_primal_restored = 0;
    };
    [[nodiscard]] const DegeneracyStats& getDegeneracyStats() const { return degeneracy_stats_; }

    /// Whether the last solve ended Infeasible after a point optimal to the
    /// primal feasibility tolerance (1e-7): final_primal_tolerance (#695)
    /// refuted it. The LP is infeasible by about that tolerance or less, which
    /// presolve's rounding of a side alone can cause, so a caller that
    /// presolved solves the model as loaded before it reports Infeasible.
    [[nodiscard]] bool infeasibleAtFinalPrimalTol() const {
        return status_ == Status::Infeasible && degeneracy_stats_.final_primal_pricings > 0;
    }

    /// Basis factorizations of the most recent solve() by what asked for
    /// them (#517), summed over all of its passes (cold retry, unscaled
    /// clean-up included). Each counts an attempt, so one that fails or
    /// throws is counted too. edits counts those of the edit calls since
    /// the solve before it or the last load() (removeCols swapping a basic
    /// column out).
    struct RefactorStats {
        // Each pass's first factorization of the basis it starts from: the
        // warm basis after the edits, or a cold start's crash basis.
        Int start = 0;
        // Scheduled: the LU's update count reached lu_update_limit, or its
        // Forrest-Tomlin updates cost more than twice the base factors
        // (small bases only); update_work: the work trigger
        // (lu_work_refactor_ratio).
        Int update_limit = 0;
        Int update_cost = 0;
        Int update_work = 0;
        // Numerical trouble: an updated U entry passed the growth limit; a
        // Forrest-Tomlin update failed its stability check; a pivot too
        // small on use; row and column pivots that disagree; an empty ratio
        // test on a dual-infeasible basis; no BFRT group; the primal ray
        // guard on updated factors; a singular basis replaced by a crash
        // basis; or by the basis of the last factorization that succeeded
        // (singular_backtrack).
        Int growth = 0;
        Int ft_unstable = 0;
        Int pivot_rejected = 0;
        Int pivot_mismatch = 0;
        Int empty_ratio_test = 0;
        Int no_bfrt_group = 0;
        Int ray_guard = 0;
        Int singular_recovery = 0;
        Int singular_backtrack = 0;
        // Adaptive: a degenerate pivot streak, consecutive high-flip BFRT
        // iterations, a stall restart from a crash basis.
        Int degenerate_stall = 0;
        Int bfrt_high_flip = 0;
        Int stall_restart = 0;
        // After the loop: the warm point put back after a cold retry that
        // stopped on a limit, and the unscaled clean-up's scaled basis.
        Int cold_restore = 0;
        Int unscaled_cleanup = 0;
        Int edits = 0;

        [[nodiscard]] Int total() const {
            return start + update_limit + update_cost + update_work + growth + ft_unstable +
                   pivot_rejected + pivot_mismatch + empty_ratio_test + no_bfrt_group + ray_guard +
                   singular_recovery + singular_backtrack + degenerate_stall + bfrt_high_flip +
                   stall_restart + cold_restore + unscaled_cleanup + edits;
        }
    };
    [[nodiscard]] const RefactorStats& getRefactorStats() const { return refactor_stats_; }

    /// Bench-only (#556): the matrix the basis is factorized from, [A | -I]
    /// of the model as the solver holds it (scaled while it is), and the
    /// basis's columns of it, as the last solve() left them. Column
    /// numCols() + i is row i's logical.
    [[nodiscard]] const SparseMatrix& basisMatrixForBench() const { return augmented_; }
    [[nodiscard]] std::span<const Index> basisColumnsForBench() const { return basis_; }
    /// Bench-only (#842): `observer` sees the basis LU's factorizations,
    /// solves and updates (SparseLU::setObserver).
    void setLuObserverForBench(LuObserver* observer) { lu_.setObserver(observer); }

    /// Test-only (#544): before each refactorization inside the pivot loop
    /// of factors that carry updates, check B^-1 B e_k = e_k at about
    /// `samples` basis positions through the updated factors
    /// (SparseLU::identityResidualForTesting). A solve's start, its restarts
    /// and restores, and the last window (which no refactorization ends) are
    /// not checked. The dual simplex runs no mixed-precision solves, so the
    /// probe leaves the pivot path as it was. 0 turns it off. The counts
    /// cover every solve() since this call.
    struct BasisCheckForTesting {
        Int checks = 0;           // refactorizations probed
        Real max_residual = 0.0;  // worst ||B^-1 B e_k - e_k||_inf seen
    };
    void setBasisCheckForTesting(Index samples) {
        basis_check_samples_ = samples;
        basis_check_ = {};
    }
    [[nodiscard]] const BasisCheckForTesting& basisCheckForTesting() const { return basis_check_; }

private:
    friend class BarrierSolver;
    friend class MipSolver;
    friend class PdlpSolver;
    // Loads with loadUntil, as PDLP's crossover does (lp_folding.h, #654).
    friend LpResult crossoverLifted(const LpProblem& lp, std::span<const Real> primal,
                                    std::span<const Real> reduced_costs,
                                    std::span<const Real> duals, DualSimplexSolver& simplex,
                                    const Deadline& deadline);
    // Pushes on makeBasisMatrix, as the barrier's crossover does (#1112).
    friend std::optional<std::vector<BasisStatus>> liftedBasis(const LpProblem& lp,
                                                               std::span<const Real> primal,
                                                               std::span<const Real> reduced_costs,
                                                               std::span<const Real> duals,
                                                               const Deadline& deadline);
    friend struct test::DualSimplexPricingAccess;

    // A crossover load shares its caller's solve deadline. A stopped load
    // leaves the simplex solver unloaded.
    [[nodiscard]] bool loadUntil(const LpProblem& problem, const Deadline& deadline);

    // Total number of variables = num_cols (structural) + num_rows (slacks).
    Index numVars() const { return num_cols_ + num_rows_; }

    // The current solve()'s iterations so far over all of its passes, as
    // DegeneracyStats counts them (#589's diagnostics).
    [[nodiscard]] Int solveIterationCount() const {
        return degeneracy_stats_.dual_pivots + degeneracy_stats_.primal_pivots +
               degeneracy_stats_.retry_iterations;
    }

    /// The only ways to change matrix_: setMatrix marks augmented_ out of date,
    /// the row edits edit it too (#961).
    void setMatrix(SparseMatrix matrix);
    void appendMatrixRows(std::span<const Index> starts, std::span<const Index> indices,
                          std::span<const Real> values);
    /// Drops the rows that `row_map` sends to -1 (SparseMatrix::removeRows).
    void removeMatrixRows(std::span<const Index> row_map);
    /// Build [A | -I], the matrix the basis is factorized from.
    [[nodiscard]] static std::optional<SparseMatrix> makeBasisMatrix(const SparseMatrix& matrix,
                                                                     const Deadline& deadline);
    /// Bring augmented_ up to date with matrix_. False at the deadline.
    [[nodiscard]] bool buildBasisMatrixSource(const Deadline& deadline = {});
    /// Swap each basic column in @p cols for a nonbasic variable (removeCols):
    /// the one removalRatioEntering picks under column_removal_dual_ratio,
    /// else, as also when it picks none, a row's logical.
    /// False, with the basis unchanged in meaning, when it cannot be done.
    bool swapOutBasicColumns(std::span<const Index> cols);
    /// The pivot row rho^T [A | -I] of a column removal, on the variables in
    /// `touched` (listed once each, `listed` set); zero and unset elsewhere.
    struct RemovalRow {
        std::vector<Real> alpha;
        std::vector<char> listed;
        std::vector<Index> touched;
    };
    /// column_removal_dual_ratio's choice for the basis position whose row
    /// of B^-1 is @p rho: the nonbasic variable, outside @p gone, whose pivot
    /// keeps the feasible entries of @p d (reduced costs of the current
    /// basis) feasible, or -1. Fills @p row, which must be clear on entry.
    Index removalRatioEntering(std::span<const Real> rho, std::span<const char> gone,
                               std::span<const Real> d, RemovalRow& row) const;
    /// Pivot the logical of each row with @p row_map entry -1 into the basis
    /// (removeRows with keep_basis_on_row_removal), on the model before the
    /// removal. False when the basis cannot be factorized or a pivot is too
    /// small; the basis is then to be dropped.
    bool pivotInRemovedRowLogicals(std::span<const Index> row_map);
    /// Drop the basis, sizing every per-variable vector to the model.
    void dropBasis();

    // Set up initial basis (all slacks basic).
    void setupInitialBasis();

    // Compute primal values for basic variables: x_B = B^{-1} * b.
    void computePrimals();

    // Compute dual values and reduced costs.
    void computeDuals();

    // The Lagrangian bound of the current basis's multipliers for the true
    // costs @p cost (internal units), over the unperturbed bounds: at most the
    // LP's internal optimum, offset left out, whatever the basis, up to
    // round-off. A reduced cost that needs a side its column lacks takes the
    // bound the rows imply for the column; with none the result is -kInf,
    // unless the reduced cost is round-off (kCutoffRoundOff of its terms, or
    // kResolvableRelTol for a basic column), which counts as zero.
    // @p y and @p d get the multipliers it is taken at and their reduced costs.
    Real dualBound(std::span<const Real> cost, std::vector<Real>& y, std::vector<Real>& d);
    // The bound at any multipliers @p y; those that need an infinite side are
    // set to zero. @p of_basis: they are the current basis's, whose basic
    // variables then count as priced at zero, round-off aside.
    Real lagrangianBound(std::span<const Real> cost, std::vector<Real>& y, std::vector<Real>& d,
                         bool of_basis);

    // Refactorize the basis, counting it in refactor_stats_ under @p trigger
    // (#517); the no-deadline form is an edit call's, counted in
    // pending_edit_refactors_ until the next solve() (a load() drops it).
    void refactorize();
    [[nodiscard]] bool refactorize(const Deadline& deadline, Int RefactorStats::* trigger);

    // Scaling.
    [[nodiscard]] bool computeScaling(const Deadline& deadline = {});
    [[nodiscard]] bool computeEquilibrationScaling(const Deadline& deadline);
    [[nodiscard]] bool computeGeometricMeanScaling(const Deadline& deadline);
    [[nodiscard]] bool computeRuizScaling(const Deadline& deadline);
    // Fills row_scale_/col_scale_ and returns whether to scale (factors left
    // at 1 when not); nullopt when the deadline passed.
    [[nodiscard]] std::optional<bool> computePow2EquilibrationScaling(const Deadline& deadline);
    [[nodiscard]] bool applyScaling(const Deadline& deadline = {});
    // The inverse of applyScaling(): the matrix, sides, bounds and objective
    // back in the model's units, with row_scale_/col_scale_ left as they were.
    [[nodiscard]] bool unapplyScaling(const Deadline& deadline = {});
    // Move primal_, dual_ and reduced_cost_ between the scaled and the model's
    // units with the current row_scale_/col_scale_.
    void convertValues(bool to_model);
    void rescaleKeepingBasis();
    LpResult solveFromCurrentBasis(const Deadline& deadline);
    // Verify warm verdicts before accepting them. A failed reach screen alone
    // gets a chance at unscaled clean-up before the cold retry.
    LpResult solveWithColdFallback(const Deadline& deadline);
    // A solve through the box dual phase 1: the box pass, then the main pass
    // warm from its basis. Cold (options_.box_phase1) from the crash basis, or
    // warm (options_.warm_box_phase1, #664) from the current one; either way
    // only when the start needs it, else the main pass alone.
    LpResult solveWithBoxPhase1(const Deadline& deadline, bool warm);
    // Whether the all-slack basis's reduced costs (the costs) ask for a bound
    // some column lacks: a lower-only column with c_j < 0, an upper-only one
    // with c_j > 0, or a free one with c_j != 0.
    bool allSlackBasisNeedsBoxPhase1() const;
    // The same test on the current warm basis, every nonbasic variable
    // priced from its factors (refactorized first when there are none).
    // False when the basis cannot be factorized: the main pass then deals
    // with it as without the box pass.
    bool warmBasisNeedsBoxPhase1(const Deadline& deadline);
    // Re-solve a refuted verdict in the model's units from its basis
    // (#307, #306, #305). Checked skips a check already passed by the warm
    // verdict. ReachOnly requires verification before replacing the warm point.
    enum class CleanupCheck { Unchecked, Checked, ReachOnly };
    LpResult cleanUpUnscaled(LpResult res, const Deadline& deadline, CleanupCheck check);
    bool dualRayMeetsContract() const;
    // A Farkas proof for the model beyond round-off, read in the model's
    // units on scaled or unscaled data; not the contract's tolerances (#602,
    // #655). `contract_d`, for a ray that meets the contract: a column
    // without the bound its d_j interval needs counts as zero, near the
    // contract's reading (round-off no ray computed in floating point avoids
    // on a free basic column). Then it is no proof, only a screen of the
    // contract's gap margin. Either way the gap need only exceed the sums'
    // round-off (#670).
    bool dualRayProves(const Deadline& deadline, bool contract_d = false) const;
    bool primalRayHoldsUnscaled(const Deadline& deadline) const;
    enum class UnscaledOptimality { Holds, ReachOnly, Failed };
    UnscaledOptimality checkUnscaledOptimality() const;
    // `tight`: absolute, as pointViolation() reads a point (#304).
    bool primalHoldsUnscaled(bool tight = false) const;
    // Replace an uncertified verdict by `status`, a non-verdict, keeping the
    // point and the basis (#249).
    LpResult withdrawVerdict(LpResult res, Status status);
    void unscaleResults();

    // Record the Farkas ray proven by basis position `row` (rho = B^{-T} e_row,
    // internal scaled space): sigma = +1 when the basic variable sits below
    // its lower bound, -1 when above its upper.
    void storeDualRay(std::span<const Real> rho, Real sigma);

    // Record the unbounded direction of the primal ratio test: the entering
    // variable moves by delta_dir, basis position i by -delta_dir *
    // pivot_col[i] (internal scaled space).
    void storePrimalRay(std::span<const Real> pivot_col, Index entering, Real delta_dir);

    // Variable bounds (structural + slack).
    Real varLower(Index k) const;
    /// Bring one nonbasic variable's status and value in line with its bounds.
    void reconcileNonbasicStatus(Index k);
    /// The same against the given bounds (internal units, unperturbed).
    void reconcileNonbasicStatus(Index k, Real lo, Real up);
    Real varUpper(Index k) const;
    Real varCost(Index k) const;

    // Problem data (internal, after sign flip for maximize).
    Index num_cols_ = 0;
    Index num_rows_ = 0;
    Sense sense_ = Sense::Minimize;
    Real obj_offset_ = 0.0;
    std::vector<Real> obj_;         // size num_cols
    std::vector<Real> col_lower_;   // size num_cols
    std::vector<Real> col_upper_;   // size num_cols
    std::vector<Real> row_lower_;   // size num_rows
    std::vector<Real> row_upper_;   // size num_rows
    SparseMatrix matrix_{0, 0};     // original constraint matrix
    SparseMatrix augmented_{0, 0};  // [A | -I]
    // augmented_ is that of matrix_ as it is now (setMatrix()).
    bool augmented_current_ = false;

    // Scaling factors.
    std::vector<Real> row_scale_;  // size num_rows
    std::vector<Real> col_scale_;  // size num_cols
    bool scaled_ = false;
    // Scaling dropped a nonzero entry since load(), or added rows or columns
    // summed duplicate entries in scaled units, so what it unscales to is not
    // the model within round-off (#602).
    bool scaling_dropped_ = false;
    // Times the data was scaled since load(): each scaling and its unscaling
    // add their roundings to every entry, side and bound (#602).
    Index scalings_ = 0;

    // Basis representation.
    // basis_[i] = variable index (0..numVars-1) in basis position i.
    std::vector<Index> basis_;
    // nonbasic_ = list of nonbasic variable indices.
    std::vector<Index> nonbasic_;
    // nonbasic_pos_[k] = position in nonbasic_ if nonbasic, -1 otherwise.
    std::vector<Index> nonbasic_pos_;
    // basis_pos_[k] = position in basis_ if basic, -1 otherwise.
    std::vector<Index> basis_pos_;
    // var_status_[k] = status of variable k.
    std::vector<BasisStatus> var_status_;

    // Solution data.
    std::vector<Real> primal_;        // size numVars
    std::vector<Real> dual_;          // size num_rows
    std::vector<Real> reduced_cost_;  // size numVars
    // Bumped by computePrimals, which rewrites every basic value; the solve
    // loop's row-indexed copy of the basic values is stale once it moves.
    std::uint64_t primal_epoch_ = 0;
    // Farkas ray in external row space, set when a solve ends Infeasible.
    std::vector<Real> dual_ray_;
    // Primal ray in external column space, set when a solve ends Unbounded.
    std::vector<Real> primal_ray_;

    // LU factorization.
    SparseLU lu_;

    // Solver state.
    Status status_ = Status::Error;
    bool optimal_basis_current_ = false;
    bool optimal_basis_from_unscaled_cleanup_ = false;
    // Set for the main pass after the box phase 1: it starts warm from the box
    // pass's basis but is still the cold solve, so it perturbs its costs
    // afresh.
    bool box_phase1_main_pass_ = false;
    // Set for the box pass itself. Its cost perturbation is sized and signed
    // by the true bounds (box_true_*, valid only then), as HiGHS's
    // initialiseCost is, and it stops at the perturbed optimum rather than
    // taking the perturbation off and cleaning up the box LP.
    bool box_phase1_pass_ = false;
    // Set for the unscaled clean-up of an optimum whose multipliers the
    // model's units refuted (cleanUpUnscaled(), #693): its final dual
    // tolerance phase also enters a column by its reach (kReachGainRelTol).
    bool reach_cleanup_pass_ = false;
    const Real* box_true_col_lower_ = nullptr;
    const Real* box_true_col_upper_ = nullptr;
    Index box_true_num_boxed_ = 0;
    Int iterations_ = 0;
    Int iter_limit_ = 1000000;
    // setObjectiveCutoff's, in the model's sense with the offset.
    std::optional<Real> objective_cutoff_;
    // setWorkLimit's cap (0: none), lu_.totalRefactorWork() at the start of
    // solve(), and the last solve()'s W and setup W.
    std::uint64_t work_limit_ = 0;
    std::uint64_t solve_work_mark_ = 0;
    std::uint64_t last_solve_work_ = 0;
    std::uint64_t setup_work_ = 0;
    bool setup_work_taken_ = false;
    // W so far in this solve(), while the actual work counter is open: its
    // ticks, the LU ticks no lap has handed out yet, and the eliminations'.
    [[nodiscard]] std::uint64_t solveWorkSoFar() const {
        return actual_work_.ticks() + (lu_.workUnits().ticks() - actual_lu_mark_) +
               (lu_.totalRefactorWork() - solve_work_mark_);
    }
    // The counter is open whenever a limit is set.
    [[nodiscard]] bool workLimitReached() const {
        return work_limit_ > 0 && solveWorkSoFar() >= work_limit_;
    }
    bool loaded_ = false;
    bool has_basis_ = false;          // true after first solve or setBasis()
    bool factors_available_ = false;  // whether LU matches the installed basis
    // Factorizations started, so state built from a basis (the row price's
    // nonbasic row copy, #549) can tell it was built before the latest one.
    uint64_t factorization_serial_ = 0;
    // Loads and row or column edits, which a KeptBasis does not survive (#890).
    std::uint64_t structure_serial_ = 0;
    // Set by returnToBasis() for the next pass alone: it starts from the
    // factors at hand, and with kept_start_weights_ from the weights too.
    // Whatever installs another basis or edits the model clears it.
    bool kept_start_ = false;
    bool kept_start_weights_ = false;
    // Set by solve() under keep_start_factors, for its first pass alone.
    bool may_keep_factors_ = false;
    // structure_serial_ when the LU was last factorized.
    std::uint64_t factors_structure_serial_ = 0;
    // Whether the LU is of basis_ in its order, over the model as it is, and
    // no trigger asks to factorize it anew.
    [[nodiscard]] bool factorsFitModel() const {
        return has_basis_ && factors_available_ && augmented_current_ &&
               lu_.dimension() == num_rows_ && factors_structure_serial_ == structure_serial_ &&
               lu_.refactorReason() == SparseLU::RefactorReason::None;
    }
    // Factorizes basis_ unless the factors at hand are its own, for an edit
    // call; `source_current` says that augmented_ is [A | -I] of the model.
    // False on a singular basis or a passed deadline.
    bool factorizeCurrentBasis(bool source_current = false);
    bool verbose_ = true;
    BasisStartStats basis_start_stats_;

    // Pricing weights (one per basis position, size num_rows).
    // When DSE is active, these estimate steepest-edge weights w_i = ||B^{-T} e_i||^2.
    // When Devex is active, these hold approximate Devex weights.
    std::vector<Real> devex_weights_;
    Int devex_reset_count_ = 0;
    // The one Devex weight that may sit below kDualTol: the last update's
    // leaving row (1 / pivot^2). The next update clamps it, as the dense loop
    // it replaced clamped every row. kDevexClampAll asks for a full pass, after
    // weights were restored from elsewhere.
    static constexpr Index kDevexClampAll = -2;
    Index devex_clamp_row_ = -1;
    static constexpr Int kDevexResetFreq = 200;  // reset every N pivots
    // The HiGHS Devex framework's reference set (#568), one flag per
    // variable: 1 if it was basic when the framework began. Empty until a
    // framework begins; solve() and setupInitialBasis() empty it, so each
    // call and each new basis begins its own.
    std::vector<std::uint8_t> devex_reference_;
    // Unit weights, the current basis as the reference set, no pivots yet.
    // Called after a basis swap that is to be left out, it takes the basis
    // before it: `entered` as nonbasic, `left` as basic.
    void beginDevexFramework(Index entered = -1, Index left = -1);
    // Primal Devex restarts its reference framework when the entering
    // column's kept weight and its exact one differ by more than this factor
    // (Forrest & Goldfarb 1992: the weights only bound the reference norms
    // and drift; an error past a small factor means the framework is stale).
    static constexpr Real kPrimalDevexErrorRatio = 3.0;

    // DSE state.
    bool dse_active_ = false;         // true when using DSE pricing
    bool dse_fell_back_ = false;      // true once auto-fallback switched to Devex
    bool dse_weights_valid_ = false;  // opted-in weights correspond to the current basis
    Int dse_pivots_since_init_ = 0;   // pivots since last DSE weight init
    double dse_btran_work_ = 0.0;     // cumulative DSE BTRAN work in window
    double dse_total_work_ = 0.0;     // cumulative total iteration work in window
    Int dse_window_pivots_ = 0;       // pivots counted in current window
    // devex_stall_dse_switch_pivots (#712), both for the current solve():
    // the Devex dual pivots under Auto, and whether the switch back to DSE
    // was made (DSE then keeps its weights and does not fall back).
    Int auto_devex_pivots_ = 0;
    bool dse_stall_switched_ = false;
    // DSE weights are still to be computed exactly, at the next weight
    // initialization (the factorization then matches the basis): after #712's
    // switch, or at the start of a call that auto_dse_each_solve takes back
    // to DSE.
    bool dse_exact_init_pending_ = false;
    // Rows or columns were added or removed since load() or the last solve
    // that took the edit: one that started cold or without
    // warm_exact_dse_init, or initialized DSE weights after the edit
    // (warm_exact_dse_init, #774).
    bool structure_edited_ = false;
    // warm_exact_dse_reuse (#829): by basis position, 1 where devex_weights_
    // holds the row's DSE weight for the current basis, computed exactly and
    // since then carried by Goldfarb-Forrest updates; unlike
    // dse_weights_valid_, never 1 for a unit guess. Any size but num_rows_
    // means no row is known. Whatever writes the weights or changes the basis
    // otherwise must clear it or the rows it touches.
    std::vector<std::uint8_t> dse_row_exact_;
    [[nodiscard]] bool reuseDseWeights() const {
        return options_.warm_exact_dse_reuse && options_.warm_exact_dse_init &&
               options_.retain_dse_weights && options_.dse_exact_pivot_weight;
    }
    [[nodiscard]] bool dseRowsTracked() const {
        return !dse_row_exact_.empty() &&
               dse_row_exact_.size() == static_cast<std::size_t>(num_rows_);
    }
    [[nodiscard]] bool retainDseWeights() const {
        return options_.retain_dse_weights || dse_stall_switched_;
    }
    [[nodiscard]] Int devexStallSwitchPivots() const;
    // DseFallbackRule::HiGHS state, reset at each solveFromCurrentBasis pass
    // (HiGHS's HEkk::initialiseControl resets it once a solve): running densities (as fractions of
    // m, or n for the pivot row's structurals), the costly DSE iterations, the running log errors
    // of low and high updated pivot weights, and the iteration count when the solve began.
    struct HighsDseSwitch {
        Real row_ep_density = 0.0;
        Real col_aq_density = 0.0;
        Real row_ap_density = 0.0;
        Real row_dse_density = 0.0;
        Int num_costly_iterations = 0;
        Real avg_log_low_error = 0.0;
        Real avg_log_high_error = 0.0;
        Int iteration0 = 0;
    };
    HighsDseSwitch highs_dse_switch_{};

    // Tolerances.
    static constexpr Real kPrimalTol = 1e-7;
    static constexpr Real kDualTol = 1e-7;
    // The objective cutoff (#889): iterations between fresh estimates of the
    // objective, and from a failed proof to the next, doubled each time up to
    // the cap; and the round-off of a reduced cost, relative to its largest
    // term.
    static constexpr Int kCutoffSyncPivots = 10;
    static constexpr Int kCutoffProofWait = 5;
    static constexpr Int kCutoffProofMaxWait = 320;
    static constexpr Real kCutoffRoundOff = 1e-14;
    // And how far, relatively, a bound implied by the rows is moved outwards
    // in the proof, for the round-off of the row's sum.
    static constexpr Real kImpliedBoundRoom = 1e-9;
    // A dual step this small counts as zero in DegeneracyStats (#422).
    static constexpr Real kDualZeroStepTol = 1e-12;
    static constexpr Real kPivotTol = 1e-7;
    static constexpr Real kZeroTol = 1e-13;
    // Smallest pivot the ratio test admits when no entry reaches kPivotTol
    // but a small one, over its column's range, can still repair the row.
    static constexpr Real kRepairPivotTol = 1e-9;
    // Smallest |alpha| / ||column|| a primal repair pivot may have while
    // another row or the entering bound blocks the step within
    // kRepairMaxStep. Below it the row is overshot instead, if its row of
    // B^-1 N has a larger entry the dual phase can repair it with (solve()
    // re-solves without it an Infeasible that follows and fails its ray):
    // greenbea under power-of-two scaling and the box pass pivoted on 1e-7
    // against a column of norm 1.4e5 (7e-13), and the next pivot read a
    // reduced cost of -8e7 (#539). #237's cycling case pivots at 2e-9.
    static constexpr Real kRepairRelPivotTol = 1e-11;
    // Relative disagreement between the row- and column-wise pivot element
    // above which updated factors are refreshed before pivoting.
    static constexpr Real kAlphaTroubleTol = 1e-7;
    // A primal ray must improve the objective by more than this fraction of
    // the magnitude of the terms its reduced cost sums.
    static constexpr Real kRayGainRelTol = 1e-9;
    // Relative tolerance of the check of an optimum in the model's units.
    static constexpr Real kUnscaledRelTol = 1e-6;
    // An optimum's point is cleaned up unscaled when it misses a row or bound
    // by more than kUnscaledAbsTol in the model's units, unless that is below
    // what double arithmetic resolves on the row: kResolvableRelTol of its
    // largest term (#304).
    static constexpr Real kUnscaledAbsTol = 1e-6;
    static constexpr Real kResolvableRelTol = 1e-12;
    // In the clean-up of an optimum whose duality gap the model's units
    // refuted (reach_cleanup_pass_, #693), the final dual tolerance phase also
    // enters a nonbasic column whose reduced cost is under final_dual_tolerance
    // but of the improving sign, beyond kResolvableRelTol of its terms, if its
    // move to the far bound (unbounded when there is none) would change the
    // objective by more than kReachGainRelTol of max(1, |objective|): a
    // thousandth of what the check allows, so a thousand left behind stay in.
    // A reduced cost of 1e-9 on a column free to move 3000 left a gap of 3e-6.
    static constexpr Real kReachGainRelTol = 1e-9;
    // addRows rescales the whole model when a new row's coefficients, in the
    // current column scaling, spread more than this or sit further than this
    // from 1.
    static constexpr Real kRescaleSpread = 1e3;
    // Largest move (scaled units) a repair may count on. Reaching a bound
    // only past it puts the column where round-off in its value exceeds the
    // primal tolerance, so such a row still stands as a proof.
    static constexpr Real kRepairMaxStep = 1e9;
    static constexpr Int kLogFrequency = 200;

    // Hyper-sparse pivot-row ("row price") switching constants (#131).
    // Lifted from the EMA-density-guided switching in the LU hyper-sparse
    // solves (SparseLU::kHyperSparseMaxDensity / kEmaAlpha): below this
    // density the indexed walk over the BTRAN support beats a full O(m) scan
    // of rho; above it the sequential dense scan wins on locality.
    static constexpr Real kRowPriceMaxDensity = 0.12;
    static constexpr Real kRowPriceEmaAlpha = 0.15;
    // Predicted alpha density above which row_price_untracked lists the row's
    // entries by a scan instead of as they are touched.
    static constexpr Real kRowPriceUntrackedMinDensity = 0.5;
    // Mid-assembly bail-out budget, as a multiple of kRowPriceMaxDensity.
    // Matches the LU solves, which bail from the hyper-sparse iteration to a
    // dense scan once the output exceeds 2x the entry threshold.
    static constexpr Real kRowPriceFillInFactor = 2.0;

    // Timing for iteration log.
    SolveClock::time_point solve_start_;

    // Deterministic work counter.
    WorkUnits work_;
    bool bound_perturb_active_ = false;
    Int bound_perturb_activations_ = 0;
    Int bound_perturb_level_ = 0;  // current escalation level (0 = initial)
    // The active bound perturbation is an outward one (the a priori one,
    // #425, or the stall-triggered one in outward mode, #426): negative
    // entries in the perturbation arrays, kept until an optimum.
    bool bound_perturb_outward_ = false;
    Int bfrt_high_flip_iters_ = 0;  // consecutive iterations with high flip count
    // Adaptive Harris (#159) numerical-incident tracking, reset each solve().
    AdaptiveHarrisStats adaptive_harris_stats_{};
    // Whether the primal ratio test may overshoot a repair row (#539), off
    // for solve()'s re-solve of an Infeasible it left unproven, and whether
    // this solve() call overshot one.
    bool repair_overshoot_enabled_ = true;
    bool repair_overshot_ = false;
    bool box_phase1_ran_ = false;
    DegeneracyStats degeneracy_stats_{};
    RefactorStats refactor_stats_{};
    Int pending_edit_refactors_ = 0;  // edit calls' since the last solve() or load()
    // Test-only B^-1 probe (#544): see setBasisCheckForTesting().
    Index basis_check_samples_ = 0;
    BasisCheckForTesting basis_check_{};
    // Hyper-sparse row-price (#131) path tracking and density history,
    // reset each solve().
    RowPriceStats row_price_stats_{};
    DseFallbackStats dse_fallback_stats_{};
    DseInitStats dse_init_stats_{};
    ChuzrStats chuzr_stats_{};
    // The second work counter (#622). Open for the length of a solve() under
    // actual_work_counter; closed, the two calls below do nothing.
    ActualWorkStats actual_work_{};
    bool actual_work_open_ = false;
    std::uint64_t actual_lu_mark_ = 0;  // lu_'s ticks already given to a phase
    SolveClock::time_point actual_time_mark_{};
    void chargeWork(ActualWorkStats::Phase p, std::uint64_t n) {
        if (actual_work_open_) {
            actual_work_.phase[p].loops += n;
        }
    }
    // Gives phase p the LU ticks and time since the last lap.
    void lapWork(ActualWorkStats::Phase p) {
        if (actual_work_open_) {
            lapOpenWork(p);
        }
    }
    void lapOpenWork(ActualWorkStats::Phase p);
    // Added to finite lowers and subtracted from finite uppers: positive
    // shrinks the box (the stall-triggered perturbation), negative widens it
    // (the outward one).
    std::vector<Real> lower_bound_perturb_;
    std::vector<Real> upper_bound_perturb_;
    DualSimplexOptions options_{};
};

}  // namespace mipx
