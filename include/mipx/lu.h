#pragma once

#include "mipx/core.h"
#include "mipx/work_units.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

class Deadline;
class SparseMatrix;

/// Bench-only (#842): sees every factorization, solve and update of a
/// SparseLU (SparseLU::setObserver), so a bench can record them and replay
/// the same work elsewhere. The spans are the caller's, valid only during the
/// call. A pattern lists every position where the vector may be nonzero.
class LuObserver {
public:
    LuObserver() = default;
    virtual ~LuObserver() = default;
    LuObserver(const LuObserver&) = delete;
    LuObserver& operator=(const LuObserver&) = delete;
    /// Before a factorization of `matrix`'s columns `basis_cols`.
    virtual void onFactorize(const SparseMatrix& matrix, std::span<const Index> basis_cols) = 0;
    /// Before an FTRAN; `keep_spike` as ftranSparse's Spike::Keep.
    virtual void onFtran(std::span<const Real> rhs, std::span<const Index> pattern,
                         bool keep_spike) = 0;
    /// Before a BTRAN, and after it with its result.
    virtual void onBtran(std::span<const Real> rhs, std::span<const Index> pattern) = 0;
    virtual void onBtranResult(std::span<const Real> result, std::span<const Index> pattern) = 0;
    /// Before an update at basis position `pivot_pos`.
    virtual void onUpdate(Index pivot_pos) = 0;
};

/// Sparse LU factorization with Markowitz pivoting and Forrest-Tomlin updates.
///
/// After factorize(), the basis B is represented as:
///     B = P^T * L * U * Q^T
/// where P, Q are row/column permutations, L is unit lower triangular
/// (stored as eta vectors), and U is upper triangular (stored row-wise).
class SparseLU {
public:
    SparseLU() = default;

    /// Minimum basis dimension at which BTF detection is attempted. Below this,
    /// the matching + Tarjan SCC scan costs more than a single-block Markowitz
    /// factorization saves.
    static constexpr Index kBtfMinDim = 100;
    /// detectBTF gives up when dim * (basis nonzeros) exceeds this: the
    /// augmenting-path matching is O(V*E) worst case.
    static constexpr long long kBtfMaxWork = 2000000LL;

    /// Minimum basis dimension at which supernode detection is attempted.
    static constexpr Index kSupernodeDetectMinDim = 64;

    /// Minimum number of consecutive elimination steps needed before a group of
    /// nested eta patterns is stored as a dense panel.
    static constexpr Index kSupernodeMinWidth = 4;

    /// Factorize a square basis matrix (given as columns from constraint matrix).
    /// basis_cols[i] = column index in the original matrix for basis position i.
    void factorize(const SparseMatrix& matrix, std::span<const Index> basis_cols);

    /// Like factorize(), but returns false if the deadline stops the build.
    /// After false, factorize again before using the factors.
    [[nodiscard]] bool factorizeUntil(const SparseMatrix& matrix, std::span<const Index> basis_cols,
                                      const Deadline& deadline);

    /// Solve B*x = rhs in-place.
    void ftran(std::span<Real> rhs) const;

    /// Solve B^T*y = rhs in-place.
    void btran(std::span<Real> rhs) const;
    /// As btran(rhs), and `nonzero_rows` is set to the rows whose result exceeds
    /// 1e-13 in magnitude (an output only: its content on entry is ignored).
    void btran(std::span<Real> rhs, std::vector<Index>& nonzero_rows) const;

    /// Solve B*x = rhs in-place, given the right-hand side's nonzero pattern
    /// and returning the result's, so the solve costs the patterns it walks
    /// rather than the dimension (hyper-sparse, Gilbert-Peierls reach).
    ///
    /// On entry `pattern` lists the rows where rhs may be nonzero, and rhs is
    /// zero at every other row. On return rhs holds x, and `pattern` lists,
    /// without duplicates, every basis position where x is nonzero; x is
    /// exactly zero elsewhere. No value is dropped, however small: the result
    /// is the dense solve's up to round-off. The L and U stages each run
    /// hyper-sparse or dense on their predicted result density; the update
    /// etas go by pattern (an eta stored dense costs the dimension).
    void ftranSparse(std::span<Real> rhs, std::vector<Index>& pattern) const;
    /// Whether an FTRAN keeps its spike, the partial result after L and the
    /// row etas, for the Forrest-Tomlin update of the column it solved for
    /// (see updateFromFtranColumn). Discard under the product form.
    enum class Spike : uint8_t { Discard, Keep };
    void ftranSparse(std::span<Real> rhs, std::vector<Index>& pattern, Spike spike) const;

    /// Solve B^T*y = rhs in-place by pattern, as ftranSparse: `pattern` lists
    /// basis positions on entry and rows on return. The update etas go by
    /// their row-wise copy, so they cost the entries in the rows the result
    /// reaches rather than all eta nonzeros. Under the Forrest-Tomlin update
    /// a unit rhs keeps its partial result after U^T, which the update of
    /// that position reads.
    void btranSparse(std::span<Real> rhs, std::vector<Index>& pattern) const;

    /// Rank-1 update: replace basis column at position `pivot_pos` with new
    /// column `entering_col` (given in terms of original row indices/values).
    void update(Index pivot_pos, std::span<const Index> indices, std::span<const Real> values);
    /// Rank-1 update with pre-transformed column `d = B^{-1} a_q`.
    /// `transformed_col` is in basis-position order and must have size dimension().
    void updateFromFtranColumn(Index pivot_pos, std::span<const Real> transformed_col);
    /// As above, with `pattern` listing without duplicates every position
    /// where `transformed_col` is nonzero (ftranSparse's output pattern), so
    /// only those are read. Spike::Keep says the last ftranSparse with
    /// Spike::Keep solved for this column, so a Forrest-Tomlin update takes
    /// its spike from there; otherwise, or if the factors changed since, it
    /// computes the spike as U times the column (same result up to round-off).
    void updateFromFtranColumn(Index pivot_pos, std::span<const Real> transformed_col,
                               std::span<const Index> pattern, Spike spike = Spike::Discard);

    /// A point in the updates since the last factorize(), to roll back to
    /// (#890).
    struct UpdateMark {
        uint64_t factor_gen = 0;
        Index num_updates = 0;
        uint64_t update_solve_work = 0;
        Real max_u_entry = 0.0;
    };
    [[nodiscard]] UpdateMark markUpdates() const {
        return {factor_gen_, num_updates_, update_solve_work_, max_u_entry_};
    }
    /// Drops the product-form updates made since `mark`, so that the solves
    /// give what they gave there, bit for bit. False, with the factors as they
    /// were, if they cannot go back: they were refactorized since, or took a
    /// Forrest-Tomlin update, which overwrites U.
    [[nodiscard]] bool rollBackUpdates(const UpdateMark& mark);

    /// Forrest-Tomlin update (#543), opt-in, from the next factorize(): an
    /// update replaces the column of U at the pivot with the spike, moves the
    /// pivot last in U's order, and stores one row eta between L and U,
    /// instead of a product-form column eta of the whole B^-1 a_q. After
    /// HiGHS's HFactor::updateFT. Mixed precision stays off while it is on
    /// (its refinement residual is built from the product-form etas), and
    /// U's rows get at least kFtURowSpare spare slots.
    static constexpr Index kFtURowSpare = 5;
    void setForrestTomlin(bool enable) { forrest_tomlin_enabled_ = enable; }
    [[nodiscard]] bool forrestTomlinEnabled() const { return forrest_tomlin_enabled_; }
    /// Whether the current factors take Forrest-Tomlin updates.
    [[nodiscard]] bool forrestTomlin() const { return forrest_tomlin_; }
    /// Test-only: fail the next Forrest-Tomlin update's stability check.
    void failNextFtStabilityCheckForTesting() { ft_force_unstable_ = true; }

    /// Test-only: how each triangular stage chooses between its hyper-sparse
    /// and dense kernels. Auto decides on predicted density; the forced modes
    /// exist so tests can check both kernels on the same basis.
    enum class SolveKernel : uint8_t { Auto, AlwaysHyperSparse, AlwaysDense };
    void setSolveKernel(SolveKernel kernel) { solve_kernel_ = kernel; }
    [[nodiscard]] SolveKernel solveKernel() const { return solve_kernel_; }

    /// Why a refactorization is needed, the first of the tests that holds
    /// (#517): a Forrest-Tomlin update failed its stability check (#543), the
    /// update count reached its limit, an updated U entry passed the growth
    /// limit, or the updates cost more than twice the base factors (small
    /// bases only). UpdateWork is the work trigger
    /// (setWorkRefactorRatio).
    enum class RefactorReason : uint8_t {
        None,
        UpdateLimit,
        Growth,
        UpdateCost,
        Unstable,
        UpdateWork
    };
    [[nodiscard]] RefactorReason refactorReason() const;
    /// Check if refactorization is needed.
    [[nodiscard]] bool needsRefactorization() const {
        return refactorReason() != RefactorReason::None;
    }
    [[nodiscard]] Index numUpdates() const { return num_updates_; }
    [[nodiscard]] Index dimension() const { return dim_; }
    void setMaxUpdates(Index limit) { max_updates_ = std::max<Index>(1, limit); }
    [[nodiscard]] Index maxUpdates() const { return max_updates_; }
    /// Work-based refactor trigger (#556), HiGHS's synthetic clock in
    /// spirit: refactor once the solve work the update etas have added since
    /// the last factorization reaches `ratio` times that factorization's own
    /// work, after at least kMinUpdatesForWorkRefactor updates. Both are
    /// deterministic counts of entries, not times: the update work is what
    /// each solve's eta pass touches (plus, under the Forrest-Tomlin update,
    /// U's growth since the factorization, once per solve), and the
    /// factorization's work is the basis's nonzeros plus the L and U it
    /// stored, U's diagonal included, plus the entries its eliminations
    /// touched, plus the caller's overhead (setRefactorOverheadWork). For a
    /// window of k updates whose extra solve cost grows by c
    /// per update, the average cost (R + c k^2 / 2) / k is lowest where the
    /// accumulated extra work c k^2 / 2 equals R, so a ratio around 1 is the
    /// balance point. 0 (the default) turns it off. Under mixed precision,
    /// each refinement step's correction solve is counted; the eta pass of
    /// its residual is not. The trigger is checked before the
    /// cost trigger, so a refactor both would ask for counts as UpdateWork.
    void setWorkRefactorRatio(Real ratio) { work_refactor_ratio_ = std::max<Real>(0.0, ratio); }
    [[nodiscard]] Real workRefactorRatio() const { return work_refactor_ratio_; }
    /// Work the caller does after each factorization (a simplex method's
    /// recompute of its primal and dual values), added to the
    /// factorization's own in the work trigger's comparison. 0 by default.
    void setRefactorOverheadWork(uint64_t work) { refactor_overhead_work_ = work; }
    /// Update-eta solve work since the last factorization, and that
    /// factorization's work (see setWorkRefactorRatio).
    [[nodiscard]] uint64_t updateSolveWork() const { return update_solve_work_; }
    [[nodiscard]] uint64_t lastRefactorWork() const { return last_refactor_work_; }
    /// Running total, over this object's life, of each completed
    /// factorization's lastRefactorWork() plus the caller's overhead at that
    /// time: the factorizations' share of a solve's work count (#651).
    /// Never reset; take differences.
    [[nodiscard]] uint64_t totalRefactorWork() const { return total_refactor_work_; }
    static constexpr Index kMinUpdatesForWorkRefactor = 50;
    /// Absolute drop tolerance for a product-form eta's entries. The
    /// Forrest-Tomlin update ignores it and keeps every nonzero of its spike
    /// and row eta, as HiGHS's updateFT does (its solves zero only entries
    /// below 1e-14): an entry dropped there perturbs U or R, which every
    /// later solve uses, and the error compounds over the window (#544).
    void setFtDropTolerance(Real tol) { ft_drop_tol_ = std::max<Real>(0.0, tol); }
    [[nodiscard]] Real ftDropTolerance() const { return ft_drop_tol_; }

    /// Use thresholded Markowitz search on large bases and search longer
    /// before accepting a pivot. Used by the opt-in barrier crossover pushes.
    void setLowFillPivotSearch(bool enable) { low_fill_pivot_search_ = enable; }

    /// Finish the factorization with a dense kernel once the active
    /// submatrix's live entries reach `density` times its dimension squared
    /// (and the dimension is at most 2048): right-looking LU with partial
    /// pivoting over the remaining block, sparser columns first. 0 (the
    /// default) keeps the sparse Markowitz steps to the end. A pivot-rule
    /// change, so the factors differ (#551). Ignored under BTF block-wise
    /// elimination.
    void setDenseSwitchDensity(Real density) {
        dense_switch_density_ = std::clamp<Real>(density, 0.0, 1.0);
    }
    [[nodiscard]] Real denseSwitchDensity() const { return dense_switch_density_; }
    /// Eliminations the last factorization left to the dense tail.
    [[nodiscard]] Index denseTailStepsForTesting() const { return dense_tail_steps_; }

    /// Peel the basis's column singletons (slacks among them), then its row
    /// singletons (the other way round under setRowSingletonsFirst), in a
    /// counting pass over a compact copy of the basis before
    /// the Markowitz structures are built, and build those for the remaining
    /// kernel only, as HiGHS's buildSimple does (#556). Singleton steps
    /// update no other entry, so the peeled factors' values are the ones the
    /// Markowitz loop gives; their order, and so the kernel's bucket order
    /// and its pivot choices, differ. Off by default. Ignored while BTF
    /// block-wise elimination confines the search (more than one block).
    void setSingletonPrepass(bool enable) { singleton_prepass_ = enable; }
    [[nodiscard]] bool singletonPrepass() const { return singleton_prepass_; }
    /// Peel the pre-pass's row singletons before its column singletons (#852),
    /// not after. A column singleton's step leaves its row's other active
    /// entries in U, a row singleton's its column's in L, so this moves
    /// entries from U to L; their number stays the same. The rows of U, and
    /// with them the Forrest-Tomlin update's row etas, get shorter: on pds-100
    /// 1.8 entries per eta instead of 39. HiGHS's buildSimple takes a row
    /// singleton where it meets one, for much the same split. The pivots are
    /// the same in another order, so results differ in round-off. Takes effect
    /// at the next factorization. Off by default here, on in the dual simplex's
    /// LP defaults (DualSimplexOptions::lu_row_singletons_first).
    void setRowSingletonsFirst(bool enable) { row_singletons_first_ = enable; }
    [[nodiscard]] bool rowSingletonsFirst() const { return row_singletons_first_; }
    /// Eliminations the last factorization's singleton pre-pass took.
    [[nodiscard]] Index prepassStepsForTesting() const { return prepass_steps_; }

    /// No effect since #864: the kernel always moves each row and column a
    /// Markowitz step touches to its count bucket once per step, as HiGHS's
    /// buildKernel does (#570), where off used to move them on every fill-in
    /// and cancellation. The factors were the same either way. Kept for the
    /// options and command lines that name it.
    void setBatchedBucketMoves(bool enable) { batched_bucket_moves_ = enable; }
    [[nodiscard]] bool batchedBucketMoves() const { return batched_bucket_moves_; }
    /// Cut the factorization's setup around the Markowitz kernel (#576),
    /// with the same pivots and the same factors: skip detectBTF where it
    /// cannot find blocks (dim * dim > 2e6, past its own work cap), read the
    /// basis columns without SparseMatrix::col's per-call CSC check, and remap
    /// U's columns to elimination order inside finishUStorage's spread pass,
    /// counting its column-wise copy there too. After the singleton
    /// pre-pass, without a BTF permutation, it also builds the Markowitz
    /// kernel's structures for the kernel's rows and columns only, in an
    /// index space of their own (#579), and takes the column singletons' U
    /// rows straight from the pre-pass's row-wise copy in finishUStorage
    /// rather than copying them out entry by entry first (#580); under
    /// setRowSingletonsFirst only those of setLogicalFirst's unit columns,
    /// the others are copied out. There, when
    /// the filter drops no basis entry, the pre-pass reads the basis through
    /// views of the matrix's CSC instead of a copy, and L's adjacency and
    /// supernode detection jump the runs of steps with empty etas (#581).
    /// Off by default.
    void setFastSetup(bool enable) { fast_setup_ = enable; }
    [[nodiscard]] bool fastSetup() const { return fast_setup_; }
    /// The last factorization's kernel dimension: dim, or the rows the
    /// pre-pass left when the fast setup built the kernel in its own space.
    [[nodiscard]] Index kernelDimForTesting() const { return kernel_dim_; }
    /// The last factorization's pre-pass read the basis through views of the
    /// matrix's CSC, not a copy (#581).
    [[nodiscard]] bool prepassViewsForTesting() const { return prepass_views_; }
    /// Test-only: the factors are those of `other`, bit for bit: the
    /// permutations, L's etas, their adjacency and supernodal panels, U's
    /// diagonal and the live entries of its rows and columns, in order.
    [[nodiscard]] bool sameFactorsForTesting(const SparseLU& other) const;
    /// Let the Markowitz pivot search jump over empty column count buckets
    /// (#578): a bitmap of the nonempty ones, kept by the bucket moves, finds
    /// the next with countr_zero instead of testing every count up to dim.
    /// It visits the same buckets in the same order, so every pivot and the
    /// factors are as they were. Off by default.
    void setSkipEmptyBuckets(bool enable) { skip_empty_buckets_ = enable; }
    [[nodiscard]] bool skipEmptyBuckets() const { return skip_empty_buckets_; }
    /// On bases of dimension 500 and up, search pivots as HiGHS's
    /// buildKernel does (#577) instead of the fast path's one largest entry
    /// per column: count by count, the columns and then the rows of that
    /// count, every entry at or above kPivotTol of its column's largest a
    /// candidate, stopping after 9 columns and rows in all once one is found.
    /// A pivot-rule change, so the factors differ. Off by default; ignored
    /// under setLowFillPivotSearch. It walks the counts one by one, so
    /// setSkipEmptyBuckets does not apply to it.
    void setThresholdPivotSearch(bool enable) { threshold_pivot_search_ = enable; }
    [[nodiscard]] bool thresholdPivotSearch() const { return threshold_pivot_search_; }
    /// Pivot the basis's unit columns first, the basic logicals among them,
    /// as HiGHS's buildSimple pivots its logicals (#582): a basis column
    /// whose CSC holds one entry, kept by the build's filter, in a row no
    /// earlier unit column took, is pivoted there in basis order before
    /// anything else, and the pre-pass's column views (or copy) and row
    /// copy hold only the other columns. Their column and row singletons
    /// follow as before. The singleton steps come in another order, so the
    /// pivot sequence, the entry order in U and the FT updates' later
    /// choices can differ, while the kernel and the fill stay as they were
    /// up to a column count's ties among the peeled steps. Takes effect only
    /// with the singleton pre-pass and the fast setup on, and without a BTF
    /// permutation (the fast setup's kernel-local space). Off by default.
    void setLogicalFirst(bool enable) { logical_first_ = enable; }
    [[nodiscard]] bool logicalFirst() const { return logical_first_; }
    /// Unit-column steps the last factorization took first (setLogicalFirst).
    [[nodiscard]] Index unitStepsForTesting() const { return unit_steps_; }

    /// Keep a row-wise copy of L's values and run BTRAN's L^-T stage over it
    /// (#842), as HiGHS's btranL does: each step's value, once final, is
    /// scattered into the earlier steps whose etas hold it, and a zero skips
    /// its row. Without it every step the stage reaches takes the dot product
    /// of its whole eta, whatever is zero in it. The sums come in another
    /// order, so results differ in round-off. Takes effect at the next
    /// factorization. Off by default.
    void setLTransposeByRow(bool enable) { ltranspose_by_row_ = enable; }
    [[nodiscard]] bool lTransposeByRow() const { return ltranspose_by_row_; }
    /// In the FTRAN and BTRAN stages, take a solution entry of at most `tol`
    /// in magnitude as zero once it is final, before the division by U's
    /// pivot, as HiGHS's solves do at 1e-14 (#842): it is not scattered,
    /// it is zero in the result, and it is in neither the spike nor the row
    /// eta a Forrest-Tomlin update stores from those solves. Such entries are
    /// mostly cancellations that missed zero by round-off, each of which
    /// spreads to everything it reaches. Product-form etas and mixed
    /// precision ignore it. 0, the default, keeps every nonzero.
    void setSolveDropTolerance(Real tol) { solve_drop_tol_ = std::max<Real>(0.0, tol); }
    [[nodiscard]] Real solveDropTolerance() const { return solve_drop_tol_; }
    /// U's pivots by elimination step, as the last factorization left them.
    /// Valid until the next factorize() or update.
    [[nodiscard]] std::span<const Real> pivotsForTesting() const { return u_diag_; }

    /// Enable/disable mixed-precision mode (FP32 factorization + FP64 iterative refinement).
    void setMixedPrecision(bool enable) { mixed_precision_enabled_ = enable; }
    [[nodiscard]] bool mixedPrecision() const { return mixed_precision_active_; }
    [[nodiscard]] bool mixedPrecisionEnabled() const { return mixed_precision_enabled_; }

    /// Enable/disable BTF block-wise elimination: when on, the Markowitz pivot
    /// search is confined to one BTF diagonal block at a time, so each block is
    /// factorized independently.
    ///
    /// OFF BY DEFAULT, pending the benchmark in issue #179. Confinement makes
    /// the factorization itself cheaper (the search only ever ranges over one
    /// block) but gives up the global Markowitz freedom that keeps the
    /// off-diagonal region sparse. Measured on the Netlib bases that reach
    /// kBtfMinDim, it costs 0.7-14% more L+U nonzeros -- and L+U nonzeros are
    /// the per-iteration FTRAN/BTRAN cost, paid thousands of times per LP,
    /// against a one-off factorization gain. Turning it into a win needs the
    /// off-diagonal blocks left unfactorized and handled by block forward/back
    /// substitution in the solves, which is a change to the solve engine rather
    /// than to pivot selection.
    ///
    /// With this off, factorize() behaves exactly as it did before block-wise
    /// elimination existed: BTF is still detected and still used to relabel
    /// rows/columns, only the pivot confinement is skipped.
    void setBtfBlockElimination(bool enable) { btf_block_elimination_ = enable; }
    [[nodiscard]] bool btfBlockElimination() const { return btf_block_elimination_; }

    /// Number of BTF diagonal blocks the last factorization was *confined to*.
    /// 1 means no confinement happened -- block-wise elimination is disabled,
    /// the basis was below kBtfMinDim, or no usable block structure was found --
    /// and a single global Markowitz pass was used.
    [[nodiscard]] Index numBtfBlocks() const { return num_btf_blocks_; }

    /// Number of dense L panels (supernodes of width >= kSupernodeMinWidth)
    /// built by the last factorization.
    [[nodiscard]] Index numSupernodes() const { return static_cast<Index>(supernodes_.size()); }

    /// Entries of the factors as they stand: L's eta entries, U's live
    /// off-diagonal entries and the dim diagonal ones, as HiGHS's
    /// HFactor::invert_num_el counts them. The dense L panels copy eta
    /// entries and are not counted again.
    [[nodiscard]] std::size_t factorNnz() const {
        const std::size_t l_nnz =
            eta_start_.empty() ? 0 : static_cast<std::size_t>(eta_start_.back());
        return l_nnz + static_cast<std::size_t>(u_nnz_) + static_cast<std::size_t>(dim_);
    }

    /// Of those, L's. factorNnz() - lNnz() - dimension() is U's share.
    [[nodiscard]] std::size_t lNnz() const {
        return eta_start_.empty() ? 0 : static_cast<std::size_t>(eta_start_.back());
    }
    /// Entries of the Forrest-Tomlin row etas of the updates so far.
    [[nodiscard]] std::size_t rowEtaNnz() const { return fr_index_.size(); }

    /// Test-only: force the scalar eta L/L^T solve by suppressing supernode
    /// detection. This is not a tuning knob -- it exists so tests can check the
    /// dense-panel path against the scalar path on the same basis. Production
    /// callers should leave it enabled.
    void setSupernodalEnabled(bool enable) { supernodal_enabled_ = enable; }
    [[nodiscard]] bool supernodalEnabled() const { return supernodal_enabled_; }

    /// Spare entries left after each row of U's row-wise copy when the next
    /// factorize() packs it (default 0: packed, as before #542). A
    /// Forrest-Tomlin update inserts into rows of U in place while a row has
    /// room, and moves a full row to the end of the storage otherwise
    /// (HiGHS's HFactor keeps 5). It changes no solve result.
    /// Clamped to [0, kMaxURowSpare], so the spread rows stay addressable.
    static constexpr Index kMaxURowSpare = 64;
    void setURowSpare(Index spare) { u_row_spare_ = std::clamp<Index>(spare, 0, kMaxURowSpare); }
    [[nodiscard]] Index uRowSpare() const { return u_row_spare_; }
    /// Test-only: the slots U's row-wise copy holds, live, spare and dead.
    [[nodiscard]] std::size_t uRowCapacityForTesting() const { return u_col_.size(); }
    /// Test-only: walk U's pivot order through its lookup even while it is
    /// the identity, until the next factorize(), so tests can check the path
    /// a Forrest-Tomlin update takes against the direct one.
    void forceUOrderLookupForTesting() { u_order_identity_ = false; }
    /// Test-only: max over about `samples` evenly spaced basis positions k
    /// (every n/samples-th) of ||B^-1 (B e_k) - e_k||_inf through the
    /// current factors and updates, with B's columns `matrix`'s basis_cols.
    /// Leaves the work counter and the solve-kernel densities as they were;
    /// under mixed precision its solves still count as refinement solves
    /// (#544).
    [[nodiscard]] Real identityResidualForTesting(const SparseMatrix& matrix,
                                                  std::span<const Index> basis_cols,
                                                  Index samples) const;

    /// rowPermutation()[k] = original matrix row eliminated at step k.
    [[nodiscard]] std::span<const Index> rowPermutation() const { return row_perm_; }
    /// colPermutation()[k] = basis position (index into basis_cols) pivoted at step k.
    [[nodiscard]] std::span<const Index> colPermutation() const { return col_perm_; }

    /// Access work unit counter.
    [[nodiscard]] const WorkUnits& workUnits() const { return work_; }
    void resetWorkUnits() { work_.reset(); }

    /// Bench-only (#556): where factorize() spends its wall-clock time, summed
    /// over the factorizations since setFactorProfiling(true). Each
    /// elimination step's pivot work goes to the bin of the pivot it took,
    /// failed singleton scans included within a run. The clock is read when a
    /// step takes another kind of pivot than the step before, so at a change
    /// of kind the step's leading checks and failed scans stay in the
    /// previous run's bin, and a run of singletons costs one read. A factorization that stops (a
    /// deadline) or throws (a singular basis) leaves a partial profile: it is
    /// counted, as are its steps so far, but the time of its last stage is
    /// lost. Profiling changes no factor.
    struct FactorProfile {
        Int factorizations = 0;
        double setup_seconds = 0.0;  ///< CSC, update data and scratch reset
        double btf_seconds = 0.0;    ///< detectBTF
        /// Active submatrix, counts, buckets, pre-pass copy, and
        /// setLogicalFirst's unit pass, whose steps count as column singletons.
        double build_seconds = 0.0;
        double col_singleton_seconds = 0.0;  ///< steps that took a column singleton
        double row_singleton_seconds = 0.0;  ///< steps that took a row singleton
        double kernel_seconds = 0.0;         ///< steps that took a Markowitz search's pivot
        double dense_tail_seconds = 0.0;     ///< the dense tail (setDenseSwitchDensity)
        double finish_u_seconds = 0.0;       ///< U's column remap and finishUStorage
        double eta_adjacency_seconds = 0.0;  ///< L's elimination-order adjacency
        double supernodal_seconds = 0.0;     ///< supernode detection and panels
        double rest_seconds = 0.0;           ///< work count and FP32 copies
        Int col_singleton_steps = 0;
        Int row_singleton_steps = 0;
        Int kernel_steps = 0;
        Int dense_tail_steps = 0;
        /// Deadline checks by work done (DeadlinePoll), of the factorizations
        /// that ran to the end.
        Int deadline_asks = 0;
    };
    /// Turn the profile on or off; either way it starts again from zero.
    void setFactorProfiling(bool enable) {
        factor_profiling_ = enable;
        factor_profile_ = {};
    }
    [[nodiscard]] const FactorProfile& factorProfile() const { return factor_profile_; }

    /// Bench-only (#842): `observer` (null for none, the default) sees every
    /// factorization, solve and update. It must outlive its use here.
    void setObserver(LuObserver* observer) { observer_ = observer; }

    /// Bench-only (#842): what the solves' triangular stages did, in the order
    /// L^-1 (FTRAN), L^-T, U^-T (BTRAN), U^-1 (FTRAN). `entries` counts the
    /// factor entries the numeric pass multiplied (zero partners of L^-T's dot
    /// products included, those of the product form's dense U^-1 not), `reach_edges` those the
    /// symbolic search walked (of the searches that completed), `result` the stage's result pattern
    /// and `tiny` its nonzeros of at most 1e-14 in magnitude, HiGHS's drop tolerance. Counting
    /// walks the stage's result again, so time no solve while it is on.
    struct SolveStats {
        struct Stage {
            uint64_t solves = 0;
            uint64_t hyper = 0;
            uint64_t entries = 0;
            uint64_t reach_edges = 0;
            uint64_t result = 0;
            uint64_t tiny = 0;
        };
        Stage stages[4];
        uint64_t row_eta_entries = 0;
    };
    /// Counts go to `stats` until this is called again (null, the default,
    /// turns counting off).
    void setSolveStats(SolveStats* stats) { solve_stats_ = stats; }

private:
    /// Solve stages whose result density is predicted (index into ema_density_).
    enum SolveStage : uint8_t {
        kStageFtranL = 0,
        kStageBtranLTranspose = 1,
        kStageBtranUTranspose = 2,
        kStageFtranU = 3,
    };

    /// Mark of sparse_epoch_: 16 bits, so that the reach's marks take half the
    /// cache of an Index array; newMarkEpoch() clears them when the id wraps.
    using MarkEpoch = uint16_t;

    /// Apply Forrest-Tomlin update etas forward (dense x).
    void applyFT(std::span<Real> x) const;

    /// Apply Forrest-Tomlin update etas in reverse (dense x).
    void applyFTTranspose(std::span<Real> x) const;

    /// The same by pattern: `pattern` lists where x may be nonzero, and is
    /// extended by the positions the etas make nonzero.
    void applyFTSparse(std::span<Real> x, std::vector<Index>& pattern) const;
    void applyFTTransposeSparse(std::span<Real> x, std::vector<Index>& pattern) const;
    /// applyFTTransposeSparse's hyper-sparse kernel, by the etas' row-wise copy.
    /// `mark`/`id` must be a fresh epoch, nothing marked: the kernel marks the
    /// positions of `pattern` itself, and skips one it finds already marked
    /// as a repeat.
    void applyFTTransposeByRow(std::span<Real> x, std::vector<Index>& pattern, MarkEpoch* mark,
                               MarkEpoch id) const;

    /// Forrest-Tomlin row etas R_1..R_k, in elimination-step space between
    /// L and U: forward in order (FTRAN), transposed in reverse (BTRAN).
    /// `pattern` lists where x may be nonzero, without duplicates, and is
    /// extended by the positions the etas make nonzero.
    void applyRowEtas(std::span<Real> x, std::vector<Index>& pattern) const;
    void applyRowEtasTranspose(std::span<Real> x, std::vector<Index>& pattern) const;
    /// The Forrest-Tomlin update of updateFromFtranColumn.
    void updateForrestTomlin(Index pivot_pos, std::span<const Real> d,
                             std::span<const Index> pattern, Spike spike);
    /// The spike as U times Q^T d, into spike_idx_/spike_val_.
    void computeSpikeFromColumn(std::span<const Real> d, std::span<const Index> pattern);
    /// U^-T e_step, into ep_idx_/ep_val_.
    void computeRowEp(Index step);
    /// Append (col, val) to row `row` of U's row-wise copy, moving the row
    /// to the end of the storage when it has no spare slot.
    void insertURowEntry(Index row, Index col, Real val);

    /// Dense L and L^T solves in elimination order (supernodal when panels exist).
    void solveLDense(std::span<Real> x) const;
    void solveLTransposeDense(std::span<Real> x) const;
    /// The dense L^T solve over L's row-wise copy (setLTransposeByRow);
    /// `pattern` is replaced by the result's nonzeros, in reverse order.
    void solveLTransposeRowsDense(std::span<Real> x, std::vector<Index>& pattern) const;

    /// Backward solve with U (upper triangular, row-wise).
    void solveU(std::span<Real> x) const;

    /// Backward solve with U by columns, in pivot order, skipping the columns
    /// whose x_j is zero; `pattern` is replaced by the result's nonzeros, in
    /// reverse pivot order. The Forrest-Tomlin FTRAN's dense U stage (#547).
    void solveUColumnsDense(std::span<Real> x, std::vector<Index>& pattern) const;

    /// Forward solve with U^T.
    void solveUTranspose(std::span<Real> x) const;

    /// One triangular stage in elimination order by pattern: hyper-sparse over
    /// the reach of `pattern`, or the dense kernel; `pattern` is replaced by
    /// the stage result's pattern either way.
    void solveLStage(std::span<Real> x, std::vector<Index>& pattern) const;
    void solveUStage(std::span<Real> x, std::vector<Index>& pattern) const;
    void solveUTransposeStage(std::span<Real> x, std::vector<Index>& pattern) const;
    void solveLTransposeStage(std::span<Real> x, std::vector<Index>& pattern) const;

    /// Drop the steps whose value the drop tolerance takes as zero from
    /// `pattern`, the first stage's result and the row etas' fill: the next
    /// stage would search everything they reach for nothing. Without a
    /// tolerance it keeps them all: fewer seeds change the order of the sums,
    /// and those solves stay bit for bit as they were.
    void pruneSeeds(std::span<Real> x, std::vector<Index>& pattern) const;

    /// Whether `stage` runs hyper-sparse on an input of `nnz` nonzeros.
    [[nodiscard]] bool useHyperSparse(SolveStage stage, std::size_t nnz) const;
    /// Fold a stage's result size into its density prediction.
    void recordDensity(SolveStage stage, std::size_t nnz) const;
    /// Adds one solve of `stage` to *solve_stats_ (setSolveStats).
    void countStage(SolveStage stage, bool hyper, std::span<const Real> work,
                    std::span<const Index> pattern) const;

    /// Depth-first reach of `seeds` in the graph whose node v has successors
    /// adj[adj_start[v] .. adj_end[v]) (adj_end = adj_start + 1 for a packed
    /// CSR). On success reach_order_'s first reach_count_ entries are the
    /// reached nodes in postorder (so their reverse is a topological order:
    /// every node before its successors). Returns false, leaving the reach
    /// incomplete, once more than `limit` nodes are reached.
    bool reach(std::span<const Index> seeds, const Index* adj_start, const Index* adj_end,
               const Index* adj, Index limit) const;
    /// Node count past which a hyper-sparse stage gives up for the dense kernel.
    [[nodiscard]] Index reachLimit() const;
    /// Start a fresh marking in sparse_epoch_ (all entries unmarked).
    void newMarkEpoch() const;

    /// Mixed-precision (FP32 + iterative refinement) solves on dense rhs.
    void ftranMixed(std::span<Real> rhs) const;
    void btranMixed(std::span<Real> rhs) const;

    /// BTF detection: find block upper-triangular form via maximum matching
    /// and Tarjan's SCC algorithm. Returns the number of blocks found.
    /// Populates btf_row_perm and btf_col_perm with the BTF ordering, and
    /// btf_block_start with the block boundaries.
    static Index detectBTF(Index dim, const SparseMatrix& matrix, std::span<const Index> basis_cols,
                           std::vector<Index>& btf_row_perm, std::vector<Index>& btf_col_perm,
                           std::vector<Index>& btf_block_start, const Deadline& deadline);

    // --- FP32 mixed-precision solve helpers ---

    /// Apply L eta vectors forward in FP32.
    void applyL32(std::span<float> x) const;

    /// Apply L^T eta vectors backward in FP32.
    void applyLTranspose32(std::span<float> x) const;

    /// Backward solve with U in FP32.
    void solveU32(std::span<float> x) const;

    /// Forward solve with U^T in FP32.
    void solveUTranspose32(std::span<float> x) const;

    /// Apply Forrest-Tomlin update etas forward in FP32.
    void applyFT32(std::span<float> x) const;

    /// Apply Forrest-Tomlin update etas in reverse in FP32.
    void applyFTTranspose32(std::span<float> x) const;

    /// Full FP32 FTRAN solve (no permutation, operates in elimination order).
    void ftranFp32(std::span<Real> rhs) const;

    /// Full FP32 BTRAN solve.
    void btranFp32(std::span<Real> rhs) const;

    /// Build FP32 copies of L and U factors from FP64 data.
    /// Returns false if element growth exceeds FP32 range.
    bool buildFp32Factors(const Deadline& deadline);
    /// The steps' U rows as factorize() finds them, packed.
    struct PackedURows {
        std::vector<Index> col;
        std::vector<Real> val;
    };
    /// U rows still in the pre-pass's row-wise basis copy (fast setup, #580):
    /// step s's, s < steps, is row row_perm_[s] of the copy without its pivot
    /// column col_perm_[s]. The first whole_steps of them (setLogicalFirst's
    /// unit steps) have no pivot entry in the copy, which leaves their columns
    /// out: their U row is the whole row.
    struct URowSource {
        const Index* row_start = nullptr;  ///< the copy's row r: [row_start[r], row_start[r+1])
        const Index* row_col = nullptr;
        const Real* row_val = nullptr;
        Index steps = 0;
        Index whole_steps = 0;
        Index nnz = 0;  ///< their U entries: the rows' lengths, less one each but whole_steps'
    };
    /// U rows still in the basis columns (row singletons first, #847): those
    /// of the unit steps, the first `steps`, are their rows' entries in the
    /// basis columns `cols` (ascending, every column but the unit steps').
    /// Column j's entries are row/val[beg[j] .. end[j]).
    struct UColSource {
        std::span<const Index> cols;
        const Index* beg = nullptr;
        const Index* end = nullptr;
        const Index* row = nullptr;
        const Real* val = nullptr;
        Index steps = 0;
    };
    /// Lay U's rows out in u_col_/u_val_ with u_row_spare_ spare slots per
    /// row, build the column-wise copy and the identity pivot order. u_start_
    /// comes in as the packed starts (size dim+1) and leaves as the rows'
    /// places. Returns false if the deadline passes.
    ///
    /// With remap_cols, packed holds internal columns c, and each becomes
    /// col_perm_inv_[col_to_orig[c]] (col_to_orig null: the identity).
    /// The first steps' rows may come from `rows` or from `unit_cols`, not
    /// both; either needs remap_cols and a null col_to_orig. u_start_ counts
    /// unit_cols' entries but not those of rows, and packed holds neither.
    /// packed is left with unspecified contents.
    bool finishUStorage(const Deadline& deadline, PackedURows& packed, bool remap_cols,
                        const Index* col_to_orig, const URowSource* rows,
                        const UColSource* unit_cols);

    Index dim_ = 0;
    // Number of BTF diagonal blocks the last factorization was confined to
    // (1 = no usable block structure, i.e. one global Markowitz pass).
    Index num_btf_blocks_ = 1;

    // Permutations: row_perm_[k] = original row for elimination step k.
    std::vector<Index> row_perm_;
    std::vector<Index> col_perm_;
    std::vector<Index> row_perm_inv_;
    std::vector<Index> col_perm_inv_;

    // L stored as sequence of eta vectors.
    // eta_start_[k] .. eta_start_[k+1] gives the range for eta k.
    // eta_index_[p], eta_value_[p] are the (row, multiplier) pairs.
    // The pivot row entry (= 1.0) is not stored.
    std::vector<Index> eta_start_;
    std::vector<Index> eta_index_;
    std::vector<Real> eta_value_;
    // Elimination-order target index for each eta entry (same size as eta_index_).
    std::vector<Index> eta_target_;
    // Reverse adjacency: for elimination index t,
    // eta_rev_src_[eta_rev_start_[t]..eta_rev_start_[t+1]) are steps s such that eta has an edge s
    // -> t.
    std::vector<Index> eta_rev_start_;
    std::vector<Index> eta_rev_src_;
    // The etas' values in that order (setLTransposeByRow); the solves use them
    // when the last factorization built them (ltranspose_rows_).
    std::vector<Real> eta_rev_value_;
    bool ltranspose_by_row_ = false;
    bool ltranspose_rows_ = false;
    Real solve_drop_tol_ = 0.0;

    // Supernodal grouping for dense panel L-solve.
    // A supernode is a group of consecutive elimination steps where the eta
    // patterns are nested. For supernodes >= kSupernodeMinWidth, we store a
    // dense panel for efficient application.
    struct Supernode {
        Index start;         // first elimination step
        Index width;         // number of steps in the supernode
        Index panel_rows;    // number of affected rows (dense panel height)
        Index panel_offset;  // offset into snode_panel_values_
        // Row indices offset into snode_panel_row_indices_.
        Index row_offset;
    };
    std::vector<Supernode> supernodes_;
    bool supernodal_enabled_ = true;
    // BTF block-wise elimination: off by default, see setBtfBlockElimination().
    bool btf_block_elimination_ = false;
    bool low_fill_pivot_search_ = false;
    Real dense_switch_density_ = 0.0;
    bool singleton_prepass_ = false;
    bool row_singletons_first_ = false;
    bool batched_bucket_moves_ = false;
    bool fast_setup_ = false;
    bool prepass_views_ = false;
    Index kernel_dim_ = 0;
    bool skip_empty_buckets_ = false;
    bool threshold_pivot_search_ = false;
    bool logical_first_ = false;
    Index unit_steps_ = 0;
    Index prepass_steps_ = 0;
    Index dense_tail_steps_ = 0;
    // Dense panel values: column-major, panel_rows x width.
    std::vector<Real> snode_panel_values_;
    // Row indices for each supernode (in original row space).
    std::vector<Index> snode_panel_row_indices_;

    // U is kept in a form a Forrest-Tomlin update can change in place (#542),
    // after HiGHS's HFactor. Rows and columns of U are named by position: the
    // elimination step k (0..dim-1) that pivoted them, which also indexes the
    // solves' work vectors. Off-diagonal entries only; the diagonal is
    // u_diag_[k], u_diag_inv_[k].
    //
    // Row-wise copy: u_col_/u_val_[u_start_[k] .. u_end_[k]) are the columns
    // (positions) and values of row k, followed by u_space_[k] unused slots
    // the row can grow into. A row may live anywhere in the arrays, not only
    // in position order.
    std::vector<Index> u_start_;
    std::vector<Index> u_end_;
    std::vector<Index> u_space_;
    std::vector<Index> u_col_;
    std::vector<Real> u_val_;
    std::vector<Real> u_diag_;  // u_diag_[k] = U(k,k)
    std::vector<Real> u_diag_inv_;
    // Column-wise copy, in step with the row-wise one: ucol_row_/ucol_val_
    // [ucol_start_[j] .. ucol_end_[j]) are the rows (positions) and values of
    // column j. A replaced column is appended at the end, so it needs no
    // spare room.
    std::vector<Index> ucol_start_;
    std::vector<Index> ucol_end_;
    std::vector<Index> ucol_row_;
    std::vector<Real> ucol_val_;
    // Live off-diagonal entries of U (the arrays above may hold dead slots).
    Index u_nnz_ = 0;
    Index u_row_spare_ = 0;
    // Pivot sequence: u_order_[t] is the position pivoted t-th (-1: a slot
    // whose pivot moved on), u_slot_[k] the slot of position k. U is upper
    // triangular in this order: every off-diagonal entry of row k is in a
    // column pivoted after it. factorize() leaves it the identity; moving a
    // pivot to the end appends a slot, and no storage is renumbered.
    std::vector<Index> u_order_;
    std::vector<Index> u_slot_;
    // u_order_ is still the identity, so the dense solves can walk positions
    // directly and skip the lookup (1-1.7% of the dual simplex's time on
    // greenbea, pilot and pilot87, #542).
    bool u_order_identity_ = true;

    /// Call f(k) for each live position k of U, last pivot first / first
    /// pivot first.
    template <class F>
    void forEachUPivotBackward(F&& f) const {
        if (u_order_identity_) {
            for (Index step = dim_ - 1; step >= 0; --step) {
                f(step);
            }
            return;
        }
        for (auto t = static_cast<Index>(u_order_.size()) - 1; t >= 0; --t) {
            if (const Index step = u_order_[t]; step >= 0) {
                f(step);
            }
        }
    }
    template <class F>
    void forEachUPivotForward(F&& f) const {
        if (u_order_identity_) {
            for (Index step = 0; step < dim_; ++step) {
                f(step);
            }
            return;
        }
        for (const Index step : u_order_) {
            if (step >= 0) {
                f(step);
            }
        }
    }

    // Forrest-Tomlin update etas.
    // Each update stores an eta vector and the position of the replaced column.
    std::vector<Index> ft_start_;
    std::vector<Index> ft_index_;
    std::vector<Real> ft_value_;
    std::vector<Index> ft_pivot_pos_;  // column position in elimination order
    std::vector<Real> ft_pivot_val_;   // new diagonal value
    std::vector<Real> ft_pivot_inv_;
    std::vector<uint8_t> ft_is_dense_;
    std::vector<Index> ft_dense_offset_;
    std::vector<Real> ft_dense_value_;
    uint64_t ft_dense_nnz_ = 0;
    // The sparse etas' entries again, by position, for BTRAN by pattern.
    // ft_row_head_[i] is the newest entry k (index into ft_index_) at
    // position i, ft_row_next_[k] the next older one there (-1 ends both),
    // and ft_entry_eta_[k] the eta holding entry k.
    std::vector<Index> ft_row_head_;
    std::vector<Index> ft_row_next_;
    std::vector<Index> ft_entry_eta_;
    // ft_last_pivot_[i] is the newest eta pivoting at position i (-1: none).
    // For eta u, ft_prev_pivot_[u] is the previous eta pivoting at the same
    // position (-1: none), and ft_pivot_head_[u] was ft_row_head_ at that
    // position when u was added: the newest entry there of an eta before u.
    std::vector<Index> ft_last_pivot_;
    std::vector<Index> ft_prev_pivot_;
    std::vector<Index> ft_pivot_head_;
    // Per-eta dot products accumulated by applyFTTransposeByRow.
    mutable std::vector<Real> ft_acc_;

    // Forrest-Tomlin state (#543). Row eta r is x[fr_pivot_[r]] -=
    // sum fr_value_[k] * x[fr_index_[k]] over k in [fr_start_[r],
    // fr_start_[r+1]), in elimination-step space.
    bool forrest_tomlin_enabled_ = false;
    bool forrest_tomlin_ = false;
    std::vector<Index> fr_start_;
    std::vector<Index> fr_index_;
    std::vector<Real> fr_value_;
    std::vector<Index> fr_pivot_;
    // A Forrest-Tomlin update failed its stability check since factorize().
    bool ft_unstable_ = false;
    bool ft_force_unstable_ = false;
    // Live off-diagonal entries of U at factorize(), for the update cost.
    Index u_nnz_base_ = 0;
    // Counts factorizations and updates: a kept spike or row ep is valid
    // only for the factors it was computed from.
    uint64_t factor_gen_ = 0;
    // The kept spike (step, value) and the kept U^-T e_step, with the
    // factor_gen_ each was computed at.
    mutable std::vector<Index> spike_idx_;
    mutable std::vector<Real> spike_val_;
    mutable uint64_t spike_gen_ = 0;
    mutable std::vector<Index> ep_idx_;
    mutable std::vector<Real> ep_val_;
    mutable Index ep_step_ = -1;
    mutable uint64_t ep_gen_ = 0;
    // Step-space scratch for the update, all zero between uses.
    std::vector<Real> ft_scratch_;
    std::vector<Index> ft_pattern_;
    // Relative disagreement between the new diagonal from the FTRAN pivot
    // and from the spike and row ep past which the update is unstable.
    static constexpr Real kFtStabilityTol = 1e-7;

    Index num_updates_ = 0;

    // Work-based refactor trigger (setWorkRefactorRatio): the update etas'
    // solve work since the last factorization, and that factorization's work.
    Real work_refactor_ratio_ = 0.0;
    mutable uint64_t update_solve_work_ = 0;
    uint64_t last_refactor_work_ = 0;
    uint64_t refactor_overhead_work_ = 0;
    uint64_t total_refactor_work_ = 0;

    // Reusable dense scratch buffers for hot-path solves/updates.
    // solve_work_ is all zero between solves: each solve leaves it so by
    // zeroing the pattern it read out.
    mutable std::vector<Real> solve_work_;
    std::vector<Real> update_work_;
    // update_work_'s nonzero pattern (zero elsewhere), from the last update().
    std::vector<Index> update_touched_;
    mutable std::vector<MarkEpoch> sparse_epoch_;
    mutable MarkEpoch sparse_epoch_id_ = 1;
    // reach()'s result, the first reach_count_ entries, and its stack: a node
    // and its next successor's position. Both are sized to dim_ once, so that
    // the search writes them without a capacity check per node (#814).
    struct ReachFrame {
        Index node;
        Index pos;
    };
    mutable std::vector<Index> reach_order_;
    mutable std::vector<ReachFrame> reach_stack_;
    mutable Index reach_count_ = 0;
    // Elimination-order pattern inside a solve, and the pattern the dense
    // entry points build for the pattern solves.
    mutable std::vector<Index> stage_pattern_;
    mutable std::vector<Index> api_pattern_;
    SolveKernel solve_kernel_ = SolveKernel::Auto;

    Index max_updates_ = 500;
    static constexpr Real kPivotTol = 0.1;
    static constexpr Real kZeroTol = 1e-13;
    static constexpr Real kGrowthLimit = 1e12;
    // Floor on update count before the cost-based refactor trigger applies.
    // Prevents repeated tiny re-factorizations when ft_index_ briefly bursts.
    static constexpr Index kMinUpdatesForCostRefactor = 8;
    // Upper bound on basis dimension for the cost-based refactor trigger.
    // The trigger targets tiny bases (e.g. dim ~74) where max_updates=500 lets
    // Forrest-Tomlin etas balloon to many times the base eta+U cost before a
    // refactor fires. On larger bases a refactorization is O(nnz)-expensive and
    // firing it speculatively (the 2x-base ratio is easy to reach when L/U are
    // sparse) causes a refactor storm — this regressed MIPLIB "gen" (dim ~780)
    // from optimal to a 20s timeout. Restrict the product form's trigger to
    // small bases. The Forrest-Tomlin update's acts at every dim, against a
    // base that also counts U's diagonal (see refactorReason(), #544).
    static constexpr Index kCostRefactorMaxDim = 256;
    static constexpr Index kHyperSparseMinDim = 256;
    static constexpr Real kHyperSparseMaxDensity = 0.10;
    static constexpr Index kFtDenseMinDim = 512;
    static constexpr Real kFtDenseThreshold = 0.85;

    /// Exponential moving average of each stage's result density (SolveStage).
    static constexpr int kNumSolveStages = 4;
    static constexpr Real kEmaAlpha = 0.15;  // smoothing factor
    mutable Real ema_density_[kNumSolveStages] = {0.0, 0.0, 0.0, 0.0};

    Real max_u_entry_ = 0.0;  // track growth
    Real ft_drop_tol_ = 1e-13;

    // --- Mixed-precision (FP32) state ---
    bool mixed_precision_enabled_ = false;  // user opt-in
    mutable bool mixed_precision_active_ =
        false;  // actually using FP32 (mutable: fallback in const solves)

    // Stored references for residual computation during iterative refinement.
    // Lifetime: the matrix must outlive the SparseLU (caller's responsibility).
    const SparseMatrix* ir_matrix_ = nullptr;
    std::vector<Index> ir_basis_cols_;

    // FP32 copies of L eta vectors.
    std::vector<float> eta_value_f32_;

    // FP32 copies of U values.
    std::vector<float> u_val_f32_;
    std::vector<float> u_diag_f32_;
    std::vector<float> u_diag_inv_f32_;

    // FP32 copies of Forrest-Tomlin update etas.
    std::vector<float> ft_value_f32_;
    std::vector<float> ft_pivot_val_f32_;
    std::vector<float> ft_pivot_inv_f32_;
    std::vector<float> ft_dense_value_f32_;

    // FP32 scratch buffers for solve.
    mutable std::vector<float> solve_work_f32_;

    // Iterative refinement scratch buffers (mutable to avoid allocation per solve).
    mutable std::vector<Real> ir_residual_;
    mutable std::vector<Real> ir_z_;
    mutable std::vector<Real> ir_rhs_save_;

    // Iterative refinement tracking.
    static constexpr Real kFp32GrowthLimit = 1e4;  // FP32 growth -> fallback to FP64
    static constexpr int kMaxRefinementSteps = 3;  // max IR steps per solve
    static constexpr Real kRefinementTol = 1e-10;  // residual convergence tolerance
    static constexpr int kFallbackRefinementCount =
        3;                               // if IR consistently needs this many, fall back
    mutable int ir_step_ema_count_ = 0;  // exponential moving count of refinement steps needed
    mutable int ir_solves_count_ = 0;    // number of solves performed with IR

    // Deterministic work counter.
    mutable WorkUnits work_;

    // Bench-only (setObserver, setSolveStats).
    LuObserver* observer_ = nullptr;
    SolveStats* solve_stats_ = nullptr;

    // Bench-only stage times (setFactorProfiling).
    bool factor_profiling_ = false;
    FactorProfile factor_profile_{};
};

}  // namespace mipx
