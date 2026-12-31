#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"
#include "mipx/lp_solver.h"
#include "mipx/sparse_matrix.h"

#include <atomic>
#include <span>
#include <vector>

namespace mipx {

/// The norm the residuals are measured in.
enum class PdlpOptimalityNorm {
    L2,
    LInf,
};

/// Options of PDLP.
struct PdlpOptions {
    /// Most iterations.
    Int max_iter = 4000000;
    /// The relative gap at which it stops.
    Real optimality_tol = 5e-5;
    /// The relative primal residual at which it stops.
    Real primal_tol = 5e-5;
    /// The relative dual residual at which it stops.
    Real dual_tol = 5e-5;
    /// Wall-clock limit in seconds; negative for none.
    Real max_solve_seconds = -1.0;
    /// The norm of the residuals.
    PdlpOptimalityNorm optimality_norm = PdlpOptimalityNorm::L2;

    // The row residual is tested relative to 1 + the norm of the row sides. A
    // caller that reads the point back into another model (a presolved LP's
    // postsolve) sets that model's pdlpBoundNorm() here, and the smaller norm
    // is used: presolve gave tuff, whose sides are all 0, large ones, and the
    // point accepted on them missed its rows by 1.4e-3 (#813).
    Real bound_norm_limit = kInf;

    // Step size (power iteration for spectral norm).
    Int sv_max_iter = 5000;
    Real sv_tol = 1e-4;

    // Adaptive step size: a mipx heuristic, not a published rule. It is not
    // Malitsky-Tam's forward-reflected-backward line search, nor PDLP's
    // adaptive step (Applegate et al. 2021, §3.1); cuPDLPx keeps the step
    // constant. It estimates a local Lipschitz constant L = ‖AΔx‖/‖Δx‖
    // (preconditioner-weighted) from two primal points, shrinks the step by
    // adaptive_step_down when it exceeds 0.998/L and otherwise multiplies it
    // by adaptive_step_up, within [adaptive_step_min, adaptive_step_max]
    // times the spectral-norm step. A step is never rejected and retried.
    // The CPU loop compares consecutive reflected iterates and adjusts every
    // iteration, between the primal and the dual update; the GPU path
    // compares the PDHG points of consecutive convergence checks and
    // adjusts once per batch. No convergence guarantee is claimed for it.
    bool adaptive_step = false;
    Real adaptive_step_down = 0.7;  // Shrink factor when step > 0.998/L.
    Real adaptive_step_up = 1.0;    // Grow factor otherwise; 1 never grows.
    Real adaptive_step_min = 1e-6;  // Lower bound relative to initial step.
    Real adaptive_step_max = 1e3;   // Upper bound relative to initial step.

    // Primal weight (PI controller at restart).
    Real primal_weight = 1.0;
    bool update_primal_weight = true;
    Real pid_kp = 0.99;
    Real pid_ki = 0.01;
    Real pid_kd = 0.0;
    Real pid_i_smooth = 0.3;

    // Fixed-point restart rules and convergence check interval.
    Real restart_sufficient_decay = 0.2;
    Real restart_necessary_decay = 0.5;
    Real restart_artificial_fraction = 0.36;
    Int termination_eval_frequency = 200;

    // Matrix filtering: drop entries with |a_ij| < matrix_zero_tol before
    // scaling/solve. 0 = disabled (default).
    Real matrix_zero_tol = 0.0;

    /// Go on from the converged point to tighter tolerances.
    // Polishing (post-solve): more PDHG iterations on the same problem, with
    // the main loop's restarts and primal weight update but a fixed step, until
    // the residuals meet the polish tolerances, polish_max_iter, the time
    // limit or stop_flag. Its point replaces the converged one only if it met
    // the tolerances and passes the solver's acceptance checks. Not PDLP's
    // feasibility polishing, which solves separate zero-objective primal and
    // dual feasibility problems.
    bool enable_polishing = true;
    Real polish_primal_tol = 1e-8;
    Real polish_dual_tol = 1e-8;
    Int polish_max_iter = 500000;

    // Scaling.
    bool do_ruiz_scaling = true;
    Int ruiz_iterations = 10;
    bool do_pock_chambolle_scaling = true;
    bool do_bound_obj_rescaling = true;

    // Preconditioner refresh: recompute sigma_base/tau_base at restart when
    // primal_weight has drifted far from its value at last preconditioning.
    // Off by default — experimental.
    bool preconditioner_refresh = false;
    Real preconditioner_refresh_ratio = 10.0;

    // Anderson acceleration (AA) for iterate extrapolation at restarts.
    bool anderson_acceleration = false;
    Int anderson_window_size = 5;
    Real anderson_regularization = 1e-10;

    /// Use the GPU where there is one and the model is large enough.
    // GPU acceleration.
    bool use_gpu = true;
    Int gpu_min_rows = 512;
    Int gpu_min_nnz = 10000;

    /// Print the log.
    // Execution.
    bool verbose = true;
    /// Set to true by the caller to stop the solve.
    const std::atomic<bool>* stop_flag = nullptr;

    // The simplex that cleans up after it starts from the options of a MIP's
    // LPs, DualSimplexOptions::mip() without the final tolerances. Its scaling,
    // warm start and refactorization window are the clean-up's own, as for an
    // LP: crossoverCleanupOptions() in src/lp/lp_crossover.h.
    bool mip_simplex = false;

    // Optional decay rules. A fraction in (0, 1) enables a rule.
    Real restart_gap_decay = 0.0;
    Real restart_kkt_decay = 0.0;
    // Adapt termination_eval_frequency within [50, 1000] using KKT progress.
    bool adaptive_eval_frequency = false;
    // Measure the restart FPE baseline at the epoch's first projected PDHG
    // step. By default the first convergence check supplies the baseline.
    bool restart_first_step_anchor = false;

    /// Turn the point into a basis.
    // Try to recover an optimal simplex basis after PDHG converges, using the
    // remaining time budget. If cleanup fails, keep the PDHG solution.
    bool crossover = false;
};

/// The norm of @p problem's finite row sides that PDLP's row residual is
/// relative to: an equation's side counts once, a ranged row's both.
[[nodiscard]] Real pdlpBoundNorm(const LpProblem& problem, PdlpOptimalityNorm norm);

/// PDLP's relative row residual of @p x in @p problem, unscaled: the norm of
/// the row violations over 1 + pdlpBoundNorm(), or 1 + @p bound_norm_limit if
/// that is smaller (PdlpOptions::bound_norm_limit). An Optimal point holds it
/// to PdlpOptions::primal_tol in the model PDLP solved. Infinite when @p x has
/// another size or is not finite.
[[nodiscard]] Real pdlpRowResidual(const LpProblem& problem, std::span<const Real> x,
                                   PdlpOptimalityNorm norm, Real bound_norm_limit = kInf);

struct PdlpRestartStats {
    Int first_batch = 0;
    Int sufficient_fpe = 0;
    Int necessary_fpe = 0;
    Int artificial = 0;
    Int gap = 0;
    Int kkt = 0;
};

/// The first-order method.
class PdlpSolver : public LpSolver {
public:
    PdlpSolver() = default;

    void load(const LpProblem& problem) override;
    LpResult solve() override;

    Status getStatus() const override { return status_; }
    Real getObjective() const override { return objective_; }

    std::vector<Real> getPrimalValues() const override;
    std::vector<Real> getDualValues() const override;
    std::vector<Real> getReducedCosts() const override;

    /// The last solve's recovered basis, if crossover succeeded.
    std::vector<BasisStatus> getBasis() const override;
    /// PDHG warm starts take primal and dual vectors via setWarmStart().
    void setBasis(std::span<const BasisStatus> basis) override;

    void addRows(std::span<const Index> starts, std::span<const Index> indices,
                 std::span<const Real> values, std::span<const Real> lower,
                 std::span<const Real> upper) override;
    void removeRows(std::span<const Index> rows) override;
    void addCols(std::span<const Index> starts, std::span<const Index> indices,
                 std::span<const Real> values, std::span<const Real> obj,
                 std::span<const Real> lower, std::span<const Real> upper) override;
    void removeCols(std::span<const Index> cols) override;

    // The model edits above and below defer the scaling to the next solve(),
    // so a batch of them costs one rebuild (#442).
    void setColBounds(Index col, Real lower, Real upper) override;
    void setRowBounds(Index row, Real lower, Real upper) override;
    void setObjective(std::span<const Real> obj) override;
    void setColObjective(Index col, Real cost) override;

    /// Set warm-start primal/dual solution from the original (unscaled) space.
    /// Vectors are scaled internally through the Ruiz/Pock-Chambolle/bound-obj
    /// pipeline at solve() time.  Silently ignored when vector dimensions do
    /// not match the loaded problem (e.g. after presolve changes the variable
    /// space).  Cleared automatically by load().
    void setWarmStart(std::span<const Real> x, std::span<const Real> y);
    /// Forget the warm start.
    void clearWarmStart();

    /// Replace every option.
    // A pending edit's rebuild runs first, under the options it was made with.
    void setOptions(const PdlpOptions& options) {
        if (loaded_ && scaled_stale_) {
            buildScaledProblem();
        }
        options_ = options;
    }
    [[nodiscard]] const PdlpOptions& options() const { return options_; }
    /// Whether the last solve ran on the GPU.
    [[nodiscard]] bool usedGpu() const { return used_gpu_; }
    /// Restart counts from the last solve, including polishing.
    [[nodiscard]] const PdlpRestartStats& restartStats() const { return restart_stats_; }
    /// Whether solve() can take the GPU path: a CUDA build, a device, and
    /// device code for it. Checked once per process; false on a CPU
    /// build. use_gpu falls back to the CPU path without it.
    [[nodiscard]] static bool gpuAvailable();

private:
    LpResult solvePdhg();
    void buildScaledProblem();
    void invalidateScaled();
    void buildTransposeCSR();
    void refreshPreconditioner(Real primal_weight);
    Real estimateSpectralNorm() const;
    bool acceptsPoint(std::span<const Real> x, std::span<const Real> y) const;
#ifdef MIPX_HAS_CUDA
    LpResult solveGpu();
#endif

    PdlpOptions options_{};
    LpProblem original_;
    bool loaded_ = false;
    bool scaled_stale_ = false;  // an edit since the last buildScaledProblem()

    Real obj_sign_ = 1.0;
    SparseMatrix scaled_a_{0, 0};
    std::vector<Real> cscaled_;
    std::vector<Real> scaled_col_lower_, scaled_col_upper_;
    std::vector<Real> scaled_row_lower_, scaled_row_upper_;
    std::vector<Real> row_scale_, col_scale_;
    Real objective_scale_ = 1.0;
    Real constraint_scale_ = 1.0;
    std::vector<Real> sigma_base_, tau_base_;
    Real precond_primal_weight_ = 1.0;  // primal_weight when preconditioner was last computed

    // Finite-bound arrays for GPU kernels: infinities replaced with zero
    // so that multiplication by a bound never produces ±inf in reductions.
    std::vector<Real> finite_col_lower_, finite_col_upper_;
    std::vector<Real> finite_row_lower_, finite_row_upper_;

    // Constraint type per row: 0=equality, 1=upper-only, 2=lower-only, 3=ranged.
    std::vector<Int> row_constraint_type_;

    // Explicit A^T CSR storage (for GPU path).
    std::vector<Real> at_values_;
    std::vector<Index> at_col_indices_;
    std::vector<Index> at_row_starts_;

    std::vector<Real> primal_orig_;
    std::vector<Real> dual_orig_;
    std::vector<BasisStatus> basis_;
    Status status_ = Status::Error;
    Real objective_ = 0.0;
    Int iterations_ = 0;
    bool used_gpu_ = false;
    // solveGpu() could not start; solve() runs on the CPU. Unread without CUDA.
    [[maybe_unused]] bool gpu_fallback_ = false;
    PdlpRestartStats restart_stats_{};

    // Warm-start (original/unscaled space).
    std::vector<Real> warm_start_x_;
    std::vector<Real> warm_start_y_;
    bool has_warm_start_ = false;
};

}  // namespace mipx
