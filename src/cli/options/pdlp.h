#pragma once

#include "../option.h"

namespace mipx::cli {

struct PdlpGroup : OptionGroup {
    PdlpGroup() : OptionGroup("PDLP and the GPU") {}

    Option<PdlpOptimalityNorm> pdlp_opt_norm{
        *this,
        {"--pdlp-opt-norm", "Norm of the optimality test"},
        choice<PdlpOptimalityNorm>(
            {{"l2", PdlpOptimalityNorm::L2}, {"linf", PdlpOptimalityNorm::LInf}}),
        &PdlpOptions::optimality_norm};
    Option<Real> pdlp_restart_gap_decay{
        *this,
        {"--pdlp-restart-gap-decay",
         "Also restart once the duality gap falls by this factor, in (0, 1)", "off"},
        fraction(),
        &PdlpOptions::restart_gap_decay};
    Option<Real> pdlp_restart_kkt_decay{
        *this,
        {"--pdlp-restart-kkt-decay",
         "Also restart once the KKT error falls by this factor, in (0, 1)", "off"},
        fraction(),
        &PdlpOptions::restart_kkt_decay};
    Option<bool> pdlp_restart_first_step_anchor{
        *this,
        {"--pdlp-restart-first-step-anchor",
         "Measure restarts from the first step of an epoch, not its first check"},
        &PdlpOptions::restart_first_step_anchor};
    Option<bool> pdlp_adaptive_eval_frequency{
        *this,
        {"--pdlp-adaptive-eval-frequency",
         "Check convergence more or less often as the error falls"},
        &PdlpOptions::adaptive_eval_frequency};
    /// The barrier's algorithm on an LP goes by it too (BarrierGroup).
    Option<bool> gpu{*this,
                     {"--[no-]gpu", "Let the barrier and PDLP use a GPU, where the build has one"},
                     &PdlpOptions::use_gpu,
                     &MipSolver::setBarrierUseGpu};
    Option<Int> gpu_min_rows{*this,
                             {"--gpu-min-rows", "Rows from which PDLP uses the GPU on an LP"},
                             lenientInteger("N", 0),
                             &PdlpOptions::gpu_min_rows};
    Option<Int> gpu_min_nnz{*this,
                            {"--gpu-min-nnz", "Nonzeros from which PDLP uses the GPU on an LP"},
                            lenientInteger("N", 0),
                            &PdlpOptions::gpu_min_nnz,
                            [this](MipSolver& solver, Int nonzeros) {
                                solver.setBarrierGpuThresholds(*gpu_min_rows, nonzeros);
                            }};

private:
    static Reader<Real> fraction() {
        return number(
            "F", [](Real value) { return value >= 0.0 && value < 1.0; },
            "Invalid {name} value: {value} (expected a fraction in [0, 1))");
    }
};

}  // namespace mipx::cli
