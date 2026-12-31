#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct RefinementOptions : OptionGroup {
    RefinementOptions() : OptionGroup("Refinement of the root LP's solution (MIP)") {}

    Option<ExactRefinementMode> exact_refine_mode{
        *this,
        {"--exact-refine-off, --exact-refine-auto, --exact-refine-on",
         "Check the solution in higher precision and repair it: never, when it misses "
         "--exact-warning-tol, or always",
         "off"},
        BySpelling<ExactRefinementMode>{
            {ExactRefinementMode::Off, ExactRefinementMode::Auto, ExactRefinementMode::On}},
        ExactRefinementMode::Off,
        &MipSolver::setExactRefinementMode};
    Option<bool> exact_rational_check{
        *this,
        {"--exact-rational-check, --exact-no-rational-check",
         "Also check it with every number rounded to a common denominator"},
        false,
        &MipSolver::setExactRefinementRationalCheck};
    Option<Real> exact_warning_tol{*this,
                                   {"--exact-warning-tol", "Violation from which auto refines"},
                                   lenientNumber("T", 1e-12),
                                   1e-7,
                                   &MipSolver::setExactRefinementWarningTolerance};
    Option<Real> exact_cert_tol{*this,
                                {"--exact-cert-tol", "Violation at which the repair stops"},
                                lenientNumber("T", 1e-12),
                                1e-8,
                                &MipSolver::setExactRefinementCertificateTolerance};
    Option<Int> exact_max_rounds{*this,
                                 {"--exact-max-rounds", "Refinement rounds"},
                                 lenientInteger("N", 1),
                                 2,
                                 &MipSolver::setExactRefinementMaxRounds};
    Option<Int> exact_repair_passes{*this,
                                    {"--exact-repair-passes", "Repair passes per round"},
                                    lenientInteger("N", 1),
                                    2,
                                    &MipSolver::setExactRefinementRepairPasses};
    Option<Real> exact_rational_scale{*this,
                                      {"--exact-rational-scale", "That denominator"},
                                      lenientNumber("S", 1.0),
                                      1.0e6,
                                      &MipSolver::setExactRefinementRationalScale};
};

}  // namespace mipx::cli
