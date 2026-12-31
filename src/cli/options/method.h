#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

enum class LpMode { Dual, Barrier, Pdlp, Concurrent };

struct MethodOptions : OptionGroup {
    MethodOptions() : OptionGroup("LP method (an LP, or a MIP's root)") {}

    LpMode lp_mode = LpMode::Dual;

    Action dual{*this, {"--dual", "Dual simplex", showValue(lp_mode == LpMode::Dual)}, [this] {
                    lp_mode = LpMode::Dual;
                }};
    Action barrier{*this,
                   {"--barrier", "Interior point method with crossover",
                    showValue(lp_mode == LpMode::Barrier)},
                   [this] { lp_mode = LpMode::Barrier; }};
    Action pdlp{*this,
                {"--pdlp", "First-order primal-dual method", showValue(lp_mode == LpMode::Pdlp)},
                [this] { lp_mode = LpMode::Pdlp; }};
    Action concurrent{
        *this,
        {"--concurrent-root", "Race the methods", showValue(lp_mode == LpMode::Concurrent)},
        [this] { lp_mode = LpMode::Concurrent; }};
    Option<bool> root_lp_folding{
        *this,
        {"--root-lp-folding",
         "Where a MIP's root reaches its work cap and folding, as --lp-folding does it, drops "
         "a tenth of the nonzeros, start afresh from the folded LP's optimum. Few models reach "
         "the default cap and fold that far"},
        &MipSolver::getRootLpFolding,
        &MipSolver::setRootLpFolding};
    Option<std::uint64_t> root_lp_work_cap{
        *this,
        {"--root-lp-work-cap",
         "Work after which a MIP's root dual simplex, or an LP of the root's RENS dive, starts "
         "afresh on an LP's defaults, in the root, RINS and nested sub-MIPs too. 0 is no cap"},
        lenientUnsigned("N"),
        &MipSolver::getRootLpWorkCap,
        &MipSolver::setRootLpWorkCap};
};

}  // namespace mipx::cli
