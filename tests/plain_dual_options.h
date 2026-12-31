#pragma once

#include "mipx/dual_simplex.h"

namespace mipx::test {

/// The dual simplex without the settings that change its path most: no box
/// phase 1, bound flips, Forrest-Tomlin update or power-of-two scaling, the
/// inward bound perturbation on, and no final tolerances. For a test that
/// needs a primal phase, a verdict that fails its check or a pivot count.
inline DualSimplexOptions plainDualOptions() {
    DualSimplexOptions o = DualSimplexOptions::mip();
    o.scaling_strategy = ScalingStrategy::Auto;
    o.scaling_round_pow2 = false;
    o.enable_primal_devex = false;
    o.box_phase1 = false;
    o.warm_box_phase1 = false;
    o.enable_bfrt = false;
    o.enable_adaptive_bfrt = true;
    o.bfrt_sparse_flip_update = false;
    o.lu_forrest_tomlin = false;
    o.lu_dense_switch_density = 0.0;
    o.lu_singleton_prepass = false;
    o.lu_row_singletons_first = false;
    o.singular_backtrack = false;
    o.lu_threshold_pivot_search = false;
    o.lu_logical_first = false;
    o.lu_work_refactor_ratio = 0.0;
    o.lu_ltranspose_by_row = false;
    o.lu_solve_drop_tolerance = 0.0;
    o.enable_bound_perturbation = true;
    o.row_price_nonbasic_only = false;
    o.final_dual_tolerance = 0.0;
    o.final_primal_tolerance = 0.0;
    o.keep_basis_on_row_removal = false;
    o.column_removal_dual_ratio = false;
    return o;
}

}  // namespace mipx::test
