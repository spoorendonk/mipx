#pragma once

#include "../option.h"
#include "mipx/mip_solver.h"

namespace mipx::cli {

struct BarrierGroup : OptionGroup {
    BarrierGroup() : OptionGroup("Barrier (LPs, unless an option says otherwise)") {}

    Option<BarrierOrdering> barrier_ordering{
        *this,
        {"--barrier-ordering",
         "Fill-reducing ordering. screened compares amd and nd; cudss is for the GPU. Also on a "
         "MIP"},
        choice<BarrierOrdering>({{"auto", BarrierOrdering::Auto},
                                 {"amd", BarrierOrdering::Amd},
                                 {"nd", BarrierOrdering::Nd},
                                 {"cudss", BarrierOrdering::CuDSS},
                                 {"screened", BarrierOrdering::Screened}},
                                {"Unknown barrier ordering: {value}"}),
        &BarrierOptions::ordering,
        &MipSolver::setBarrierOrdering};
    /// The sparse supernodal LL' of #290 (the CPU default, #295) or dense LL'.
    Option<BarrierAlgorithm> barrier_ne{
        *this,
        {"--barrier-ne",
         "Solve by the normal equations on the CPU only, factorized this way. By default the "
         "augmented system takes over if they fail",
         "sparse on the CPU"},
        choice<BarrierAlgorithm>({{"dense", BarrierAlgorithm::CpuCholesky},
                                  {"sparse", BarrierAlgorithm::CpuSparseCholesky}},
                                 {"Unknown barrier normal-equations factor: {value}"}),
        kUnset};
    /// The sparse LDL' of #140, whatever Auto would choose; over --barrier-ne.
    Option<bool> barrier_augmented{
        *this, {"--barrier-augmented", "Solve by the augmented system on the CPU only"}, false};
    Option<bool> barrier_ne_lower_updates{
        *this,
        {"--barrier-ne-lower-updates", "Triangular BLAS updates in the sparse factorization"},
        &BarrierOptions::ne_lower_updates};
    Option<BarrierDualize> barrier_dualize{
        *this,
        {"--barrier-dualize",
         "Solve the dual of the presolved LP. auto compares the estimated work. Also on a MIP"},
        choice<BarrierDualize>({{"off", BarrierDualize::Off},
                                {"on", BarrierDualize::On},
                                {"auto", BarrierDualize::Auto}},
                               {"Unknown barrier dualization mode: {value}"}),
        &BarrierOptions::dualize,
        &MipSolver::setBarrierDualize};
    /// Left out of the factor and solved by Schur complement (#314).
    Option<Int> barrier_dense_cols{
        *this,
        {"--barrier-dense-cols", "Most dense columns the sparse CPU normal equations handle apart"},
        lenientInteger("N", 0),
        &BarrierOptions::ne_max_dense_cols};
    Option<Int> barrier_gpu_dense_cols{
        *this,
        {"--barrier-gpu-dense-cols", "Most dense columns the GPU normal equations handle apart"},
        lenientInteger("N", 0, std::numeric_limits<Int>::max()),
        &BarrierOptions::gpu_ne_max_dense_cols};
    /// Inside the CPU IPM instead of as rows (#299).
    Option<bool> barrier_implicit_bounds{
        *this,
        {"--barrier-implicit-bounds",
         "Keep upper bounds and row ranges out of the constraint matrix"},
        &BarrierOptions::implicit_upper_bounds};
    Option<bool> barrier_hsd{*this,
                             {"--barrier-hsd", "The homogeneous self-dual model, on the CPU"},
                             &BarrierOptions::homogeneous};
    Option<BarrierInitialPoint> barrier_initial_point{
        *this,
        {"--barrier-initial-point",
         "Starting point. auto is Mehrotra's, with a run from HiPO's if both systems fail"},
        choice<BarrierInitialPoint>({{"auto", BarrierInitialPoint::Auto},
                                     {"mehrotra", BarrierInitialPoint::Mehrotra},
                                     {"hipo", BarrierInitialPoint::Hipo}},
                                    {"Unknown barrier initial point: {value}"}),
        &BarrierOptions::initial_point};
    Option<Int> barrier_gondzio{
        *this,
        {"--barrier-gondzio", "Most centrality correctors per iteration, on the CPU"},
        lenientInteger("N", 0, 1000),
        &BarrierOptions::gondzio_correctors};
    /// On the whole Newton system of each normal-equations solve (#740).
    Option<Int> barrier_newton_refine{
        *this,
        {"--barrier-newton-refine",
         "Refinement steps on the Newton system. Negative is the solver's choice"},
        lenientInteger("N", -1, 100),
        &BarrierOptions::newton_refine_steps};
    Option<bool> barrier_crossover_pushes{
        *this,
        {"--barrier-[no-]crossover-pushes",
         "Push the solution towards a basis before the simplex clean-up"},
        &BarrierOptions::crossover_pushes};
    Option<bool> barrier_skip_probe{
        *this,
        {"--barrier-[no-]skip-probe",
         "After a stop short of tolerance, skip the cold check for infeasibility where the "
         "clean-up's point meets each side to 1e-11 * max(1, |side|)"},
        &BarrierOptions::crossover_skip_probe};

    /// The algorithm the options ask for, with --gpu or without.
    [[nodiscard]] BarrierAlgorithm algorithm(bool gpu) const {
        if (*barrier_augmented) {
            return BarrierAlgorithm::CpuAugmented;
        }
        if (barrier_ne.given()) {
            return *barrier_ne;
        }
        return gpu ? BarrierAlgorithm::Auto : BarrierAlgorithm::CpuSparseCholesky;
    }
};

}  // namespace mipx::cli
