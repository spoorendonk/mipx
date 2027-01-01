add_library(mipx STATIC
    core.cpp
    simd_dense.cpp
    lp/sparse_matrix.cpp
    lp/lp_problem.cpp
    lp/lp_solver.cpp
    lp/lu.cpp
    lp/rank_revealing_lu.cpp
    lp/dual_simplex.cpp
    lp/dual_simplex_pass.cpp
    lp/dual_simplex_option_names.cpp
    lp/basis_store.cpp
    lp/triangular_crash.cpp
    lp/nonbasic_row_matrix.cpp
    lp/row_price_kernel.cpp
    lp/exact_refinement.cpp
    lp/lp_crossover.cpp
    lp/barrier.cpp
    lp/barrier_dual.cpp
    lp/barrier_cpu.cpp
    lp/barrier_presolve.cpp
    lp/cgroup_memory.cpp
    lp/amd_ordering.cpp
    lp/nd_ordering.cpp
    lp/nd_separator.cpp
    lp/sparse_cholesky.cpp
    lp/pdlp.cpp
    io/mps_reader.cpp
    io/mps_writer.cpp
    io/lp_reader.cpp
    io/model_reader.cpp
    io/solu_reader.cpp
    mip/bound_reasons.cpp
    mip/bound_conflict.cpp
    mip/domain.cpp
    mip/domain_scheduling.cpp
    mip/implication_graph.cpp
    mip/variable_bounds.cpp
    mip/probing.cpp
    mip/cutoff_probing.cpp
    mip/rapid_learning.cpp
    mip/root_lp_lookahead.cpp
    mip/conflict_graph.cpp
    mip/clique_propagation.cpp
    mip/clique_table.cpp
    mip/node_queue.cpp
    mip/branching.cpp
    mip/branching_select.cpp
    mip/reduced_cost_fixer.cpp
    mip/root_cutoff_feedback.cpp
    mip/slack_cuts.cpp
    mip/tree_rows.cpp
    mip/node_cuts.cpp
    mip/implied_integers.cpp
    mip/objective_integrality.cpp
    mip/objective_propagator.cpp
    mip/mip_conflicts.cpp
    mip/mip_log.cpp
    mip/mip_node.cpp
    mip/mip_node_run.cpp
    mip/mip_restart.cpp
    mip/mip_root_cuts.cpp
    mip/mip_root_probing.cpp
    mip/mip_solve_run.cpp
    mip/mip_solver.cpp
    mip/mip_tree_parallel.cpp
    mip/mip_tree_serial.cpp
    mip/lurking_bounds.cpp
    mip/sub_mip.cpp
    mip/conflict_ray.cpp
    mip/orbital_fixing_propagator.cpp
    mip/orbitopal_fixing_propagator.cpp
    mip/symmetry_fixing.cpp
    mip/symmetry_detection.cpp
    heuristics/rounding.cpp
    heuristics/diving.cpp
    heuristics/rins.cpp
    heuristics/central_rounding.cpp
    heuristics/lp_rounding.cpp
    heuristics/rounded_point.cpp
    heuristics/rens.cpp
    heuristics/feaspump.cpp
    heuristics/local_branching.cpp
    heuristics/aux_objective.cpp
    heuristics/zero_objective.cpp
    heuristics/feasibility_jump.cpp
    heuristics/pre_root_feasibility_jump.cpp
    heuristics/pre_root_local_mip.cpp
    heuristics/set_local_search.cpp
    heuristics/gpu_improve.cpp
    heuristics/gpu_improve_worker.cpp
    heuristics/gpu_jump.cpp
    heuristics/gpu_jump_host.cpp
    heuristics/crossover.cpp
    heuristics/proximity_search.cpp
    heuristics/undercover.cpp
    heuristics/zi_rounding.cpp
    heuristics/clique_rounding.cpp
    heuristics/shifting.cpp
    heuristics/randomized_rounding.cpp
    heuristics/reduced_cost.cpp
    heuristics/propagation_completion.cpp
    heuristics/local_search.cpp
    heuristics/budget.cpp
    heuristics/runtime.cpp
    heuristics/symmetry.cpp
    presolve/dependent_equations.cpp
    presolve/dominated_columns.cpp
    presolve/dual_bounds.cpp
    presolve/enumeration.cpp
    presolve/presolve_probing.cpp
    presolve/propagator_domain.cpp
    presolve/set_rows.cpp
    presolve/lp_folding.cpp
    lp/lazy_rows.cpp
    lp/sifting.cpp
    presolve/parity_system.cpp
    presolve/presolve.cpp
    presolve/presolve_clique_table.cpp
    presolve/clique_search.cpp
    presolve/presolve_matrix.cpp
    presolve/presolve_proof.cpp
    cuts/cover_lifting.cpp
    cuts/cut_generation.cpp
    cuts/cut_pool.cpp
    cuts/gfk_solve.cpp
    cuts/gomory.cpp
    cuts/tableau_cut.cpp
    cuts/cut_manager.cpp
    cuts/separators.cpp
    cuts/aggregate.cpp
    cuts/cmir.cpp
    cuts/cmir_legacy.cpp
    cuts/cut_strengthening.cpp
    cuts/flow_cover.cpp
    cuts/implied_bound_probing.cpp
    cuts/clique_separator.cpp
    cuts/intersection_cut.cpp
    cuts/lifted_covers.cpp
    cuts/mod_k.cpp
    cuts/mod_k_aggregation.cpp
    cuts/path_mixing.cpp
    cuts/path_separator.cpp
    cuts/tableau_separator.cpp
    cuts/transformed_lp.cpp
)

set_target_properties(mipx PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(mipx PUBLIC ${PROJECT_SOURCE_DIR}/include)

target_link_libraries(mipx PUBLIC ZLIB::ZLIB)

# On the one file that prints it: a target-wide definition would recompile all
# of them when the version changes.
set_property(SOURCE mip/mip_solve_run.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    "MIPX_VERSION=\"${PROJECT_VERSION}\"")

if(MIPX_USE_BZIP2)
    target_link_libraries(mipx PUBLIC BZip2::BZip2)
    target_compile_definitions(mipx PUBLIC MIPX_HAS_BZIP2)
endif()

if(MIPX_USE_TBB)
    target_link_libraries(mipx PUBLIC TBB::tbb)
    target_compile_definitions(mipx PUBLIC MIPX_HAS_TBB)
endif()

# BLAS is not linked: sparse_cholesky.cpp dlopens the shared library found
# here on first use (OpenBLAS reserves its thread pool at load time, which
# would otherwise fail every mipx binary under an address-space limit). The
# path is a system library's, the same in every checkout, so it does not
# defeat ccache across worktrees.
if(MIPX_BLAS_SHARED_LIBRARY)
    set_property(SOURCE lp/sparse_cholesky.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        "MIPX_BLAS_LIBRARY=\"${MIPX_BLAS_SHARED_LIBRARY}\""
        "MIPX_BLAS_LIBRARY_REAL=\"${MIPX_BLAS_SHARED_LIBRARY_REAL}\"")
    target_link_libraries(mipx PRIVATE ${CMAKE_DL_LIBS})
endif()

# The GPU jump's pairs of floats need each operation rounded as written (gpu/layer.h).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # All that include the kernel: its functions are inline, so the linker picks one copy.
    # tests/CMakeLists.txt does the same for its test.
    set_property(SOURCE heuristics/gpu_improve.cpp heuristics/gpu_jump.cpp
        heuristics/gpu_jump_host.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

if(MIPX_USE_METAL)
    # The kernel's text goes into the library, for Metal to compile at run time.
    set(_kernel_source "")
    foreach(_header gpu/layer.h heuristics/gpu_jump_kernel.h)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_header})
        file(READ ${_header} _text)
        string(REPLACE "#pragma once" "" _text "${_text}")
        string(REPLACE "#include \"../gpu/layer.h\"" "" _text "${_text}")
        string(APPEND _kernel_source "${_text}")
    endforeach()
    configure_file(gpu/kernel_source.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/gpu_jump_source.cpp @ONLY)
    target_sources(mipx PRIVATE gpu/metal_runner.mm
                   ${CMAKE_CURRENT_BINARY_DIR}/gpu_jump_source.cpp)
    set_source_files_properties(gpu/metal_runner.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    set_property(SOURCE heuristics/gpu_jump_host.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        MIPX_HAS_METAL)
    target_link_libraries(mipx PUBLIC "-framework Foundation" "-framework Metal")
endif()

if(MIPX_CUDA_BACKEND_ENABLED)
    target_sources(mipx PRIVATE
        lp/pdlp_kernels.cu
    )
    target_link_libraries(mipx PUBLIC CUDA::cudart CUDA::cusparse)
    target_compile_definitions(mipx PUBLIC MIPX_HAS_CUDA)

    if(MIPX_HAS_CUDSS)
        target_sources(mipx PRIVATE lp/barrier_gpu.cu lp/barrier_gpu_wrap.cpp)
        target_include_directories(mipx PRIVATE ${CUDSS_INCLUDE_DIR})
        target_link_libraries(mipx PUBLIC ${CUDSS_LIBRARY} PRIVATE CUDA::cublas CUDA::cusolver)
        target_compile_definitions(mipx PUBLIC MIPX_HAS_CUDSS)
        set_source_files_properties(lp/barrier_gpu.cu PROPERTIES
            LANGUAGE CUDA
            COMPILE_FLAGS "--expt-relaxed-constexpr")
    endif()
endif()

mipx_set_compiler_flags(mipx)
