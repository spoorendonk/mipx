add_executable(mipx-tests
    test_core.cpp
    test_deadline.cpp
    test_sparse_work_vector.cpp
    test_sparse_matrix.cpp
    test_lp_problem.cpp
    test_benchmark.cpp
    test_lp_solver.cpp
    test_lu.cpp
    test_rank_revealing_lu.cpp
    test_pdlp_residual.cpp
    test_dual_simplex.cpp
    test_objective_cutoff.cpp
    test_refuted_sides.cpp
    test_inherited_bounds.cpp
    test_dual_simplex_option_names.cpp
    test_basis_store.cpp
    test_dual_warm_start.cpp
    test_triangular_crash.cpp
    test_nonbasic_row_matrix.cpp
    test_incremental.cpp
    test_column_changes.cpp
    test_node_queue.cpp
    test_branching.cpp
    test_domain.cpp
    test_implication_graph.cpp
    test_mip_solver.cpp
    test_heuristics.cpp
    test_gpu_jump.cpp
    test_presolve.cpp
    test_presolve_matrix.cpp
    test_presolve_clique_table.cpp
    test_dual_bounds.cpp
    test_lp_folding.cpp
    test_lazy_rows.cpp
    test_sifting.cpp
    test_cuts.cpp
    test_cut_manager.cpp
    test_gfk_solve.cpp
    test_parity_system.cpp
    test_dominated_columns.cpp
    test_set_rows.cpp
    test_set_local_search.cpp
    test_implied_integers.cpp
    test_mod_k_aggregation.cpp
    test_path_separator.cpp
    test_tableau_separator.cpp
    test_clique_separator.cpp
    test_row_variable_bounds.cpp
    test_cover_lifting.cpp
    flow_cover_test.cpp
    test_parallel.cpp
    test_symmetry.cpp
    test_symmetry_detection.cpp
    test_orbital_fixing.cpp
    test_orbitopal_fixing.cpp
    test_symmetry_fixing.cpp
    test_barrier.cpp
    test_barrier_dual.cpp
    test_barrier_augmented.cpp
    test_barrier_dense_cols.cpp
    test_barrier_implicit_bounds.cpp
    test_barrier_gondzio.cpp
    test_barrier_initial_point.cpp
    test_barrier_hsd.cpp
    test_barrier_gap.cpp
    test_barrier_time_limit.cpp
    test_cgroup_memory.cpp
    test_sparse_cholesky.cpp
    test_amd_ordering.cpp
    test_nd_ordering.cpp
    test_pdlp.cpp
    test_exact_refinement.cpp
    test_conflict_graph.cpp
    test_clique_propagation.cpp
    test_clique_table.cpp
    test_binary_columns.cpp
    test_reduced_cost_fixer.cpp
    test_root_cutoff_feedback.cpp
    test_objective_integrality.cpp
    test_cutoff_probing.cpp
    test_root_restart.cpp
    test_loaded_jump.cpp
    test_slack_cuts.cpp
    test_node_cuts.cpp
    test_tree_rows.cpp
    test_root_sub_mips.cpp
    test_objective_propagator.cpp
    test_validity.cpp
    test_lp_validity.cpp
    test_cli.cpp
    test_cli_options.cpp
    test_presolve_bench.cpp
    test_paths.cpp
)

target_link_libraries(mipx-tests PRIVATE
    Catch2::Catch2WithMain
    mipx
)

mipx_set_compiler_flags(mipx-tests)

# Absolute paths go to test_paths.cpp alone. On the whole target they would put
# the checkout's path on every test file's command line, so each fresh
# worktree the pre-push gate builds in would miss the compiler cache for all of
# them (#217); here one small file misses instead.
set_property(SOURCE test_paths.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data"
)

# Barrier tests that drive a backend directly use src/lp/newton_solver.h.
# This covers sparse ordering, dense columns, time limits, the augmented
# backend and the HSD denominator.
set_property(SOURCE test_barrier.cpp test_barrier_dense_cols.cpp test_barrier_time_limit.cpp
    test_barrier_augmented.cpp test_barrier_hsd.cpp
    APPEND PROPERTY INCLUDE_DIRECTORIES
    ${PROJECT_SOURCE_DIR}/src
)
# Likewise presolve's working matrix (src/presolve/presolve_matrix.h, #326),
# and the rank-revealing LU presolve will use (src/lp/rank_revealing_lu.h, #392),
# PDLP's restart policy and fixed-point residual, and the row price's nonbasic
# row copy (src/lp/nonbasic_row_matrix.h, #549) and its loops
# (src/lp/row_price_kernel.h, #857), the SIMD layer's dense kernels
# (src/simd_dense.h, #894), the triangular crash
# (src/lp/triangular_crash.h, #614), nested dissection
# (src/lp/nd_ordering.h, #629), presolve's dependent equations
# (src/presolve/dependent_equations.h, #679), activity tightening's
# outward quotient (src/presolve/compensated_sum.h, #669), the GF(k) solver
# of mod-k cuts (src/cuts/gfk_solve.h, #756), the lifted covers of the
# shared cut generation (src/cuts/cover_lifting.h, #757), and parity
# fixing's GF(2) system (src/presolve/parity_system.h, #871), and the
# implied integer columns (src/mip/implied_integers.h, #1149), and the cgroup
# memory headroom (src/lp/cgroup_memory.h, #1187).
set_property(SOURCE test_presolve_matrix.cpp test_presolve_clique_table.cpp test_dual_bounds.cpp test_rank_revealing_lu.cpp
    test_pdlp.cpp test_pdlp_residual.cpp test_nonbasic_row_matrix.cpp test_triangular_crash.cpp
    test_nd_ordering.cpp test_presolve.cpp test_gfk_solve.cpp
    test_parity_system.cpp
    test_dominated_columns.cpp
    test_set_rows.cpp
    test_set_local_search.cpp
    test_implied_integers.cpp
    test_mod_k_aggregation.cpp test_path_separator.cpp test_cover_lifting.cpp
    test_sparse_work_vector.cpp test_clique_separator.cpp test_cgroup_memory.cpp
    APPEND PROPERTY INCLUDE_DIRECTORIES
    ${PROJECT_SOURCE_DIR}/src
)

# It includes the GPU jump's kernel, whose inline functions have to be compiled as in the
# library (src/CMakeLists.txt).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE test_gpu_jump.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

# A build that found a shared BLAS must load it at run time (#290).
if(MIPX_BLAS_SHARED_LIBRARY)
    set_property(SOURCE test_sparse_cholesky.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        MIPX_TEST_EXPECT_BLAS)
endif()

# The CLI tests in test_cli.cpp spawn the real binary; they compile to nothing
# when there is no binary to spawn (MIPX_BUILD_CLI=OFF).
if(TARGET mipx-solve)
    target_compile_definitions(mipx-tests PRIVATE MIPX_HAS_SOLVE_BINARY)
    set_property(SOURCE test_paths.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        MIPX_SOLVE_BINARY="$<TARGET_FILE:mipx-solve>"
    )
    add_dependencies(mipx-tests mipx-solve)
    # The table of its options, which test_cli_options.cpp goes over in process.
    target_link_libraries(mipx-tests PRIVATE mipx-cli-options)
endif()

# The presolve-only bench tool's tests (test_presolve_bench.cpp) spawn it too.
if(TARGET mipx-presolve-bench)
    target_compile_definitions(mipx-tests PRIVATE MIPX_HAS_PRESOLVE_BENCH_BINARY)
    set_property(SOURCE test_paths.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        MIPX_PRESOLVE_BENCH_BINARY="$<TARGET_FILE:mipx-presolve-bench>"
    )
    add_dependencies(mipx-tests mipx-presolve-bench)
endif()
if(TARGET mipx-presolve-check-highs)
    target_compile_definitions(mipx-tests PRIVATE MIPX_HAS_PRESOLVE_CHECK_HIGHS_BINARY)
    set_property(SOURCE test_paths.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        MIPX_PRESOLVE_CHECK_HIGHS_BINARY="$<TARGET_FILE:mipx-presolve-check-highs>"
    )
    add_dependencies(mipx-tests mipx-presolve-check-highs)
endif()

# The factorization bench (#556) on a small column-generation master: it runs
# and writes its row. A smoke test; its times gate nothing.
foreach(_lu_bench mipx-lu-bench mipx-lu-bench-highs)
    if(TARGET ${_lu_bench})
        add_test(NAME "LU bench (${_lu_bench}): grid2_master_0001"
            COMMAND ${_lu_bench} "${PROJECT_SOURCE_DIR}/tests/data/grid2_master_0001.mps"
                --iterations 20 --repeats 2)
        set_tests_properties("LU bench (${_lu_bench}): grid2_master_0001" PROPERTIES
            PASS_REGULAR_EXPRESSION "\ngrid2_master_0001,mipx,(iter_limit|optimal),")
    endif()
endforeach()

# The LU solve replay (#842) on the same master: record, count, time. The
# HiGHS build also fails if the two codes' results differ.
foreach(_lu_replay mipx-lu-replay mipx-lu-replay-highs)
    if(TARGET ${_lu_replay})
        add_test(NAME "LU replay (${_lu_replay}): grid2_master_0001"
            COMMAND ${_lu_replay} "${PROJECT_SOURCE_DIR}/tests/data/grid2_master_0001.mps"
                --windows 0 --repeats 1)
        set_tests_properties("LU replay (${_lu_replay}): grid2_master_0001" PROPERTIES
            PASS_REGULAR_EXPRESSION "\ngrid2_master_0001,mipx,btran,"
            FAIL_REGULAR_EXPRESSION "Error:")
    endif()
endforeach()

# LP sequence replay (#267): column-generation masters from the public
# CommaLab grid1 replayed on every LP solver. Each solve must reach the
# recorded objective. The tests take seconds.
if(TARGET mipx-lpseq-replay)
    foreach(devex off on)
        set(_args "${PROJECT_SOURCE_DIR}/tests/data/lpseq/grid1"
            --arm dual-warm --arm dual-cold --arm barrier --arm pdlp)
        # Both arms name the option, so each keeps its meaning whatever the
        # solver's default is.
        if(devex STREQUAL "on")
            list(APPEND _args --primal-devex)
        else()
            list(APPEND _args --no-primal-devex)
        endif()
        add_test(NAME "LP sequence replay: grid1 masters, primal Devex ${devex}"
            COMMAND mipx-lpseq-replay ${_args} --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_${devex}.csv")
    endforeach()
    add_test(NAME "LP sequence replay: grid1 primal bound perturbation and pivot counts"
        COMMAND ${CMAKE_COMMAND}
            -DREPLAY=$<TARGET_FILE:mipx-lpseq-replay>
            "-DSEQUENCE=${PROJECT_SOURCE_DIR}/tests/data/lpseq/grid1"
            "-DSTATS=${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_dual_stats.csv"
            "-DREFACTOR=${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_refactor.csv"
            "-DPATH_CSV=${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_path.csv"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_lpseq_dual_stats.cmake")
    # The DSE weight options (#665) on both dual arms: retained weights with
    # the exact pivot weight, under auto with HiGHS's switch rule and under
    # pure DSE with exact initial weights.
    add_test(NAME "LP sequence replay: grid1 with retained, exact-pivot DSE weights, auto"
        COMMAND mipx-lpseq-replay "${PROJECT_SOURCE_DIR}/tests/data/lpseq/grid1"
            --arm dual-warm --arm dual-cold --pricing auto --dse-fallback highs
            --dse-retain-weights --dse-exact-pivot-weight
            --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_dse_auto.csv"
            --work-csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_dse_auto_work.csv")
    add_test(NAME "LP sequence replay: grid1 with retained, exact-pivot DSE weights, pure DSE"
        COMMAND mipx-lpseq-replay "${PROJECT_SOURCE_DIR}/tests/data/lpseq/grid1"
            --arm dual-warm --arm dual-cold --pricing dse --dse-exact-init
            --dse-retain-weights --dse-exact-pivot-weight --dse-fallback cost
            --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_dse_pure.csv")
    # A hand-written sequence with known optima for the ops grid1 has none
    # of (bounds, costs, coefficients, an infeasible solve), and one whose
    # out-of-range index must be a format error.
    add_test(NAME "LP sequence replay: bound, cost and coefficient edits"
        COMMAND mipx-lpseq-replay "${PROJECT_SOURCE_DIR}/tests/data/lpseq/edits"
            --arm dual-warm --arm dual-cold --arm barrier
            --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_edits.csv")
    # The homogeneous self-dual barrier's arm (#370, #372) on both CPU
    # normal-equations factors: grid1's masters and the edits. The edits'
    # infeasible solve is settled before the IPM; the HSD loop's own
    # certificates are tested in test_barrier_hsd.cpp (#371).
    foreach(ne dense sparse)
        foreach(seq grid1 edits)
            add_test(NAME "LP sequence replay: ${seq} on the HSD barrier, ${ne} NE"
                COMMAND mipx-lpseq-replay "${PROJECT_SOURCE_DIR}/tests/data/lpseq/${seq}"
                    --arm barrier-hsd --barrier-ne ${ne}
                    --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_${seq}_hsd_${ne}.csv")
        endforeach()
    endforeach()
    add_test(NAME "LP sequence replay: an out-of-range index is a format error"
        COMMAND mipx-lpseq-replay "${PROJECT_SOURCE_DIR}/tests/data/lpseq/malformed")
    set_tests_properties("LP sequence replay: an out-of-range index is a format error"
        PROPERTIES PASS_REGULAR_EXPRESSION "col_costs: index 5 out of range")

    set(_bad_manifest_dir "${CMAKE_CURRENT_BINARY_DIR}/lpseq_bad_format")
    file(GENERATE OUTPUT "${_bad_manifest_dir}/manifest.txt" CONTENT "format = example-lpseq 1\n")
    add_test(NAME "LP sequence replay: an unsupported manifest marker is a format error"
        COMMAND mipx-lpseq-replay "${_bad_manifest_dir}")
    set_tests_properties("LP sequence replay: an unsupported manifest marker is a format error"
        PROPERTIES PASS_REGULAR_EXPRESSION "unsupported format: example-lpseq 1 \\(expected lpseq 1\\)")
endif()
# The same sequences on HiGHS, in bench builds only (MIPX_BENCH_HIGHS).
if(TARGET mipx-lpseq-replay-highs)
    foreach(seq grid1 edits)
        add_test(NAME "LP sequence replay (HiGHS): ${seq}"
            COMMAND mipx-lpseq-replay-highs "${PROJECT_SOURCE_DIR}/tests/data/lpseq/${seq}"
                --arm simplex-warm --arm primal-warm --arm simplex-cold --arm ipx-cold --arm hipo-cold
                --csv "${CMAKE_CURRENT_BINARY_DIR}/lpseq_${seq}_highs.csv")
    endforeach()
    # --dev-log (#773): HiGHS's developer log, one section per solve.
    add_test(NAME "LP sequence replay (HiGHS): grid1 developer log"
        COMMAND ${CMAKE_COMMAND}
            "-DREPLAY=$<TARGET_FILE:mipx-lpseq-replay-highs>"
            "-DSEQUENCE=${PROJECT_SOURCE_DIR}/tests/data/lpseq/grid1"
            "-DDEV_LOG=${CMAKE_CURRENT_BINARY_DIR}/lpseq_grid1_highs_dev.log"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_lpseq_highs_dev_log.cmake")
endif()
# HiGHS's presolve alone (#287), on the LP the mipx tool's tests use.
if(TARGET mipx-presolve-bench-highs)
    add_test(NAME "Presolve bench (HiGHS): presolve_bench.lp"
        COMMAND mipx-presolve-bench-highs "${PROJECT_SOURCE_DIR}/tests/data/presolve_bench.lp"
            --repeats 2)
    set_tests_properties("Presolve bench (HiGHS): presolve_bench.lp" PROPERTIES
        PASS_REGULAR_EXPRESSION "\npresolve_bench,highs,reduced,")
endif()

# The C++ example of docs/quickref.md, with the output the page gives.
add_executable(mipx-docs-example ${PROJECT_SOURCE_DIR}/docs/examples/solve.cpp)
target_link_libraries(mipx-docs-example PRIVATE mipx)
mipx_set_compiler_flags(mipx-docs-example)
add_test(NAME "docs: C++ example" COMMAND mipx-docs-example)
set_tests_properties("docs: C++ example" PROPERTIES
    PASS_REGULAR_EXPRESSION "^33 at \\(3, 3\\)\n$"
)

# Fast correctness suite -- the default, and what the git hooks run.
catch_discover_tests(mipx-tests
    TEST_SPEC "~[benchmark]~[miplib]~[netlib]"
)

# Instance-driven solver tests, labelled so the hooks can skip them.
#
# These load real Netlib/MIPLIB instances and assert objectives under
# wall-clock limits, so they measure the machine and the build as much as the
# code: an unoptimized build alone is enough to fail them on timing. That makes
# them a poor per-commit gate. They still run on demand:
#
#   ctest --test-dir build -L solver-regression --output-on-failure
#
# They are a placeholder for a proper benchmark bed with recorded times; the
# intent is to fold them into the MIPLIB benchmark suite rather than keep them
# as pass/fail unit tests. See issue #213.
catch_discover_tests(mipx-tests
    TEST_SPEC "[benchmark],[miplib],[netlib]"
    TEST_PREFIX "solver-regression: "
    PROPERTIES LABELS "solver-regression"
)

# Instance gate (#208): every listed Netlib LP (per backend) and curated MIPLIB
# MIP is classified against its .solu reference and held to the expected class
# checked in under tests/perf/instance_gate/. A wrong answer always fails.
#
#   ctest --test-dir build -L instance-gate --output-on-failure
#
# Also labelled solver-regression, so the commit and push gates (which run
# -LE solver-regression) leave it out. Without downloaded instances the script
# exits 77, which ctest reports as skipped.
find_package(Python3 COMPONENTS Interpreter QUIET)

# The benchmark numbers in the README and docs/results.md, against the committed
# rows they are made from.
if(Python3_Interpreter_FOUND)
    add_test(NAME "docs: results match the committed rows"
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/docs/update_results.py" --check)
endif()

if(TARGET mipx-solve AND Python3_Interpreter_FOUND)
    foreach(suite lp mip)
        add_test(NAME "instance-gate: ${suite}"
            COMMAND Python3::Interpreter
                "${PROJECT_SOURCE_DIR}/tests/perf/run_instance_gate.py" ${suite}
                --binary "$<TARGET_FILE:mipx-solve>"
        )
        set_tests_properties("instance-gate: ${suite}" PROPERTIES
            LABELS "solver-regression;instance-gate"
            SKIP_RETURN_CODE 77
        )
    endforeach()

    # CPU barrier gate (#296): every Netlib LP (#330) and 15 later
    # column-generation masters with coupled rows (#358) on both backends,
    # against tests/perf/instance_gate/barrier{,_cg}_expected.csv. Minutes,
    # not seconds, so it has a label of its own and stays out of instance-gate:
    #
    #   ctest --test-dir build -L barrier-gate --output-on-failure
    foreach(gate IN ITEMS "netlib;barrier" "cg-masters;barrier-cg")
        list(GET gate 0 gate_name)
        list(GET gate 1 gate_suite)
        add_test(NAME "barrier-gate: ${gate_name}"
            COMMAND Python3::Interpreter
                "${PROJECT_SOURCE_DIR}/tests/perf/run_instance_gate.py" ${gate_suite}
                --binary "$<TARGET_FILE:mipx-solve>"
        )
        set_tests_properties("barrier-gate: ${gate_name}" PROPERTIES
            LABELS "solver-regression;barrier-gate"
            SKIP_RETURN_CODE 77
        )
    endforeach()
endif()
