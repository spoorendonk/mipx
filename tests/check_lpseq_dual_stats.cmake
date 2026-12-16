# --no-primal-devex: the pivot and perturbation counts checked below were
# written against the primal phase's non-Devex pricing, and
# --no-warm-box-phase1 --no-warm-exact-dse-init against a warm start that
# goes straight to the main pass (the defaults before #774).
execute_process(
    COMMAND "${REPLAY}" "${SEQUENCE}" --arm dual-warm --arm dual-cold --arm barrier
        --no-primal-devex --primal-bound-perturbation --no-warm-box-phase1
        --no-warm-exact-dse-init --dual-stats-csv "${STATS}" --refactor-csv "${REFACTOR}"
    RESULT_VARIABLE result OUTPUT_VARIABLE replay_output ERROR_VARIABLE replay_error)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "grid1 replay failed (${result}): ${replay_error}")
endif()
if(NOT replay_output MATCHES "^seq,arm,status,objective,recorded,rel_err,iterations,seconds,reloaded\n")
    message(FATAL_ERROR "The main replay CSV header changed")
endif()

file(STRINGS "${STATS}" rows)
list(POP_FRONT rows header)
if(NOT header STREQUAL "seq,arm,added_columns,dual_pivots,primal_pivots,primal_degenerate_pivots,primal_bound_perturbation_activations,box_phase1_iterations")
    message(FATAL_ERROR "Unexpected dual stats CSV header")
endif()
list(LENGTH rows count)
if(NOT count EQUAL 18)
    message(FATAL_ERROR "Expected two dual rows for each of the nine solves, got ${count}")
endif()
foreach(row IN LISTS rows)
    if(NOT row MATCHES "^[0-9]+,dual-(warm|cold),[0-9]+,[0-9]+,[0-9]+,[0-9]+,[0-9]+,[0-9]+$")
        message(FATAL_ERROR "Unexpected dual stats row: ${row}")
    endif()
endforeach()

# Solve 3 adds 21 columns and exercises primal bound perturbation.
# Solve 4 adds 7 more. Both arms see the new columns and the count resets.
# Warm, --no-warm-box-phase1 runs no box dual phase 1.
string(JOIN "\n" data ${rows})
if(NOT data MATCHES "\n3,dual-warm,21,[0-9]+,[1-9][0-9]*,[0-9]+,[1-9][0-9]*,0\n"
   OR NOT data MATCHES "\n3,dual-cold,21,"
   OR NOT data MATCHES "\n4,dual-warm,7,"
   OR NOT data MATCHES "\n4,dual-cold,7,")
    message(FATAL_ERROR "Missing grid1 added columns, primal pivots, or perturbation activation")
endif()

# --refactor-csv (#517): one row per solve and dual arm. Every solve
# factorizes its start basis; dual-cold starts each from a crash basis,
# dual-warm only the first.
file(STRINGS "${REFACTOR}" rows)
list(POP_FRONT rows header)
if(NOT header STREQUAL "seq,arm,iterations,cold_start,start,update_limit,update_cost,update_work,growth,ft_unstable,pivot_rejected,pivot_mismatch,empty_ratio_test,no_bfrt_group,ray_guard,singular_recovery,degenerate_stall,bfrt_high_flip,stall_restart,cold_restore,unscaled_cleanup,edits")
    message(FATAL_ERROR "Unexpected refactor CSV header")
endif()
list(LENGTH rows count)
if(NOT count EQUAL 18)
    message(FATAL_ERROR "Expected two refactor rows for each of the nine solves, got ${count}")
endif()
foreach(row IN LISTS rows)
    if(NOT row MATCHES "^[0-9]+,dual-(warm|cold),[0-9]+,[01],[1-9][0-9]*(,[0-9]+)+$")
        message(FATAL_ERROR "Unexpected refactor row: ${row}")
    endif()
    if(row MATCHES "^[0-9]+,dual-cold,[0-9]+,0,")
        message(FATAL_ERROR "A dual-cold solve did not start cold: ${row}")
    endif()
endforeach()
string(JOIN "\n" data ${rows})
if(NOT data MATCHES "\n2,dual-warm,[0-9]+,0,")
    message(FATAL_ERROR "The dual-warm solve of seq 2 did not start warm")
endif()

# The warm box dual phase 1 (#664), on by default since #774: the warm
# re-solve after solve 3's columns runs it first, and every solve still
# matches.
execute_process(
    COMMAND "${REPLAY}" "${SEQUENCE}" --arm dual-warm --dual-stats-csv "${STATS}"
    RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE replay_error)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "grid1 replay with the default options failed (${result}): ${replay_error}")
endif()
file(STRINGS "${STATS}" rows)
string(JOIN "\n" data ${rows})
if(NOT data MATCHES "\n3,dual-warm,21,[0-9]+,[0-9]+,[0-9]+,[0-9]+,[1-9][0-9]*\n")
    message(FATAL_ERROR "The default warm box phase 1 ran no box pass on grid1's solve 3")
endif()

# --path-csv (#773): one row per solve and dual arm, its pivots summing to
# the solve's iterations. dual-cold starts every solve cold and on DSE;
# dual-warm starts seq 2 warm.
execute_process(
    COMMAND "${REPLAY}" "${SEQUENCE}" --arm dual-warm --arm dual-cold --path-csv "${PATH_CSV}"
    RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE replay_error)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "grid1 replay with --path-csv failed (${result}): ${replay_error}")
endif()
file(STRINGS "${PATH_CSV}" rows)
list(POP_FRONT rows header)
if(NOT header STREQUAL "seq,arm,iterations,added_columns,cold_start,devex_at_entry,dual_pivots,primal_pivots,retry_iterations,box_phase1_iterations,dual_degenerate_pivots,primal_degenerate_pivots,cost_perturbed,cost_shifted_columns,stall_cost_perturbations,cost_perturbation_removals,first_cost_perturbation_removal,cleanup_phases,final_dual_pricings,first_final_dual_pricing,bound_flips,dse_fallbacks,first_fallback_iteration,devex_stall_switches,dse_solve_restarts,reach_only_cleanup,cold_fallback,fallback_warm_iterations")
    message(FATAL_ERROR "Unexpected path CSV header")
endif()
list(LENGTH rows count)
if(NOT count EQUAL 18)
    message(FATAL_ERROR "Expected two path rows for each of the nine solves, got ${count}")
endif()
foreach(row IN LISTS rows)
    if(NOT row MATCHES "^[0-9]+,dual-(warm|cold),[0-9]+,[0-9]+,[01],[01],[0-9]+,[0-9]+,[0-9]+,[0-9]+,[0-9]+,[0-9]+,[01],[0-9]+,[0-9]+,[0-9]+,-?[0-9]+,[0-9]+,[0-9]+,-?[0-9]+,[0-9]+,[0-9]+,-?[0-9]+,[0-9]+,[01],[01],[01],[0-9]+$")
        message(FATAL_ERROR "Unexpected path row: ${row}")
    endif()
    string(REPLACE "," ";" fields "${row}")
    list(GET fields 2 iterations)
    list(GET fields 6 dual_pivots)
    list(GET fields 7 primal_pivots)
    list(GET fields 8 retries)
    math(EXPR pivots "${dual_pivots} + ${primal_pivots} + ${retries}")
    if(NOT pivots EQUAL iterations)
        message(FATAL_ERROR "Path row pivots do not sum to its iterations: ${row}")
    endif()
    # #804: a cold retry starts cold and comes after at most the solve's
    # iterations; without one there are none before it.
    list(GET fields 4 cold_start)
    list(GET fields 26 cold_fallback)
    list(GET fields 27 fallback_warm)
    if((cold_fallback EQUAL 1 AND NOT cold_start EQUAL 1)
       OR (cold_fallback EQUAL 0 AND NOT fallback_warm EQUAL 0)
       OR fallback_warm GREATER iterations)
        message(FATAL_ERROR "Inconsistent cold fallback columns: ${row}")
    endif()
    if(row MATCHES "^[0-9]+,dual-cold," AND NOT row MATCHES ",0,0,0$")
        message(FATAL_ERROR "A dual-cold solve reports a warm verdict's fallback: ${row}")
    endif()
    if(row MATCHES "^[0-9]+,dual-cold,[0-9]+,[0-9]+,0," OR row MATCHES "^[0-9]+,dual-cold,[0-9]+,[0-9]+,[01],1,")
        message(FATAL_ERROR "A dual-cold solve did not start cold on DSE: ${row}")
    endif()
endforeach()
string(JOIN "\n" data ${rows})
if(NOT data MATCHES "\n2,dual-warm,[0-9]+,[0-9]+,0,"
   OR NOT data MATCHES "\n3,dual-warm,[0-9]+,21,"
   OR NOT data MATCHES "\n4,dual-cold,[0-9]+,7,")
    message(FATAL_ERROR "Missing grid1 warm start or added columns in the path CSV")
endif()

file(READ "${STATS}" saved_stats)
execute_process(
    COMMAND "${REPLAY}" "${SEQUENCE}" --csv "${STATS}" --dual-stats-csv "${STATS}"
    RESULT_VARIABLE result ERROR_VARIABLE replay_error)
if(NOT result STREQUAL "2" OR NOT replay_error MATCHES "must name different files")
    message(FATAL_ERROR "The replay must reject a shared output destination")
endif()
file(READ "${STATS}" retained_stats)
if(NOT retained_stats STREQUAL saved_stats)
    message(FATAL_ERROR "The rejected replay modified the existing CSV")
endif()

# The same check covers every pair of output files.
foreach(pair "--dual-stats-csv;--refactor-csv" "--refactor-csv;--edit-csv" "--work-csv;--path-csv")
    list(GET pair 0 first)
    list(GET pair 1 second)
    execute_process(
        COMMAND "${REPLAY}" "${SEQUENCE}" ${first} "${REFACTOR}" ${second} "${REFACTOR}"
        RESULT_VARIABLE result ERROR_VARIABLE replay_error)
    if(NOT result STREQUAL "2" OR NOT replay_error MATCHES "must name different files")
        message(FATAL_ERROR "The replay must reject ${first} and ${second} on one file")
    endif()
endforeach()
