# mipx-lpseq-replay-highs --dev-log (#773): HiGHS's developer log of every
# solve, each section opened by "# solve SEQ ARM", in solve order, and
# carrying the simplex's per-phase iteration line.
execute_process(
    COMMAND "${REPLAY}" "${SEQUENCE}" --arm simplex-warm --arm simplex-cold --dev-log "${DEV_LOG}"
    RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE replay_error)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "grid1 HiGHS replay with --dev-log failed (${result}): ${replay_error}")
endif()
file(READ "${DEV_LOG}" log)
string(REGEX MATCHALL "# solve [0-9]+ simplex-(warm|cold)\n" headers "${log}")
list(LENGTH headers count)
if(NOT count EQUAL 18)
    message(FATAL_ERROR "Expected a section for each arm of the nine solves, got ${count}")
endif()
# The sequence numbers its solves from 0. The warm arm's start-up banner
# comes before the first section.
list(GET headers 0 first)
if(NOT first STREQUAL "# solve 0 simplex-warm\n")
    message(FATAL_ERROR "The developer log's first section is not solve 0's: ${first}")
endif()
set(previous "")
foreach(header IN LISTS headers)
    if(header STREQUAL previous)
        message(FATAL_ERROR "Repeated section: ${header}")
    endif()
    set(previous "${header}")
endforeach()
# Every section carries HiGHS's own log, not only the header.
string(REGEX MATCH "# solve [0-9]+ simplex-(warm|cold)\n# solve " empty "${log}")
if(empty)
    message(FATAL_ERROR "A solve's section is empty: ${empty}")
endif()
string(REGEX MATCHALL "Simplex iterations: [^\n]*DuPh2" phases "${log}")
list(LENGTH phases phase_count)
if(phase_count EQUAL 0)
    message(FATAL_ERROR "No per-phase simplex iteration line in the developer log")
endif()
