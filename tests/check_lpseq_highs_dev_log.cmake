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
# grid1 numbers its nine solves 0 to 8; each solve runs the arms in the
# order given. The warm arm's start-up banner comes before the first section.
string(REGEX MATCHALL "# solve [0-9]+ simplex-(warm|cold)\n" headers "${log}")
set(expected "")
foreach(seq RANGE 0 8)
    list(APPEND expected "# solve ${seq} simplex-warm\n" "# solve ${seq} simplex-cold\n")
endforeach()
if(NOT headers STREQUAL expected)
    message(FATAL_ERROR "The developer log's sections are not each arm of solves 0 to 8 in order: ${headers}")
endif()
# Every section carries HiGHS's own log, not only the header.
string(REGEX MATCH "# solve [0-9]+ simplex-(warm|cold)\n(# solve |$)" empty "${log}")
if(empty)
    message(FATAL_ERROR "A solve's section is empty: ${empty}")
endif()
string(REGEX MATCHALL "Simplex iterations: [^\n]*DuPh2" phases "${log}")
list(LENGTH phases phase_count)
if(phase_count EQUAL 0)
    message(FATAL_ERROR "No per-phase simplex iteration line in the developer log")
endif()
