# The clang tools version check (#262, #769).
#
# clang-format and clang-tidy are 22.1.8 on every machine and in every repo of
# the group: clang-format's output, and clang-tidy's checks, change between
# versions, so a tool of another version reports violations in files nobody
# touched, or misses the ones it should find. The pins live in
# `.checking-tools`, one `name version` line per tool, which the git hooks read
# and hold both tools to. The hooks run only the pinned build in wcp's tools
# directory, `${XDG_DATA_HOME:-~/.local/share}/wcp/tools/<tool>/<version>/bin`,
# which plain uv installs (see CLAUDE.md, C++):
#
#     UV_TOOL_DIR=~/.local/share/wcp/tools/clang-format/22.1.8 \
#       UV_TOOL_BIN_DIR=~/.local/share/wcp/tools/clang-format/22.1.8/bin \
#       uv tool install 'clang-format==22.1.8.*'    # and the same for clang-tidy
#
# This check searches that directory first, then this checkout's `.venv/bin`
# (pyproject.toml's `dev` group, for editors), then PATH. At configure, a
# missing tool, or one of another major version than its pin's, is a warning,
# or an error with MIPX_REQUIRE_CLANG_TOOLS=ON, its default when the CI
# environment variable is set (and not `false` or `0`). The wheel build
# (scikit-build) lints nothing and skips the check.

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/.checking-tools" _mipx_checking_tools)

set(_mipx_require_default OFF)
if(DEFINED ENV{CI} AND NOT "$ENV{CI}" MATCHES "^(|0|false|FALSE|False)$")
    set(_mipx_require_default ON)
endif()
option(MIPX_REQUIRE_CLANG_TOOLS
       "Fail configuration when clang-format or clang-tidy is missing or of another major version"
       ${_mipx_require_default})

function(_mipx_clang_tools_complain msg)
    if(MIPX_REQUIRE_CLANG_TOOLS)
        message(FATAL_ERROR "clang tools: ${msg} (MIPX_REQUIRE_CLANG_TOOLS is ON)")
    else()
        message(WARNING "clang tools: ${msg}")
    endif()
endfunction()

# As the hooks: a relative XDG_DATA_HOME is ignored.
set(_mipx_data_home "$ENV{XDG_DATA_HOME}")
if(NOT _mipx_data_home MATCHES "^/")
    set(_mipx_data_home "$ENV{HOME}/.local/share")
endif()

foreach(_mipx_tool IN ITEMS clang-format clang-tidy)
    # The first line of .checking-tools that names the tool, as the hooks read it.
    set(_mipx_clang_pin "")
    foreach(_mipx_line IN LISTS _mipx_checking_tools)
        if(_mipx_line MATCHES "^[ \t]*${_mipx_tool}[ \t]+([0-9]+(\\.[0-9]+)*)")
            set(_mipx_clang_pin "${CMAKE_MATCH_1}")
            break()
        endif()
    endforeach()
    if(_mipx_clang_pin STREQUAL "")
        _mipx_clang_tools_complain(".checking-tools pins no version of ${_mipx_tool}")
        continue()
    endif()
    string(REGEX MATCH "^[0-9]+" _mipx_clang_major "${_mipx_clang_pin}")

    string(MAKE_C_IDENTIFIER "MIPX_${_mipx_tool}_EXE" _mipx_var)
    string(TOUPPER "${_mipx_var}" _mipx_var)
    # Not cached, so a tool installed after the first configure is found by the
    # next one; the pinned directory, then `.venv/bin`, alone first, so no
    # CMAKE_PREFIX_PATH outranks them. A -D of the variable skips the searches.
    find_program(${_mipx_var} NAMES ${_mipx_tool}
                 PATHS "${_mipx_data_home}/wcp/tools/${_mipx_tool}/${_mipx_clang_pin}/bin"
                       "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin"
                 NO_DEFAULT_PATH NO_CACHE)
    find_program(${_mipx_var} NAMES ${_mipx_tool} NO_CACHE)
    if(NOT ${_mipx_var})
        _mipx_clang_tools_complain(
            "${_mipx_tool} not found; CLAUDE.md (C++) names the command that installs ${_mipx_clang_pin}")
        continue()
    endif()
    execute_process(COMMAND "${${_mipx_var}}" --version
                    OUTPUT_VARIABLE _mipx_version_out ERROR_QUIET)
    string(REGEX MATCH "version ([0-9]+)\\.[0-9.]*" _mipx_version "${_mipx_version_out}")
    if(_mipx_version STREQUAL "")
        set(_mipx_version "of an unknown version")
    endif()
    if(NOT CMAKE_MATCH_1 STREQUAL _mipx_clang_major)
        _mipx_clang_tools_complain("${${_mipx_var}} is ${_mipx_tool} ${_mipx_version}, not \
${_mipx_clang_pin} as .checking-tools pins; CLAUDE.md (C++) names the command that installs it")
    else()
        message(STATUS "clang tools: ${_mipx_tool} ${_mipx_version} (${${_mipx_var}})")
    endif()
endforeach()
