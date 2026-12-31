cmake_minimum_required(VERSION 3.25)

# Default to Release for single-config generators. Several benchmark tests
# carry wall-clock limits (MIPLIB gen allows 20s against ~1.2s optimized), so
# an unoptimized build fails them on timing alone -- a confusing signal that
# looks like a solver regression. Multi-config generators pick per-build and
# are left alone. Set -DCMAKE_BUILD_TYPE=Debug explicitly for ASan/UBSan.
get_property(_mipx_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _mipx_multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
  message(STATUS "CMAKE_BUILD_TYPE not set; defaulting to Release")
endif()

# Compiler cache. The pre-push gate does `rm -rf build` and a full rebuild on
# every push, which is exactly the case a compile cache is for: measured here,
# a wiped build directory goes from ~52s to ~2s once the cache is warm.
# Opportunistic -- no-op when neither tool is installed, and never overrides a
# launcher the caller set.
option(MIPX_USE_CCACHE "Use ccache/sccache as a compiler launcher when available" ON)
if(MIPX_USE_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(MIPX_COMPILER_CACHE NAMES ccache sccache)
    if(MIPX_COMPILER_CACHE)
        set(CMAKE_C_COMPILER_LAUNCHER "${MIPX_COMPILER_CACHE}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${MIPX_COMPILER_CACHE}")
        message(STATUS "Compiler cache: ${MIPX_COMPILER_CACHE}")
    endif()
endif()

project(mipx VERSION 0.1.0 LANGUAGES CXX)

find_package(CUDAToolkit QUIET)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/CompilerFlags.cmake)
if(NOT SKBUILD)
    include(cmake/ClangTools.cmake)
endif()
include(FetchContent)

# --- Dependencies ---

find_package(ZLIB REQUIRED)

find_package(BZip2 QUIET)
option(MIPX_USE_BZIP2 "Enable bzip2 decompression for .mps.bz2 files" ${BZIP2_FOUND})

find_package(TBB QUIET)
option(MIPX_USE_TBB "Enable TBB for parallel tree search" ${TBB_FOUND})

# BLAS for the dense blocks of the barrier's supernodal Cholesky (#290),
# OpenBLAS preferred, loaded at run time (src/CMakeLists.txt). On macOS the
# system's Accelerate is the next choice (#806). Optional: without any, those
# blocks run on mipx's own loops.
if(NOT DEFINED BLA_VENDOR)
    set(BLA_VENDOR OpenBLAS)
    find_package(BLAS QUIET)
    unset(BLA_VENDOR)
endif()
if(NOT BLAS_FOUND)
    find_package(BLAS QUIET)
endif()
option(MIPX_USE_BLAS "Use BLAS for the barrier's supernodal Cholesky" ${BLAS_FOUND})
# The shared library to dlopen; empty without one. Its resolved file is the
# fallback: the found path is often a -dev package's symlink, absent on a
# host with the runtime package only, while the symlink itself follows a
# library upgrade, so it is tried first.
set(MIPX_BLAS_SHARED_LIBRARY "")
set(MIPX_BLAS_SHARED_LIBRARY_REAL "")
if(MIPX_USE_BLAS)
    foreach(_lib IN LISTS BLAS_LIBRARIES)
        if(_lib MATCHES "\\.(so|dylib)(\\.[0-9]+)*$" AND EXISTS "${_lib}")
            set(MIPX_BLAS_SHARED_LIBRARY "${_lib}")
            file(REAL_PATH "${_lib}" MIPX_BLAS_SHARED_LIBRARY_REAL)
            break()
        endif()
    endforeach()
    # CMake finds Accelerate as a .framework directory or a .tbd stub. The
    # library itself is in dyld's shared cache, not on disk, so there is no
    # file to test for; dlopen resolves this path.
    if(NOT MIPX_BLAS_SHARED_LIBRARY AND CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set(MIPX_BLAS_SHARED_LIBRARY
            "/System/Library/Frameworks/Accelerate.framework/Accelerate")
        set(MIPX_BLAS_SHARED_LIBRARY_REAL "${MIPX_BLAS_SHARED_LIBRARY}")
    endif()
    if(MIPX_BLAS_SHARED_LIBRARY)
        message(STATUS "mipx: barrier BLAS loaded at run time from ${MIPX_BLAS_SHARED_LIBRARY}")
    else()
        message(STATUS "mipx: no shared BLAS library in BLAS_LIBRARIES; own loops")
    endif()
endif()
set(_mipx_use_gpu_default ${CUDAToolkit_FOUND})
if(DEFINED MIPX_USE_CUDA AND NOT DEFINED MIPX_USE_GPU)
    set(_mipx_use_gpu_default "${MIPX_USE_CUDA}")
endif()
option(MIPX_USE_GPU "Enable GPU acceleration" ${_mipx_use_gpu_default})
if(DEFINED MIPX_USE_CUDA)
    message(WARNING "MIPX_USE_CUDA is deprecated; use MIPX_USE_GPU instead.")
    if(NOT "${MIPX_USE_GPU}" STREQUAL "${MIPX_USE_CUDA}")
        message(FATAL_ERROR
                "MIPX_USE_GPU (${MIPX_USE_GPU}) and deprecated MIPX_USE_CUDA "
                "(${MIPX_USE_CUDA}) disagree")
    endif()
endif()
# The GPU feasibility jump on an Apple GPU (#1104). Off by default, and no solve calls
# it. Metal compiles the kernel at run time, so the command line tools suffice.
option(MIPX_USE_METAL "Build the GPU feasibility jump for Apple GPUs" OFF)
if(MIPX_USE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "MIPX_USE_METAL=ON needs macOS.")
    endif()
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 23)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()
option(MIPX_ENABLE_LP_LIGHT_HEURISTICS
       "Enable LP-light heuristic adapter and optional LP-assisted pre-root arms"
       ON)
option(MIPX_STRICT_WARNINGS
       "Treat warnings as errors for project targets"
       ON)
option(MIPX_BUILD_CLI "Build mipx CLI executable" ON)
option(MIPX_BUILD_TESTS "Build and run C++ test suite" ON)
# Build the Python bindings by default when a suitable Python development
# environment is present; fall back to OFF on C++-only systems. Matches the
# auto-detect convention used for TBB/GPU/BZip2 above.
find_package(Python 3.12 QUIET COMPONENTS Interpreter Development.Module)
option(MIPX_BUILD_PYTHON "Build Python nanobind extension module" ${Python_FOUND})

set(MIPX_CUDA_BACKEND_ENABLED OFF)
set(MIPX_HAS_CUDSS OFF)
if(MIPX_USE_GPU)
    if(CUDAToolkit_FOUND)
        # nvcc's own default architecture (75 for CUDA 13) may be one the
        # driver cannot JIT for the GPU at hand, and then no kernel runs at
        # all (#192). Build for the GPUs found here, or for every major
        # architecture when nvidia-smi finds none.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
            execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                            RESULT_VARIABLE _mipx_smi_result
                            OUTPUT_VARIABLE _mipx_gpu_caps
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_QUIET)
            if(_mipx_smi_result EQUAL 0 AND _mipx_gpu_caps)
                set(_mipx_cuda_archs native)
            else()
                set(_mipx_cuda_archs all-major)
            endif()
            set(CMAKE_CUDA_ARCHITECTURES ${_mipx_cuda_archs} CACHE STRING
                "CUDA architectures (default: native with a GPU, else all-major)")
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(MIPX_CUDA_BACKEND_ENABLED ON)

        find_library(CUDSS_LIBRARY
                     NAMES cudss
                     HINTS
                         /usr/lib/x86_64-linux-gnu
                         /lib/x86_64-linux-gnu
                         ${CUDAToolkit_LIBRARY_DIR}
                         ${CUDAToolkit_LIBRARY_ROOT}
                     PATH_SUFFIXES lib lib64)
        find_path(CUDSS_INCLUDE_DIR
                  NAMES cudss.h
                  HINTS
                      /usr/include
                      /usr/local/include
                      ${CUDAToolkit_INCLUDE_DIRS})
        if(CUDSS_LIBRARY AND CUDSS_INCLUDE_DIR)
            set(MIPX_HAS_CUDSS ON)
            message(STATUS "Found cuDSS: ${CUDSS_LIBRARY}")
        else()
            message(WARNING
                    "MIPX_USE_GPU=ON but cuDSS was not found; GPU barrier backends will be disabled.")
        endif()
    else()
        message(WARNING
                "MIPX_USE_GPU=ON but CUDAToolkit was not found; building CPU-only.")
    endif()
endif()

# SIMD codegen policy:
# - default is native for maximum local performance
# - avx2/off remain available for standardized distribution builds
# - neon turns on the NEON kernels on aarch64, where native leaves them off (#933)
set(MIPX_SIMD_ISA "native" CACHE STRING
    "SIMD code generation target (off, avx2, neon, native)")
set_property(CACHE MIPX_SIMD_ISA PROPERTY STRINGS off avx2 neon native)
option(MIPX_SIMD_REQUIRE_SUPPORTED
       "Fail configure if requested SIMD ISA flags are not supported"
       OFF)
option(MIPX_FP_CONTRACT_OFF
       "Disable CPU C++ FP contraction, use scalar dense LU and dual AXPY, and break tableau cut ties (GCC and Clang)"
       OFF)
option(MIPX_RELEASE_LTO
       "Enable link-time optimization and -fno-math-errno for CPU Release builds"
       OFF)

if(MIPX_RELEASE_LTO)
    if(MIPX_CUDA_BACKEND_ENABLED)
        message(FATAL_ERROR "MIPX_RELEASE_LTO requires a CPU-only build. Set MIPX_USE_GPU=OFF.")
    endif()
    mipx_check_cxx_flag("-fno-math-errno" mipx_has_no_math_errno)
    if(NOT mipx_has_no_math_errno)
        message(FATAL_ERROR "MIPX_RELEASE_LTO requires compiler support for -fno-math-errno.")
    endif()
    include(CheckIPOSupported)
    check_ipo_supported(LANGUAGES CXX)
endif()

# --- Library ---

add_subdirectory(src)

# --- CLI executable ---

if(MIPX_BUILD_CLI)
    # The table of the options, for mipx-solve and for its test.
    add_library(mipx-cli-options STATIC src/cli/help.cpp src/cli/option.cpp src/cli/options.cpp)
    target_include_directories(mipx-cli-options PUBLIC ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(mipx-cli-options PUBLIC mipx)
    mipx_set_compiler_flags(mipx-cli-options)

    add_executable(mipx-solve src/cli/main.cpp src/cli/solve_lp.cpp src/cli/solve_mip.cpp
        src/cli/write_solution.cpp)
    set_source_files_properties(src/cli/main.cpp src/cli/solve_lp.cpp PROPERTIES
        COMPILE_DEFINITIONS "MIPX_VERSION=\"${PROJECT_VERSION}\"")
    target_link_libraries(mipx-solve PRIVATE mipx-cli-options)
    mipx_set_compiler_flags(mipx-solve)

    # Replays LP sequences in the "lpseq 1" format (#267).
    add_executable(mipx-lpseq-replay tests/perf/lpseq_replay.cpp)
    target_link_libraries(mipx-lpseq-replay PRIVATE mipx)
    mipx_set_compiler_flags(mipx-lpseq-replay)

    # Presolve alone, without the solve, per reduction (#287).
    add_executable(mipx-presolve-bench tests/perf/presolve_bench.cpp)
    target_link_libraries(mipx-presolve-bench PRIVATE mipx)
    mipx_set_compiler_flags(mipx-presolve-bench)

    # The GPU feasibility jump against the CPU's on one presolved model (#1104).
    add_executable(mipx-gpu-jump-bench EXCLUDE_FROM_ALL tests/perf/gpu_jump_bench.cpp)
    target_link_libraries(mipx-gpu-jump-bench PRIVATE mipx)
    target_include_directories(mipx-gpu-jump-bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
    mipx_set_compiler_flags(mipx-gpu-jump-bench)

    # Better points than a given one, by the GPU search and by the CPU's (#1105).
    add_executable(mipx-gpu-improve-bench EXCLUDE_FROM_ALL tests/perf/gpu_improve_bench.cpp)
    target_link_libraries(mipx-gpu-improve-bench PRIVATE mipx)
    target_include_directories(mipx-gpu-improve-bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
    mipx_set_compiler_flags(mipx-gpu-improve-bench)

    # The basis factorization alone, per stage, on a fixed basis (#556).
    add_executable(mipx-lu-bench tests/perf/lu_bench.cpp)
    target_link_libraries(mipx-lu-bench PRIVATE mipx)
    mipx_set_compiler_flags(mipx-lu-bench)

    # The dual's own LU solves, recorded and replayed alone (#842).
    add_executable(mipx-lu-replay tests/perf/lu_replay.cpp)
    target_link_libraries(mipx-lu-replay PRIVATE mipx)
    mipx_set_compiler_flags(mipx-lu-replay)

    # AMD against nested dissection: fill of the barrier's systems (#633).
    add_executable(mipx-ordering-bench EXCLUDE_FROM_ALL tests/perf/ordering_bench.cpp)
    target_link_libraries(mipx-ordering-bench PRIVATE mipx)
    target_include_directories(mipx-ordering-bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
    mipx_set_compiler_flags(mipx-ordering-bench)

    # Cost and bound edits on a kept barrier and PDLP solver, timed against
    # the solve (#442).
    add_executable(mipx-lp-edit-bench EXCLUDE_FROM_ALL tests/perf/lp_edit_bench.cpp)
    target_link_libraries(mipx-lp-edit-bench PRIVATE mipx)
    mipx_set_compiler_flags(mipx-lp-edit-bench)

    # Dual simplex iterations from a start basis built from approximate
    # duals, against a cold solve (#618).
    add_executable(mipx-dual-start-bench EXCLUDE_FROM_ALL tests/perf/dual_start_bench.cpp)
    target_link_libraries(mipx-dual-start-bench PRIVATE mipx)
    target_include_directories(mipx-dual-start-bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
    mipx_set_compiler_flags(mipx-dual-start-bench)

    # Families of same-structure LPs through BasisStore, against cold (#648).
    add_executable(mipx-basis-store-bench EXCLUDE_FROM_ALL tests/perf/basis_store_bench.cpp)
    target_link_libraries(mipx-basis-store-bench PRIVATE mipx)
    mipx_set_compiler_flags(mipx-basis-store-bench)

    add_executable(mipx-root-heuristic-deadline-bench EXCLUDE_FROM_ALL
                   tests/perf/root_heuristic_deadline_bench.cpp)
    target_link_libraries(mipx-root-heuristic-deadline-bench PRIVATE mipx)
    mipx_set_compiler_flags(mipx-root-heuristic-deadline-bench)
endif()

# --- Bench-only HiGHS comparator (#268) ---
#
# mipx-lpseq-replay-highs replays the same LP sequences on HiGHS through its
# API (warm as well as cold), for comparison benches. Opt-in and OFF by
# default; the mipx library never links HiGHS (AGENTS.md, "No external
# solver dependencies": bench targets only). HiGHS is the v1.16.1 release
# archive, pinned by hash, built static with HiPO (needs a BLAS, e.g.
# libopenblas-dev).
option(MIPX_BENCH_HIGHS
       "Fetch HiGHS v1.16.1 for the LP sequence, presolve and LU benches (bench only)"
       OFF)
if(MIPX_BENCH_HIGHS)
    function(mipx_fetch_highs)
        # HiGHS's own build options, scoped to this function.
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_TESTING OFF)
        set(BUILD_EXAMPLES OFF)
        set(BUILD_CXX_EXE OFF)
        set(FAST_BUILD ON)
        set(HIPO ON)
        # HiPO's extras statically in libhighs: as a shared extras library
        # they can go unresolved at run time, and HiGHS then falls back to
        # dual simplex while still reporting "hipo".
        set(BUILD_SHARED_EXTRAS_LIB OFF)
        FetchContent_Declare(highs
            URL https://github.com/ERGO-Code/HiGHS/archive/refs/tags/v1.16.1.tar.gz
            URL_HASH SHA256=91c2c1ff3e062590f37fbc3e8f37d4107bae6e663fab63e1093bb3d209266a3b
            DOWNLOAD_EXTRACT_TIMESTAMP FALSE
            # Its headers as system ones for consumers, outside mipx's
            # warnings.
            SYSTEM)
        FetchContent_MakeAvailable(highs)
    endfunction()
    mipx_fetch_highs()
    add_executable(mipx-lpseq-replay-highs tests/perf/lpseq_replay_highs.cpp)
    target_link_libraries(mipx-lpseq-replay-highs PRIVATE highs::highs)
    # mipx's warnings and sanitizers on this file and the shared parser.
    mipx_set_compiler_flags(mipx-lpseq-replay-highs)

    # HiGHS's presolve alone, beside mipx-presolve-bench (#287). It reads the
    # model with mipx's reader, so it links mipx as well; HiGHS stays out of
    # the mipx library.
    add_executable(mipx-presolve-bench-highs tests/perf/presolve_bench_highs.cpp)
    target_link_libraries(mipx-presolve-bench-highs PRIVATE mipx highs::highs)
    mipx_set_compiler_flags(mipx-presolve-bench-highs)

    if(TARGET mipx-presolve-bench)
        # Keep HiGHS and its startup dependencies out of the regular bench.
        add_executable(mipx-presolve-check-highs tests/perf/presolve_bench.cpp)
        target_compile_definitions(mipx-presolve-check-highs PRIVATE MIPX_PRESOLVE_BENCH_USE_HIGHS)
        target_link_libraries(mipx-presolve-check-highs PRIVATE mipx highs::highs)
        mipx_set_compiler_flags(mipx-presolve-check-highs)
    endif()

    if(TARGET mipx-lu-bench)
        # The same bench, with HiGHS's HFactor::build on the same basis (#556).
        add_executable(mipx-lu-bench-highs tests/perf/lu_bench.cpp)
        target_compile_definitions(mipx-lu-bench-highs PRIVATE MIPX_LU_BENCH_USE_HIGHS)
        target_link_libraries(mipx-lu-bench-highs PRIVATE mipx highs::highs)
        mipx_set_compiler_flags(mipx-lu-bench-highs)
    endif()

    if(TARGET mipx-lu-replay)
        # The same solves through HiGHS's HFactor as well (#842).
        add_executable(mipx-lu-replay-highs tests/perf/lu_replay.cpp)
        target_compile_definitions(mipx-lu-replay-highs PRIVATE MIPX_LU_REPLAY_USE_HIGHS)
        target_link_libraries(mipx-lu-replay-highs PRIVATE mipx highs::highs)
        mipx_set_compiler_flags(mipx-lu-replay-highs)
    endif()
endif()

# --- Python extension ---

if(MIPX_BUILD_PYTHON)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    FetchContent_Declare(
        nanobind
        GIT_REPOSITORY https://github.com/wjakob/nanobind.git
        GIT_TAG        v2.4.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nanobind)
    add_subdirectory(python)
endif()

# --- Tests ---

if(MIPX_BUILD_TESTS)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.7.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(Catch2)

    include(${Catch2_SOURCE_DIR}/extras/Catch.cmake)

    enable_testing()
    add_subdirectory(tests)

    # pytest, not ctest, builds the docs site (python/tests/test_docs.py).
    # The environment's MIPX_DOXYGEN names the binary where it is not on PATH.
    find_program(doxygen_path doxygen NO_CACHE)
    if(NOT doxygen_path AND NOT EXISTS "$ENV{MIPX_DOXYGEN}")
        message(WARNING "No doxygen found: pytest skips the docs site's tests. "
                        "Install the package doxygen to run them.")
    endif()
endif()
