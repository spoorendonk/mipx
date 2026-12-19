#!/usr/bin/env bash
# Profile-guided build of mipx-solve with GCC (#893): build instrumented, solve
# a training set, rebuild the same directory with the profile.
#
# Usage: tests/perf/pgo_build.sh BUILD_DIR [cmake args...]
#   tests/perf/pgo_build.sh build-pgo -DMIPX_USE_GPU=OFF
#
# The training set comes from tests/data/download_miplib.sh --small and
# tests/data/download_netlib.sh. MIPX_PGO_MIPLIB and MIPX_PGO_NETLIB name other
# directories that hold it. It has no instance of highs_panel.csv's panel, so
# the panel can measure the build. Extra compiler flags go in CXXFLAGS.
set -euo pipefail

MIPS=(blend2 dcmulti gen gt2 noswot p0201 ran13x13)
LPS=(25fv47 d2q06c pilot greenbea bnl2 80bau3b)

if [[ $# -lt 1 || "$1" == -* ]]; then
    echo "Usage: $0 BUILD_DIR [cmake args...]" >&2
    exit 2
fi
build_dir="$1"
shift

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
miplib="${MIPX_PGO_MIPLIB:-$repo/tests/data/miplib}"
netlib="${MIPX_PGO_NETLIB:-$repo/tests/data/netlib}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

models=()
for name in "${MIPS[@]}"; do models+=("$miplib/$name.mps.gz"); done
for name in "${LPS[@]}"; do models+=("$netlib/$name.mps.gz"); done
for model in "${models[@]}"; do
    if [[ ! -f "$model" ]]; then
        echo "Missing $model: run tests/data/download_miplib.sh --small and" \
            "tests/data/download_netlib.sh first." >&2
        exit 1
    fi
done

# Both steps use one build directory, as GCC finds an object's profile by the
# object's path. ccache stays out: it would have to know the profile's content.
build() {
    cmake -S "$repo" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DMIPX_BUILD_PYTHON=OFF \
        -DMIPX_BUILD_TESTS=OFF "$@" -DMIPX_USE_CCACHE=OFF \
        -DCMAKE_CXX_FLAGS="${CXXFLAGS:-} $profile_flags"
    cmake --build "$build_dir" -j "$jobs" --target mipx-solve
}

profile_flags="-fprofile-generate"
build "$@"
if ! grep -qs 'CMAKE_CXX_COMPILER_ID "GNU"' "$build_dir"/CMakeFiles/*/CMakeCXXCompiler.cmake; then
    echo "The recipe needs GCC: Clang keeps its profiles in another form." >&2
    exit 1
fi

# A profile of an earlier run would be added to.
find "$build_dir" -name '*.gcda' -delete

for model in "${models[@]}"; do
    log="$("$build_dir/mipx-solve" "$model" --threads 1 --node-limit 500 --time-limit 60)"
    echo "trained on $(basename "$model" .mps.gz):" \
        "$(grep -E '^(Status|Nodes|LP iterations|Iterations|Time):' <<<"$log" | paste -sd' ')"
done

# Partial training: code the training set never ran is optimized as without a
# profile, not for size. It is most of the barrier and PDLP.
profile_flags="-fprofile-use -fprofile-partial-training -Wno-missing-profile"
build "$@"
echo "Built $build_dir/mipx-solve with the profile."
