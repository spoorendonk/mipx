# Building, testing and the clang tools

How the build is configured, how the tests are organised, which tests run
outside the gate, and how the pinned clang tools are installed. Read it before
you change the build, a dependency or a test, when a build or a test fails for
no clear reason, and when a commit fails for want of clang-format.

## The CMake build

- CMake options and their defaults are in `CMakeLists.txt` and `cmake/`; TBB
  (parallel tree search), CUDA, BLAS, bzip2 and Python 3.12 are auto-detected.
- `MIPX_FP_CONTRACT_OFF=ON` turns FP contraction off and compiles in the
  Gomory tie-break regression test; benchmark and baseline builds stay on the
  default until the timing comparison of #524.
- Keep the build Release (the default when unset): instance tests carry
  wall-clock limits, so an unoptimized build fails them on timing, which reads
  like a solver regression. If C++ tests get slower, check `CMAKE_BUILD_TYPE`
  in `build/CMakeCache.txt` first. Debug turns on ASan and UBSan.
- The gate's `clean` block keeps `build/_deps` (Catch2, nanobind). Use
  `rm -rf build` after a dependency pin changes and after switching generators
  (`export CMAKE_GENERATOR=Ninja` is optional): a kept `_deps/*-subbuild` of
  another generator fails with `CMake step for nanobind failed`.
- The gate builds from scratch in a new worktree under
  `${XDG_CACHE_HOME:-~/.cache}/local-ci`. ccache, used when installed, hits
  there only with `base_dir` in its config set to a directory above both
  checkouts, e.g. `$HOME`.
- A gate host needs `uv`, and `doxygen` for the docs site's tests: without
  `doxygen` they are skipped with a warning.
- `CMAKE_CUDA_ARCHITECTURES` is cached at the first configure. If PDLP skips
  the GPU and the `[gpu]` tests skip, reconfigure with
  `cmake -U CMAKE_CUDA_ARCHITECTURES -B build` (#192).
- A static library built with `MIPX_RELEASE_LTO=ON` holds the compiler's
  intermediate code: link it with the same compiler, and with Clang on Linux
  add `-fuse-ld=lld`.
- On macOS the barrier's BLAS is Accelerate unless CMake finds an OpenBLAS.
  `--threads 1` holds Accelerate to one thread from macOS 15 on; with more it
  picks the number itself, up to `VECLIB_MAXIMUM_THREADS`. For a Homebrew
  OpenBLAS, configure a fresh build directory with
  `-DCMAKE_PREFIX_PATH="$(brew --prefix openblas)"`.
- `MIPX_USE_METAL=ON` (macOS 15 or later, off by default) builds the GPU feasibility jump for
  Apple GPUs (#1104). It needs the command line tools only: CMake puts the text of
  `src/gpu/layer.h` and the kernel into the library, and Metal compiles it at run
  time. The rules a kernel keeps to, so that Metal, CUDA and the CPU take the same
  source, are at the top of `layer.h`. The default build runs the same kernel as a
  plain CPU loop, in `test_gpu_jump.cpp`; with Metal on, that test also asks the GPU
  for the same bits. No gate builds with Metal, so run it by hand after a change to
  the kernel. No solve calls the jump.
- Dependencies come through FetchContent.
- A new source file goes in the list in `src/CMakeLists.txt`, a new test in
  `tests/CMakeLists.txt`. CUDA code sits beside the CPU code (`.cu`, `.cuh`).

## C++ tests

C++ tests are Catch2, in one binary. A new test file is
`tests/test_<module>.cpp`, with descriptive test names.

```bash
ctest --test-dir build -R "test_name_regex" --output-on-failure  # one test
./build/tests/mipx-tests "test name or tag"  # or by Catch2 name or tag
```

- The gates run correctness tests only. Do not add wall-clock assertions to
  the default suite: timing belongs in a benchmark with recorded baselines
  (#213).
- Checkout paths go in `tests/test_paths.cpp` and nowhere else: an absolute
  path in a target-wide definition makes every file miss ccache in the gate's
  worktree, whose path is new each push (#217).

## Instance tests, outside the gate

```bash
./tests/data/download_netlib.sh  # full Netlib LP set
./tests/data/download_miplib.sh --small  # curated subset; without --small, all of MIPLIB 2017
./tests/data/download_commalab.sh  # archives for the barrier gate's masters
ctest --test-dir build -L solver-regression --output-on-failure  # every instance test
ctest --test-dir build -L instance-gate --output-on-failure  # results against .solu
ctest --test-dir build -L barrier-gate --output-on-failure  # Netlib, about six minutes on one thread, and the CommaLAB masters
```

Tests tagged `[benchmark]`, `[miplib]` or `[netlib]` solve downloaded
instances under wall-clock limits and carry the ctest label
`solver-regression`, which the gate leaves out.

The instance gate and the barrier gate (`tests/perf/README.md`) carry
`solver-regression` too; a wrong answer always fails them. Instances are not
in git: without them a test skips and a gate reports `Skipped`, not a pass
(`-V` names what it did not run).

A benchmark writes where its `--out`, `--output` or `--out-dir` says. The
committed results are the baselines in `tests/perf/baselines/` and the
expected lists in `tests/perf/instance_gate/`.

## clang-format and clang-tidy

Both are **22.1.8**, pinned in `.checking-tools`. The hooks run only the
pinned build in wcp's tools directory, never `.venv/bin` or PATH, so every
host that commits or gates needs both there; a commit fails without
clang-format. Install them with plain uv, once per host:

```sh
# The hooks ignore a relative XDG_DATA_HOME, so this does too.
case "${XDG_DATA_HOME:-}" in /*) b=$XDG_DATA_HOME ;; *) b=$HOME/.local/share ;; esac
for t in clang-format clang-tidy; do
  d="$b/wcp/tools/$t/22.1.8"
  UV_TOOL_DIR="$d" UV_TOOL_BIN_DIR="$d/bin" uv tool install "$t==22.1.8.*"
done
```

Bump the pin in `.checking-tools` and `pyproject.toml`'s `dev` group together.

No gate runs clang-tidy (mipx registers no `clang_tidy:` tests): its findings
are advice.
