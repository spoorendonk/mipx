# mipx

A branch-and-cut MIP solver built from scratch in C++ with Python bindings.

> **Work in progress.** This project is under active development.

## Performance

On Netlib LP instances, mipx is roughly 2-5x slower than HiGHS on medium problems and 10-40x on the hardest ones. On easy MIPLIB MIPs, it's typically 2-8x slower.

## Features

| Component | Description |
|-----------|-------------|
| **Dual simplex** | Devex pricing, bound-flipping ratio test, Forrest-Tomlin LU, SIMD kernels |
| **Barrier** | Interior-point with CPU and GPU (cuDSS) backends |
| **PDLP** | First-order primal-dual method with CPU and CUDA paths |
| **Branch-and-bound** | Best-first, depth-first, best-estimate node selection, reliability branching with pseudocosts |
| **Cutting planes** | Gomory MIR, cover, clique, zero-half, implied bound, mixing cuts |
| **Presolve** | Variable fixing, singleton elimination, dual fixing, coefficient tightening, bounds propagation |
| **Heuristics** | Rounding, diving, feasibility pump, RINS, RENS, local branching |
| **Parallel search** | TBB-based tree exploration with deterministic and opportunistic modes |
| **Symmetry** | Orbit detection, symmetry-breaking constraints, canonical branching |
| **Exact refinement** | Optional extended-precision LP repair for numerical certification |
| **Concurrent root** | Race dual simplex, barrier, and PDLP at root with cooperative stop |
| **Python API** | nanobind bindings for model I/O and solve |

## Build

Requires C++23 and CMake 3.25+.

```bash
cmake -B build && cmake --build build --parallel
```

Optional dependencies:

```bash
# TBB for parallel tree search
cmake -B build -DMIPX_USE_TBB=ON && cmake --build build --parallel

# CUDA for GPU-accelerated barrier and PDLP
cmake -B build -DMIPX_USE_GPU=ON && cmake --build build --parallel
```

Use `-DMIPX_RELEASE_LTO=ON -DMIPX_USE_GPU=OFF` to enable link-time optimization
and `-fno-math-errno` for `-DCMAKE_BUILD_TYPE=Release` (or `--config Release`
with a multi-config generator). Configuration fails if CUDA is enabled or the
toolchain lacks CMake IPO or `-fno-math-errno` support. The static library then
holds the compiler's intermediate code, so link it with the same compiler: GCC
needs no flag for that, Clang on Linux needs `-fuse-ld=lld`. It is off by
default because it did not make mipx faster on Linux (#893). Nor did a
profile-guided build; `tests/perf/README.md` has its recipe and the numbers.

On macOS, the default Apple Clang build works with the Command Line Tools.
CUDA and cuDSS tests require those backends and are unavailable on Apple Silicon.
The sparse barrier runs its dense blocks on the system's Accelerate framework,
loaded at run time. `--threads 1` (the default) keeps it to one thread; with
more, Accelerate picks the number itself, and `VECLIB_MAXIMUM_THREADS` caps it.
Before macOS 15 `--threads` does not reach Accelerate. Configure with
`-DMIPX_USE_BLAS=OFF` for mipx's own loops. To use an installed Homebrew
OpenBLAS instead, add its prefix when configuring a fresh build directory:

```bash
cmake -B build -DCMAKE_PREFIX_PATH="$(brew --prefix openblas)"
```

Build the Python package and install all extras with `uv sync --all-extras`.
For the local correctness suite on macOS, run
`ctest --test-dir build --output-on-failure -LE solver-regression`.

## Usage

```bash
./build/mipx-solve instance.mps
./build/mipx-solve instance.lp
./build/mipx-solve instance.mps --time-limit 300 --threads 4
```

The reader is chosen from the extension, case-insensitively: `.lp` is read as
CPLEX LP, anything else as MPS, ignoring a `.gz`/`.bz2` suffix
(`instance.mps.gz` is MPS). `--format` overrides that. A file that is not in
the format it is read as fails with an error instead of quietly solving as an
empty or nonsense model.

An RHS entry on the MPS objective row is read as the *negated* objective
constant (`obj_offset = -RHS`), as HiGHS and CPLEX do; the Netlib reference
values in `tests/data/netlib.solu` follow the same convention.

`./build/mipx-solve --help` lists every option with its default, and
`--version` prints the version.

## Python API

```bash
python3 -m venv .venv
.venv/bin/pip install .[test]
```

```python
import mipx

result = mipx.solve_file("instance.mps", time_limit=60, verbose=False)
print(result.status, result.objective)

model = mipx.read_model("instance.lp")                           # reader from the extension
model = mipx.read_model("instance.txt", format=mipx.ModelFormat.Lp)  # or forced
```

Every reader checks that the file really is in the format it is read as and
raises `mipx.ModelFormatError` (a `ValueError`) when it is not, rather than
returning an empty model. `solve_mps` is the older name of `solve_file` and
behaves identically: despite the name it reads `.lp` files as LP.

Pass `sos2_adjacent_intervals=True` to `solve_file` or call
`solver.set_sos2_adjacent_intervals(True)` before `solver.load(model)` to use
adjacent interval selectors for SOS2 sets.

SOS1 uses binary selectors by default. To branch directly on SOS1 sets, pass
`--sos1-native-branching` on the CLI, `sos1_native_branching=True` to
`solve_file`, or call `set_sos1_native_branching(True)` in Python or
`setSos1NativeBranching(true)` in C++ before loading the model. Native SOS1
accepts sets of unique columns with finite bounds containing zero, including
signed bounds. A valid set with any interval excluding zero uses binary
selectors. Duplicate columns and infinite bounds are errors. Presolve keeps
native members, including fixed ones, and remaps their column indices when
it removes other columns.

In C++, `MipSolver::setSerialBranchObserver(observer, max_events)` reports
committed branch decisions in a one-thread solve. Each event gives the depth,
reason, original column when applicable, and available scores from the winning
rule. `getSerialBranchEventsOmitted()` reports how many decisions exceeded the
per-solve cap.

## Tests

```bash
ctest --test-dir build --parallel
```

Netlib and MIPLIB instances are not in the repo. Download them for benchmark tests:

```bash
./tests/data/download_netlib.sh           # full Netlib LP set
./tests/data/download_miplib.sh --small   # curated MIPLIB subset
```

Tests that require missing instances are skipped automatically.

## Project structure

```
include/mipx/     Public headers
src/
  lp/             Dual simplex, barrier, PDLP, LU factorization, sparse matrix
  mip/            Branch-and-bound, node queue, branching, domain propagation
  cuts/           Cut pool, separators, cut manager
  presolve/       Reductions and postsolve stack
  heuristics/     Primal heuristics and runtime orchestration
  io/             MPS/LP readers, solution file I/O
  cli/            Command-line interface
tests/            Catch2 tests and benchmark instances
python/           nanobind bindings and pytest tests
```

## References

- [HiGHS](https://github.com/ERGO-Code/HiGHS) -- high-performance LP/MIP solver
- [SCIP](https://scipopt.org/) -- constraint integer programming framework
- [Achterberg (2007)](https://doi.org/10.1007/s10107-006-0023-0) -- branch-and-cut thesis
- [Maros (2003)](https://doi.org/10.1007/978-1-4615-0257-9) -- simplex textbook

## License

[MIT](LICENSE). Code translated from other projects keeps their notices; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
