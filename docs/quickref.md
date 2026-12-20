# Quick reference

How to call mipx, as a command or a library, and what it prints.
The examples run in the root of a clone.

## Terminal

```bash
# Build the command-line solver, ./build/mipx-solve, tied to this CPU
git clone https://github.com/spoorendonk/mipx && cd mipx
cmake -B build && cmake --build build --parallel
# or, for other machines too:
#   cmake -B build -DMIPX_SIMD_ISA=off

# Install for Python
pip install git+https://github.com/spoorendonk/mipx
```

```console
$ ./build/mipx-solve docs/figures/two_variables.lp --time-limit 60 --threads 4
...
Status: Optimal
Objective: 3.3000000000e+01
...
$ ./build/mipx-solve docs/figures/two_variables.lp --relax-integrality --barrier
...
Status: Optimal
Objective: 3.5325581395e+01
...
```

`./build/mipx-solve --help` prints every option and its default, as the [options page](options.md) does.

### Output lines

| Line | Value |
|---|---|
| `Status:` | `Optimal`, `Infeasible`, `Unbounded`, `Time limit`, `Error`; for a MIP also `Gap limit` (solved within `--gap-tol`) and `Node limit`; for an LP also `Iteration limit` |
| `Objective:` | Of the best solution, in the model's own sense; `none` without one |
| `Nodes:`, `LP iterations:` | Of a MIP's tree search |
| `Iterations:` | Of the method that solved an LP |
| `Work units:` | A measure of the work done that does not depend on the machine's speed |
| `Time:` | Wall-clock seconds |

`--write-solution` writes the status, the objective, the number of columns and one `name value` line per column, each number with all its digits.

### Exit codes

| Code | When |
|---|---|
| 0 | The solve ended, whatever its `Status:`, `Error` included; also `--help` and `--version` |
| not 0 | No result: an unknown option or a bad value, or a model that cannot be read or solved; or the solution file cannot be written. The reason is on stderr |

## Python

```python
import mipx

# Solve a file: integer columns by branch-and-cut, else as an LP
result = mipx.solve_file("docs/figures/two_variables.lp", time_limit=60)
print(result.status.name, round(result.objective, 6))  # Optimal 33.0

# Read a model, change it, and solve it with more settings
model = mipx.read_model("docs/figures/two_variables.lp")
model.obj = [1.0, 2.0]
model.col_upper = [2.0, 4.0]
solver = mipx.MipSolver()
solver.set_verbose(False)
solver.set_cuts_enabled(False)
solver.load(model)
result = solver.solve()
print([round(x) for x in result.solution], round(result.best_bound, 6))  # [1, 4] 9.0

# The LP relaxation alone, with its dual values
lp = mipx.DualSimplexSolver()
lp.load(model)
lp.solve()
print(round(lp.get_objective(), 6), len(lp.get_dual_values()))  # 9.6 3
```

- Costs, sides, bounds and column types can be changed; the coefficients of the rows come from the file.
- A list is copied when read: assign a whole list, as above, not one entry of it.

## C++

```{literalinclude} examples/solve.cpp
:language: cpp
```

It prints `33 at (3, 3)`. In CMake, with the example as `solve.cpp`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(example LANGUAGES CXX)

include(FetchContent)
set(MIPX_BUILD_TESTS OFF)
set(MIPX_BUILD_CLI OFF)
set(MIPX_BUILD_PYTHON OFF)
FetchContent_Declare(mipx GIT_REPOSITORY https://github.com/spoorendonk/mipx GIT_TAG main)
FetchContent_MakeAvailable(mipx)

add_executable(solve solve.cpp)
target_compile_features(solve PRIVATE cxx_std_23)
target_link_libraries(solve PRIVATE mipx)
```

`mipx::readModel(path)` in `mipx/io.h` reads a file instead.

## Model files

- **Format.** A name that ends in `.lp`, in any case, is read as CPLEX LP and any other as MPS. An MPS file may be compressed, as `.gz` or, in a build with bzip2, `.bz2`; an LP file may not. `--format` in the terminal, `format=` in Python and the second argument of `readModel` in C++ override that.
- **A file in another format is an error**, not an empty model: `mipx.ModelFormatError`, a `ValueError`, in Python and `mipx::ModelFormatError` in C++.
- **Objective constant in MPS.** An entry for the objective row in `RHS` is the negated constant, as in CPLEX.
- **SOS1 and SOS2 sets** become binary columns and rows. `--sos1-native-branching` and `--sos2-native-branching` branch on the sets instead; an SOS1 set with a column that cannot be zero still gets binaries. Either way the columns of a set must be distinct and have finite bounds, at least zero in an SOS2 set.
