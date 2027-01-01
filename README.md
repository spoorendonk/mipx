# mipx

<!-- docs:start -->

*Mixed-integer linear programming by branch-and-cut*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/spoorendonk/mipx/blob/main/LICENSE)

mipx solves linear and mixed-integer linear programs. It brings its own simplex,
interior-point and first-order LP methods, presolve, cutting planes, heuristics
and tree search, with no other solver underneath. It is a C++23 library with a
command-line solver and Python bindings.

<!-- figure:start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/integer-program-dark.svg">
  <img src="docs/figures/integer-program-light.svg" alt="A polygon of feasible points with the integer points marked in it; a dashed line cuts off the corner with the LP optimum and passes through the integer optimum." width="460">
</picture><br>
<em>An integer program in two variables: the cut removes the optimum of the LP relaxation and no integer point.</em></p>
<!-- figure:end -->

## Problem

Minimise (or maximise) a linear objective over linear rows and column bounds, some of the columns integer.

$$
\begin{aligned}
\min \quad & c^\top x \\
\text{s.t.} \quad
& L \le A x \le U \\
& l \le x \le u \\
& x_j \in \mathbb{Z} && \forall j \in I
\end{aligned}
$$

- `A`: the constraint matrix, sparse; `L`, `U`: row bounds; `l`, `u`: column bounds. Any bound may be infinite, and `L_i = U_i` makes row `i` an equation.
- `I`: the integer columns. With `I` empty the problem is a linear program.
- MPS files may add semi-continuous and semi-integer columns, SOS1 and SOS2 sets, and indicator rows.

## Method

Each step, with its pseudocode and options, is on the [method page](docs/method.md).

1. **Presolve** removes rows and columns, tightens bounds and coefficients, and probes binary columns, after [Achterberg et al. (2020)](https://doi.org/10.1287/ijoc.2018.0857). Solutions are mapped back to the model as given.
2. **LP relaxation.** A dual simplex with [steepest-edge](https://doi.org/10.1007/BF01581089) pricing that can fall back to Devex, [Forrest–Tomlin](https://doi.org/10.1007/BF01584548) or product-form basis updates and a bound-flipping ratio test ([Maros, 2003](https://doi.org/10.1007/978-1-4615-0257-9)). A [predictor–corrector](https://doi.org/10.1137/0802028) barrier method and the first-order method [PDLP](https://arxiv.org/abs/2106.04756), as a [restarted Halpern iteration](https://arxiv.org/abs/2407.16144), are options.
3. **Cutting planes** at the root: Gomory, [mixed-integer rounding](https://doi.org/10.1287/opre.49.3.363.11211), strong Chvátal–Gomory, zero-half, mod-k, knapsack cover, clique, implied bound and mixing cuts, from rows, paths of rows and simplex tableau rows.
4. **Branch-and-bound** with [reliability branching](https://doi.org/10.1016/j.orl.2004.04.002), bound propagation and reduced-cost fixing at the nodes, and symmetry handling.
5. **Conflict analysis** learns constraints from infeasible nodes, by default on one thread ([Achterberg, 2007](https://doi.org/10.1016/j.disopt.2006.10.006)).
6. **Primal heuristics:** [feasibility jump](https://doi.org/10.1007/s12532-023-00234-8) and, where that finds no point, [LocalMIP](https://doi.org/10.4230/LIPIcs.CP.2024.19) before the root LP, then rounding, dives until there is an incumbent, and sub-MIPs: [RINS](https://doi.org/10.1007/s10107-004-0518-7), [RENS](https://doi.org/10.1007/s12532-013-0060-9), and one that frees integer columns linked by rows.
7. **Parallel search** (optional) explores the tree on several threads, in a deterministic or an opportunistic mode. It needs a build with oneTBB, which the Python package is not.

## Results

mipx against [HiGHS](https://highs.dev) 1.16.1 on the benchmark set of [MIPLIB 2017](https://doi.org/10.1007/s12532-020-00194-3), one thread each:

<!-- results:start -->
|  | mipx | HiGHS | Ratio |
| --- | --: | --: | --: |
| Solved, of 240 | 58 | 118 |  |
| Solved by it alone | 4 | 64 |  |
| Time, all 240 | 322.4 s | 190.5 s | 1.7 |
| Time, the 122 that either solves | 174.8 s | 58.4 s | 3.0 |
| Time, the 54 that both solve | 33.1 s | 20.9 s | 1.6 |
| Primal integral, the 233 feasible | 69.7 s | 33.2 s | 2.1 |
| No feasible point found, of 233 | 43 | 19 |  |
<!-- results:end -->

<!-- claim:start -->
- **Claim:** mipx solves 58 of the 240 instances and HiGHS 118. mipx's mean time is 1.7 times HiGHS's over all of them, and 1.6 times over the 54 that both solve.
<!-- claim:end -->
- **Setup:** both solvers on their defaults, a time limit of 600 s, Apple M5 Pro, December 2026. Times are shifted geometric means (shift 10 s), an unsolved run counting as 600 s.
- **Caveat:** one run per instance, on a machine shared with other work. The [results page](docs/results.md) defines the primal integral and lists known issues.

## Usage

```bash
pip install git+https://github.com/spoorendonk/mipx    # Python package
```

Both this and the command-line build below compile mipx, with CMake 3.25, a C++23 compiler and zlib.
The examples run in the root of a clone, where their model file is.

### Command line

CMake also uses bzip2, oneTBB and CUDA where it finds them:

```bash
cmake -B build && cmake --build build --parallel
```

```console
$ ./build/mipx-solve docs/figures/two_variables.lp --quiet
...
Status: Optimal
Objective: 3.3000000000e+01
...
$ ./build/mipx-solve docs/figures/two_variables.lp --relax-integrality --quiet
...
Status: Optimal
Objective: 3.5325581395e+01
...
```

The model is an LP file or an MPS file, which may be compressed (`.gz`, and `.bz2` in a build with bzip2). `--help` lists every [option](docs/options.md) and its default.

### Python

```python
import mipx

result = mipx.solve_file("docs/figures/two_variables.lp")
print(result.status.name, round(result.objective, 6))  # Optimal 33.0
print([round(x) for x in result.solution])  # [3, 3]

# The LP relaxation, by the dual simplex
lp = mipx.DualSimplexSolver()
lp.load(mipx.read_model("docs/figures/two_variables.lp"))
lp.solve()
print(round(lp.get_objective(), 6))  # 35.325581
```

More examples, C++, the output lines and the model formats: [quick reference](docs/quickref.md).

## Citing

```bibtex
@software{spoorendonk2026mipx,
  title   = {mipx: a branch-and-cut solver for mixed-integer linear programs},
  author  = {Spoorendonk, Simon},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/spoorendonk/mipx}
}
```

GitHub's *Cite this repository* reads [`CITATION.cff`](https://github.com/spoorendonk/mipx/blob/main/CITATION.cff).

## License

MIT. See [LICENSE](https://github.com/spoorendonk/mipx/blob/main/LICENSE).
Code translated from other projects keeps their notices, listed in [THIRD_PARTY_NOTICES.md](https://github.com/spoorendonk/mipx/blob/main/THIRD_PARTY_NOTICES.md).
