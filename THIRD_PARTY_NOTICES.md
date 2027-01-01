# Third-party notices

mipx contains code translated from HiGHS. The head of each translated file
says so and names the version it follows. It also names the source files and
either carries the project's notice or names the file in `src/` that does; of
a source file and its header, one may point to the other for this. The
documentation site also ships two JavaScript libraries and icons, which are no
part of the solver.

## HiGHS

<https://github.com/ERGO-Code/HiGHS>

Translated in mipx:

- `src/lp/rank_revealing_lu.h`, `src/lp/rank_revealing_lu.cpp`: the
  elimination of `HFactor::build()` (HiGHS 1.16: `highs/util/HFactor.cpp`,
  `highs/util/HFactor.h`, `highs/util/HFactorConst.h`).
- `src/presolve/dependent_equations.h`, `src/presolve/dependent_equations.cpp`:
  `HPresolve::removeDependentEquations()` up to the removal (HiGHS 1.16:
  `highs/presolve/HPresolveDependent.cpp`).
- `src/presolve/dual_bounds.h`, `src/presolve/dual_bounds.cpp`: the implied
  column and row-dual bounds of `HPresolve` and the sums of
  `HighsLinearSumBounds` (HiGHS 1.16: `highs/presolve/HPresolve.cpp`,
  `highs/util/HighsLinearSumBounds.h`, `highs/util/HighsLinearSumBounds.cpp`).
- `src/presolve/presolve.cpp`, in part: single-equation dual fixing,
  the selection loop of `HPresolve::aggregator()` with its tests for implied
  integral columns and implied row duals, and
  `HPresolve::detectDominatedCol()` (HiGHS 1.16:
  `highs/presolve/HPresolveDualFixing.cpp`,
  `highs/presolve/HPresolveAggregator.cpp`,
  `highs/presolve/HPresolveImpliedInts.cpp`, `highs/presolve/HPresolve.cpp`);
  the substitution of `HPresolve::dualFixing()`, the strengthening of integer
  rows and the probing of single equations of `HPresolve::rowPresolve()`,
  `HPresolve::sparsify()` and `HPresolve::normaliseCliqueRows()` (HiGHS 1.16.1:
  `highs/presolve/HPresolveDualFixing.cpp`, `highs/presolve/HPresolve.cpp`,
  `highs/presolve/HPresolveSparsify.cpp`,
  `highs/presolve/HPresolveProbingUtil.cpp`).
- `src/presolve/presolve_clique_table.h`,
  `src/presolve/presolve_clique_table.cpp`, `src/presolve/clique_search.cpp`:
  the parts of `HighsCliqueTable` that presolve and the clique separation use
  (HiGHS 1.16.1: `highs/mip/HighsCliqueTable.h`,
  `highs/mip/HighsCliqueTable.cpp`).
- `src/presolve/presolve_probing.h`, `src/presolve/presolve_probing.cpp`,
  `src/presolve/binary_prober.h`: `HPresolve::runProbing()`,
  `HPresolve::computeProbingScore()`, `HighsImplications::runProbing()` and
  `HighsImplications::computeImplications()` (HiGHS 1.16:
  `highs/presolve/HPresolveProbing.cpp`, `highs/mip/HighsImplications.cpp`).
- `src/presolve/enumeration.h`, `src/presolve/enumeration.cpp`:
  `HPresolve::enumerateSolutions()` and `HPresolve::computeProbingScore()`
  (HiGHS 1.16: `highs/presolve/HPresolveEnumeration.cpp`,
  `highs/presolve/HPresolveProbing.cpp`).
- `src/presolve/propagator_domain.h`, `src/presolve/propagator_domain.cpp`, in
  part: `HPresolve::prepareProbing()` and `HPresolve::finaliseProbing()`
  (HiGHS 1.16: `highs/presolve/HPresolveProbingUtil.cpp`).
- `src/presolve/dominated_columns.h`, `src/presolve/dominated_columns.cpp`:
  `HPresolve::dominatedColumns()` (HiGHS 1.16.1:
  `highs/presolve/HPresolveDominatedCols.cpp`).
- `src/presolve/cdouble.h`: the compensated double `HighsCDouble`, the
  operations mipx uses (HiGHS 1.16.1: `highs/util/HighsCDouble.h`).
- `src/presolve/integral_scale.h`: `HighsIntegers::denominator()` and
  `HighsIntegers::integralScale()` (HiGHS 1.16.1:
  `highs/util/HighsIntegers.h`).
- `src/cuts/cut_generation.h`, `src/cuts/cut_generation.cpp`,
  `src/cuts/cover_lifting.h`, `src/cuts/cover_lifting.cpp`: the cut generation
  of `HighsCutGeneration`, with its lifted covers (HiGHS 1.16.1:
  `highs/mip/HighsCutGeneration.cpp`).
- `src/cuts/transformed_lp.h`, `src/cuts/transformed_lp.cpp`:
  `HighsTransformedLp` (HiGHS 1.16.1: `highs/mip/HighsTransformedLp.h`,
  `highs/mip/HighsTransformedLp.cpp`).
- `src/cuts/mod_k_aggregation.cpp`: `HighsModkSeparator`, with
  `HighsCutGeneration::generateCut()` (HiGHS 1.16.1:
  `highs/mip/HighsModkSeparator.cpp`, `highs/mip/HighsCutGeneration.cpp`).
- `src/cuts/gfk_solve.h`, `src/cuts/gfk_solve.cpp`: `HighsGFkSolve` and its
  splay tree (HiGHS 1.16.1: `highs/mip/HighsGFkSolve.h`,
  `highs/mip/HighsGFkSolve.cpp`, `highs/util/HighsSplay.h`).
- `src/cuts/path_separator.cpp`, `src/cuts/path_mixing.h`,
  `src/cuts/path_mixing.cpp`: `HighsPathSeparator` (HiGHS 1.16.1:
  `highs/mip/HighsPathSeparator.cpp`).
- `src/cuts/tableau_separator.cpp`: `HighsTableauSeparator` (HiGHS 1.16.1:
  `highs/mip/HighsTableauSeparator.cpp`).
- `src/cuts/clique_separator.cpp`: `HighsCliqueTable::separateCliques()` and
  the probing of `HighsImplications::separateImpliedBounds()` (HiGHS 1.16.1:
  `highs/mip/HighsCliqueTable.cpp`, `highs/mip/HighsImplications.cpp`).
- `src/mip/sub_mip.cpp`, in part: the RENS, RINS and reduced-cost sub-MIPs of
  `HighsPrimalHeuristics` and the dive of `HighsSearch` they share (HiGHS 1.16:
  `highs/mip/HighsPrimalHeuristics.cpp`, `highs/mip/HighsSearch.cpp`).
- `src/lp/lu.cpp`, in part: the Forrest-Tomlin update `HFactor::updateFT()` and
  its solves `ftranFT()` and `btranFT()` (HiGHS 1.16: `highs/util/HFactor.cpp`).
- `src/lp/dual_simplex.cpp`, in part: the equilibration scaling of `scaleLp()`
  and `equilibrationScaleMatrix()` (HiGHS 1.16.0:
  `highs/lp_data/HighsLpUtils.cpp`).
- `src/lp/dual_simplex_pass.cpp`, in part: the dual ratio test of `HEkkDualRow`
  and the cost perturbation of `HEkk::initialiseCost()`, with the deviations
  the file's head names (first translated from an unrecorded version,
  following HiGHS 1.16:
  `highs/simplex/HEkkDualRow.cpp`, `highs/simplex/HEkk.cpp`).

```
MIT License

Copyright (c) 2026 HiGHS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## The documentation site

- MathJax 3.2.2, <https://github.com/mathjax/MathJax>, Apache License 2.0:
  `docs/_static/mathjax/`, with its `LICENSE`.
- pseudocode.js 2.4.1, <https://github.com/SaswatPadhi/pseudocode.js>, MIT:
  `docs/_static/pseudocode/`, with its `LICENSE`. Its style sheet is changed
  as `docs/conf.py` says.
- Octicons, <https://github.com/primer/octicons>, MIT: the paths of the icons
  `mark-github-16` in `docs/conf.py` and `docs/figures/make_card.py`, and
  `book-24` in the latter.

```
MIT License

Copyright (c) 2026 GitHub Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
