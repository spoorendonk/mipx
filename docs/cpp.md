# C++ reference

The user-facing part of the library, in namespace `mipx`.

- A model is an `LpProblem`, filled in code or read with `readModel`.
- `MipSolver` solves a model with integer columns, and one without.
- `DualSimplexSolver`, `BarrierSolver` and `PdlpSolver` solve the LP relaxation, through one interface, `LpSolver`.
- An example and its CMake file are in the [quick reference](quickref.md#c). What the options do is on the [method page](method.md).
- The long classes are shown in part: their headers, in `include/mipx/`, have the rest.

## Model

```{doxygenstruct} mipx::LpProblem
:members:
:undoc-members:
```

```{doxygenclass} mipx::SparseMatrix
:members: SparseMatrix, numRows, numCols, numNonzeros, row, col, coeff, addRow
```

```{doxygenstruct} mipx::Triplet
```

```{doxygenstruct} mipx::SparseVectorView
```

```{doxygenenum} mipx::Sense
```

```{doxygenenum} mipx::VarType
```

## Model files

```{doxygenfunction} mipx::readModel
```

```{doxygenfunction} mipx::readMps
```

```{doxygenfunction} mipx::readLp
```

```{doxygenfunction} mipx::writeMps
```

```{doxygenenum} mipx::ModelFormat
```

```{doxygenstruct} mipx::ReadDiagnostics
```

```{doxygenclass} mipx::ModelFormatError
```

## Branch-and-cut

```{doxygenclass} mipx::MipSolver
:members: load, solve, setTimeLimit, setNodeLimit, setLpIterationLimit, setGapTolerance, setObjectiveCutoff, setNumThreads, setParallelMode, setSearchProfile, setPresolve, setCutsEnabled, setRootLpPolicy, setHeuristicSeed, setSos1NativeBranching, setSos2NativeBranching, setSos2AdjacentIntervals, setVerbose
```

```{doxygenstruct} mipx::MipResult
```

```{doxygenenum} mipx::Status
```

```{doxygenenum} mipx::ParallelMode
```

```{doxygenenum} mipx::SearchProfile
```

```{doxygenenum} mipx::RootLpPolicy
```

## Linear programs

```{doxygenclass} mipx::LpSolver
```

```{doxygenstruct} mipx::LpResult
```

```{doxygenenum} mipx::BasisStatus
```

### Dual simplex

```{doxygenclass} mipx::DualSimplexSolver
:members: clearBasis, setIterationLimit, setWorkLimit, setObjectiveCutoff, setVerbose, setOptions, getOptions
```

```{doxygenstruct} mipx::DualSimplexOptions
:members: pricing, scaling_strategy, lu_forrest_tomlin, max_solve_seconds, final_dual_tolerance, final_primal_tolerance, stop_flag
```

```{doxygenenum} mipx::PricingStrategy
```

```{doxygenenum} mipx::ScalingStrategy
```

### Barrier

```{doxygenclass} mipx::BarrierSolver
:members: setOptions
```

```{doxygenstruct} mipx::BarrierOptions
:members: max_iter, primal_dual_tol, algorithm, ordering, threads, gondzio_correctors, homogeneous, max_solve_seconds, verbose, crossover, presolve, stop_flag
```

```{doxygenenum} mipx::BarrierAlgorithm
```

```{doxygenenum} mipx::BarrierOrdering
```

### PDLP

```{doxygenclass} mipx::PdlpSolver
:members: setOptions, setWarmStart, clearWarmStart, gpuAvailable, usedGpu
```

```{doxygenstruct} mipx::PdlpOptions
:members: max_iter, optimality_tol, primal_tol, dual_tol, max_solve_seconds, optimality_norm, enable_polishing, use_gpu, verbose, crossover, stop_flag
```

```{doxygenenum} mipx::PdlpOptimalityNorm
```
