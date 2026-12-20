# mipx

A branch-and-cut MIP solver built from scratch in C++ with Python bindings.

> **Work in progress.** This project is under active development.
> Built entirely with [Claude Code](https://docs.anthropic.com/en/docs/claude-code).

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

Key options:

| Option | Default | Description |
|--------|---------|-------------|
| `--format auto\|mps\|lp` | auto | Force the model file reader |
| `--time-limit <s>` | 3600 | Wall-clock time limit |
| `--threads <n>` | 1 | Parallel tree-search threads |
| `--parallel-mode <mode>` | `deterministic` | `deterministic` repeats the same search run to run, unless a time limit ends it or one of its stages; `opportunistic` does not |
| `--deterministic-batch-branching` / `--no-deterministic-batch-branching` | on | Give every node of a deterministic batch the pseudocosts of the batch's start. Off, the deterministic mode does not repeat on more than one thread |
| `--gap-tol <g>` | 1e-4 | Relative optimality gap tolerance |
| `--node-limit <n>` | 10000000 | Maximum branch-and-bound nodes |
| `--presolve` / `--no-presolve` | on | Presolve reductions |
| `--cuts` / `--no-cuts` | on | Cutting planes |
| `--conflict-watches` / `--no-conflict-watches` | off | Index learned path no-goods by watched bound conditions in the serial tree |
| `--conflict-activity-branching` / `--no-conflict-activity-branching` | off | Bias serial pseudocost ranking by decayed learned-conflict activity |
| `--conflict-branch-override` / `--no-conflict-branch-override` | on | Let the fractional column of highest conflict activity replace the branching rule's choice. No effect with `--conflict-activity-branching` or the default `--branch-score hybrid` |
| `--branch-score max\|balanced\|product\|hybrid` | hybrid | How a branching candidate's two directional gains make one score. `hybrid` follows HiGHS's score as a whole: the product over the squared average cost plus small conflict, cutoff and inference terms. Sub-MIPs always take `max` |
| `--conflict-restart-threshold <n>` | 0 | Restart serial search when recent conflict activity reaches `n` and the open queue exceeds the restart floor. Use 0 to disable the trigger |
| `--geometric-restarts` / `--no-geometric-restarts` | off | Delay enabled serial restart triggers for 96 nodes from the start of tree search. Double the minimum interval after each restart |
| `--incumbent-guided-restarts` / `--no-incumbent-guided-restarts` | off | For the first selection after an enabled serial restart, prefer the oldest queued path that accepts the incumbent's integer values and native SOS2 support |
| `--restart-branch-diversification` / `--no-restart-branch-diversification` | off | After an enabled serial restart, use `--seed` and the restart index to perturb pseudocost rankings within 5% of the winner, by up to 2.5 percentage points |
| `--bound-conflict-learning` / `--no-bound-conflict-learning` | off | Learn and propagate 1-UIP bound conflicts in the tree search. Continuous bounds are only steps of a proof, so every literal is on a discrete column. A conflict that rests on reduced-cost fixings at the node is explained through the duals they came from, under the cutoff. On one thread, or with `--parallel-conflicts` |
| `--reconvergence-cuts` / `--no-reconvergence-cuts` | off | Add checked binary reconvergence cuts in serial search on all-discrete models with cuts and conflicts enabled |
| `--conflict-ray-shortening` / `--no-conflict-ray-shortening` | off | Shorten tree no-goods when a rechecked LP ray proves infeasibility with fewer branch bounds, under the bounds the incumbent implies, also when the ray comes from the LP solved again after reduced-cost fixing at the node, and reuse them as clauses that can also tighten a node. On one thread, or with `--parallel-conflicts` |
| `--pre-lp-propagation` / `--no-pre-lp-propagation` | off | Use bounded row propagation to prune contradictory child domains before simplex |
| `--pre-lp-propagation-bounds` / `--no-pre-lp-propagation-bounds` | off | Apply bounded row deductions before simplex at depth-scheduled tree presolve nodes of all-discrete models in serial or opportunistic search |
| `--tree-cut-propagation` | off | Requires `--tree-cuts`. Propagate newly installed cuts within a shared 64-visit node budget and re-solve on tightened bounds. The option also enables separation on private worker LPs in deterministic parallel search |
| `--parallel-root-cuts` | off | With two or more threads, start each tree worker's LP from the root LP, its cuts and basis included, as the serial tree does. Off, the workers hold the model's rows only and search from a weaker bound |
| `--cut-effort conservative\|auto\|aggressive` | auto | Set the cut limits and which cut families run. Auto drops a family that does not pay; aggressive never does. At the root, auto's number of rounds follows the model's size by default, and conservative and aggressive keep their own unless given. The limits on cuts per root round and per family, a mode's or those given below, hold only with `--no-root-cut-orthogonal-selection` |
| `--root-cut-rounds N` | by model size in auto | Run at most `N` root cut rounds. Zero keeps the cut effort's own limit, 6 in auto. The default in auto is HiGHS's number of rounds (see `--root-cut-orthogonal-selection`), or 50 without that selection or when another root cut limit is given |
| `--root-cuts-per-round N` | 200 in auto | With `--no-root-cut-orthogonal-selection`, install at most `N` cuts in a root round. Zero keeps the cut effort's own limit, 25 in auto |
| `--root-cuts-per-family N` | 100 in auto | With `--no-root-cut-orthogonal-selection`, install at most `N` cuts of one family in a root round. Zero keeps the cut effort's own limit, 8 in auto. A family auto has dropped keeps its limit of 1 |
| `--root-cut-time-share F` | 0.2 in auto | Start a root cut round after the first only while the loop has used less than `F` of the time limit; a root restart's loop takes `F` of the time left. In the deterministic mode, the default, the loop's work stands for its time, at 1000 work units a second, so that runs repeat. Zero sets no share, and without a time limit there is none to take |
| `--root-cut-recheck` / `--no-root-cut-recheck` | on | With `--no-root-cut-orthogonal-selection`, rank uninstalled root cuts by current efficacy and fill the round quota subject to family caps |
| `--root-cut-orthogonal-selection` / `--no-root-cut-orthogonal-selection` | on | Keep every root cut found that is not a duplicate, and install the violated ones that are nearly orthogonal to each other, best first, as HiGHS does. `--root-cuts-per-round`, `--root-cuts-per-family` and `--root-cut-recheck` then have no effect on the selection, at any cut effort. The root cut loop then ends by HiGHS's stall rule instead of after two rounds in a row without gain, and in auto, unless one of the root cut limits above is given, after HiGHS's number of rounds, which grows with the number of integer columns, in place of 50 (#874). Raises the root bound on some models (#884), but takes longer to solve others |
| `--root-cut-retry-backoff` / `--no-root-cut-retry-backoff` | on | Auto retries a cut family it has dropped every fifth root round. Double that wait after each retry in a row that installs none of the family's cuts (#874) |
| `--root-cut-propagation` | off | Apply bounded row deductions from the root model and installed cuts during root cut rounds |
| `--root-cut-inference` | off | Propagate installed rows and use retained global bounds in implied-bound separation. Also uses cliques with `--clique-table` and binary implications with `--probing` or `--systematic-probing` |
| `--root-inactive-cut-propagation` | off | Use a bounded set of globally valid, uninstalled pool rows, including rows satisfied by the current LP point. Tightenings wake affected active rows |
| `--propagation-scheduler` | off | Order enabled root and tree cut propagation by unique tightened endpoints per work unit. The shared budget charges one unit per row, clique or implication edge and one per block of up to 16 columns for objective and reduced-cost scans |
| `--root-cut-propagation-row-budget N` | 0 | Stop after the cut batch that spends the cumulative visit budget, including visits to inactive cuts, cliques, and implications when enabled. Zero keeps only the per-round limit |
| `--root-flow-cover` | off | Separate singleton signed flow covers from explicit on/off links and continuous balance rows at the root |
| `--path-cuts` / `--no-path-cuts` | on | Separate CMIR and path mixing cuts of rows aggregated along paths of continuous columns at the root |
| `--tableau-cuts` / `--no-tableau-cuts` | on | Separate lifted covers and CMIR cuts of rows summed by the basis inverse at the root |
| `--clique-search` / `--no-clique-search` | on | Separate clique cuts at the root from a search over the rows' cliques and the conflicts found by probing |
| `--row-variable-bounds` / `--no-row-variable-bounds` | on | Give the root's cut separators the variable bounds that single rows hold, such as `x <= 384 y` |
| `--sos1-native-branching` | off | Branch on which members may be nonzero in eligible SOS1 sets |
| `--sos2-adjacent-intervals` | off | Linearize SOS2 with one binary per adjacent interval and a linear number of rows |
| `--pre-root-fj` / `--no-pre-root-fj` | on | Seek a feasible MIP point before the root LP with an nnz-scaled work cap, then better ones (`--pre-root-fj-objective-work`). An explicitly enabled pre-root LP-free or LP-light portfolio takes precedence |
| `--pre-root-fj-fresh-retries <n>` | 7 | While that search finds no point, add up to n searches under the same deadline, each with its own work cap, which recompute the jump target of a non-binary column when one of its rows changes, not only when it moves itself |
| `--pre-root-fj-fresh-work <n>` | 1024 | Work cap of each of those added searches, as a multiple of the matrix nonzeros |
| `--pre-root-fj-objective-work <n>` | 256 | Go on from the first point for better ones, with a growing weight on the objective, until n times the matrix nonzeros of work bring none, or four times as much in all, at most 2^28. 0 stops at the first point, as the search of `--loaded-fj` always does |
| `--loaded-fj` / `--no-loaded-fj` | off | Run one such search on the loaded model too, before presolve. Presolve then keeps only points as good as the one it found, and the search on the presolved model starts from that point. Needs presolve and `--pre-root-fj` |
| `--root-feasjump-restarts <n>` | 4 | Cap post-LP root feasibility-jump passes at 0 through 4, including the initial pass. Use 0 to skip these passes |
| `--root-lp-rounding-iterations <n>` | 10000 | Iteration limit of each LP that completes a rounding of the integer columns at the root. Use 0 to skip the heuristic |
| `--barrier` | off | Use barrier for root LP |
| `--barrier-dualize off\|on\|auto` | off | With barrier, force the compact dual with `on` or compare estimated Newton-factor work in both orientations with `auto` |
| `--pdlp` | off | Use PDLP for root LP |
| `--concurrent-root` | off | Race LP solvers at root |
| `--quiet` | off | Suppress progress output |
| `--objective-integrality` / `--no-objective-integrality` | on | Where the costs mean that a best solution's objective can only be one of a grid of values, such as a whole number, search only for points at least as good as the next value better than the incumbent. Continuous columns that the rows make integer count as integer. Off in the sub-MIPs |
| `--probing` / `--no-probing` | off | Root probing in the solver. It applies the fixings it finds, and keeps its binary implications only when it found one |
| `--probing-rounds <n>` / `--probing-probes <n>` / `--probing-time <s>` | 3 / 10000 / 30 | Rounds, probes per legacy round, and a time limit checked between pairs. Systematic probing uses its pair and row caps when a deterministic root allowance is active |
| `--probing-work <n>` | 200000000 | Stop `--probing` after this much work (row visits, matrix entries read and implications stored), one to two seconds. Zero sets no limit |
| `--probing-implications` / `--no-probing-implications` | on | Let the tree use the implications `--probing` keeps |
| `--probing-vubs` / `--no-probing-vubs` | off | Give the variable bounds `--probing` learns to the cut separators |
| `--cutoff-probing` / `--no-cutoff-probing` | on | With an incumbent at the end of the root, probe the root LP's fractional binaries under its objective cutoff, apply the fixings and re-solve the root LP, in up to three passes. A pass that fixes no column leaves the bounds and the root LP as they were |
| `--cutoff-probing-work <n>` | 200000000 | Stop `--cutoff-probing` after this much work (matrix and objective entries read, implications followed and stored). Zero sets no limit |
| `--root-restart` / `--no-root-restart` | on | When the root fixes at least 2.5% of the integer columns for good, presolve what is left again and solve it as a new model, up to ten times. The incumbent carries over as a cutoff, the cuts as `--restart-cuts` says |
| `--early-root-restart` | off | With an incumbent or `--objective-cutoff` at hand after the root LP, fix by reduced costs and by one pass of `--cutoff-probing` before the root cut loop, and restart at once if at least 10% of the integer columns are fixed. With fewer, nothing is kept. Needs `--root-restart` |
| `--root-fixing-after-heuristics` | off | With an incumbent after the root heuristics, fix by reduced costs and `--cutoff-probing` before the root sub-MIPs too, not only after them, in up to three probing passes each time. What this fixes the sub-MIPs need not search, and it can end the solve before them |
| `--restart-cuts` / `--no-restart-cuts` | on | After a restarted root's own cut loop, add the cuts of the root before it that the new LP's point violates. Needs `--root-restart` |
| `--root-cut-cost-perturbation` / `--no-root-cut-cost-perturbation` | off | Perturb the nonbasic columns' costs at the start of the LP re-solves after root cuts, unless that start is nearly optimal. Meant for re-solves that stall on zero dual steps (#988) |
| `--root-cut-stall-cost-perturbation` / `--no-root-cut-stall-cost-perturbation` | off | In the LP solves of the root cut loop, perturb the nonbasic columns' costs only after 8 zero dual steps in a row; a re-solve that does not stall is left as it is (#991) |
| `--root-cut-removal` / `--no-root-cut-removal` | on | Take root cuts that went slack out of the LP, during the cut loop and after it, and put them back at tree nodes that violate them. One thread only: with more, nothing is removed |
| `--node-cuts` / `--no-node-cuts` | off | At tree nodes taken from the queue, separate path cuts that hold in the whole tree, from the global column bounds, and add the violated ones to the LP until they go unused in 10 node LPs in a row. At most as many cuts as the model has rows, and within a work budget held against the node LPs'. One thread only, ignored with `--tree-cuts` and where `--reconvergence-cuts` applies |
| `--node-tableau-cuts` / `--no-node-tableau-cuts` | off | With `--node-cuts`, separate tableau cuts at those nodes too, from the global column bounds and under the same limits |
| `--root-submip` / `--no-root-submip` | on | After the root cuts, fix the integer columns that reduced costs would fix at a better objective and solve what is left as a sub-MIP of at most 200 nodes, then do the same from the LP point's rounding (RENS). The sub-MIPs take the root's cuts as rows, run both themselves, and count the nodes of their own sub-MIPs, scaled by the share of the columns left open, towards the 200. Both look only for points better than the incumbent, and once there is one, neither starts, and RENS's dive backtracks no further, after the root sub-MIPs have used 10000 LP iterations plus 5% of the solve's |
| `--submip-rins` / `--no-submip-rins` | on | At the nodes of the one-thread tree and of the `--root-submip` sub-MIPs' trees, fix the integer columns on which the node's LP point and the incumbent agree and solve what is left as a sub-MIP (RINS), at most once in 100 nodes of a tree, and half as often after each call in a row that finds no incumbent. After a root restart, the point from before it stands in for the incumbent until the restarted run finds its own. Its LP iteration limit grows as the tree closes. Off without `--root-submip` |
| `--submip-rins-own-allowance` / `--no-submip-rins-own-allowance` | off | In the solve's own tree, the limit of `--submip-rins` leaves out the LP iterations that the `--root-submip` sub-MIPs used before it. Without it they count, as in HiGHS, and can keep RINS out of the whole tree. In the sub-MIPs' trees they always count |
| `--submip-rins-iteration-limit` / `--no-submip-rins-iteration-limit` | off | In the solve's own tree, end a `--submip-rins` call once it has used what was left of its LP iteration limit when it started, and at least 10000, counted as that limit counts them. Without it, the limit only decides whether a call starts, as in HiGHS |
| `--submip-stall-nodes <n>` | 12 | End a `--root-submip` or `--submip-rins` sub-MIP after this many nodes in a row whose estimate was no better than its incumbent or cutoff, not counting those a plunge (`--submip-plunge-depth`) dives into. 0 turns it off. The sub-MIPs nested in it have no such limit; in HiGHS they have it too |
| `--submip-plunge-depth <n>` | 100 | `--plunge-depth` for the `--root-submip` and `--submip-rins` sub-MIPs and those nested in them, at a bound quotient of 0.05 and from the first node on, with or without an incumbent. 0 turns it off |
| `--nested-submip-cut-rounds <n>` | 0 | Give the sub-MIPs nested in the `--root-submip` and `--submip-rins` ones at most this many root cut rounds, with path cuts and the near-orthogonal cut selection. HiGHS gives every sub-MIP at most 5. At 0 they have the plain cut loop of the other sub-MIPs |
| `--systematic-probing` / `--no-systematic-probing` | off | Use a single checked root probing pass in column order. Learn binary fixings and implications and publish checked conflicts in serial search. Takes precedence over `--probing` |
| `--systematic-probing-pairs <n>` / `--systematic-probing-rows <n>` | 128 / 10000 | Cap complete binary probe pairs and row visits per branch |
| `--root-rapid-learning` / `--no-root-rapid-learning` | off | Search binary branches with row propagation before the root LP. Import checked global bounds, serial conflicts and validated incumbents. Stop after two consecutive eight-node blocks yield no new facts |
| `--root-rapid-learning-nodes <n>` / `--root-rapid-learning-rows <n>` | 128 / 20000 | Cap search nodes and total row visits. A zero cap skips the stage |
| `--root-lp-lookahead` / `--no-root-lp-lookahead` | off | Probe shallow paths after the first optimal root LP. Use qualified LP gains for pseudocosts and first-pass propagation for serial inference history when inference scoring or coverage is enabled. Publish independently checked global propagation conflicts to the serial tree |
| `--root-lp-lookahead-depth <n>` / `--root-lp-lookahead-work <n>` | 2 / 20000 | Explore two levels, or three with depth `3`, subject to the solve deadline. Share one work allowance across propagation and proof row visits, LP starts and simplex iterations. A zero work cap skips the stage |
| `--root-learning-allowance <fraction> <work>` | off | Share an allowance across enabled systematic probing, rapid learning and LP look-ahead. With a finite solve limit use its fraction in [0, 1], capped by remaining time. With an infinite limit charge one unit per probing pair or rapid-learning node, look-ahead row or proof visit, LP start and simplex iteration |
| `--restart-overhead-allowance <fraction> <work>` | off | Cap cumulative serial restart preparation. With a finite solve limit use its fraction in [0, 1], capped by remaining time. With an infinite limit charge one unit per preparation and one per queued node or path bound visited while looking for an incumbent-compatible node. Skip counts are per-node eligibility checks |
| `--presolve-probing` / `--no-presolve-probing` | on for a MIP | HiGHS's presolve probing over the clique table, scheduled as HiGHS schedules it |
| `--presolve-probing-time <s>` | none | An additional time limit, for all its calls in one presolve call. Probing always stops on counted work too, so without this limit only the solve's time limit makes the result depend on the machine's speed |
| `--clique-table` / `--no-clique-table` | on | Root conflict graph and clique table (propagation, clique cuts), skipped above `--clique-max-binaries` (2000) binaries |
| `--probe-start basis\|factors\|factors-and-weights` | `factors` | What a strong-branching probe starts from: the node's basis, factorized anew (but see `DualSimplexOptions::keep_start_factors`, off by default); the node's factorization too, with the last probe's updates rolled back and unit pricing weights; or the node's pricing weights as well. Sub-MIPs always take the default |
| `--strong-branch-lp-budget` / `--no-strong-branch-lp-budget` | on | Bound strong branching below the root by a share of the search's LP iterations, as HiGHS does: fewer samples make a column reliable past half of the budget, and none are needed past all of it. Sub-MIPs run without it |
| `--probe-until-best-reliable` / `--no-probe-until-best-reliable` | off | Below the root, probe until the best-scored column is reliable, not only where no candidate is. Needs `--strong-branch-lp-budget`. Sub-MIPs always take the default |
| `--probe-every-unreliable` / `--no-probe-every-unreliable` | off | Below the root, probe every column that is not reliable, best-scored first, within the LP budget and 200 probes a selection (or the probe budget in use, if larger). With `--branch-score hybrid` a probe stopped at its iteration limit counts toward reliability. Includes `--probe-until-best-reliable`. Needs `--strong-branch-lp-budget`. Sub-MIPs run without it |
| `--strong-branch-reliability <n>` | 4 | Samples per side that make a column reliable, which then needs no probe. Sub-MIPs always take the default |
| `--tighten-refuted-sides` / `--no-tighten-refuted-sides` | off | Below the root, propagate each side of a strong-branch probe before its LP, and at the first refuted side take the other side's bound and solve the node again instead of branching. The log counts the refuted sides. Sub-MIPs always take the default |
| `--inherit-bounds` / `--no-inherit-bounds` | on | Start a node from the integer column bounds that its parent's propagation and reduced-cost fixing found, not only from the branchings. Sub-MIPs run without it |
| `--lp-objective-cutoff` / `--no-lp-objective-cutoff` | on | Stop a node LP or a strong-branching probe once its dual bound proves nothing better than the incumbent below it, and prune a child a probe closed without solving it. With an incumbent, an infeasible node LP mostly stops there too, and then teaches neither the no-good that conflict learning takes from it nor the ray of `--conflict-ray-shortening` |
| `--incumbent-dive <nodes>` / `--no-incumbent-dive` | 100 | Until there is an incumbent, search depth first with backtracking, in dives of about this many nodes; serial search only |
| `--plunge-depth <n>` / `--no-plunge` | 0 (off) | Maximum consecutive dives after a branch; serial search only, and only once there is an incumbent unless `--no-incumbent-dive` is given |
| `--plunge-bound-quotient <q>` | 0.05 | Decline a dive whose bound is this far (relative) behind the best |
| `--plunge-gap-quotient <q>` | off | Once there is an incumbent, decline a dive whose bound is more than this share of the gap behind the best, instead of `--plunge-bound-quotient` |
| `--best-bound-interval <n>` | 0 (off) | Make at least one of every this many picks from the queue a best-bound node, whatever the queue's order (a node picked by an incumbent-guided restart goes first); serial search only |
| `--serial-node-policy <p>` | schedule | Order of the serial tree's queue: `best-first`, `best-estimate`, `depth-biased` or `hybrid-estimate` (half bound, half estimate) |
| `--dual-primal-devex` / `--dual-no-primal-devex` | on | LP solves (`--dual`): Devex pricing for the simplex's primal pivots once the basis is primal feasible, as after added columns (`DualSimplexOptions::enable_primal_devex`) |
| `--dual-box-phase1` / `--dual-no-box-phase1` | on | LP solves (`--dual`): on a cold start whose slack basis is dual infeasible, solve the LP with every bound boxed first and start the main pass from its basis (`DualSimplexOptions::box_phase1`) |
| `--dual-triangular-crash M` | off | LP solves (`--dual`): on a cold start (the box pass's too) and on a stall restart, move off the slack basis by one dual simplex pivot (bound flips included) on each infeasible row of a set, in an order that leaves the basis triangular and a dual feasible start dual feasible: `gub` takes disjoint rows, `network` rows that scale and reflect to a network, `off` none; not with the idiot or structural crash (`DualSimplexOptions::triangular_crash`, #614); the `Triangular crash:` line (with `--verbose`) counts the rows and pivots, which are in no iteration count |
| `--dual-pricing P` | auto | LP solves (`--dual`): the dual simplex's CHUZR pricing, one of `auto` (dual steepest edge with a Devex fallback), `dse` (steepest edge throughout) or `devex` (`DualSimplexOptions::pricing`) |
| `--dual-dse-exact-pivot-weight` | on | LP solves (`--dual`): under DSE, take the leaving row's weight exactly from its BTRAN before updating the others, as HiGHS (`DualSimplexOptions::dse_exact_pivot_weight`); on by default since #666 with `--dual-retain-dse-weights` and `--dual-dse-fallback highs`; `--dual-no-dse-exact-pivot-weight` turns it off, as `--legacy-lp-defaults` does |
| `--dual-retain-dse-weights` | on (LP), off (MIP) | Keep the DSE weights of the current basis across refactorizations and warm solves instead of resetting them to 1 (`DualSimplexOptions::retain_dse_weights`); on by default for LP solves since #666; `--dual-no-retain-dse-weights` turns it off, as `--legacy-lp-defaults` does. On a MIP it turns it on for the search's LPs |
| `--dual-final-dual-tol T` | 1e-9 | LP solves (`--dual`): at the final clean-up, once optimal to the dual tolerance 1e-7 for the true costs, price from fresh duals and hold the reduced costs to `T` (in (0, 1e-7); 0 turns it off, as `--legacy-lp-defaults` does) for the rest of the pass, or for at most 500 iterations of it (`final_dual_tolerance_iter_limit`), after which the pass goes on to an optimum at 1e-7 (`DualSimplexOptions::final_dual_tolerance`, #608; on by default since #685); `--dual-path-stats` prints `Path clean-up:` when it was applied |
| `--dual-final-primal-tol T` | 1e-9 | LP solves (`--dual`): at the final clean-up, once optimal to the primal tolerance 1e-7, hold the rows and bounds to `T` (in (0, 1e-7); 0 turns it off, as `--legacy-lp-defaults` does) if the point misses it, for the rest of the pass or at most 500 iterations (`final_primal_tolerance_iter_limit`); an LP infeasible by less than 1e-7 is then Infeasible only with a ray that proves it, and one presolved is checked without presolve. Not on a MIP's LPs, nor in a crossover's clean-up (`DualSimplexOptions::final_primal_tolerance`, #695); `--dual-path-stats` prints `Path clean-up:` when it was applied |
| `--dual-chuzr-division-free` | off | LP solves (`--dual`): CHUZR compares a row's merit against the best score times its weight and divides only on a new best, as HiGHS's `chooseNormal`; a near-tie may pick another row (`DualSimplexOptions::chuzr_division_free`, #562) |
| `--dual-fused-update-passes` / `--dual-no-fused-update-passes` | on | LP solves (`--dual`): cheaper passes around the pivot column with the same results: under DSE the update vector's FTRAN runs in place on the BTRAN result and the weight update is one branch-free pass, dense on a dense pivot column; the dense pattern scan is branch-free (`DualSimplexOptions::fused_update_passes`, #587) |
| `--dual-fused-chuzc` / `--dual-no-fused-chuzc` | on | LP solves (`--dual`): CHUZC computes each candidate's dual slack, Harris bound and checks as it collects it, as HiGHS's `choosePossible`, instead of in passes afterwards; the path is bit-identical to the serial candidate scan (`DualSimplexOptions::fused_chuzc`, #586) |
| `--dual-option NAME=VALUE` | | LP solves (`--dual`) and MIPs, repeatable: sets any `DualSimplexOptions` field by its member name, after every other `--dual-*` flag (#779). On a MIP it changes that field alone in the options the search's LPs start from, `DualSimplexOptions::mip()`, for the root, node, strong branching, heuristic and sub-MIP LPs, but not for the simplex that cleans up after a barrier or PDLP root (#811); `final_primal_tolerance` stays off on a MIP (#695). `tests/perf/README.md` has the values each kind of field takes |
| `--dual-path-stats` | off | LP solves (`--dual`): after the solve, print the pivot-path counters: degenerate pivots and zero dual steps, bound flips, the cold-start cost perturbation's size and when it came off, cleanups, the first DSE fallback, and refactorizations by cause, for comparing the path with HiGHS's analysis output; also the second work counter, `Actual work:`, in total and by phase (`DualSimplexOptions::actual_work_counter`, #622); the path is unchanged (#589) |
| `--dual-work-times` | off | LP solves (`--dual`): `--dual-path-stats`, with the clock time of each phase of the second work counter (`DualSimplexOptions::actual_work_times`, #622) |
| `--lp-folding` / `--no-lp-folding` | on with the dual simplex, else off | On by default for the dual simplex (#826, from #667's panel: faster overall, same answers), off for the barrier, PDLP and the concurrent root and under `--legacy-lp-defaults`; `--no-lp-folding` turns it off (and an earlier `--lp-folding-crossover` with it; the last flag wins), `--lp-folding` on. LP solves (every backend): after presolve, merge the rows and columns colour refinement cannot tell apart, solve the smaller LP and copy each class's value back; the point must hold the unfolded LP (with `--pdlp`, miss it by no more than it misses the folded LP and hold PDLP's tolerance relative to the sides of the model as loaded, #813), and any other outcome but a time limit is solved again without folding (`foldLp`, #612). The lifted point is not a basic solution; duals and reduced costs lift too (`LpFold::liftDuals`, `liftReducedCosts`, #654) |
| `--lp-folding-crossover` | off | `--lp-folding`, then from the lifted point and reduced costs to an optimal basis of the unfolded LP in the time left (`crossoverLifted`, #654): the basis is built as PDLP's crossover builds one and cleaned up by the dual simplex on its default options less the warm box pass (#774) and the final primal tolerance (#695) and with Auto scaling, unrounded (#786), as the barrier's and PDLP's crossovers (`--legacy-lp-defaults` applies, other `--dual-*` flags do not); its pivots and work count in Iterations and Work units, not in the pivot and refactor lines. The cleanup's optimum replaces the lifted point, also when it started cold (logged); on any other outcome the lifted point stands |
| `--lazy-rows` | off | Dual simplex LP solves: after presolve, leave out the inequality rows an approximate point (200 PDHG iterations) holds with room to spare, solve the rest, then add the violated rows and re-solve from the last basis until none is violated (`solveLazyRows`, #617). Solves in full when under a third of the rows would be left out, a re-solve takes more iterations than the first solve did (or than 1000, when that is more), a solve fails, or the point misses a row. `Iterations:`, `Work units:`, `Actual work:`, `Row price:`, `DSE fallbacks:`, `Pivots:`, `Box phase 1:` and `Refactors:` are sums over its solves, the other `--dual-path-stats` lines the last solve's; choosing the rows is not counted. Turns on the DSE options it needs: `--dual-retain-dse-weights` and `--dual-dse-exact-pivot-weight` always (their `--no-` forms do not apply), and `--dual-dse-fallback highs` unless a rule is given |
| `--sifting` | off | Dual simplex LP solves: after presolve, solve over a subset of the columns (the free ones and the 3 cheapest of each row), price the rest against the duals, add the best and re-solve from the last basis until none prices out (`solveSifting`, #628). Boxed columns join without their upper bound until a point passes it; an infeasible restricted LP starts a phase 1 with an artificial per row and direction. For LPs with far more columns than rows; it can lose badly on those the dual simplex solves fast. The give-up guard solves the full LP from scratch when the columns in the set would pass a share of all of them (`--sifting-give-up-share F`, 0.5) or the iterations of all solves pass F times the rows (`--sifting-give-up-iters F`, 50); 0 turns either off. It also solves in full on an error, an unbounded restricted LP with every bound in place, 1000 rounds, or a point that misses a row. `--sifting-trace` logs a line per round. Counts sum over its solves as under `--lazy-rows`, whose DSE options it turns on too; the two cannot be combined |
| `--dual-dse-fallback R` | highs | LP solves (`--dual`): the rule by which `--dual-pricing auto` falls back from DSE to Devex, `cost` (DSE's share of the work, or a degenerate streak; `--legacy-lp-defaults`'s) or `highs` (HiGHS's `switchToDevex`: costly DSE FTRAN density, or a large running log error of the updated pivot weights; pair it with `--dual-retain-dse-weights`; the default since #666) (`DualSimplexOptions::dse_fallback_rule`); the `DSE fallbacks:` line counts each cause |
| `--dual-highs-devex-update` | off | LP solves (`--dual`): under Devex, HiGHS's weight update: the leaving row takes `max(1, w_p / α_p²)`, with `w_p` its exact weight in the reference framework, and every other row `max(w_i, that × α_i²)` (`DualSimplexOptions::devex_highs_update`, #568) |
| `--dual-highs-devex-framework` | off | LP solves (`--dual`): under Devex, HiGHS's framework reset: a new reference framework after a pivot whose updated weight is off its exact one by more than 9x, in place of a reset every 200 pivots (`DualSimplexOptions::devex_highs_framework`, #568); with either option, a `Devex frameworks:` line counts the frameworks begun |
| `--dual-scaling S` | ruiz | LP solves (`--dual`): the dual simplex's scaling, one of `auto`, `equilibration`, `geomean`, `ruiz` or `pow2`, HiGHS's power-of-two equilibration (`DualSimplexOptions::scaling_strategy`). Ruiz with every factor rounded to a power of two (`scaling_round_pow2`) by default since #786. The rounding applies whatever the strategy, so `--dual-scaling auto` alone is Auto rounded, which #786 did not time: the scaling before #786 is `--dual-scaling auto --dual-option scaling_round_pow2=false`, which `--legacy-lp-defaults` also sets (with the rest of its pre-#609 defaults). Crossover clean-ups keep `auto`, unrounded |
| `--dual-dense-row-price` | off | LP solves (`--dual`): assemble every pivot row by the dense scan instead of the hyper-sparse row price, a baseline for benchmarking it; the `Row price:` line (not under `--quiet`) reports which kernel ran (`DualSimplexOptions::force_dense_pivot_row`) |
| `--dual-row-price-actual-work` | off | LP solves (`--dual`): charge each pivot-row assembly the work it does (rows visited plus the nonzeros and slack entry of each row it accumulates) instead of the whole matrix, which changes `Work units:` and so, under the cost rule (`--dual-dse-fallback cost`, or `--legacy-lp-defaults`), the DSE-to-Devex cost fallback; the `DSE fallbacks:` line, printed on every dual LP solve not under `--quiet`, counts those fallbacks by cause (`DualSimplexOptions::row_price_actual_work`) |
| `--dual-row-price-nonbasic` / `--dual-no-row-price-nonbasic` | on | LP solves (`--dual`): price the pivot row over the nonbasic columns only, from a row-wise copy of A that keeps each row's nonbasic entries first in their own order, as HiGHS's row copy does; each nonbasic alpha and the row's support order are the full scan's, but the support is smaller, and the sparse candidate scan's gate reads its size, so the path can differ (the row price's own kernel switch reads it too, which picks a kernel but not the values), as can the work units under `--dual-row-price-actual-work`, which charge each row its nonbasic entries (`DualSimplexOptions::row_price_nonbasic_only`, #549) |

Run `./build/mipx-solve --help` for the full list. The `--probing` and
plunging switches are off by default until benchmarks decide otherwise; leaving
a flag out keeps the solver's own default.

`--legacy-lp-defaults` restores the LP and presolve defaults before #609 as a
whole (the final dual tolerance of #685 and the DSE bundle of #666 off among
them, the aggregator of #846 and #865 and the skipping of presolve rounds that
only move bounds of #844 too, and the inward bound perturbation of #843 on; the
column-gap implied-equation test of #677 stays on, as the kTol rule it replaced
gets well-posed LPs wrong), and flags beside it override it wherever they
stand. On a MIP it only turns off the faster passes of
`DualSimplexOptions::mip()`: a MIP's dual simplex keeps the old defaults' path
either way (the new ones solved fewer held-out models, #887), a MIP's
aggregator stays on, and dependent equations runs on LPs only. The C++ forms are
`DualSimplexOptions::legacy()`, `PresolveOptions::legacy()` and
`MipSolver::setLpOptions()`.

Root cut rounds select only cuts that are valid throughout the search tree
independently of the incumbent cutoff. Serial search reuses those rows in
descendant LPs (#525).

Since #874 the near-orthogonal selection, the retry backoff, the tableau cuts,
the clique search, the row variable bounds and, on a MIP, presolve probing are
on by default. The evidence is small: 25 MIPLIB instances held out from their
tuning, one 120 s run each on one thread. Both settings solved 6, no answer was
wrong, and the mean gap was 43.9 % with them against 45.3 % without. On the 7
instances that either solved, the new default took 0.31 times the time. It also
lost something: eil33-2 was no longer solved, unitcal_7 ended without an
incumbent, and piperout-27 was slower. So were app1-1, irp and piperout-08 on
the panel the settings were tuned on (#917). The six `--no-` flags together
restore the old default.

Since #915 a MIP branches by the hybrid score, with strong branching bounded by
the LP budget. The evidence is small: 26 MIPLIB instances held out from their
tuning, three copies each, one 60 s run per cell on one thread, with no wrong
answer. 18 of 78 runs were solved against 16, and the mean gap was 31.7 %
against 33.9 %. The solved runs, and so the time ratio of 0.74, come only from
6 small models that the old default already solved, from outside the benchmark
set; neither setting solved any of the 20 benchmark instances, where the mean
gap was 41.3 % against 43.9 %. rmatr100-p10 lost, 5.7 % against 4.5 %. More
than one thread was not measured. `--branch-score max
--no-strong-branch-lp-budget` restores the old default.

Since #929 a node starts from the integer column bounds that its parent's
propagation and reduced-cost fixing found. The evidence is small: 36 MIPLIB
instances held out from its tuning, three copies each, one 60 s run per cell on
one thread, with no wrong answer. 13 of 108 runs were solved against 11, the
time ratio was 0.95 over the 14 copies that either solved, and the mean gap was
35.01 % against 35.17 %. That takes the first root's bound where a run stopped
after a root restart with a weaker one: ten such runs logged a weaker gap, or
none. As logged, with no gap counted as 100 %, it was 35.94 % against 35.24 %,
which failed the rule set before the run; the correction was found afterwards.
neos-498623 lost: solved in 19 s without it, not in 60 s with it. A larger tree
can take about twice the memory. More than one thread was not measured.
`--no-inherit-bounds` restores the old default.

Barrier dualization can shrink the normal equations on LPs with many more
rows than columns. Returned solutions and objectives use the input model's
coordinates. The C++ option is `BarrierOptions::dualize`.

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
