# Instance Gate (correctness on real instances)

`run_instance_gate.py` solves Netlib LPs (per backend: dual, barrier, PDLP) and
the curated MIPLIB subset, and classifies every result against the `.solu`
reference:

| Class | Meaning |
|---|---|
| `match_1e-6` | right verdict, objective within 1e-6 (relative, absolute below 1) |
| `match_1e-4` | right verdict, objective within 1e-4 |
| `disagree` | a wrong answer: Optimal off by more than 1e-4; or a verdict (Optimal / Infeasible / Unbounded) the reference contradicts |
| `dnf` | did not finish: time, node or iteration limit, error, crash |
| `time_limit` | the solver reported its time limit in `barrier-cg` |

The expected class for each instance and backend is checked in under
`instance_gate/` (`lp_expected.csv`, `mip_expected.csv`). The gate fails on any
`disagree`, whatever the list says, since a wrong answer is never tolerated. It
also fails when a run expected to match no longer does, or when a listed
instance's file or `.solu` reference is missing. Better than listed is reported,
not failed. A run in which nothing was gated (an empty or missing list) fails
too. MIPs run with `--gap-tol 1e-9`, so Optimal means proven and the objective
can be held to 1e-6. A MIP stopped by a limit is `dnf` whatever its incumbent:
the CLI prints `Objective: none` when it has none (#224), and checking a
limited incumbent is follow-up work on #223.

```bash
./tests/data/download_netlib.sh && ./tests/data/download_miplib.sh --small
python3 tests/perf/run_instance_gate.py lp      # dual, barrier, PDLP under both norms
python3 tests/perf/run_instance_gate.py mip     # curated MIPLIB subset
ctest --test-dir build -L instance-gate --output-on-failure   # both, via ctest
```

Each run prints one line per instance and a per-backend count of the
classes. Without downloaded instances the script prints `SKIPPED` and exits 77,
which ctest shows as a skip. Options: `--backends dual,pdlp`, `--time-limit S`
(defaults: 10s per LP, 60s per MIP), `--binary PATH`. A row's own
`time_limit` wins over `--time-limit`: to try such an instance at a longer
limit, pass `--expected-file` with a copy of the list without it.

Regenerating the lists:

```bash
python3 tests/perf/run_instance_gate.py lp --write-expected        # refresh listed rows
python3 tests/perf/run_instance_gate.py lp --all --write-expected  # add every instance with a reference
```

`--write-expected` keeps every existing row and overwrites only what this run
observed, at this run's time limit: combine it with `--time-limit` only when
you mean the list to hold at that limit. Review the diff before committing it: a row moving to `dnf` is a
regression, and `disagree` is a bug to file, not a class to accept.

The lists currently cover the instances the unit tests already gate: dual
simplex on nine Netlib LPs, and barrier and PDLP on a four-instance smoke subset.
The barrier matches to 1e-6 on all four since #204, so a barrier that stops
converging on one fails the gate (#256). Those rows were observed on the CPU
barrier: the `lp` suite passes no `--no-gpu`, so a CUDA build runs the GPU
barrier there, which no run has checked against them yet. PDLP also runs forplan, greenbeb and
bnl2, which it once reported Optimal up to 7.7% from the optimum (#205): `dnf`
is expected there, and the gate fails if they disagree again. `pdlp` stops on
L2 residuals and `pdlp-linf` on Linf ones (#150), over the same seven
instances. The MIP list
expects `match_1e-6` for flugpl, gen, gt2 and p0201. That includes gt2 after
current main proved its optimum in under one second on one thread across
seeds 1–8 (#350), superseding the temporary `dnf` expectation from #341.
A gate with no instance files exits 77 and names the listed instances it did
not run; ctest shows only `Skipped` for it unless run with `-V`. Widening the
lists to the full sets is a benchmark-scale run, tracked in #223. The gate
records no timings; timing baselines belong to #213.

The gate's own tests: `uv run --with pytest pytest tests/perf/test_run_instance_gate.py
tests/perf/test_generate_cg_masters.py`.

## CPU Barrier Gate (#296)

The `barrier` suite runs the CPU barrier over every Netlib LP in
`tests/data/netlib`, once per normal-equations backend (#290):
`barrier-dense` (`--barrier --barrier-ne dense --no-gpu`) and `barrier-sparse`
(`--barrier --barrier-ne sparse --no-gpu`), one thread each, classified as
above against `instance_gate/barrier_expected.csv`, with `--time-limit 10`
per instance (the barrier honours it since #275; a time-limit stop reads as
`dnf`), the normal-equations backends' setup included (#347). The dense
backend still holds its m × m normal equations, about 2.2 GB on stocfor3
(m ≈ 16.7k), so it needs that much memory free; the limit bounds the time,
not the memory. It takes minutes, so it has its own ctest label and stays out
of `instance-gate` and the commit and push gates.

The `barrier-cg` suite runs both backends on 15 later column-generation
masters with shared demand and capacity columns (#358). The v1 panel (#483)
uses grid1–9 and planar30/50/80/100/150/300 from Larsson and Yuan's 2004
instances in the [CommaLAB collection](https://commalab.di.unipi.it/datasets/mmcf/#Plnr).
The download script fetches the grid and planar archives and checks them
against `tests/data/commalab_archives.sha256`. The gate checks the archives
again and generates temporary MPS files on each run. It checks their bytes
against `instance_gate/barrier_cg_v1.sha256` before running the solver. CTest
reports `Skipped` when neither archive is present. A partial or corrupt
download or a model checksum mismatch fails the gate.

The v1 generator starts with an artificial column per demand, then prices
one shortest path per commodity using the original arc costs. Equal-cost
routes keep the first predecessor reached in input arc order, with equal-distance
nodes processed in node-ID order. The resulting master keeps the artificial
columns and adds one path column per commodity. Each path touches its demand
row and the capacity rows of its arcs, producing off-diagonal normal equations.
The gate passes `--no-presolve` to reach the barrier on every case. The
barrier's own presolve still runs.

`instance_gate/barrier_cg_v1.solu` records the objectives of these generated
LPs from HiGHS 1.14.0 with `solver=simplex`, `presolve=off` and `threads=1`.
`instance_gate/barrier_cg_expected.csv` records the default 10-second classes
for that panel. The dense backend reached the time limit on grid8, grid9,
planar150 and planar300. Dense Cholesky costs cubic time in the order of
the normal equations, even when the matrix is sparse. It accounted for
97–99% of sampled CPU cycles in five-second runs of the four dense cases.
The sparse backend matched all 15 objectives at 1e-6, and dense matched
the other 11. The `time_limit` expectation accepts a solver deadline or a
result that matches at 1e-6.
A crash, error or wrong completed objective fails the gate.

To inspect the exact models or solve them independently, export the same
v1 panel with `python3 tests/perf/generate_cg_masters.py --out PATH` after
downloading the archives. When testing different fixtures with `--data-dir`,
pair them with their own expected list via `--expected-file`.

```bash
python3 tests/perf/run_instance_gate.py barrier                          # both backends
python3 tests/perf/run_instance_gate.py barrier --backends barrier-sparse
python3 tests/perf/run_instance_gate.py barrier --all --write-expected   # regenerate the list
./tests/data/download_commalab.sh
python3 tests/perf/run_instance_gate.py barrier-cg                       # the cg masters
ctest --test-dir build -L barrier-gate --output-on-failure               # both suites
```

## Root heuristic deadline benchmark

This benchmark runs the one-thread seeded set cover from #355 through `MipSolver`,
with the root LP heuristic thresholds raised. Build the target explicitly, then
run it with a time limit in seconds (8 by default).

```bash
cmake --build build --target mipx-root-heuristic-deadline-bench
./build/mipx-root-heuristic-deadline-bench 8 > root-heuristic-deadline.csv
```

The CSV records the solver outcome, bound, work, reported time, and wall time
relative to the limit. On the original one-thread run for #355, the root LP and
cuts used about 7.4 s of the 8 s limit. The solve ran about 0.96 s past the limit
before the root portfolio got the deadline and about 0.07 s past it after the
fix. Use those figures as historical measurements and record fresh samples on
the same host and build when comparing revisions. Root LP and cut times vary
with load, so the stopping stage can differ between runs. The correctness suite
checks deterministic expiry at a root heuristic LP via `HeuristicRuntime`.

## GPU feasibility jump bench (#1104)

`mipx-gpu-jump-bench MODEL` presolves a model as a MIP solve does and runs the CPU's
feasibility jump and the GPU's on the reduced model, one after the other, for
`--seconds` each (3 by default). It writes one CSV row: which found a point, when, its
objective, and how many of the GPU's points the check in double precision refused.
`--presolved` takes the model as it is. The GPU needs a build with
`-DMIPX_USE_METAL=ON`; `--device cpu-lanes` runs its kernel on one CPU thread, for
debugging and not for timing.

```bash
cmake -B build-metal -DCMAKE_BUILD_TYPE=Release -DMIPX_USE_METAL=ON
cmake --build build-metal --target mipx-gpu-jump-bench
./build-metal/mipx-gpu-jump-bench model.mps.gz --csv gpu-jump.csv
```

## Better points than a given one: GPU against CPU (#1105)

`mipx-gpu-improve-bench MODEL --start FILE.sol` carries a point, as `mipx-solve` writes
it, into the presolved model and gives two arms `--seconds` each (30 by default) to
improve on it, one after the other:

- the CPU's: LocalMIP from the best point and the feasibility jump under a cutoff on the
  costs, for half of the time each, on one thread;
- the GPU's: `runGpuImprovementSearch` (`src/heuristics/gpu_improve.h`).

The LP over the continuous columns, with the integer ones fixed, is solved once before
both arms, so that neither gets credit for it, and in both arms for a better point, under
the same limits (`ContinuousLps`). The GPU's arm also solves it for points that miss some
rows. LocalMIP takes any better point, while the cutoffs of the GPU's search and of the
CPU's jump ask for a step of `--least-step`. The row has each arm's best objective, when a
point within that step of it was first found, and the CPU time of the arm, the thread that
drives the GPU included. The CPU's times are when a search returned its best point, not
when it found it, so they are upper bounds: do not compare the arms on them. `--trace FILE` adds a row for each better point with its source: the search, the
LP on a point that held (`lp_on_point`) or the LP on a state that violated a row
(`lp_on_violated`). Swap the arms' order with `--gpu-first` on half of the runs. Exit code 3 means that the start does not hold the
presolved model, not even with its continuous columns solved for anew, or that the
presolved model has no costs.

```bash
cmake --build build-metal --target mipx-gpu-improve-bench
./build-metal/mipx-gpu-improve-bench model.mps.gz --start model.sol --csv improve.csv
```

## Comparing two arms: permuted copies (#777, #778)

Smokes that compare two arms (two option sets, or two builds) on an instance
use row- and column-permuted copies of it, not repeats or seeds. On many MIPs
`--seed` moves neither the root sub-MIPs nor the tree, so a repeat, or another
seed, runs the same search path again and hides how far one instance varies
(#777). A permuted copy is the same model in another row and column order:

```bash
python3 tests/perf/permute_mps.py model.mps.gz model-p1.mps.gz 1   # seed 1, 2, ...
```

It shuffles the ROWS lines (the objective row stays first) and the COLUMNS
blocks, each column with its own integer markers, and keeps RHS, RANGES,
BOUNDS and the other sections as they are. Row and column names do not change,
so a solution maps by name onto the original model: check it there. Its tests: `uv run --with pytest pytest tests/perf/test_permute_mps.py`.

## Four-thread smoke for features of the tree search (#1138)

The tree search is developed and measured at one thread, so a feature that is
wrong or breaks on several threads goes unseen. For a new or changed feature of
the tree search (nodes, propagation, conflicts, branching, node cuts, restarts):

1. **Its issue says how it works on several threads:** what is shared, what each
   worker keeps for itself, and what a node carries to another worker. Or it says
   that the feature is for one thread only, and why. The code then turns it off
   on several threads, the option's help says so, and it joins the list in
   `dev/design-notes.md`, "One thread only".
2. **This smoke passes before it lands,** opt-in or on by default, and again
   before an opt-in feature goes on by default if the search has changed since:

   ```bash
   python3 tests/perf/run_thread_smoke.py --on=--x --off=--no-x MODEL ...   # 10 models
   python3 tests/perf/run_thread_smoke.py --one-thread-only --on=--x --off=--no-x MODEL MODEL
   ```

   Take 10 models that the feature acts on from `thread_smoke_models.csv`, which
   main solves with `--threads 4` in under 30 s of wall time in both parallel
   modes. If too few fit, add others that do the same: half of a set picked at one
   thread did not finish on four. Each is solved on 4 threads, three times with the
   feature on and once with it off, 60 s of wall time a run, two runs at a time: 40
   runs, at most 20 minutes unless a run hangs. As the deterministic mode repeats
   its path, two of the three runs are in the opportunistic mode. A feature that
   acts in one of the modes only needs `--mode` with that mode, as its runs in the
   other have it off; one run with it on is then enough in the deterministic mode,
   and all three are opportunistic in the other. A run that hits
   the limit still counts for a crash, a hang and an incumbent better than the
   optimum. A feature that is off on several threads needs two models: both arms
   must do the same nodes and LP iterations. That covers the deterministic mode
   only; read in the code that it is off in the opportunistic mode too.
3. **The result is one line on the issue,** the script's last.

It fails on a wrong answer, a crash or a hang in either arm, and on a model that
is solved with the feature off and in no run with it on. A fault with the feature
off can still come from the change, as both arms run its build. Only if a build of
main has the fault too is it main's own: file it, and take another model. This is
no parallel benchmark, and its times judge nothing.

`thread_smoke_models.csv` has each model's optimum, columns by type, and the nodes
and wall seconds of one run a mode on a loaded server, on 2027-01-02: a guide to the
pick, not a timing. Of the pool's 82 solved models, 80 were tried on 2026-12-30, 31
passed, and the 26 that took more than one node were listed. Three of them left on
2027-01-02, as main no longer solves them in time on 4 threads: beasleyC2,
mik-250-20-75-2 and mik-250-20-75-3 (#1217: one root restart instead of
several for the first two, and chance for the third, whose permuted copies main
solves). A model that a smoke loses in both arms is main's loss: compare its nodes with
the list's. They are solved models of the held-out pool (below), whose
`sha256` is in `heldout_register.csv` and whose address is in `heldout_urls.csv`, or
`https://miplib.zib.de/WebData/instances/NAME.mps.gz` for one that is not there. A
smoke judges no change, so it does not mark them as read.

Options: `--data-dir`, the folder with the model files (default
`tests/data/miplib`), `--solu-file` with the optima of models not in the list
(default `miplib.solu` in that folder), `--binary`. Its tests:
`uv run --with pytest pytest tests/perf/test_run_thread_smoke.py`.

## Held-out sets for a change of a default (#949)

A change of a MIP default is judged on two kinds of draw:

- **The solved count and the time ratio** on a draw from the pool (`--pool`, see
  "Draws from the pool" below). Few models that main solves with a tree are
  unread, so these are used again and again.
- **The gaps** on the pool's unsolved models, and as an extra check on a fresh set:
  models that no earlier change of its kind was judged or tuned on.

`heldout_register.csv` records every use, one row per
model, with one column per kind of change: `branching` (and node
selection), `heuristics` (and sub-MIPs), `cuts`, `presolve`, `conflicts` (and
propagation) and `node_lp`. Each holds the numbers of the issues that compared
two versions of mipx on the model for that kind.

```bash
python3 tests/perf/draw_heldout_set.py                                # what is left
python3 tests/perf/draw_heldout_set.py heuristics --issue N --pool    # from the pool
python3 tests/perf/draw_heldout_set.py heuristics --issue N           # the next unread set
```

A draw prints the set's models with their known optimum, SHA-256 and download
address, and marks them as read in the register. Commit the register before the first run on them:
if another session drew the same set, the rebase conflicts, and the later one
draws again. If smokes for a change use other models, add the issue to their
rows by hand.

The register has 620 of the collection's models: the benchmark set, every other
model that a change was judged on, and the 231 of #949's screen. No issue is
known to have judged a change on a model without a row; when you use one, add
its row in name order. #1118 added the missing marks of 35 presolve issues. Where
an issue does not name all its models, only the named ones are marked: #723, #725,
#726, #727, #728, #734, #741, #748, #751, #752, #873, #878 and #942.

It also has 224 models of #957's screen, which the collection does not have
(see "Other sources" below).

There are four fresh sets. Sets 1 and 2, of 41 and 40 models, are from the
collection, and main solved only 5 of each within 60 s: the collection has few
easy models left that it solves with a tree. Sets 3 and 4, of 44 and 43 models,
are from the other sources, and main solved 7 and 6 of them. They judge gaps.
#971 was set 4's second read for heuristics: passed by the letter, not turned on by
the hub's ruling. Its mean final gap was 19.27 against main's 19.33 %, but 19.09
against 18.38 % without opm2-z7-s2-p1, where the change cannot have acted
(https://github.com/spoorendonk/mipx/issues/971#issuecomment-7877172254). For the
solved count and the time ratio, add a draw from the reserve with
`--reserve COUNT`. How many of its 59 models are unread depends on the kind; at
the start:

| | branching | heuristics | cuts | presolve | conflicts | node_lp |
|---|---:|---:|---:|---:|---:|---:|
| Unread in the reserve | 34 | 31 | 14 | 20 | 4 | 59 |
| Of these, solved | 9 | 9 | 14 | 20 | 4 | 33 |

#1083 read the last 31 for heuristics.

#1202 compared main with HiGHS 1.16.1 on all 44 models of set 3, at 60 s and at
300 s, and read both solvers' logs for causes. It judged no change, so the
register's columns do not show it.

#1185 is marked under `node_lp` on 79 models of which it read only the log of the
root's first LP solve, to find and check an early sign that this solve will reach
`--root-lp-work-cap`. It compared no whole solves on them.

#1094 judged a default for sub-MIPs on 27 of the benchmark set's models, those
of the 55 unread for heuristics, cuts and branching on whose original main
started a sub-MIP within 120 s of CPU time. On 28 of their 81 copies neither
arm started one. Main solved 2 of the 81 in that time, so these models judge
gaps too.

The other columns:

- `source`: `benchmark` for MIPLIB 2017's benchmark set, `collection` for the
  rest of its collection, else one of the other sources below.
- `family`: the collection's model group, else the submitter and name stem. The
  other sources' models are joined to these groups by name, and their neos and
  ns models to the group of the collection's nearest neos or ns model in shape,
  density and column types, if one is near: a guess, made to keep the limit, not
  knowledge of the models. `like <name>` is a group of such models with none
  near; a model with none near that resembles one with a group is in that
  group. The sets and the reserve together have at most 3 models of one, where
  `neos-pseudoapplication-87` and `-93` count as one for sets 3 and 4.
- `known`, `optimum`: the state and value in MIPLIB's solution file (v38), as in
  `miplib_benchmark.csv`; `none` is a model without an entry there. One value
  is mipx's and HiGHS's instead: `australia-abs-cta`, whose published point
  needs binaries at 8e-6 (#931). For the other sources it is MIPLIB 2010's
  solution file, the MIPLIB 3 and 2 catalogues or COR@L's table of bounds; a
  model in none of these has the value that mipx and HiGHS 1.16.1 both
  proved, or `none`. With `none`, check each incumbent against the model, and
  compare the arms' bounds with each other's incumbents: a wrong bound shows
  only where some run has a better point.
- `set`: a number for the sets that no change had read when they were made, or
  `reserve` for models read for some kinds only. `--reserve COUNT` draws from
  these the ones unread for the kind, seeded with the issue's number.
- `screen`, `seconds`, `nodes`, `gap` (%): main at eecebed, for the other
  sources at 46597c0, on the original model, defaults, one thread, 60 s.
  `solved` took at least 1 s and more than one node, `trivial` less, `unsolved` ended with an incumbent and a tree,
  `error` is a run without a verdict (#699), and `none` is the rest. Only solved
  and unsolved models are in a set, split at random with seed 949 (sets 3 and 4:
  957).
- `pool`: the model's part in the pool of "Draws from the pool" below, or empty.

The models are not in git. Download those of the collection from
`https://miplib.zib.de/WebData/instances/<name>.mps.gz`, and the others as
`heldout_urls.csv` says: `url`, and for an archive the `member` in it. Check the
SHA-256 of that file or member.

### Draws from the pool (#1109)

The pool has two parts: `solved`, 82 models that main solves with a tree in 1 to
120 s, and `unsolved`, 311 that it leaves with an incumbent and a tree at the
time limit. They come from the screens (60 s) and, for the benchmark set, from
#1100's run (600 s), and from #902's for the 28 models that #1100 did not finish,
as it was ended early. The three models that
formulate another one anew (see "Other sources") are in neither part. Nor are two
on which tolerances alone can make an answer look wrong: `binkar10_1` (#1034), and
`markshare_4_0`, where binaries off by 6e-8 gave 0.9999962 for the optimum of 1.

```bash
python3 tests/perf/draw_heldout_set.py branching --issue N --pool --follows M
```

- **The draw** takes the models least used for the kind first, at random among
  equals with the issue's number as seed, and at most 2 of a family.
- **Left out** are the models that the register lists for the issue itself or for
  one that it follows from (`--follows`), for any kind. Name with `--leave-out`
  those that the change was found, tuned or picked on and that the register does
  not list. Sets 1 to 4 are spared while no change of the kind has read them, as
  one use would spoil the whole set. The reserve is not: the pool replaces it.
- **The copies:** solve permuted copies only, never the original file, made by
  `permute_mps.py` with the seeds that the draw prints. Both arms solve the copies
  in `seeds`. Read main against main too, two of its copies against the other two:
  that shows how far the numbers move when only the search path changes, where two
  runs on one copy show only the machine's noise. As it has half the runs, its time
  ratio moves 1.4 times as much as that of the reading itself. With `--copies 1`,
  main also solves the copy in `main_seeds` for this.
- **A change of several kinds:** name the others with `--also`.
- **Before the first run,** commit the register, and post the draw, the seeds and
  the reading rule on the issue.

The reading rule, unless the issue says otherwise, asks for no wrong answer and
all of:

1. at least as many runs solved as main;
2. a lower mean gap, and more models with a smaller gap than with a larger one, by
   over 0.1 points of the mean over a model's copies;
3. a time ratio of at most 1.02: the geometric mean of (new + 1 s) / (main + 1 s)
   over the copies that either arm solves, an unsolved run at the limit.

Gaps are capped at 100 %, which a run without an incumbent counts as, and a solved
run counts as 0.

**How sure a reading is.** Main was read against itself on 4 copies of 45 models
(`markshare_4_0` then left out, 120 s). The error is the time ratio's standard
error from the search path alone. The last columns are the chance that a change
with that same true time ratio on every model meets point 3. The rows for 1 and 2
copies agree with draws from the results; the one for 4 is computed from the same
spread:

| Solved + unsolved | Copies | Runs, two arms | Error | 0.90 | 1.00 | 1.05 | 1.10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 + 15 | 1 | 90 | 9.0 % | 92 % | 59 % | 37 % | 20 % |
| 30 + 15 | 2 | 180 | 6.4 % | 97 % | 62 % | 33 % | 12 % |
| 30 + 15 (default) | 4 | 360 | 4.5 % | 100 % | 67 % | 26 % | 5 % |

A real change helps some models and harms others, which adds to the error, and
more copies do not reduce that part, only more models do. If its effect differs by
25 % between models, the default's error is 6.4 %, not 4.5 %. So compute the error
of a reading from its own spread between models, not from this table. For as many
runs, 40 + 20 models with 3 copies would give 6.0 %, but leave fewer models for the
issues that follow.

The whole rule passes a change that does nothing about once in 5, with more models
or copies too: they make a harmful change fail more often, not a neutral one. So a
pass alone does not show a gain. State the time ratio with its error, and next to
main against main.

**A second draw (#1113).** A change that adds much code or is hard to take back
needs a second, fresh draw, and becomes a default only if it passes the whole rule
on both. A change that does nothing passes both in about 4 % of cases. Commit the
register with the first draw, then run the same command again: it leaves out the
models already listed for the issue. Where too few are left, as can happen with
`--follows`, it draws nothing and says so: settle on the issue, before any run,
whether a smaller draw will do. Every other change needs one draw.

What it costs: these models are not unread, so over many changes a default can be
fitted to them. New copies do not remove that, as they change the search path and
not the model. The random draws and the models left out limit it, and so does a
second set from outside MIPLIB (#1110).

### Other sources (#957)

| `source` | What it is | Terms of use found |
|---|---|---|
| `miplib2010` | [MIPLIB 2010](https://miplib2010.zib.de), the complete archive | none stated |
| `miplib2010-submissions` | models sent in for it, as sent | "Use at your own risk" |
| `miplib2003`, `miplib3`, `miplib2` | the older releases | none stated |
| `miplib2003-contrib` | models sent in for MIPLIB 2003 | "Use at your own risk" |
| `mittelmann` | [Hans Mittelmann's `ftp/milp`](https://plato.asu.edu/ftp/milp/) | none stated |

As no licence says that the models may be passed on, do not commit or repost them.
A model with the rows, columns and nonzeros of a collection model is left out
as a copy, and so is `var.SmallEmery.m6.j6`, which differs from the benchmark's
`var-smallemery-m6j6` by 2 nonzeros. Three that formulate the problem of another
model anew are in the register but in no set: `gesa3_o` and
`normalized-reduced-mps-v2-20-10-gesa3` (`gesa3`, in set 4) and `neos-911880`
(the benchmark's `neos-911970`). The models `normalized-*` are from the
pseudo-Boolean competition; those made from a model of the MIPLIB 2017
collection are left out too. `gesa2`, `rgn` and `vpm2` are not in it.

Tests: `uv run --no-project --with pytest pytest
tests/perf/test_draw_heldout_set.py`.

## A second test set outside MIPLIB: D-MIPLIB, by problem type (#1110)

[Distributional MIPLIB](https://huggingface.co/datasets/dmiplib/D-MIPLIB) (Huang,
Huang, Ferber and Dilkina 2024, [arXiv:2406.06954](https://arxiv.org/abs/2406.06954))
has alike models by problem type and level of difficulty, mostly 1,000 of each.
The levels below are under the
[CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/legalcode). The
models are not in git, and the whole set is 406 GB: do not download it whole.

**When to use it:** beside a draw from the pool of MIPLIB models (`--pool`, see
"Draws from the pool" above), for a change of a MIP default that is judged by the
solved count and the time ratio. The pool's models are used again and again, so a
default can slowly be fitted to them; the models here are unread in every test.
Never use this set alone: it has few problem types, most of them synthetic, and
more models of one type add little. The pool's reading decides. A gain there that
is a loss here is a reason to look closer before the default changes.

```bash
python3 tests/perf/dmiplib.py draw --issue N --count 5 --models DIR   # 5 of each level, both parts
python3 tests/perf/dmiplib.py draw --issue N --count 5 --models DIR --part time
python3 tests/perf/dmiplib.py fetch --models DIR NAME ...    # drawn models again
python3 tests/perf/dmiplib.py score RESULTS.csv --limit 120  # a table for each part
```

A draw takes the same number of models of each level, seeded with the issue's
number, and adds them with their SHA-256 to `dmiplib_used.csv`. Within a part
each type has one level; MMCN has one in both, so a draw of both parts takes
twice as many of its models. No model is drawn twice, whatever the kind of
change. Commit the record before the first run on them: if another session drew
too, the rebase conflicts, and the later one draws again. Run both arms on the
same models at the same time, one thread, 120 s of CPU time (`--clock cpu`).

`dmiplib_levels.csv` has the levels screened, how many models of each file a
draw may use, and the part a level is in. Main at 02ec136, 6 models a level,
120 s of CPU time:

| Part | Level | Problem | Solved | CPU time of these, s |
|---|---|---|---:|---:|
| time | CA/easy | combinatorial auctions | 6 | 13 to 42 |
| time | SC/easy | set covering | 6 | 9 to 23 |
| time | GISP/easy | generalized independent set | 6 | 42 to 74 |
| time | CFLP/easy | facility location | 6 | 9 to 24 |
| time | MMCN/very-easy-BI | middle-mile consolidation | 6 | 1 to 9 |
| time | SRPN/easy | pipe network planning | 3 | 3 to 110 |
| gap | MIS/easy | independent set | 1 | 64 |
| gap | MVC/easy | vertex cover | 3 | 1 to 63 |
| gap | WF_OTS_UG/easy | transmission switching | 0 | |
| gap | MMCN/medium-BI | middle-mile consolidation | 0 | |

In no part: CA/very-easy, as one level a type is enough, and NNV/easy (neural
network verification), where main has no tree in 120 s on 4 of 6 models. A draw
of 5 costs an arm about 17 CPU minutes for the time part and 35 for the gap part.

**The score** is of each part on its own, so that MMCN's two levels are never
mixed. It is by type first, then over the types, each counted once: the
geometric mean of (new + 1 s) / (main + 1 s) over the models that either arm
solves, an unsolved run at the limit; and the mean final gap, 0 for a solved run
and at most 100 %, which a run without a point counts as. Give the table per type
beside the overall line. How far main moves against itself on a draw has not been
measured here. On the pool the time ratio's error was 9 % for 30 solved models
with one run an arm, so do not read a small ratio as a gain.

- The files of a level are used up in the order `test`, `val`, `train`. Only
  models that were counted may be drawn. All of SRPN/easy's 171 are in; of
  NNV/easy only the first 33 of its test file of 6.8 GB, all in the first 400 MB;
  for the other levels these are the 100 of the test file. Before one runs out,
  put the size of its next file in `dmiplib_levels.csv`.
- The dataset gives no optima. Check a solved model against HiGHS or the other
  arm, and the bounds against each other's points. In the screen, mipx and
  HiGHS 1.16.1 found the same optimum on the 43 models that both solved, and on
  the other 29 no bound of one was past the other's point.
- The LP files of CA/easy, SC and MIS lack the closing `end`. mipx reads them;
  for HiGHS 1.16.1 append that line to a copy.
- `permute_mps.py` reads MPS only, and most of the models are LP files.

Tests: `uv run --no-project --with pytest pytest tests/perf/test_dmiplib.py`.

## A third test set, by problem type, from public instances (#1173)

Six kinds of problem that people often solve as a MIP and that the pool and
D-MIPLIB have little or nothing of. `problem_types.py` writes the models from
published instances, so the formulation and the size are ours. MIPLIB's models are
not among them.

**When to use it:** beside the pool and D-MIPLIB, for a change of a MIP default.
Never alone, and never mixed into them: its score is a third reading. The same
models serve each time, unlike a draw, so they are read once they have judged a
change: name the issue under "Read by" below, and do not tune on them.

```bash
python3 tests/perf/problem_types.py fetch --data DATA                    # the sources, 6 MB
python3 tests/perf/problem_types.py write --data DATA --models MODELS    # the set's models
python3 tests/perf/problem_types.py score RESULTS.csv --limit 120        # a table for each part
python3 tests/perf/problem_types.py screen --data DATA --models MODELS \
    --highs path/to/highs --out OUT --jobs 8 --time-limit 120            # all listed, against HiGHS
```

`problem_types_models.csv` lists the models: the SHA-256 of the MPS file, the
known value, and the `part`, `time` or `gap`, empty for a model that is drawn but
not in the set. `write` makes the same bytes on every machine and checks them:
the 125 models of the set, 278 MB, and with `--all` the 49 in no part too.
`score` and RESULTS.csv are D-MIPLIB's, above. `screen` fetches and writes what is
missing and runs `run_miplib_benchmark.py --list` on every model listed: the two solves of a
model one after the other in a job slot, a row per solve in `OUT/rows.csv`, and
each final point kept and checked on the MPS file. The same command goes on with a
run that was cut.

| Type | Source | Model | Sizes |
|---|---|---|---|
| `jobshop` | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/jobshopinfo.html) | an order binary a pair of operations; each big-M from the time windows that a greedy schedule's length allows | the first 7 to 9 jobs of an instance, or all 10; 5 or 10 machines |
| `location` | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html), capa to capc | customers split over warehouses, or each served by one | 50x200 to 100x1000 sites and customers |
| `landing` | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/airlandinfo.html) | an order binary a pair of planes, time windows, 1 to 3 runways | 15 to 150 planes |
| `assign` | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/gapinfo.html), gapa to gapd | generalised assignment | 5 to 20 agents, 100 or 200 jobs |
| `netdesign` | [Canad](https://commalab.di.unipi.it/datasets/mmcf/) | arc flows of several commodities, `weak`, or `strong` with a row a commodity and arc | 10 to 30 nodes, 10 to 400 commodities |
| `lotsize` | [Suerie](https://www.suerie.de/testsets.html) | several items on one machine, with setups carried over to the next period | 4 to 30 items, 15 to 30 periods |

- **Terms:** OR-Library states the MIT licence. The Canad and Suerie pages state
  none. No instance is in git: `fetch` gets them from their pages and checks
  their SHA-256 (`problem_types_sources.csv`).
- **Known values** hold for whole instances only: job shops with 10 jobs from
  [JSPLIB](https://github.com/tamy0612/JSPLIB) (no licence found), split location
  at 100x1000 from OR-Library's `capopt.txt`, landing with all planes from Tables 1
  and 2 of Awasthi, Kramer and Lässig
  ([arXiv:1311.2880](https://arxiv.org/abs/1311.2880)), lot sizing from the tables
  in Suerie's archive. The other values are the best checked points of the screen,
  also where such a point was better than the published value, as for 14 of the
  lot sizing models. The status is `optimal` where the value is proven: in the
  publication, for lot sizing by the table's bound; or in the screen, where both
  solvers claimed the value and HiGHS's bound met it (rounded up for job shop and
  assignment, whose optima are whole numbers). It is `best` otherwise, also where
  HiGHS claimed the value only within its gap of 0.01 %, or mipx alone proved it:
  there the report holds both solvers to the best checked point of the two, if
  that is better.
- **Cut instances:** a location model with fewer than the 1000 customers has its
  capacities and fixed costs reduced in the same proportion; at their full size no
  capacity would matter.
- **Left out, as too easy:** fixed-charge network flow of one commodity (at most
  0.7 s, for 28 of the 30 models of the two largest sizes), OR-Library's location
  files cap41 to cap134 (at most 1.8 s, for the 19 models tried) and its small
  assignment files gap1 to gap12 (at most 0.5 s, for the 9 tried).
- **Network design** has two formulations of each instance, with the same optimum:
  the 30 models drawn are 15 instances. The choice of the set takes both or
  neither, and counts them as one.
- **The choice:** from 174 models drawn, up to 30 a type, with the seed
  `1173 <type>`, by a screen of main at 46565d24 and HiGHS 1.16.1, one thread,
  120 s. An instance that one of the two solves in 1 to 120 s is for the `time`
  part, one that neither solves for the `gap` part; which of them was faster was
  not looked at. Of these, at most 20 and 5 a type were taken, going round the
  sizes, with the seed `1173 <type> <part>`. In no part: 29 instances that were
  solved, but by neither in 1 to 120 s, and 20 past these numbers.

| Type | Instances in `time` | in `gap` |
|---|---:|---:|
| `jobshop` | 20 | 3 |
| `location` | 20 | 5 |
| `landing` | 11 | 5 |
| `assign` | 11 | 5 |
| `netdesign`, two models each | 10 | 5 |
| `lotsize` | 10 | 5 |

An arm takes about an hour of one thread for each part, at 120 s a model.

Read by: the screen that chose the set, mipx against HiGHS (#1173), all of it once;
#1179 (root cutoff probing that keeps continuous bounds), on the models it changes of
`jobshop`, `landing`, `lotsize` and `netdesign`; and #1177 (zero-cost dual fixing), on
the 21 models whose presolve it changes (12 `landing`, 6 `lotsize`, 2 `assign`, 1
`jobshop`), after a look at the log of `jobshop-la14-9` before the change was made.
For #1178 (sub-MIPs), the logs of #1173's screen were read on data-364, data-367,
data-375, data-469, datam-560, datam-561 and datam-712 of `lotsize`, before the
change was written; it was then judged on the whole `gap` part and the 10 `lotsize`
models of `time`. #1180 (conflict replay) was judged on la03-10, la17-10, la18-10,
la19-10, orb01-10 and orb04-10 of `jobshop`, and on four job shops not in the list:
la20-10, orb02-10, orb07-10 and orb09-10. It was written after counts on la10-9,
la04-10 and orb10-8, which are in no part. #1182 (the limit on node cuts) was judged on
the 16 `landing` models of both parts, and the logs of landing-13-50-r3, which is in no
part, were read before the change was written. #1186 (one root restart) was judged on
one permuted copy each of seven `location` models of `time` that restarted twice in
older logs: capa-10000-50x400 and capb-5000-50x200 split, capc-5750-50x200,
capc-5750-50x400, capc-6500-50x400, capc-6500-100x400 and capc-7250-50x200 single.
It was also judged on a copy of capb-6000-100x400 split, which is in no part. That
model, and capa-12000-100x400 and capb-6000-100x400 single, in no part either, were
compared before the rule was set. #1188 read all of it once more, mipx at 46565d24 and
at f3c7b37d and HiGHS, as a reading: no default was judged on it. The logs of its
`jobshop` and `landing` models, and of capa-8000-100x1000 split, were then read for what
to change next. #1190 (rows and clauses in turn before a node's LP) was judged on six
job shops that are in no part: la13-8, la04-9, la18-7, la20-8, abz5-10 and ft10-10. It
was tried first on la05-8, la07-9, orb05-7 and orb08-7, which are in no part either and
had been read, with orb04-8 and orb09-8, to compare mipx at the same two commits.
That it is on by default was judged on one permuted copy each of ten models of
`time`, beside 16 of the pool: capb-5000-50x200 split and capc-7250-50x200 single of
`location`, landing-5-20-r3 and landing-10-30-r3, assign-b-5-200 and assign-c-5-100,
c57 and r04.7, both weak, of `netdesign`, and data-358 and data-632 of `lotsize`.
#1192 read mipx with that default against HiGHS, logs included, on eight job shops that
are in no part: la06-8, la06-9, la09-9, abz5-7, orb09-7, la17-8, orb06-8 and la16-10.
#1193 (learned clauses kept longer) was read on six job shops that are in no part:
la11-8, la01-9, la15-9, orb06-7, orb01-8 and orb03-10. #1194 (an index from a changed
bound to the clauses it can affect) was read on the same six, and on six more in no
part: la12-8, la13-9, la19-7, orb03-8, orb05-10 and orb10-10.

Tests: `uv run --no-project --with pytest --with highspy==1.16.1 pytest
tests/perf/test_problem_types.py`.

## mipx against HiGHS on the MIPLIB panel (#869)

`highs_panel.csv` holds the 20 MIPLIB 2017 instances of #705's comparison with
the SHA-256 of each model file and its known optimum, and two easy ones for a
smoke. One command solves each as the original and as two permuted copies with
both solvers, on defaults, one thread and 120 s:

```bash
python3 tests/perf/run_highs_panel.py --highs path/to/highs --out results   # 120 runs
python3 tests/perf/run_highs_panel.py --highs path/to/highs --out smoke --smoke --time-limit 10
python3 tests/perf/run_highs_panel.py --report results   # the tables again, no solves
```

It needs Python 3.11 or later, a Release `build/mipx-solve` (or `--mipx`) and a
HiGHS binary (the published table uses 1.16.1). Models are downloaded into
`tests/data/highs_panel/` (or `--models`) on first use. The two runs of a cell
start together, the first one alternating, with `--jobs` solves at a time
(default 8): compare times within a cell, as they move with the machine's load.

The report (stdout and `results/report.md`) has the solved counts and shifted
geomeans (10 s shift, unsolved at the limit), each instance and cell, and where
mipx's time went, read from its log: a phase's line is printed at its end, and
each line is stamped when it arrives. Each final solution is checked against the
original model and each logged bound against the optimum. Look at an entry
under "Wrong answers" by hand before filing it. Each solve's CPU time stands
beside its wall time, and a solve that hit the time limit with less than 90% of
it as CPU time is listed: on a busy machine that is not a fair "not solved". Its
tests:
`uv run --no-project --with pytest pytest tests/perf/test_run_highs_panel.py`.

`--resume` finishes a run that was cut: it solves the cells in `--out` that lack
a result and refuses other binaries or settings. Only `--jobs` may differ, which
the report states: it moves the machine's load, so prefer the same. If the
script outlived a solver that something else killed, that cell has a result with
exit code -9: delete its folder first.

`--cutoff` (#898) runs each cell a second time, next to the first, with the same
objective cutoff for both solvers: the known optimum plus 1e-5 of
`max(1, |optimum|)`. The gap to HiGHS that is left is in proving the optimum,
the rest in finding it. HiGHS 1.16.1 as released drops the cutoff
(`objective_bound`) when it solves a MIP, which the report lists as a wrong
answer. Build it from source without these lines of `solveMip` in
`highs/lp_data/HighsSolve.cpp`, for both kinds of run, and only for
minimizations, which the panel's instances all are. Build it with
`-DBUILD_SHARED_LIBS=OFF`: the run records the hash of the executable, which
does not tell one shared library from another.

```cpp
  if (options.objective_bound < kHighsInf) {
    // ... two warnings ...
    options.objective_bound = kHighsInf;
  }
```

With a cutoff the two still differ: HiGHS prunes by it but accepts a worse
solution, mipx does not. mipx also stops once its bound is within the gap rule
of the cutoff, without a solution (`proven` in the tables).

`--cuopt BIN` (#1059) adds the branch and bound of cuOpt, built for the CPU, as a
third solver, `cuOpt B&B` in the tables:

```bash
python3 tests/perf/run_highs_panel.py --highs path/to/highs --cuopt path/to/cuopt_mip_cpu --out results
```

`cuopt_mip_cpu` is built from the branch
[`cpu-only-26.10` of spoorendonk/cuopt](https://github.com/spoorendonk/cuopt/tree/cpu-only-26.10/cpp/cpu_only).
It is not cuOpt: its README lists what it lacks, and the report repeats that
under each table. Never put a result of cuOpt with its GPU in the same row.

- cuOpt needs two threads. So every solve, of all three solvers, is held to one
  CPU with `taskset`, each on a core of its own: `--jobs` is from 3 to the
  number of cores the script may use, and it runs on Linux only. Where the
  machine's cores differ in speed or cache, start the script on like ones, with
  `taskset`: the solvers of a cell would not have equal cores otherwise.
- `cuopt_mip_cpu` writes no solution file. The report takes its own check of the
  point (`feasible:` in its log), made on the model as read, to cuOpt's
  tolerances. It checks the objective and the bounds as for the others.
- It takes no cutoff, so `--cuopt` does not go with `--cutoff`.

`--clock cpu` (#1057) puts the time limit in CPU time in place of wall-clock
time, so that waiting for a core cuts no solve short, and the report's solve times
and solved counts follow it; its table of every cell shows both times. A loaded
machine may still do less in a second of CPU time (see below). What the report
takes from the arrival of log lines, the time of the first incumbent and mipx's
phases, stays on the wall clock, for every solver. mipx stops at the limit by its
own `--clock cpu`, which its internal time budgets follow too. HiGHS and cuOpt
have no such limit: the kernel ends them there, so they leave no final report or
solution. A solve that runs up no CPU time, as in a deadlock, is killed after ten
limits of wall-clock time and reported as `stalled`.

### Instructions, cycles or time: what to judge by (#1057)

Each solve's `.json` holds its CPU time in seconds (`cpu`), `instructions` and
`cycles`, all read from outside the solver (`solve_counts.py`) and shown in the
report. One thread, 120 s a model. No count is compared between two machines.

- **mipx against an earlier mipx: instructions.** Take the ratio on the models
  both solve. An LP repeats them to 0.0 %, on a loaded machine too, and a MIP on
  the same path to 0.1 %, from a second of solving on. Beside it, the ratio of
  cycles, from 3 to 5 paired, interleaved runs; and the solved count and the gap
  at the same CPU time (`--clock cpu`), paired and interleaved too.
- **Where the two disagree, look into the cycles** before judging the change.
  Instructions miss cache misses and the width of vector instructions, so a
  change to memory layout or vector code is judged by cycles. These are noisy: a
  few per cent between sets of runs on an LP, more on a loaded machine.
- **mipx against another solver: CPU time**, both on one core, the fastest of 3
  paired, interleaved runs. A solve without a result counts as the limit. Not
  instructions: solvers differ in how much work one instruction does and in how
  many run per cycle.
- **More than one core: wall-clock time and busy cores.**

One thread takes the same path on a MIP alone or beside other solves: on 18 panel
models that end before the limit, nodes, LP iterations and log were the same for a
solve alone and for one of nine at a time. The size of the limit does change the
path, as it sets budgets counted in work: give both runs the same one.

**Cycles and CPU time depend on the load, so compare them only between runs that
share it.** On an Apple M5 Pro those solves, but for one of 2 ms, took 17 % more
cycles in the mean (8 to 47 %) and 2.2 times the CPU time (1.9 to 2.7) at nine at a
time, as the cores then ran at about half the cycles per second. In 120 s of CPU
time a solve got as little as 63 % of the instructions it got alone. Not measured
on Linux.

On Linux the counts are of user code, with threads and child processes, and need
`kernel.perf_event_paranoid` at 2 or less. On macOS they include the kernel's
work and leave out child processes; the performance and efficiency cores differ
in cycles and CPU time, and macOS picks the core. A `~` marks counters that shared
the processor's with others (`multiplexed`): scaled up, not exact. To hold the
counts against the system's tool, run the same solve under both:

```bash
python3 tests/perf/solve_counts.py build/mipx-solve model.mps --threads 1
perf stat -e instructions:u,cycles:u build/mipx-solve model.mps --threads 1   # Linux
/usr/bin/time -l build/mipx-solve model.mps --threads 1                       # macOS
```

### The whole MIPLIB 2017 benchmark set (#902)

`miplib_benchmark.csv` holds the 240 instances of MIPLIB 2017's benchmark set
with the SHA-256 of each model file and its known answer: an optimum, a best
known value that nobody has proven (`best`: supportcase22), or `infeasible`.
One command solves each with both solvers on defaults, one thread and 600 s, one
after the other in the same job slot, the one that goes first alternating, the
instances in a seeded random order:

```bash
python3 tests/perf/run_miplib_benchmark.py --highs path/to/highs --out results --window 7000
python3 tests/perf/run_miplib_benchmark.py --highs path/to/highs --out smoke --smoke --time-limit 10
python3 tests/perf/run_miplib_benchmark.py --report results   # the tables, no solves
```

That is up to 80 h of one-thread time, so it goes in windows: `--window S` starts
no pair that could outlast S seconds, and the same command goes on with the pairs
`results` lacks. It exits with 3 while pairs are left, and refuses other binaries,
limits or seeds than the first window's. Write the report with `--report` then. Keep a copy of both binaries: a rebuild
would change them between windows. `--jobs` is 6 by default. Models (0.6 GB)
go into `tests/data/miplib_benchmark/` or `--models` on first use; where Python does
not accept the server's certificate, put them there with `curl`. `--list CSV` runs
another set, such as `problem_types_models.csv`, on models that are in `--models`
already. The status `unknown` there says that no answer is known. For it, and for
`best`, the report judges both solvers by the best of their final points that hold
in the model, and of the known value.

The report (stdout and `results/report.md`) has the solved counts, the shifted
geomeans of the time and their ratio, wrong answers, each instance, and the primal
integral: the primal gap `|value - optimum| / max(|value|, |optimum|)`, 1 before
the first incumbent, summed over the time limit. It comes from the incumbents in
the logs, each stamped when its line arrives. mipx logs them with
`--log-incumbents` (a line per improvement, off by default), and HiGHS prints a
row for each. `results/incumbents.csv` lists them all, for another definition of
the integral, and the report names the improvements whose time a log lacks.

`results/rows.csv` has a row per solve. `miplib_benchmark_results.csv` is such a
file, of #902's run (mipx 7d7a90d, HiGHS 1.16.1; from its report's table, so the
times are to 0.1 s, and binkar10_1 is checked against 6742.2000240, #1034). The
README's and `docs/results.md`'s numbers are generated from it. To show a new run
there, copy its `rows.csv` over the file, run `python3 docs/update_results.py`,
and change the setup lines of both pages by hand. The runner's tests: `uv run --no-project --with pytest pytest
tests/perf/test_run_miplib_benchmark.py`.

### MIPfeas (#1101)

[MIPfeas](https://gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/)
scores how soon a solver has good points, on the same set without its 7 infeasible
instances: 233, at 600 s and a gap tolerance of 0. `--mipfeas` runs that, and
`--draw N` only N instances of it, drawn at random by `--seed`:

```bash
python3 tests/perf/run_miplib_benchmark.py --highs path/to/highs --out results --mipfeas --window 7000
python3 tests/perf/run_miplib_benchmark.py --highs path/to/highs --out draw --mipfeas --draw 40 --seed 1
```

The report's section "MIPfeas" (in any run whose manifest has the reference
values, with or without `--mipfeas`) has the score of each solve (`mipfeas_score.py`): the primal integral divided by the time limit, 2
before the first point, so from 0 (best) to 2, and the geometric mean with a shift
of 0.001. That is not the primal integral of the section above. Its table puts the
instances that cost mipx the most against HiGHS first, with the part of the score
that is the wait for the first point. The column `mipfeas` of
`miplib_benchmark.csv` is the reference value MIPfeas scores against. It differs
from `optimum` on binkar10_1 and neos-3754480-nidda.

`mipfeas_score.py` says where its rules differ from the published script's. A score
here is not comparable with the published ones: they are from another machine and,
for most solvers, from all of its cores. Its tests: `uv run --no-project --with
pytest pytest tests/perf/test_mipfeas_score.py`.

### Where the time goes, by stage and by kernel (#888)

`run_mip_profile.py` runs the same panel (originals only, unless `--copies`)
with a sampling profiler preloaded into both solvers, and splits their CPU time
by stage of the MIP, by phase of the simplex solver and by function. It needs
macOS on Apple silicon, its command line tools, and both solvers built with
debug information and a dSYM:

```bash
cmake -S . -B prof -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-g -DMIPX_BUILD_PYTHON=OFF
cmake --build prof -j --target mipx-solve && dsymutil prof/mipx-solve

# In HiGHS's source, v1.16.1. The linker option keeps the debug information
# of its link-time optimization.
cmake -S . -B prof -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-g \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-object_path_lto,$PWD/prof/lto.o"
cmake --build prof -j --target highs-bin && dsymutil prof/lib/libhighs.1.16.dylib

python3 tests/perf/run_mip_profile.py --mipx prof/mipx-solve --highs path/to/highs --out results
python3 tests/perf/run_mip_profile.py --report results   # the tables again, no solves
```

Build mipx from the checkout that reports: the simplex phases come from the
`lapWork` marks in its `src/lp/dual_simplex.cpp` and `dual_simplex_pass.cpp`, by
line number. The run records digests of these and of the solvers in
`results/sources.json`, and
the report refuses a profile if one has changed since. The report goes to
stdout and `results/profile.md`. Reading it:

- Shares are of one solve's own CPU cycles, so they compare how the two solvers
  spend their time, not how fast they are. At a time limit, a share is of the
  limit: the two are not at the same point of the search.
- All cycles since the last sample go to what the sample finds running. Samples
  are not evenly spaced (code that makes system calls gets more, shorter ones),
  so they are weighted by cycles; on #888's panel that moved no mean by more
  than 0.4 points against counting them.
- mipx's refactor phase is its `Rebuild` mark: the factors, and computing x and
  the duals anew. HiGHS's is its rebuild, triangular solves and PRICE included.
  Tableau rows for cuts, outside a simplex solve, are "other LP" in both.
- A sub-MIP's time is under its own stages; "in sub-MIPs" says how much that is.
  "Other heuristics" is what is left: diving, rounding and setting sub-MIPs up.
- "Other" is reading the model and setting up, and for HiGHS its analytic
  centre and symmetry detection too.
- A solve is sampled about every 9 ms, some 13,000 times in 120 s, so a share
  under 0.1 % says nothing, and an instance that either solver ends in under
  100 samples is left out of the means. The sampler costs about 2 % or less.
- Look at a function's highest share beside its mean: several large ones come
  from one instance.
- Instructions per cycle are over the 9 ms between two samples of one stage.
  Cache and branch misses need Instruments or root on macOS, and are not read.
- Apple's cores differ in speed and solves move between them. `GHz` shows which
  a solve had; a slow one inflates nothing but the wall time, while solves that
  share a cache inflate the kernels that miss it.

Its tests:
`uv run --no-project --with pytest pytest tests/perf/test_run_mip_profile.py`.

## Link-time optimization and a profile-guided build (#893)

Both are opt-in, as neither made mipx faster. `pgo_build.sh` makes the
profile-guided build, with GCC: it builds `mipx-solve` instrumented, solves 7
MIPs and 6 Netlib LPs that are not in the panel above (one thread, 500 nodes,
60 s each; seconds in all), and rebuilds the same directory with the profile.

```bash
tests/data/download_miplib.sh --small && tests/data/download_netlib.sh
tests/perf/pgo_build.sh build-pgo -DMIPX_USE_GPU=OFF
tests/perf/pgo_build.sh build-pgo-lto -DMIPX_USE_GPU=OFF -DMIPX_RELEASE_LTO=ON
```

`cmake --build build-pgo` builds the other targets with the same profile. Run
the script again after a source change: GCC refuses a profile of other code.

CPU time against the default build, below 1 being faster, on a Ryzen 9 7950X3D
shared with other work (2026-12-19, GCC 15.2, one thread, no GPU):

| | LTO | Profile | Profile and LTO |
|---|---|---|---|
| 15 LP sequences, total time, median of 5 repeats | 1.020 | 1.001 | 0.993 |
| 15 LP sequences, geomean of the recordings | 0.996 | 1.001 | 0.992 |
| Panel, 200 nodes: instances with the same search | 19 of 20 | 2 of 20 | 2 of 20 |
| Panel, geomean over those | 0.995 | - | - |
| Panel, geomean over all 20, unequal searches | - | 1.018 | 0.992 |
| Full build, 8 jobs (default: 34 s) | 33 s | 34 s | 33 s |
| One-file rebuild, `dual_simplex.cpp` before its split (default: 10 s) | 13 s | 9 s | 12 s |
| `mipx-solve` (default: 5.3 MB) | 4.5 MB | 5.0 MB | 4.5 MB |

The full build is the optimized one alone; the whole recipe took 79 s. Clang
21's LTO gave 1.026 on the panel and 1.013 on the LP sequences. No run had a
wrong answer. Not measured on macOS.

A profile changes where GCC fuses multiplications and additions, so a MIP takes
another path and its time compares other work. Configure both builds with
`-DMIPX_FP_CONTRACT_OFF=ON` to compare equal searches: six short panel
instances then matched in nodes and iterations, at 1.02 in CPU time (one run
each).

# Performance Regression Gate

Use the benchmark scripts + `check_regression.py` to enforce no-regression policy.

`run_full_gate.py` now follows a dual-metric policy:
- Algorithmic regression: strict gate on `work_units` (default `0.0%` allowed).
- Runtime regression: looser tracking on `time_seconds` (non-fatal by default).

Deterministic contract defaults in `run_full_gate.py`:
- `--parallel-mode deterministic`
- fixed `--seed`
- fixed `--threads`
- `--search-stable`

Recommended LP metadata columns (used by dual-simplex gate/reporting):
- `status`
- `objective`
- `iterations`
- `time_seconds`

Full LP+MIP gate example (single command):

```bash
python3 tests/perf/run_full_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --miplib-dir ./tests/data/miplib \
  --threads 4 \
  --seed 1 \
  --algorithmic-metric work_units \
  --algorithmic-max-regression-pct 0 \
  --wall-metric time_seconds \
  --wall-max-regression-pct 35 \
  --solver-arg --quiet
```

## Dual Simplex Perf Gate (Netlib Anchors + LPopt-Style Curated Corpus)
Use `--enforce-wall-clock` if wall-clock regression should be fatal.

This gate is dual-simplex specific and enforces a **work-units-first**
regression policy:
- Primary hard gate: `work_units` (aggregate + per-instance cap).
- Secondary metric: `time_seconds` (`warn` by default; can be `fail`).

Default solver policy in this gate:
- `--dual`
- `--no-presolve`
- `--relax-integrality`
- `--quiet`

The second corpus keeps the historical `mittelman_dual_corpus.csv` name, but it
is currently curated from LPopt-style MIPLIB LP relaxations so the gate stays
deterministic and comparable in CI.

Correctness precheck (before perf comparison, default `fail` mode):
- Runs `run_dual_correctness_investigation.py` on the Netlib dual corpus.
- Uses `.solu` + HiGHS simplex parity checks.
- Modes: `off`, `warn`, `fail`.

Run candidate vs baseline binaries:

```bash
python3 tests/perf/run_dual_perf_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --mittelman-dir ./tests/data/mittelman_lp \
  --miplib-dir ./tests/data/miplib \
  --max-work-regression-pct 0 \
  --max-work-instance-regression-pct 20 \
  --time-regression-mode warn \
  --max-time-regression-pct 10
```

Artifacts (under `--out-dir`, default `/tmp/mipx_dual_perf_gate`):
- `candidate_netlib.csv`, `baseline_netlib.csv`
- `candidate_mittelman.csv`, `baseline_mittelman.csv`
- `netlib_regression_summary.json`
- `mittelman_regression_summary.json`
- `dual_perf_summary.md`

Dual baseline generation for stored anchor corpora:

```bash
python3 tests/perf/generate_dual_baselines.py \
  --binary ./build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --mittelman-dir ./tests/data/mittelman_lp \
  --miplib-dir ./tests/data/miplib \
  --netlib-time-limit 60 \
  --mittelman-time-limit 20
```

Corpora:
- Netlib anchors: `tests/perf/netlib_dual_corpus.csv`
- LPopt-style curated LP anchors: `tests/perf/mittelman_dual_corpus.csv`
  - Current source: MIPLIB LP relaxations downloaded by `./tests/data/download_miplib.sh --small`

SOTA guard policy for dual-simplex work:
- Keep changes aligned with modern HiGHS-style mechanisms.
- Do not accept speedups from numerically weaker legacy shortcuts.
- Treat status/objective mismatches as correctness failures before perf claims.

## Presolve Postsolve Check

`mipx-presolve-bench MODEL --check-postsolve` solves the reduced LP and
checks the reconstructed point's feasibility and objective on the original
LP. To use HiGHS for the solves, configure with `-DMIPX_BENCH_HIGHS=ON` and
run `mipx-presolve-check-highs MODEL --check-postsolve`. This uses one HiGHS
thread with the same mipx postsolve and checks. Supply an LP reference in
`--solu FILE` to skip the original solve when the reduced solve finds an
optimum.

## Basis Factorization Bench (#556)

`mipx-lu-bench MODEL --iterations K --repeats N` runs the dual simplex K
pivots from its cold start, then factorizes the basis it stopped at N times
on a fresh `SparseLU`, and writes one CSV row: the fastest and median time,
and per stage (the active-submatrix build, column- and row-singleton
steps, Markowitz kernel steps, the dense tail, `finishUStorage`, L's
adjacency, supernodes) the mean of N more factorizations with
`SparseLU::setFactorProfiling` on, with their mean total as
`profiled_seconds`, so the profile's own cost shows. `--dual-pricing`, `--dual-lu-update` and
`--dual-lu-dense-switch` take `mipx-solve`'s values. The pivots run under
the LP defaults with the logical jitter, `row_price_untracked` and #666's
steepest edge fields off (`lu_bench.cpp` lists them), so that these do not
move the bases. A change of another LP default does.
`--dual-lu-prepass on`
turns on the singleton pre-pass (`SparseLU::setSingletonPrepass`) for the
timed factorizations only, so both settings factorize the same basis; its
peeled steps count and time as column- and row-singleton steps, its compact
copy of the basis as the build.
`--save-basis FILE` writes the basis the solve stopped at, and
`--load-basis FILE` factorizes a saved one without running a pivot, so that
two builds time the same basis (#847). With
`-DMIPX_BENCH_HIGHS=ON`, `mipx-lu-bench-highs` also times HiGHS's
`HFactor::build` on the same basis and reports its kernel dimension.
`factor_nnz` and `highs_factor_nnz` are each code's L + U + diagonal
entries, so the fills compare (#570). The
source's header comment has the columns. A smoke test runs both on a small
master; the times gate nothing.

## LU Solve Replay (#842)

`mipx-lu-replay MODEL --windows W1,W2,...` solves the LP cold with the dual's
defaults (presolve off, one thread) and records the named factorization
windows (ordinals from 0): the basis, then every BTRAN, FTRAN and update up to
the next factorization, with the right-hand sides. It then replays them through
a fresh `SparseLU` and reports, per solve type (`btran`, `ftran`, `dse`,
`flip`) and updates since the factorization, the time per solve (the fastest
of `--repeats`), the densities, and the entries the numeric passes multiply
and the symbolic searches walk, beside the fresh factors' entries in L and in
U and the mean length of an update's row eta (#852). `--save FILE` keeps the
recording and
`--load FILE` replays one without solving, which is how to compare settings on
the same solves: `--dual-option lu_...=VALUE` sets the replayed LU's
(the options `setUp()` in the source passes on). With
`-DMIPX_BENCH_HIGHS=ON`, `mipx-lu-replay-highs` runs the same solves through
HiGHS's `HFactor` in turn with mipx's and exits 1 if the results differ.
Factorizations and updates are not timed, so an option that shifts work into
them needs full solves beside it. The source's header comment has the columns.
A smoke test runs both on a small master; the times gate nothing.

## Dual Simplex Start From Approximate Duals (#618)

`mipx-dual-start-bench MODEL` (`EXCLUDE_FROM_ALL`; `cmake --build build
--target mipx-dual-start-bench`) asks whether duals of a known accuracy make
a better dual simplex start than the cold one. It presolves the LP, solves
the reduced LP cold, perturbs the optimal duals by relative noise
(`--sigmas`, default `0,1e-4,1e-3,1e-2,1e-1`, `--seeds` draws each), builds a
start basis from the perturbed reduced costs, as the barrier's crossover
start completes its candidates, and solves again from it with the same
defaults. One CSV row per arm: iterations, work units and seconds beside the
cold solve's, and the status and objective, which a start must not change.
The source's header comment has the noise model, the basis rule and the
columns. Iterations are the measure; the seconds are one run each.

## Basis Store On Families Of LPs (#648)

`mipx-basis-store-bench MODEL` (`EXCLUDE_FROM_ALL`; `cmake --build build
--target mipx-basis-store-bench`) runs a family of the model through
`BasisStore` (#639): costs scaled by `1 + eps xi`, inequality sides and
column bounds relaxed outward by `eps |xi|`, for each `--eps` (default
`0.01,0.1`). Members `0` to `--train - 1` (5) fill one store per guard share
and pick rule (`--shares 0.1,0.2,0.3` x `--picks latest,nearest`), and each
of the `--held-out` (3) members after them is solved cold and by a copy of
each trained store, `--reps` (3) times, paired and interleaved. The cold arm
is the store's own path without the store (presolve, dual simplex,
postsolve, the CLI's check), so the ratio is what the store adds or saves.
The `newkey` rows solve the model itself through a fresh store: the overhead
on a structure the store has not seen. `--lpseq DIR` takes the LPs of an LP
sequence instead (`tests/data/lpseq/grid1`, say), each solved by the store as
it stood before it. One CSV row per solve, wall and user-space instructions
over the whole call; a summary on stderr. A store answer, train members'
included, that misses the cold status or objective (1e-6 relative), or a cold
solve that ends unproven, is `check=fail` and the exit code 1. Both arms apply
the CLI's check on the model as given themselves; the `violation` column
reports the miss it accepted. The source's header has the family, the arms
and the columns.

## Presolve Matrix (Smoke + Internal)

Run presolve correctness/performance comparisons against HiGHS across a matrix
of LP/MIP solver settings. This uses `run_presolve_compare.py` under the hood
and emits:
- `presolve_matrix_detail.csv`
- `presolve_matrix_summary.csv`
- `presolve_matrix_summary.md`

Lightweight smoke profile (quick enough to run by hand):

```bash
python3 tests/perf/run_presolve_matrix.py \
  --profile ci-smoke \
  --mipx-binary ./build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --miplib-dir ./tests/data/miplib \
  --out-dir /tmp/mipx_presolve_smoke
```

Broader internal profile (for optimization loops):

```bash
python3 tests/perf/run_presolve_matrix.py \
  --profile internal \
  --mipx-binary ./build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --miplib-dir ./tests/data/miplib \
  --out-dir /tmp/mipx_presolve_internal \
  --mipx-arg=--quiet
```

Notes:
- MIP comparisons run with exact gap checks by default (`--mipx-gap-tol 0` in
  `run_presolve_compare.py`) so objective mismatches are correctness-significant.
- `ci-smoke` is intentionally small; use `internal` for broader coverage.
- Shell wrapper: `./tests/perf/run_presolve_matrix.sh`.
- Requires HiGHS CLI (`highs`) on `PATH` or `--highs-binary <path>`.

Generate and store HiGHS CLI + mipx wall-clock baselines:

```bash
python3 tests/perf/generate_highs_baselines.py
python3 tests/perf/generate_mipx_baselines.py
python3 tests/perf/generate_dual_baselines.py
python3 tests/perf/generate_mipx_barrier_baselines.py
python3 tests/perf/generate_barrier_lp_baselines.py
python3 tests/perf/generate_pdlp_lp_baselines.py
```

This writes:
- `tests/perf/baselines/highs_lp_netlib_small.csv`
- `tests/perf/baselines/highs_mip_miplib_small.csv`
- `tests/perf/baselines/mipx_lp_netlib_small.csv`
- `tests/perf/baselines/mipx_pdlp_lp_netlib_small.csv`
- `tests/perf/baselines/mipx_mip_miplib_small.csv`
- `tests/perf/baselines/mipx_dual_lp_netlib_anchors.csv`
- `tests/perf/baselines/mipx_dual_lp_mittelman_curated.csv`
- `tests/perf/baselines/mipx_dual_lp_baseline_meta.json`
- `tests/perf/baselines/mipx_barrier_cpu_netlib_small.csv`
- `tests/perf/baselines/mipx_barrier_gpu_netlib_small.csv`
- `tests/perf/baselines/barrier_lp_compare_netlib.csv`
- `tests/perf/baselines/barrier_lp_compare_netlib_forced_gpu.csv`
- `tests/perf/baselines/pdlp_lp_compare_netlib.csv`
- `tests/perf/baselines/pdlp_lp_compare_netlib_forced_gpu.csv`

The MIP HiGHS baseline uses the stable small trio:
`p0201,gt2,flugpl`.
Shell wrapper entrypoints remain available under `tests/perf/generate_*.sh`.

LP example (Netlib, gate on `work_units`):

```bash
python3 tests/perf/run_netlib_lp_bench.py \
  --binary ./build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --output /tmp/mipx_candidate.csv \
  --repeats 3 \
  --solver-arg --quiet

python3 tests/perf/check_regression.py \
  --baseline benchmarks/baseline_v1.csv \
  --candidate benchmarks/pr_step2.csv \
  --metric work_units
```

PDLP LP example (Netlib CPU PDLP, gate on `work_units`):

```bash
python3 tests/perf/run_netlib_pdlp_lp_bench.py \
  --binary ./build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --output /tmp/mipx_pdlp_candidate.csv \
  --repeats 3 \
  --threads 1 \
  --time-limit 60 \
  --disable-presolve \
  --solver-arg --quiet

python3 tests/perf/check_regression.py \
  --baseline tests/perf/baselines/mipx_pdlp_lp_netlib_small.csv \
  --candidate /tmp/mipx_pdlp_candidate.csv \
  --metric work_units
```

MIP example (MIPLIB, gate on `work_units`):

```bash
python3 tests/perf/run_miplib_mip_bench.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --output /tmp/mipx_mip_candidate.csv \
  --repeats 1 \
  --threads 1 \
  --time-limit 30 \
  --instances p0201,pk1,gt2 \
  --solver-arg --quiet

python3 tests/perf/check_regression.py \
  --baseline benchmarks/miplib_baseline.csv \
  --candidate /tmp/mipx_mip_candidate.csv \
  --metric work_units
```

The regression gate fails if the median candidate metric regresses by more
than the configured percentage. Default gate is strict: `0.0%` allowed median
regression.

## Dedicated MIP Baseline + Gate

For a focused MIP-only regression loop (similar to dual-focused flows), use the
committed regression corpus at `tests/perf/mip_regression_corpus.csv` and the
dedicated scripts below.

Generate/update the committed MIP baseline CSV:

```bash
python3 tests/perf/generate_mip_regression_baseline.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib
```

Default outputs:
- `tests/perf/baselines/mipx_mip_regression_small_seed1_t1_stable.csv`
- `tests/perf/baselines/mipx_mip_regression_small_seed1_t1_stable_meta.json`

Run MIP self-regression gate against committed baseline (strict `work_units`):

```bash
python3 tests/perf/run_mip_regression_gate.py \
  --candidate-binary ./build/mipx-solve
```

Or compare candidate vs a baseline binary instead of committed CSV:

```bash
python3 tests/perf/run_mip_regression_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve
```

When `--baseline-binary` is provided, it takes precedence over `--baseline-csv`.

## Determinism Suite

Validate deterministic reproducibility at fixed seed in both single-thread
and configured multi-thread mode:

```bash
python3 tests/perf/run_determinism_suite.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --instances p0201,gt2,flugpl \
  --runs 5 \
  --single-threads 1 \
  --multi-threads 4 \
  --solver-arg --quiet
```

Artifacts:
- `determinism_detail.csv`
- `determinism_summary.csv`
- `determinism_summary.md`

The command exits non-zero if any `(instance, profile)` is unstable.
Use `--strict-metrics` to additionally require node/iteration/work-unit
equality across runs.
`time_seconds` remains in detail CSV for telemetry only and is not part of
deterministic stability checks.

## Benchmark Matrix Runner

Run the full `solver x time x threads x mode` matrix and generate artifacts:

```bash
python3 tests/perf/run_benchmark_matrix.py \
  --mipx-binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --solvers mipx \
  --modes deterministic,opportunistic \
  --threads 1,4 \
  --time-limits 30,120 \
  --instances p0201,gt2,flugpl \
  --solver-arg --quiet
```

Optional HiGHS rows:

```bash
python3 tests/perf/run_benchmark_matrix.py \
  --mipx-binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --solvers mipx,highs \
  --highs-binary highs \
  --instances p0201,gt2,flugpl \
  --solver-arg --quiet
```

Artifacts:
- `matrix_detail.csv`
- `matrix_summary.csv`
- `matrix_summary.md`

## Parameter Sweep Runner

Sweep common MIP controls and rank configurations with structured outputs:

```bash
python3 tests/perf/run_param_sweep.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --instances p0201,gt2,flugpl \
  --search-profiles stable,default,aggressive \
  --parallel-modes deterministic,opportunistic \
  --cuts on,off \
  --presolve on,off \
  --threads 1 \
  --time-limit 30 \
  --solver-arg --quiet
```

Artifacts:
- `sweep_detail.csv`
- `sweep_summary.csv`
- `sweep_summary.md`

## LP Sequence Replay (column-generation masters, #267)

`mipx-lpseq-replay` (built with the CLI) replays a recorded LP and its
incremental edits on mipx's LP solvers. It checks every solve against the
recorded status and objective.

```bash
./build/mipx-lpseq-replay tests/data/lpseq/grid1 \
    --arm dual-warm --arm dual-cold --arm barrier --arm barrier-hsd --arm pdlp \
    [--barrier-ne dense|sparse] [--primal-devex|--no-primal-devex] [--primal-bound-perturbation] \
    [--pricing auto|dse|devex] [--warm-box-phase1|--no-warm-box-phase1] \
    [--warm-exact-dse-init|--no-warm-exact-dse-init] \
    [--dse-retain-weights|--no-dse-retain-weights] [--dse-exact-pivot-weight|--no-dse-exact-pivot-weight] \
    [--dse-exact-init] [--dse-fallback cost|highs] [--auto-dse-each-solve|--no-auto-dse-each-solve] \
    [--dual-option NAME=VALUE]... [--csv out.csv] \
    [--dual-stats-csv dual.csv] [--refactor-csv refactor.csv] [--edit-csv edit.csv] [--work-csv work.csv] \
    [--edit-dual-infeas] [--path-csv path.csv]
```

The version 1 format is implemented in [`lpseq_format.h`](lpseq_format.h).
Each sequence directory requires three files.

- `manifest.txt` contains `key = value` lines and requires
  `format = lpseq 1`. If present, `sense` must be `min` and `obj_offset`
  must be zero. The replayers ignore other keys. `backend` identifies the
  recording solver and settings, and `tol_primal` and `tol_dual` give its
  feasibility tolerances. `snapshot_every` gives the optional snapshot
  interval in solves, with 0 indicating no extra snapshots.
  For an existing version 1 recording with a different
  format value, replace that line with `format = lpseq 1` before replay.
- `master_0000.mps` holds the LP at its first solve in free MPS, with rows
  `r<i>` and columns `c<j>` named by zero-based index. Data lines can
  start in column 1. The only `N` row is the objective. Free constraint
  rows would be dropped by the MPS reader and shift subsequent indices.
- `ops.txt` has whitespace-separated records with zero-based indices into
  the current LP. Real numbers are written with `%.17g` precision. Each
  edit starts with an operation and a count `k`.

  | Operation | Data after `k` |
  | --- | --- |
  | `add_cols` | `k` following lines of `cost lower upper nnz` and `nnz` `(row value)` pairs |
  | `add_rows` | `k` following lines of `lower upper nnz` and `nnz` `(column value)` pairs |
  | `del_cols`, `del_rows` | `k` indices on the same line |
  | `col_bounds`, `row_bounds` | `k` `(index lower upper)` triples on the same line |
  | `col_costs` | `k` `(column cost)` pairs on the same line |
  | `coeffs` | `k` `(row column value)` triples on the same line |

  Adds append rows or columns in order. Within one item, each nonzero
  position must appear only once. Deletes compact the remaining indices in
  order and merge repeated delete indices. `coeffs` replaces each listed
  value and requires distinct positions. Bounds can use `-inf` for a
  missing lower bound or `inf` for a missing upper bound.

  Start with the solve for `master_0000.mps`, then record edits before the
  solves they affect. The record `solve <seq> <status> <obj> <iters> <secs>`
  uses status `optimal`, `infeasible`, `unbounded` or `error`. Iteration
  count and seconds describe the recording run.

With a positive `snapshot_every = K`, optional `master_NNNN.mps` files
capture the LP just before each later solve whose number is a multiple of
K, with all preceding edits applied. Replayers use the initial snapshot
and `ops.txt`.

Arms: `dual-warm` keeps one dual simplex and applies each change to it, so its
basis carries over (a `coeffs` change, which `LpSolver` has no call for,
reloads it, flagged in the `reloaded` column); `dual-cold`, `barrier`,
`barrier-hsd` (the homogeneous self-dual loop of #370) and `pdlp` load the
LP afresh for every solve. `--barrier-ne dense|sparse` runs both barrier
arms on that CPU normal-equations factor, as `mipx-solve --barrier-ne X
--no-gpu` does. Without it they take the default: `barrier` the GPU when
there is one, `barrier-hsd` always the CPU (the HSD loop has no GPU path),
on the normal equations or the augmented system as the LP's density picks.
One CSV line per solve and arm:
`seq,arm,status,objective,recorded,rel_err,iterations,seconds,reloaded`.
Exit 0 when every solve matches the recorded status and objective (relative
to max(1, |recorded|), `--rel-tol` 1e-6, `--pdlp-rel-tol` 1e-4), 1 when one
does not, 2 on a format error.

`--primal-devex` and `--primal-bound-perturbation` enable the corresponding
options for both dual arms. Without either `--primal-devex` or
`--no-primal-devex`, the replay uses the solver's default
(`DualSimplexOptions::enable_primal_devex`, on since #609).
`--warm-box-phase1` and `--no-warm-box-phase1` (#664) set
`DualSimplexOptions::warm_box_phase1` (on by default since #774), which
matters only to `dual-warm`: a warm start whose reduced costs ask for
a bound some nonbasic lacks then runs the box dual phase 1 from that basis
before the main pass. `--warm-exact-dse-init` and
`--no-warm-exact-dse-init` (#774) set
`DualSimplexOptions::warm_exact_dse_init` (on by default), again only for
`dual-warm`: a warm solve after rows or columns were added or
removed starts DSE pricing with exact weights, as HiGHS does, and
recomputes only those not known to be exact (#829), such as the ones the edit,
or a primal pivot before it, changed.
Use separate replays to compare each option with
the default. `--dual-stats-csv` writes one row per solve and dual arm to a
separate file with these columns.

```text
seq,arm,added_columns,dual_pivots,primal_pivots,primal_degenerate_pivots,primal_bound_perturbation_activations,box_phase1_iterations
```

`box_phase1_iterations` counts the box dual phase 1's iterations, which the
pivot counts include (0 when it did not run).

`added_columns` counts all `add_cols` entries since the previous solve,
excluding columns loaded from the initial snapshot. To measure warm primal
pivots per added column, sum `primal_pivots` and `added_columns` over
`dual-warm` solves with added columns and divide the totals.

`--refactor-csv FILE` (#517) writes one row per solve and dual arm with the
solve's basis factorizations by trigger, the fields of
`DualSimplexSolver::RefactorStats` (see its comments in `dual_simplex.h`):

```text
seq,arm,iterations,cold_start,start,update_limit,update_cost,update_work,growth,ft_unstable,pivot_rejected,pivot_mismatch,empty_ratio_test,no_bfrt_group,ray_guard,singular_recovery,degenerate_stall,bfrt_high_flip,stall_restart,cold_restore,unscaled_cleanup,edits
```

`start` counts each pass's first factorization (a warm solve's cold retry
and the unscaled clean-up's re-solve add one), `cold_start` is 1 when a pass
started from a crash basis, and `edits` counts the factorizations the edit
calls since the previous solve made (`removeCols` swapping a basic column
out).

`--edit-csv FILE` (#442) times `dual-warm`'s edit calls, which the solve
timer leaves out, one row per op (none for `coeffs`, whose reload the solve
row's `reloaded` flags):

```text
after,arm,op,items,basic,seconds
```

`after` is the seq of the last solve (`-` before the first), `items` the
columns, rows or entries the op changes, and `basic`, for `del_cols`, how many
of the deleted columns were basic (read before the call, outside its time).
A basic deletion swaps in logicals on a fresh factorization, so it costs a
refactorization more than a nonbasic one. Since #785 a dual ratio test picks
the variable that comes in, logical or structural, and prices the basis once
more for it.

`--edit-dual-infeas` (#784, with `--edit-csv`) adds three columns, all read
outside the op's time:

```text
after,arm,op,items,basic,seconds,repairs,dual_inf,dual_inf_sum
```

`repairs` is the deletions a kept basis has to repair (read before the
call): for `del_cols` the deleted basic columns (as `basic`), for `del_rows`
the deleted rows whose logical was nonbasic, each a repair pivot when the
basis is kept on row removal (else the row removal drops the basis).
`dual_inf` counts the nonbasic reduced costs of the wrong sign for their
status beyond 1e-7, boxed variables included, and `dual_inf_sum` adds up
their magnitudes, in the units the solver holds (minimizing; scaled while
the model is), from `DualSimplexSolver::measureDualInfeasibility()` on a
copy of the solver (refactorized there, so the replay's path is unchanged).
Both are `-` where the solver has no basis, e.g. after a row removal that
dropped it, and after a `coeffs` op until the next solve reloads the model.
Read the rows of one round in order: the change across an op is what it did
to the warm start the next solve sees. The first op's baseline, not printed,
is what the solve before it left: after an Optimal solve, dual feasible
within that solve's own tolerances and units, which need not read 0 here;
after any other status, possibly dual infeasible already.

`--pricing auto|dse|devex` (#662) sets `DualSimplexOptions::pricing` for both
dual arms: `auto` (the default) is dual steepest edge with its fallback to
Devex, `dse` is steepest edge without the fallback, `devex` is Devex alone.
It changes the dual's leaving-row rule and leaves the ratio test alone. The
BFRT mode, whose unset value follows `pricing` (`bfrtEnabled()` and
`adaptiveBfrtEnabled()` in `dual_simplex.h`), keeps the default rule's value.
So `dse` and `devex` here are not `mipx-solve --dual-pricing dse|devex`, which,
without a BFRT flag of their own (`--dual-bfrt`, `--dual-adaptive-bfrt`), also
switch BFRT to its adaptive gate. `dse` keeps pure DSE's logical jitter
(`logicalJitterEnabled()`, #642), its guard against cycling. The primal phase
of a warm solve keeps its own pricing (`--primal-devex`).

The DSE weight options (#665) set the `DualSimplexOptions` fields of the same
names for both dual arms, leaving `DualSimplexOptions{}`'s defaults (since
#666 kept and exact pivot weights on and the `highs` rule; exact
initialization off) when not given, as `mipx-solve`'s
`--dual-retain-dse-weights`, `--dual-dse-exact-pivot-weight` and
`--dual-dse-fallback` do: `--dse-retain-weights` and `--no-dse-retain-weights`
(`retain_dse_weights`), `--dse-exact-pivot-weight` and
`--no-dse-exact-pivot-weight` (`dse_exact_pivot_weight`), `--dse-exact-init`
(`dse_exact_init`) and `--dse-fallback cost|highs` (`dse_fallback_rule`, which
only `auto` reads). `--no-dse-retain-weights --no-dse-exact-pivot-weight
--dse-fallback cost` is the setting before #666.

`--auto-dse-each-solve` and `--no-auto-dse-each-solve` (#775) set
`DualSimplexOptions::auto_dse_each_solve` for both dual arms, its default (on
since #775) when neither is given. It matters only to `dual-warm` under `auto`:
each warm solve starts on DSE (exact weights, with kept weights), and with
`--no-auto-dse-each-solve` on the Devex an earlier solve fell back to.

`--dual-option NAME=VALUE` (#779), repeatable, sets any
`DualSimplexOptions` field by its member name for both dual arms, after all
the flags above, so a setting with no flag of its own can be benchmarked
(`--dual-option warm_box_phase1=on --dual-option pricing=devex`).
`mipx-solve --dual-option` does the same for an LP solve, after its other
`--dual-*` flags. Bools take `on|off|true|false|1|0`, the optional bools
also `unset`, numbers any finite value (no range check: a value a tool's
own flag refuses is taken), and the enums the names
`mipx::setDualSimplexOption` (`dual_simplex_option_names.h`) lists; an
unknown name or a value that does not parse is refused before anything
runs. In the replay `--pricing dse` and `--dual-option pricing=dse` both
keep the default rule's BFRT mode, which `dualOptions` sets before either;
add `--dual-option enable_bfrt=unset --dual-option
enable_adaptive_bfrt=unset` to let it follow the pricing, as it does under
`mipx-solve --dual-pricing` and `--dual-option pricing=...` alike.

On a MIP (#811) `mipx-solve --dual-option` sets the field on the options the
search's LPs start from, `DualSimplexOptions::mip()`, again after the other
`--dual-*` flags a MIP takes; a field that none of them names keeps its
`mip()` value, so `pricing=auto` or `dse` prices with an LP's steepest edge
fields, but `pricing=dse` keeps `mip()`'s bound flips. A MIP prints no
`--dual-path-stats` lines, so the options that only count for them
(`actual_work_counter`) show nothing there.
All dual simplex solves of the search take it: the root (racing root
included), nodes, strong branching, heuristics, parallel workers and
sub-MIPs. The simplex that cleans up after a barrier root does not, the one
after a PDLP root has `warm_box_phase1` and `lu_work_refactor_ratio` off,
and the search sets its own time limits over `max_solve_seconds` and keeps
`final_primal_tolerance` and `final_dual_tolerance` off (#695).

`--work-csv FILE` (#662) writes one row per solve and dual arm with the
solve's seconds by phase, from `DualSimplexSolver::ActualWorkStats` (see its
comments in `dual_simplex.h`), the iteration of its first DSE-to-Devex
fallback (`-1` for none), and its fallbacks by reason
(`DualSimplexSolver::DseFallbackStats`, #665):

```text
seq,arm,iterations,rebuild_s,pricing_s,row_solve_s,row_price_s,ratio_test_s,column_solve_s,flip_update_s,primal_update_s,dual_update_s,weight_update_s,weight_init_s,lu_update_s,other_s,dse_fallback_iteration,dse_fallbacks_cost,dse_fallbacks_degenerate,dse_fallbacks_density,dse_fallbacks_weight_error,dse_exact_inits,dse_init_rows,dse_init_kept_rows
```

`weight_init_s` is the time of the DSE weight initializations. The last three
columns (`DualSimplexSolver::DseInitStats`, #829) count the solve's exact
ones, the rows they computed, at a BTRAN each, and the rows they kept, whose
weight was known to be exact.

It turns on `actual_work_counter` and `actual_work_times` for the dual arms.
The counters leave the pivots unchanged, but reading the clock in every phase
adds its own time to each solve, so compare the `--csv` seconds of two replays
only when both ran with `--work-csv` or neither did.

`--path-csv FILE` (#773) writes one row per solve and dual arm with the
solve's path, to set a warm re-solve beside a cold one and beside HiGHS's
phase counts (`--dev-log` below):

```text
seq,arm,iterations,added_columns,cold_start,devex_at_entry,dual_pivots,primal_pivots,retry_iterations,box_phase1_iterations,dual_degenerate_pivots,primal_degenerate_pivots,cost_perturbed,cost_shifted_columns,stall_cost_perturbations,cost_perturbation_removals,first_cost_perturbation_removal,cleanup_phases,final_dual_pricings,first_final_dual_pricing,bound_flips,dse_fallbacks,first_fallback_iteration,devex_stall_switches,dse_solve_restarts,reach_only_cleanup,cold_fallback,fallback_warm_iterations
```

`added_columns` counts the columns added since the previous solve, and
`dse_fallbacks` sums the solve's DSE-to-Devex fallbacks over their reasons.
The rest are fields of `DualSimplexSolver::DegeneracyStats` and
`DseFallbackStats` (see their comments in `dual_simplex.h`), but for
`devex_at_entry`, which the replay infers rather than reads: under `auto`
pricing a solver that fell back to Devex starts each later solve on Devex
until one starts cold, so a `dual-warm` row has 1 there after any earlier
fallback (or switch back to DSE after a Devex stall) not followed by a cold
start, unless `auto_dse_each_solve` started it on DSE: `dse_solve_restarts`
is then 1. A `dual-cold` row has 0 unless `--pricing devex`.
The last three are `BasisStartStats`' (#804): whether a warm optimum refuted
only by reach pricing went to the unscaled clean-up, whether the warm verdict
was given to the cold retry, and the iterations spent before that retry. A
`dual-warm` row with `cold_start` 1 and `cold_fallback` 0 started cold some
other way: with no basis to start from (the first solve, a reload, or an edit
that dropped the basis), or in `solve()`'s cold re-solve of an Infeasible it
does not trust (#539, #609, #614).

`mipx-lp-edit-bench` (`EXCLUDE_FROM_ALL`; `cmake --build build --target
mipx-lp-edit-bench`) does the same for the solvers the replay loads afresh:
on a kept barrier (presolve on and off) and PDLP solver, rounds of cost and
row-bound edits, each round's edits timed against its solve:

```bash
./build/mipx-lp-edit-bench LP.mps ROUNDS EDITS [barrier-p|barrier-np|pdlp]...
```

`tests/data/lpseq/grid1` contains nine restricted masters generated in-tree
from the public CommaLAB grid1 instance. CTest replays it on `dual-warm`,
`dual-cold`, `barrier` and `pdlp` with primal Devex off and on. It also
tests bound perturbation and the dual stats CSV, and replays grid1 and the
edits sequence on `barrier-hsd` with each `--barrier-ne` factor. See the
[fixture recipe](../data/lpseq/grid1/README.md) for regeneration.

**The HiGHS side** (#268): configure with `-DMIPX_BENCH_HIGHS=ON` (OFF by
default; fetches HiGHS v1.16.1 with HiPO, needs a BLAS such as
libopenblas-dev) to build `mipx-lpseq-replay-highs`. It reads the ops with
the same parser (`lpseq_format.h`) and writes the same CSV, on HiGHS
through its API, one thread unless `--threads N`:

```bash
./build/mipx-lpseq-replay-highs tests/data/lpseq/grid1 \
    --arm simplex-warm --arm primal-warm --arm simplex-cold --arm ipx-cold --arm hipo-cold \
    [--presolve] [--threads N] [--dual-edge-weight choose|devex|dse] [--csv out.csv] \
    [--dev-log highs.log]
```

`simplex-warm` (dual) and `primal-warm` keep one `Highs` across the changes.
The `-cold` arms solve each LP on a fresh one (IPX and HiPO without
crossover, held to `--ipm-rel-tol` 1e-5). Presolve is off unless `--presolve`.
The mipx library never links HiGHS.

`--dual-edge-weight choose|devex|dse` (#662) sets HiGHS's
`simplex_dual_edge_weight_strategy` for every arm (-1, 1 or 2): `choose`, the
default, starts on steepest edge and may switch to Devex; `devex` and `dse`
fix the rule. Pair `dse` or `devex` with the same mipx `--pricing` to compare
iteration counts under one dual pricing rule. The two defaults do not pair.
mipx's `auto` leaves DSE by `DualSimplexOptions::dse_fallback_rule` (DSE's
share of the work by default), and HiGHS's `choose` leaves it by its own
switch.

`--dev-log FILE` (#773) writes HiGHS's developer log (`log_dev_level` 1) of
every solve to FILE, each after a line `# solve SEQ ARM`. The warm arms'
start-up banner comes before the first, and what a warm arm logs while the
changes between two solves are applied ends the earlier solve's last
section, whichever arm's that is. Its `Simplex
iterations:` line splits the solve's iterations into dual phase 1 and 2
(`DuPh1`, `DuPh2`) and primal phase 1 and 2 (`PrPh1`, `PrPh2`, the clean-up
after the dual), and it says when the DSE weights are computed afresh. The
logging adds its own time to every solve, so time no replay with it.

`--threads N` sets HiGHS's `threads` option for every arm; it speeds up HiPO
and `pami-warm`, which is `simplex-warm` on HiGHS's parallel dual simplex
(PAMI, `simplex_strategy` 3). The serial dual of `simplex-warm` stays serial:
in HiGHS 1.16 `parallel=on` does not switch it to PAMI. `--threads` sets the
workers, not PAMI's width, which stays at HiGHS's `simplex_max_concurrency`
(8): `pami-warm` at `--threads 1` is still PAMI, on one worker, not the serial
dual. Time `pami-warm` only on otherwise idle CPUs: sharing them with a build
made a small sequence about 100 times slower.

## Barrier LP Comparison (mipx vs HiGHS IPX vs cuOpt)

For LP barrier-focused comparisons (CPU/GPU and cross-solver):

```bash
python3 tests/perf/run_barrier_lp_compare.py \
  --mipx-binary ./build/mipx-solve \
  --instances-dir tests/data/netlib \
  --output /tmp/barrier_lp_compare.csv \
  --repeats 3 \
  --threads 1 \
  --time-limit 60 \
  --disable-presolve \
  --force-mipx-gpu
```

This emits one CSV row per `(instance, solver)` with:
- `solver in {mipx_barrier_cpu, mipx_barrier_gpu, highs_ipx, cuopt_barrier}`
- `time_seconds, iterations, status, objective, work_units`

Notes:
- `--disable-presolve` isolates barrier-kernel behavior and avoids presolve skew.
- `--force-mipx-gpu` sets `--gpu-min-rows 0 --gpu-min-nnz 0` so the GPU path is always exercised.
- `--relax-integrality` solves LP relaxations for MIP instances (e.g., MIPLIB `.mps.gz`) in all solvers.

To compare mipx against HiGHS CLI, use `--metric time_seconds` and one of
the stored HiGHS baseline CSV files as `--baseline`.
These comparisons are informational (cross-solver wall-clock), not strict
no-regression gates.

## Barrier Self-Regression Gate

Dedicated barrier workflow (candidate vs committed barrier baselines):

```bash
python3 tests/perf/run_barrier_lp_regression_gate.py \
  --candidate-binary ./build/mipx-solve \
  --instances-dir tests/data/netlib
```

Shell wrapper:

```bash
./tests/perf/run_barrier_lp_regression_gate.sh \
  --candidate-binary ./build/mipx-solve \
  --instances-dir tests/data/netlib
```

Exploratory candidate-vs-binary comparison remains available:

```bash
python3 tests/perf/run_barrier_lp_regression_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve \
  --instances-dir tests/data/netlib
```

Enforced by default:
- algorithmic regression gate on `work_units` for the committed GPU barrier lane
- default instance set is the curated forced-GPU stable subset:
  - `adlittle, afiro, blend, sc50b, share2b, stocfor1`
- default baseline source is `tests/perf/baselines/mipx_barrier_gpu_netlib_small.csv`

Opt-in checks:
- separate wall-clock bands for:
  - GPU barrier lane

Current policy:
- CUDA builds default to GPU barrier execution and do not fall back to CPU at runtime
- non-CUDA builds may still use CPU barrier backends
- CPU barrier regression lanes are not part of the default workflow until CPU baselines are usable

Key flags:
- `--all-available-instances`: use all available selected instances instead of the curated GPU stable set
- `--enable-wall-clock-bands`: enable the optional wall-clock regression checks
- `--simd-wall-clock-max-regression-pct`
- `--gpu-wall-clock-max-regression-pct`
- `--work-min-common-instances`
- `--wall-clock-min-common-instances`

## PDLP LP Comparison (mipx vs cuPDLPx vs HiGHS vs cuOpt)

For LP PDLP-focused comparisons, `cuPDLPx` is the primary external reference.
The tracked compare harness supports CPU/GPU `mipx` rows plus optional
`cuPDLPx`, HiGHS, and cuOpt rows:

```bash
python3 tests/perf/run_pdlp_lp_compare.py \
  --mipx-binary ./build/mipx-solve \
  --cupdlpx-binary /path/to/cupdlpx \
  --instances-dir tests/data/netlib \
  --output /tmp/pdlp_lp_compare.csv \
  --repeats 3 \
  --threads 1 \
  --time-limit 60 \
  --disable-presolve \
  --force-mipx-gpu
```

This emits one CSV row per `(instance, solver)` with:
- `solver in {mipx_pdlp_cpu, mipx_pdlp_gpu, cupdlpx, highs_pdlp|highs_ipx, cuopt_pdlp}`
- `time_seconds, iterations, status, objective, work_units, backend`

Notes:
- `--cupdlpx-binary` or `MIPX_CUPDLPX_BINARY` enables standalone `cuPDLPx` rows.
- If `cuPDLPx` is not configured, the generic compare run skips it cleanly.
- `--time-limit` is enforced as an external wall-clock cap by the harness so cross-solver PDLP runs remain comparable even though `mipx` PDLP CLI time-limit plumbing is still incomplete.
- `backend` records actual `mipx` PDLP execution (`cpu` or `gpu`) when available, so the auto-GPU lane can be separated from threshold-driven CPU fallback.
- `--no-mipx-cpu` or `--no-mipx-gpu` lets you benchmark only the relevant lane.
- `--mipx-opt-norms l2,linf` runs each `mipx` lane once per termination norm (default `l2`). The L2 rows keep the plain name, the Linf rows end in `_linf`.
- `--disable-presolve` isolates PDLP-kernel behavior and avoids presolve skew.
- `--force-mipx-gpu` sets `--gpu-min-rows 0 --gpu-min-nnz 0` so the GPU path is always exercised.
- `--highs-ipx` forces HiGHS IPX instead of attempting HiGHS PDLP.
- `--relax-integrality` is supported for `mipx`, HiGHS, and cuOpt. The standalone `cuPDLPx` lane in this harness is LP-only.

### Termination norm: L2 or Linf (#150)

**Policy:** headline PDLP numbers, and the default (`--pdlp-opt-norm l2`), use
L2. Use Linf rows beside them when the other solver stops on Linf, and never
compare an L2 row with another solver's Linf row. The `work_units` regression
gate below and the LP instance gate run both norms.

With the default restart rules the norm enters only the stopping tests of the
main loop and of polishing, so both norms follow the same iterates until one
stops. (`restart_kkt_decay`, off by default, also reads it.) Those tests are not
the only condition: a point must also have a small enough gap and pass
`acceptsPoint()`, which checks each row on its own and reads no norm. Where one
of these is the last to hold, both norms stop at the same iteration.

The CPU comparison behind this (2026-12-16): the 90 Netlib LPs with a reference
in `netlib.solu`, presolve on, one thread per solve, 60 s limit, two passes with
the pair order flipped. It ran on a shared Apple M5 Pro (6 + 12 cores of two
speeds, four solves at once), so read the iterations, not the times, and compare
neither with another machine's. An iteration count depends on the load too when
the time limit cuts a run or its polishing short.

| | L2, pass 0 / 1 | Linf, pass 0 / 1 |
|---|---|---|
| Solved | 73 / 73 | 73 / 73 |
| `match_1e-6` | 68 / 68 | 68 / 67 |
| `match_1e-4` | 5 / 5 | 5 / 6 |
| `disagree` | 0 / 0 | 0 / 0 |
| `dnf` | 17 / 17 | 17 / 17 |

- Iterations, Linf over L2 on the LPs both solved: geomean 0.997 and 1.002 in
  the two passes. To the first convergence, before polishing: 1.000, with the
  same count on 63 of 72 and 64 of 73.
- No LP is solved by one norm only. pilotnov and d2q06c differed in pass 0
  because they run into the 60 s limit; at 300 s both norms solve both.
- The largest differences come from how long polishing runs: share2b 235000
  iterations under L2 and 156600 under Linf, fit1p 319200 and 365800, forplan
  about 3.27M and 3.88M. woodw shows a larger one in pass 1 (264081 and 410049)
  only because the limit cut its polishing: at 300 s both norms take 488400.
- Solution quality is alike. etamacro is the one LP whose class the norm
  decides: relative objective error 6.9e-7 under L2, 1.4e-6 under Linf, which
  stops without polishing.

GPU runs under both norms are not part of this comparison. On a CUDA host the
test "CPU and GPU stop on the requested norm" checks that the GPU reads the norm,
and "GPU and CPU produce matching objectives" and "GPU convergence includes
partial row and column blocks" check the objective under both.

PDLP self-regression gate (candidate vs baseline mipx binaries):

```bash
python3 tests/perf/run_pdlp_lp_regression_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve \
  --netlib-dir ./tests/data/netlib
```

This default run enforces strict PDLP algorithmic regression (`work_units`),
once per termination norm (`--norms`, default `l2,linf`), on:
- `mipx_pdlp_cpu` and `mipx_pdlp_cpu_linf`
- `mipx_pdlp_gpu` and `mipx_pdlp_gpu_linf` (forced GPU thresholds)

The wall-clock gates below run L2 only: the norm decides when PDLP stops, not
what an iteration costs.

Enable wall-clock gates (SIMD/AVX proxy, multithread probe, GPU):

```bash
python3 tests/perf/run_pdlp_lp_regression_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve \
  --netlib-dir ./tests/data/netlib \
  --wall-clock-gate \
  --wall-mt-threads 8
```

Wall-clock notes:
- CPU single-thread gate uses `time_seconds` as a SIMD/AVX proxy.
- CPU multi-thread gate is auto-skipped if the PDLP LP path reports single-thread execution.
- Forced-GPU gate is auto-skipped if backend probing does not report `PDLP backend: GPU`.

MIP comparison example (same instance set as HiGHS MIP baseline):

```bash
python3 tests/perf/run_miplib_mip_bench.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --output /tmp/mipx_mip_candidate_highsset.csv \
  --repeats 1 \
  --threads 1 \
  --time-limit 30 \
  --instances p0201,gt2,flugpl \
  --solver-arg --quiet

python3 tests/perf/check_regression.py \
  --baseline tests/perf/baselines/highs_mip_miplib_small.csv \
  --candidate /tmp/mipx_mip_candidate_highsset.csv \
  --metric time_seconds \
  --max-regression-pct 100000 \
  --min-common-instances 3
```

## Dual Correctness Investigation (Step 35)

Deterministic status/objective cross-check for `mipx --dual` against Netlib
`.solu` references plus HiGHS simplex:

```bash
python3 tests/perf/run_dual_correctness_investigation.py \
  --mipx-binary ./build/mipx-solve \
  --netlib-dir tests/data/netlib \
  --solu-file tests/data/netlib/netlib.solu \
  --corpus tests/perf/netlib_dual_corpus.csv \
  --output /tmp/dual_correctness.csv \
  --summary /tmp/dual_correctness_summary.md \
  --time-limit 60 \
  --threads 1 \
  --disable-presolve
```

Output columns include:
- `mipx_status`, `mipx_objective`, `highs_status`, `highs_objective`
- `classification` (`ok`, `false_infeasible`, `false_unknown_or_error`,
  `objective_mismatch`, ...)
- `mipx_signature` (first useful error fingerprint, e.g. singular LU path)

The script exits nonzero when hard mismatches remain.

## Mittelman Benchmarks

Benchmark configuration matching Hans Mittelman's optimization benchmarks
(https://plato.asu.edu/bench.html). These are the industry-standard benchmarks
used to compare LP/MIP solvers.

### Instance Sets

**LP (LPopt):** ~49 publicly known instances from Mittelman's LP benchmark
(65 total, 16 undisclosed). Sources: Netlib, MIPLIB LP relaxations, Meszaros
collection, and Mittelman's own test set.

**MIP (MILP):** The full MIPLIB 2017 benchmark set (240 instances), the same
instances used by Mittelman. A curated ~50-instance subset is available for
faster testing (instances HiGHS can solve in <30 min).

### Download Instances

```bash
# Quick: Mittelman LP curated subset (~20 instances)
./tests/data/download_mittelman_lp.sh

# Full: all publicly known Mittelman LP instances
./tests/data/download_mittelman_lp.sh --full

# MIPLIB 2017 benchmark set (240 instances, used by Mittelman for MILP)
./tests/data/download_miplib.sh --mittelman

# MIPLIB Mittelman-solvable subset (~50 instances, good for HiGHS comparison)
./tests/data/download_miplib.sh --mittelman-small

# All Mittelman sets at once
./tests/data/download_test_instances.sh --mittelman
```

### Mittelman Parameters

| Parameter     | LP (LPopt)  | MIP (MILP)   |
|---------------|-------------|--------------|
| Time limit    | 15000s      | 7200s (2h)  |
| Threads       | 1           | 8            |
| Gap tolerance | N/A         | 1e-4         |
| Instance set  | 65 mixed    | 240 MIPLIB   |

### Running Mittelman Benchmarks

```bash
# LP benchmark (Mittelman LPopt-style):
python3 tests/perf/run_mittelman_lp_bench.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --output /tmp/mittelman_lp.csv \
  --solver-arg --dual \
  --solver-arg --no-presolve \
  --solver-arg --relax-integrality \
  --solver-arg --quiet

# MIP benchmark (Mittelman MILP-style):
python3 tests/perf/run_mittelman_mip_bench.py \
  --binary ./build/mipx-solve \
  --miplib-dir ./tests/data/miplib \
  --output /tmp/mittelman_mip.csv \
  --threads 8 \
  --time-limit 7200 \
  --solver-arg --quiet
```

### Full Mittelman Regression Gate

Self-regression (candidate vs baseline mipx on work_units):

```bash
python3 tests/perf/run_mittelman_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-binary /tmp/mipx_main/build/mipx-solve
```

Compare against HiGHS (informational, time_seconds):

```bash
python3 tests/perf/run_mittelman_gate.py \
  --candidate-binary ./build/mipx-solve \
  --baseline-lp-csv tests/perf/baselines/highs_lp_mittelman.csv \
  --baseline-mip-csv tests/perf/baselines/highs_mip_mittelman.csv \
  --metric time_seconds \
  --max-regression-pct 100000
```

### Bounded MIP Gap Summary

The [bounded MIP corpus](mittelman_mip_corpus.csv) names the eleven MIPLIB 2017
instances used by the gap-summary script. Each row links directly to its
compressed MPS file. From the repository root, fetch exactly those files:

```bash
mkdir -p tests/data/mittelman_mip
tail -n +2 tests/perf/mittelman_mip_corpus.csv |
  while IFS=, read -r instance source notes; do
    curl --fail --location --remove-on-error \
      --output "tests/data/mittelman_mip/${instance}.mps.gz" "$source" || exit 1
  done
```

For the bounded configuration in [#135](https://github.com/spoorendonk/mipx/issues/135),
use a CPU Release build with TBB enabled, 15 seconds per instance, eight solver
threads, deterministic parallel mode, seed 1, relative gap tolerance `1e-4` and
one repeat. Use the tracked corpus directly to collect mipx results:

```bash
python3 tests/perf/run_mittelman_mip_bench.py \
  --binary ./build/mipx-solve \
  --miplib-dir tests/data/mittelman_mip \
  --corpus tests/perf/mittelman_mip_corpus.csv \
  --output /tmp/mipx_mittelman_bounded.csv \
  --time-limit 15 --threads 8 --gap-tol 1e-4 --repeats 1 \
  --solver-arg=--parallel-mode --solver-arg=deterministic \
  --solver-arg=--seed --solver-arg=1 --solver-arg=--quiet
```

The runner checks that every file in the corpus is present before solving. It
writes one row per instance with status, elapsed solve time, nodes, work units
and LP iterations. For a mipx-vs-HiGHS comparison using the same corpus:

```bash
python3 tests/perf/run_mip_gap_summary.py \
  --binary ./build/mipx-solve \
  --miplib-dir tests/data/mittelman_mip \
  --threads 8 \
  --time-limit 15 \
  --solver-arg=--parallel-mode --solver-arg=deterministic \
  --solver-arg=--seed --solver-arg=1 --solver-arg=--quiet
```

This writes matching mipx/HiGHS CSVs plus `summary.md` and `summary.json`
to `/tmp/mipx_mip_gap_summary` by default.

### Generate Mittelman Baselines

```bash
# Both HiGHS and mipx baselines
python3 tests/perf/generate_mittelman_baselines.py

# HiGHS only
python3 tests/perf/generate_mittelman_baselines.py --highs-only

# mipx only
python3 tests/perf/generate_mittelman_baselines.py --mipx-only
```

Shell wrapper equivalent:
`./tests/perf/generate_mittelman_baselines.sh [--highs-only|--mipx-only]`.

All `tests/perf/run_*.sh` scripts are compatibility wrappers that forward to
the Python entrypoints shown above.

This writes:
- `tests/perf/baselines/highs_lp_mittelman.csv`
- `tests/perf/baselines/highs_mip_mittelman.csv`
- `tests/perf/baselines/mipx_lp_mittelman.csv`
- `tests/perf/baselines/mipx_mip_mittelman.csv`
