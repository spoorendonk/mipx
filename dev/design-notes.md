# Design notes

Notes on the MIP search, the LP code and the kernels under them that outlive
any one roadmap. Read them before you change either solver, a presolve or
solver default, the sparse storage, BLAS or SIMD code.

## MIP search

- **A restart never drops open nodes.** It resets the queue policy and keeps
  every unexplored node. Throwing queued nodes away turns the restart into a
  truncated search that can claim a false "optimal".
- **In-tree presolve runs only on models without continuous columns.** On
  mixed models it was unsound, so `MipSolver` fences it off there. Work that
  lifts the fence, or adds other propagation or presolve on mixed models, ships
  with checks against the `.solu` references (the instance gate, see
  `tests/perf/README.md`). Two passes do propagate rows there: the one before
  the node LP, whose bounds on integer columns `--node-propagation-loop` (on) and
  `--pre-lp-propagation-bounds` keep, as rounding makes those safe, and the one
  after reduced-cost fixing.
- **Do not widen the gate on the root portfolio's LP heuristics by default
  without new measurements.** The gate skips them at a root with more than 12
  fractional integer columns or more than 96 integer columns. In March 2026,
  raising it to 64/192 or 128/256 made MIPLIB `gen` materially worse.
- **Nodes, LP iterations and `work_units` are diagnostics.** They explain a
  result; a change is not judged by them alone.
- **Deterministic mode stays reproducible** from run to run at a fixed thread
  count, unless a time limit ends the solve or one of its stages. It is a tool
  for measuring and debugging, not a goal in itself.

## One thread only

What `MipSolver` leaves out when `num_threads_ > 1`, read in the code on
2026-12-30 (#1138). A feature that joins or leaves the list changes it in the same
commit; the check that it needs is in `tests/perf/README.md`, "Four-thread smoke".
What an entry gives is what it is for, not a measured gain: it *finds points*,
*tightens bounds* (the LP's or the global one) or *saves time* (cheaper nodes or
fewer of them).

On by default at one thread:

| Feature | Gives | On several threads |
|---|---|---|
| Conflict learning, all kinds | saves time: prunes and fixes | with `--parallel-conflicts` (off) |
| Rows and learned conflicts in turn before a node's LP (`--node-propagation-loop`) | tightens bounds and saves time | with `--parallel-conflicts` (off): each worker in a domain of its own, and it credits the clauses it used through its buffer |
| Finding the learned conflicts that act at a node by its changed bounds (`--conflict-watches`) | saves time: same search, fewer of them read | never: a read moves watches, so what a node reads, and where the work limit stops it, would depend on timing |
| Cuts at tree nodes (`--node-cuts`, `--node-tableau-cuts`) | tightens bounds | never |
| The root's cuts in the tree's LPs | tightens bounds | with `--parallel-root-cuts` (off) |
| Taking slack root cuts out of the LP and putting them back (`--root-cut-removal`) | saves time: smaller LPs | never |
| Tree presolve | tightens bounds | in the opportunistic mode; in the deterministic one with `--deterministic-tree-presolve` (off) |
| Dives for a first incumbent (`--incumbent-dive`) | finds points | never |
| RINS sub-MIPs at tree nodes (`--submip-rins`) | finds points | never |
| Sub-MIPs on integer columns linked by rows (`--submip-rows`) | finds points | never: the workers have no turn in which one solves a sub-MIP, and no shared count of the iterations that limit them |
| A node branching on the column its sibling chose (no option) | saves time: no new scoring | never |

Opt-in, and without effect on several threads unless the entry says otherwise:

- node order: `--plunge-depth` finds points and saves time, as a child's LP starts
  from its parent's; `--best-bound-interval` tightens the global bound;
  `--serial-node-policy` does either, by the policy;
- conflicts, even with `--parallel-conflicts`: `--conflict-back-off` saves time (its
  interval follows the whole search's counts),
  `--reconvergence-cuts` tightens bounds, and the conflicts that
  `--systematic-probing`, `--root-rapid-learning` and `--root-lp-lookahead` find at
  the root save time (their bounds are kept). `--conflict-lp-proofs`,
  `--conflict-ray-shortening`, `--conflict-replay` (the worker propagates again in
  a domain of its own) and `--conflict-activity-branching` do work with it
  (the workers read the scores of the last from their snapshot);
- restarts, which save time by a smaller tree: `--conflict-restart-threshold`,
  `--geometric-restarts`, `--incumbent-guided-restarts`,
  `--restart-branch-diversification`, `--restart-overhead-allowance`. The restart
  after nodes without a new incumbent, and the change of node order with them, also
  run in the deterministic mode, but not in the opportunistic one;
- branching, which saves time by a smaller tree: `--tree-branch-lookahead-probes`,
  `--inference-branch-score`, `--branch-cutoff-score`. The counters
  `--directional-inference`, `--inference-branch-coverage`, `--branch-cutoff-stats`,
  `--branch-subtree-history` and `--branch-dual-degeneracy` only report;
- `--tree-cuts` tightens bounds, and needs `--parallel-tree-cuts`, or
  `--tree-cut-propagation` in the deterministic mode.

A sub-MIP always runs on one thread, so it has all of these that its own defaults
turn on.

## Defaults

- `MipSolver` starts from `DualSimplexOptions::mip()`: the LP defaults but for
  Devex pricing with the bound flips of `Auto` (#1145, #1169) and
  `keep_start_factors` (#1162). It turns both final tolerances off on a MIP
  itself. So a new LP default reaches a MIP's LPs too: smoke it there.
- **A MIP's LPs start from the factors in memory** when these are of the same
  basis (#1162, `keep_start_factors`). A quarter of the time spent on factors
  went to such starts: a child right after its parent, and a node's LP solved
  again after reduced-cost fixing. The gain is small. On 24 held-out models, two
  permuted copies each, 60 s, one thread: 1.017 times the LP iterations a second
  with a standard error of 1.2 %, 28 of 48 runs solved against 26, and 0.962 of
  the time with one of 4.3 %. Strong branching freezes the factors, and updates
  on frozen ones take the product form, also in the node LP after it.
- **Fixed columns restart the root once in a solve** (#1186), and not up to ten
  times as before: a later restart fixed few columns more and solved the root LP
  again. On 17 permuted copies that restart at least twice, 120 s of CPU time, one
  thread: 0.875 of the instructions on the mean of the 16 solved by both, 0.908
  without the model that gains most, 12 better and 3 worse. The gain is on the
  location models, 0.764. On the nine of other kinds it is 0.97, and 1.04
  without swath2, with neos1 at 1.46 and neos-3083819-nubu at 1.37. irp, for which
  repeated restarts were kept, restarts once in each of the four orders tried.
  **On several threads it loses models** (#1217, left to #1218): the tree's LPs
  leave the root's cuts out there, so what the root gained reaches the tree only
  through the columns it fixed. On permuted copies, 4 threads, 60 s, solved with
  one restart against up to ten: 7 and 9 of 12 on three mik models, where only
  mik-250-20-75-2 loses, and 2 and 7 of 8 on beasleyC2 and p200x1188c. Main of
  2027-01-02, which restarts once, solves all 20 with `--parallel-root-cuts`.
- A presolve default belongs where it was measured. `PresolveOptions`' member
  defaults are an LP's under any method; a rule that only one LP method's
  panel or a MIP panel supports goes on in `PresolveOptions::dualSimplex()`,
  `barrier()` or `mip()`, not in its member default.
- **Four tree switches are on as one package** (#1108): node cuts with tableau
  cuts, probing until the best column is reliable, 1-UIP conflicts, and cliques
  at every node with no practical cap on the binaries. Measured together
  (#1084: 45 models, one seed, one thread), they solve 27 models against 25, in
  0.95 of the time with a standard error of 0.05; some lose alone, so judge a
  change to one of them within the package. The gain is on models with a large
  tree (beasleyC3); on the 25 drawn models the time was 1.02, with misc07 from
  40 to 58 s, neos-585467 from 7 to 14 s and n13-3 from 4 to 8 s. Sub-MIPs were
  measured without the four, so `loadSubMip()` turns them off.
- **Dominated columns on covering models are on for a MIP on thin evidence**
  (#1137, `--presolve-covering-dominated-columns`). Judged on the 20 models that
  they change, four permuted copies each, 300 s, one thread: 17 of 80 runs
  solved against 13, no model fewer; mean gap 36.12 % against 36.88 %, with
  rail507 and fast0507 as one model. That gap rests on neos-3402294-bobin:
  without it the mean is 0.16 points worse, a reading made after the result.
  irp takes 2.1 times as long on all four copies. The time ratio, 0.990 with a
  standard error of 26 %, says little. Sub-MIPs were measured without the rule,
  so `loadSubMip()` turns it off.
- **The set search's work limits are a judgement** (#1147,
  `--pre-root-set-search-work`): 300 million visits, and 30,000 a nonzero. The
  rule written before the smoke asked for 90 % of what the search finds in 60 s
  at no more than 2 % of the time of the quickly solved models, and no setting
  has both. This one takes 0.6 s on the mean and keeps 41 %; 10,000 million
  visits keep 92 % and take 20 s. Dense models lose most: splice1k1 gets no
  better point from it, and needs a much higher limit.
- **The set search stays off, by one run** (#1147, `--pre-root-set-search`).
  Judged with these limits on 20 of the 53 models it takes, four permuted copies
  each, 300 s, one thread: 24 of 80 runs solved against 25 without it, and the
  rule wants no fewer. The run lost is a copy of n2seq36q; on another copy of it
  the search cuts 235 s to 14 s. The mean gap is 26.54 % against 26.75 %,
  smaller on four models and the same on the other 16.
  The time ratio, 0.92 with a standard error of 15 %, rests on n2seq36q too:
  0.997 without it, a reading made after the result.
- **Conflict replay stays off: it learns clauses, but the mean gap is no smaller**
  (#1180, `--conflict-replay`). The rule set before the run asked, on ten held-out
  job shops, the type it was written for, for a lower mean gap, also without the
  model that gains most, and for more models with a smaller gap than with a larger
  one. It missed all three. Two copies each, 120 s, one thread: 12.31 % with it
  against 12.19 %, a change of +0.12 points with a standard error of 0.40, and
  +0.36 without that model; smaller on five models, larger on five, none solved.
  It did act: each run replayed 3 to 4468 conflicts and learned from most of them.
  On the pool, 45 models with two copies each, 56 of 90 runs are solved with it
  and without, at a time ratio of 1.013 with a standard error of 2.8 % and a mean
  gap 0.15 points higher with a standard error of 0.15.
- **Rows and clauses in turn before a node's LP are on for job shop**
  (#1190, `--node-propagation-loop`). On six job shops, one run each, 120 s, one
  thread: 0.17 of the nodes and 0.38 of the CPU time at the same bound, better on
  all six, and four solved against three. The check on 26 other models, one
  permuted copy each, solves 25 with it and the same 25 without, at a time ratio
  of 1.005 with a standard error of 4.5 % and 0.994 of the instructions with one
  of 3.7 %. One is a flexible job shop, fjspeasy01i; without it the time ratio is
  1.002. So it excludes a large loss there, not one of a few percent. The
  pool's part of it is at 1.067, error 5.9 %, most of it ic97_tension, at twice the
  nodes and 2.22 times the time. On five more copies of it the loop takes 1.31 times
  the time, with a standard error of 17 %, and the logs name no cause (#1192).
  Sub-MIPs learn no 1-UIP conflicts, so they have no loop. With the loop on, `--conflict-replay` learned nothing on the 20 small
  models of its test, which turns the loop off.
- **Learned clauses still go after 64 nodes without use: kept, they save nodes, but
  no time saving is shown** (#1193, `--conflict-max-age`, `--conflict-pool-size`).
  No age limit and 10,000 clauses against 64 nodes and 512, on six job shops, one
  permuted copy each, 120 s, one thread: 0.62 of the nodes at the same bound, with
  a standard error of 0.16 in the logarithm and fewer on all six, but 0.99 of the
  CPU time with a standard error of 13 %, and four solved in both arms. A node
  takes 1.46 times the instructions, as the loop reads the whole pool in every
  pass: up to 29,000 literals a node against about 100. On five of the six, 39 to
  53 % of the clauses learned were used again after more than 64 nodes without use.
  On six other models the time ratio is 1.01 with a standard error of 7 %. One of
  them, fjspeasy01i, is a flexible job shop, and both arms ended it at the root.
- **The root LP's work cap stays at 1e10 for every model** (#1185,
  `--root-lp-work-cap`). Location models with 100 facilities and 1000 customers
  reach it, and 1e9 ends their root LP with 18 to 29 % fewer instructions. Over
  all models, whole solves showed no difference between 1e9 and 1e10 (#1111), and
  no rule was found that lowers it only for such LPs. The one tried stops the
  first solve at 2e9 if, at its work per iteration so far, as many iterations as
  rows and columns would cost more than the cap. Chosen on 40 root LPs, where it
  stopped 8 of the 10 that reach 1e10 and 2 of the 16 others still running, it
  failed on 39 left aside: 10 of 13, and 10 of 12 where the check allowed 1 in 10.
  No whole solve was run with it.
- **Sub-MIPs on columns linked by rows are on for their points on lot sizing**
  (#1178, `--submip-rows`), in the solve's own tree only. On 15 `lotsize`
  models of the third test set, one run each, 120 s, one thread: points 1.42 %
  better on the mean, 0.66 % without the model that gains most, and one worse.
  The seven whose point moved are those whose default logs were read before the
  change was written; both arms solve the other eight. The pool, 45 models with
  two copies each, shows no harm rather than a gain: 57 of 90 runs solved with it
  and without, time ratio 1.006 with a standard error of 2.1 %, and a mean gap of
  12.18 against 12.45 %, a difference that rests on three models and is smaller
  than the one between main's own two copies. gsvm2rl3 takes 1.4 times as long on
  both of its copies, with 24 % of its work in these sub-MIPs.
- **Orbital fixing is on where the default symmetry handling adds no cut** and
  there is symmetry beyond full orbitopes (#1216, `--auto-orbital-fixing`): 7
  models, mean ratio 0.891, 0.961 without the largest gain. It is decided once,
  before the tree starts. The default adds a cut for every orbit it finds, so the
  two never act together. Models whose symmetry is all full orbitopes were not
  measured and keep the default. Sub-MIPs were measured without the rule, so
  `loadSubMip()` turns it off.
- **No orbital or orbitopal fixing where portfolio arms share conflicts** (#1216,
  `armsShareConflicts()`). A conflict under a fixing falls back to the clause over
  the node's whole path, which holds in that tree only: each arm has its own, and
  its fixings may keep another of the equal solutions.
- **The tree's sub-MIPs have an LP allowance of their own** (#1199,
  `--submip-rins-own-allowance`), where HiGHS has one account for them and the
  root's. It acts at one thread only, as these sub-MIPs do. On 45 pool models,
  two copies each, 120 s: a mean gap of 14.00 against 14.24 %, 6 models better
  and 1 worse, 53 against 52 runs solved. The time ratio, 1.013, hung on one
  copy, so the 24 models drawn as solved got four more copies each, under a rule
  set before they ran: 1.009 over all six, with a standard error of 1.4 %. Where
  the nodes stay the same the extra calls cost 2.6 %. One call can take the rest
  of the time limit (proteindesign122trx11p8). `--submip-rins-iteration-limit`
  ends it, but with that on too the gain in the gap rests on pw-myciel4 alone.
- **Sub-MIPs have a whole solve's defaults** (#1094,
  `--submip-defaults-share 0.01`), all but the tableau cuts, #1108's four, a
  clique table above 2000 binaries, the root restart, the cut LPs' cost
  perturbations, the aggregator's long pass (#1119), the dominated columns
  on covering models (#1137), orbital fixing (#1216) and the sub-MIPs on columns
  linked by rows (#1178), which the tree itself leaves out in a sub-MIP. It passed #909's rule at one thread, on the panel and on 27
  held-out models, but no gain in the gap is shown: without one of the 81
  held-out copies (supportcase7-p2) and the two on which an arm was killed past
  the time limit, the mean gap is 54.79 against main's 54.45 %, and by copy 11
  are better, 12 worse and 58 the same. On the panel two models carry the gain
  in time (1.05 without them). The rule also holds on the 53 copies where a
  sub-MIP ran, a split chosen after the runs. All of it was measured before
  #1108's four were on in the whole solve and before #1098's cap on the
  sub-MIPs' root LPs. A new default of the whole solve reaches the sub-MIPs too
  unless `loadSubMip()` turns it off: measure it with them.

## Basis updates

"FT" in the code is not always Forrest-Tomlin. The default, an LP's and a
MIP's (#1145), is the true update (the spike in U, one row eta per update).
With `lu_forrest_tomlin` off the dual simplex keeps the product form under the
same name (`SparseLU::updateFromFtranColumn`, `applyFTSparse`,
`applyFTTransposeSparse`).

## Storage and kernels

- Sparse storage is CSR first, the CSC built lazily. Never store both eagerly.
- BLAS and LAPACK are allowed as dense kernels, not solvers (`MIPX_USE_BLAS`,
  with mipx's own loops as the fallback). BLAS threads follow
  `BarrierOptions::threads` (`--threads`), so one-thread panels stay
  one-thread. The library is `dlopen`ed on first use, never linked: OpenBLAS
  reserves its thread pool when it loads, which failed every mipx binary under
  `ulimit -v`. Keep it that way.
- Hand-written SIMD goes through `src/simd.h`, whose portable type the tests
  hold the others to. Raw intrinsics elsewhere only for what its types have no
  operation for, beside a scalar loop.
