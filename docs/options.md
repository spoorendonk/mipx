# Options

- `mipx-solve` takes the options below, after or before the model file.
- Python's `MipSolver` has setters for the most used of them, and `solve_file` takes a few as arguments. In C++ the solver classes and their option structs have those of the solve itself.

## Where Python differs

The defaults below are those of `mipx-solve`. Python's `MipSolver` and `solve_file` have the same, on a MIP and on an LP, but for the log: it is on in `mipx-solve` and `MipSolver`, and off in `solve_file`.

- `MipSolver` and `solve_file` solve an LP with the dual simplex only.
- `DualSimplexSolver` is the dual simplex alone, with warm starts and duals. It has no presolve and no LP folding, and its log is off.
- The C++ class `MipSolver` has three defaults of its own: a time limit of 3600 s on an LP too, no LP folding, and the search profile `Default` on any number of threads.

## `mipx-solve --help`

<!-- mipx-solve --help: begin -->
```text
Usage: mipx-solve <model-file> [options]

Solve the LP or MIP in an MPS or LP file. --[no-]x stands for --x and --no-x; the last one
given wins.

General:
  -h, --help                              Print this text
  --version                               Print the version
  --format auto|mps|lp                    Format of the model file. auto reads LP if the name ends
                                          in .lp, before any .gz or .bz2, else MPS (default auto)
  --time-limit S                          Limit in seconds of --clock (default 3600 on a MIP, none
                                          on an LP)
  --clock wall|cpu                        Clock of every time limit and logged time. cpu is the
                                          process's CPU time, summed over its threads, which a
                                          loaded machine does not run up; GPU work is not in it
                                          (default wall)
  --threads N                             Threads of the MIP search, and of the BLAS of an LP's
                                          barrier (default 1)
  --gap-tol G                             Relative optimality gap at which a MIP is solved (default
                                          0.0001)
  --node-limit N                          Branch-and-bound nodes (default 10000000)
  --objective-cutoff V                    Look only for points of a MIP strictly better than V.
                                          Infeasible then means none is better by more than the gap
                                          tolerance, not that the MIP has none (default none)
  --seed N                                Seed of the heuristics and of ties (default 1)
  --relax-integrality                     Solve the LP relaxation of a MIP (default off)
  --verbose, --quiet                      Print the progress of the solve, or only its result
                                          (default verbose)
  --write-solution FILE                   Write the status, the objective and a "name value" line
                                          per column

LP method (an LP, or a MIP's root):
  --dual                                  Dual simplex (default on)
  --barrier                               Interior point method with crossover (default off)
  --pdlp                                  First-order primal-dual method (default off)
  --concurrent-root                       Race the methods (default off)
  --root-lp-folding                       Where a MIP's root reaches its work cap and folding, as
                                          --lp-folding does it, drops a tenth of the nonzeros, start
                                          afresh from the folded LP's optimum. Few models reach the
                                          default cap and fold that far (default off)
  --root-lp-work-cap N                    Work after which a MIP's root dual simplex, or an LP of
                                          the root's RENS dive, starts afresh on an LP's defaults,
                                          in the root, RINS and nested sub-MIPs too. 0 is no cap
                                          (default 10000000000)

Presolve:
  --[no-]presolve                         Presolve reductions (default on)
  --[no-]presolve-forcing-rows            Fix the columns of a row that only one point satisfies
                                          (default on)
  --[no-]presolve-dual-fixing             Fix a column at the bound its cost and every row allow
                                          (default on)
  --[no-]presolve-coeff-tightening        Tighten the coefficients of integer columns in
                                          inequalities (default off)
  --[no-]presolve-integer-row-strengthening
                                          Round and strengthen inequalities over integer columns
                                          (MIP) (default off, on for a MIP)
  --[no-]presolve-aggregator              Substitute implied-free columns out of equations, with
                                          fill-in (default on)
  --[no-]presolve-free-col-substitution   Substitute implied-free singleton columns out of their row
                                          (default off)
  --[no-]presolve-zero-cost-singletons    Turn a zero-cost singleton column into its row's slack
                                          (default off)
  --[no-]presolve-dominated-columns       Fix columns by bounds on the row duals (LP) (default off)
  --[no-]presolve-dependent-equations     Drop equations that others imply (LP) (default on)
  --[no-]presolve-dual-implied-equations  Make a two-entry row an equation when an optimum has it
                                          tight (LP) (default on)
  --[no-]presolve-implied-equations       Make a row an equation when its activity allows no slack
                                          (default on)
  --[no-]presolve-proven-implied-equations
                                          Limit --presolve-implied-equations to rows proven tight
                                          with outward rounding (default off)
  --[no-]presolve-column-gap-implied-equations
                                          Limit --presolve-implied-equations to rows whose gap is
                                          small in each column's units (default on)
  --[no-]presolve-parallel-cols           Merge or fix parallel continuous columns (default off)
  --[no-]presolve-parallel-integer-cols   Merge identical integer columns, and those a whole factor
                                          apart (MIP) (default off)
  --[no-]presolve-parallel-row-intersection
                                          Merge parallel rows into one on the intersection of their
                                          sides (default off)
  --[no-]presolve-equation-probing        Probe the binary columns of a single equation (MIP)
                                          (default off)
  --[no-]presolve-continuous-equation-probing
                                          The same, only where the equation's other columns are
                                          continuous (MIP) (default off)
  --[no-]presolve-parity-fixing           Fix and substitute integer columns by equations modulo 2
                                          (MIP) (default off, on for a MIP)
  --[no-]presolve-pairwise-dominated-columns
                                          Fix a column that another one dominates (default off)
  --[no-]presolve-covering-dominated-columns
                                          The same, only where most rows are set covering or
                                          partitioning (MIP) (default off, on for a MIP)
  --[no-]presolve-late-rounds             Go on past the round limit while rounds still reduce
                                          enough (MIP) (default off)
  --[no-]presolve-doubleton-fill-in       Let a two-entry equation's substitution add entries to
                                          rows (default off)
  --[no-]presolve-doubleton-cancellation  Let a two-entry equation's substitution cancel entries
                                          (default on)
  --[no-]presolve-aggregator-cancellation
                                          Let the aggregator's substitutions cancel entries (default
                                          on)
  --[no-]presolve-aggregator-long-pass    Try more of the aggregator's substitutions, kept if they
                                          halve the entries (default off, on for a MIP)
  --[no-]presolve-sparsify                Add multiples of equations to rows where that cancels
                                          entries (default off, on for a MIP)
  --[no-]presolve-size-gate               Hold the costly rules back until the cheap ones stop
                                          reducing (default off, on for a MIP)
  --[no-]presolve-skip-bound-only-rounds  Start no new round for tightened bounds alone (LP)
                                          (default on)
  --[no-]presolve-zero-cost-dual-fixing   Fix a column without cost at its upper bound where no row
                                          keeps it from rising (default off, on for a MIP)
  --[no-]presolve-extended-dual-fixing    Dual fixing where the bounds make the locking rows
                                          redundant (default off)
  --[no-]presolve-single-equation-dual-fixing
                                          Dual fixing where one equation is the only lock (default
                                          off)
  --[no-]presolve-dual-fixing-substitution
                                          Replace a column locked by one row with a binary column, x
                                          = u + (l - u) z (MIP) (default off)
  --[no-]presolve-dual-fixing-complement  The same where the binary column relaxes the row, x = l +
                                          (u - l) z (MIP) (default off, on for a MIP)
  --[no-]presolve-enumeration             Propagate every assignment of short binary rows (MIP)
                                          (default on)
  --[no-]presolve-enumeration-clique-merging
                                          Merge cliques and drop the rows they dominate, with
                                          --presolve-enumeration (MIP) (default on)
  --[no-]presolve-probing                 Probe binary columns at 0 and at 1 (MIP) (default off, on
                                          for a MIP)
  --presolve-probing-time S               Time limit of --presolve-probing, in seconds. It stops on
                                          a count of its work without one (default none)
  --presolve-aggregator-refusals N        Substitutions refused in a row, for adding too many
                                          entries, that end a pass of --presolve-aggregator (MIP).
                                          300 solved more neural network verification models, but
                                          left a larger mean gap on the MIPLIB models it changes
                                          (default 3)

Cutting planes (MIP):
  --[no-]cuts                             Cutting planes (default on)
  --cut-effort conservative|auto|aggressive
                                          Cut limits and families. auto drops a family that does not
                                          pay (default auto)
  --root-cut-rounds N                     Most cut rounds at the root. 0 is the cut effort's limit
                                          (default by model size)
  --root-cuts-per-round N                 Most cuts per root round, with
                                          --no-root-cut-orthogonal-selection. 0 is the cut effort's
                                          limit (default 200)
  --root-cuts-per-family N                Most cuts of one family per root round, with
                                          --no-root-cut-orthogonal-selection. 0 is the cut effort's
                                          limit (default 100)
  --root-cut-time-share F                 Start root rounds after the first only within this share
                                          of the time limit. 0 is no limit (default 0.2)
  --[no-]root-cut-orthogonal-selection    Install the violated root cuts that are nearly orthogonal
                                          to each other, best first (default on)
  --[no-]root-cut-recheck                 Rank cuts not yet installed again each round, with
                                          --no-root-cut-orthogonal-selection (default on)
  --[no-]root-cut-retry-backoff           Wait twice as long after each failed retry of a dropped
                                          cut family (default on)
  --[no-]root-cut-removal                 Take slack root cuts out of the LP and put them back where
                                          violated. One thread only (default on)
  --[no-]root-cut-cost-perturbation       Perturb costs at the start of the LP solves after root
                                          cuts (default off)
  --[no-]root-cut-stall-cost-perturbation
                                          Perturb costs in those solves only once they stall
                                          (default off)
  --[no-]cut-strengthening                Tighten cut coefficients against the global bounds
                                          (default off)
  --[no-]implied-integer-cuts             Cuts treat a continuous column as integer if an equation
                                          makes it whole (default off)
  --[no-]path-cuts                        CMIR and path mixing cuts from paths of rows at the root
                                          (default on)
  --[no-]tableau-cuts                     Cover and CMIR cuts from simplex tableau rows at the root
                                          (default on)
  --[no-]clique-search                    Clique cuts from a search of the conflict graph (default
                                          on)
  --[no-]row-variable-bounds              Give the separators variable bounds read from rows, as x
                                          <= 384 y (default on)
  --root-flow-cover                       Flow cover cuts at the root (default off)
  --root-aggregate-cuts                   CMIR and mixed cover cuts from single rows at the root
                                          (default off)
  --cmir-delta-search                     Try more divisors in CMIR cuts (default off)
  --modk-aggregation                      Mod-k cuts from sums of rows at the root (default off)
  --cutgen-covers                         Lifted covers too from the rows of --cmir-delta-search,
                                          --modk-aggregation and --path-cuts (default off)
  --implbd-probing                        Probe fractional binary columns at the root for implied
                                          bound cuts (default off)
  --root-cut-propagation                  Propagate rows and cuts between root cut rounds (default
                                          off)
  --root-cut-inference                    Propagate rows and cuts for implied bound cuts, with the
                                          cliques of --clique-table and the implications of
                                          --probing or --systematic-probing (default off)
  --root-inactive-cut-propagation         Propagate cuts that are not in the LP too (default off)
  --root-cut-propagation-row-budget N     Row visits of that propagation in all. 0 is no limit
                                          (default 0)
  --propagation-scheduler                 Propagate first what tightens most per unit of work
                                          (default off)
  --root-cutoff-feedback                  Use bounds that the incumbent implies in separation
                                          (default off)
  --[no-]tree-cuts                        Cuts at tree nodes (default off)
  --tree-cut-propagation                  Propagate the new --tree-cuts and solve again (default
                                          off)
  --[no-]node-cuts                        Globally valid path cuts at tree nodes. One thread only;
                                          off with --tree-cuts, or with --reconvergence-cuts on a
                                          model with integer columns only (default on)
  --[no-]node-tableau-cuts                Tableau cuts there too, with --node-cuts (default on)

Probing, restarts and learning at the root (MIP):
  --[no-]clique-table                     Conflict graph and clique table of the binary columns
                                          (default on)
  --clique-max-binaries N                 Most binary columns for the clique table. With
                                          --no-node-clique-propagation take 2000: each step of a
                                          sub-MIP dive then reads the whole table (default
                                          100000000)
  --[no-]clique-table-probing             Add to the clique table what presolve's probing found, and
                                          clique cuts with complemented columns (default off)
  --[no-]node-clique-propagation          Propagate the clique table at every node before its LP
                                          (default on)
  --[no-]cutoff-probing                   Probe fractional binary columns under the incumbent's
                                          cutoff after the root (default on)
  --cutoff-probing-work N                 Work limit of --cutoff-probing. 0 is no limit (default
                                          200000000)
  --[no-]cutoff-probing-continuous-bounds
                                          Keep the bounds that --cutoff-probing finds for continuous
                                          columns, and restart once when they make the big-Ms enough
                                          smaller (default off)
  --[no-]root-restart                     Presolve and solve again, once, when the root fixes enough
                                          integer columns (default on)
  --early-root-restart                    Test for a restart before the root cut loop too (default
                                          off)
  --[no-]restart-cuts                     Carry violated cuts over a --root-restart (default on)
  --root-fixing-after-heuristics          Fix columns by the cutoff before the root sub-MIPs too
                                          (default off)
  --[no-]probing                          Probe binary columns at the root (default off)
  --probing-rounds N                      Rounds of --probing (default 3)
  --probing-probes N                      Probes per round of --probing (default 10000)
  --probing-time S                        Time limit of --probing, in seconds (default 30)
  --probing-work N                        Work limit of --probing. 0 is no limit (default 200000000)
  --[no-]probing-implications             Use the implications of --probing in the tree (default on)
  --[no-]probing-vubs                     Use the variable bounds of --probing in cuts (default off)
  --[no-]systematic-probing               Probe binary columns once in column order, in place of
                                          --probing (default off)
  --systematic-probing-pairs N            Columns --systematic-probing probes at most (default 128)
  --systematic-probing-rows N             Row visits per probe of --systematic-probing (default
                                          10000)
  --[no-]root-rapid-learning              Search with propagation alone before the root LP, for
                                          bounds and conflicts (default off)
  --root-rapid-learning-nodes N           Nodes of --root-rapid-learning. 0 skips it (default 128)
  --root-rapid-learning-rows N            Row visits of --root-rapid-learning. 0 skips it (default
                                          20000)
  --[no-]root-lp-lookahead                Probe short branching paths with LPs at the root (default
                                          off)
  --root-lp-lookahead-depth 2|3           Depth of --root-lp-lookahead (default 2)
  --root-lp-lookahead-work N              Work limit of --root-lp-lookahead. 0 skips it (default
                                          20000)
  --root-learning-allowance FRACTION WORK
                                          Let --systematic-probing, --root-rapid-learning and
                                          --root-lp-lookahead together take this share of the time
                                          limit, or this work without a limit (default off)

Primal heuristics (MIP):
  --[no-]pre-root-fj                      Feasibility jump before the root LP (default on)
  --pre-root-fj-fresh-retries N           More searches while it finds no point (default 7)
  --pre-root-fj-fresh-work N              Work of each of those searches, times the matrix nonzeros
                                          (default 1024)
  --pre-root-fj-objective-work N          Work to spend without a better point after the first,
                                          times the matrix nonzeros. 0 stops at the first (default
                                          256)
  --[no-]pre-root-local-mip               LocalMIP, a local search, before the root LP when the jump
                                          finds no point (default on)
  --pre-root-local-mip-work N             Its work limit, in millions of nonzeros visited, and at
                                          most 200000 visits a nonzero (default 400)
  --[no-]pre-root-local-mip-improve       Run it from the best point too, for a better one. Needs
                                          --pre-root-local-mip (default off)
  --[no-]pre-root-set-search              A local search for set covering and partitioning models
                                          before the root LP, for a first point or a better one
                                          (default off)
  --pre-root-set-search-work N            Its work limit, in millions of nonzeros visited, and at
                                          most 30000 visits a nonzero and a tenth of the time left
                                          (default 300)
  --[no-]gpu-improve                      Search for better points on the GPU beside the solve, from
                                          its first point on. Needs a build with Metal; runs do not
                                          repeat exactly without --gpu-improve-repeatable (default
                                          off)
  --[no-]gpu-improve-lp-points            Start that search from LP points of the root and the tree
                                          too. Needs --gpu-improve (default on)
  --[no-]gpu-improve-repeatable           Let that search and the solve take turns, so that a run
                                          that ends before its time limit repeats on the same
                                          device. Not with --parallel-mode opportunistic (default
                                          off)
  --[no-]loaded-fj                        Feasibility jump on the model before presolve too. Needs
                                          --presolve and --pre-root-fj (default off)
  --root-feasjump-restarts N              Feasibility jump passes after the root LP, 0 to 4 (default
                                          4)
  --root-lp-rounding-iterations N         Iterations of each LP that completes a rounding at the
                                          root. 0 skips the heuristic (default 10000)
  --[no-]root-central-rounding            Without a point, round the LP's analytic centre before the
                                          root LP, and from the LP's optimum towards it after
                                          (default off)
  --root-heur-max-int-inf N               Run the root's LP heuristics with at most this many
                                          fractional columns (default 12)
  --root-heur-max-int-vars N              And with at most this many integer columns (default 96)
  --concurrent-root-heuristics            Run the root heuristics on --threads threads (default off)
  --[no-]root-submip                      Neighbourhood searches by sub-MIP after the root (default
                                          on)
  --[no-]submip-rens                      The RENS sub-MIP alone, with --no-root-submip and without
                                          an incumbent (default off)
  --[no-]submip-rins                      RINS sub-MIPs at the nodes of a tree on one thread. Off
                                          with --no-root-submip (default on)
  --[no-]submip-rins-own-allowance        Leave the root sub-MIPs' iterations out of the limit of
                                          --submip-rins (default on)
  --[no-]submip-rins-iteration-limit      End a RINS sub-MIP once it has used up that limit (default
                                          off)
  --[no-]submip-rows                      Sub-MIPs at the nodes of a tree on one thread that free
                                          integer columns linked by rows and fix the others at the
                                          incumbent. Off with --no-root-submip (default on)
  --submip-stall-nodes N                  End a sub-MIP after this many nodes without a better
                                          estimate. 0 is no limit (default 12)
  --submip-plunge-depth N                 Nodes to dive after a branching in the sub-MIPs, with or
                                          without an incumbent. 0 is off (default 100)
  --nested-submip-cut-rounds N            Root cut rounds of sub-MIPs inside sub-MIPs, with path
                                          cuts and near-orthogonal selection. 0 gives them the cut
                                          loop of the other sub-MIPs. Only with
                                          --submip-defaults-share 0 (default 0)
  --submip-defaults-share S               Give the root, RINS and nested sub-MIPs the root cuts, all
                                          but tableau cuts, the reductions and the branching rule of
                                          a whole solve, all but --probe-until-best-reliable. They
                                          build no clique table above 2000 binary columns. Their
                                          root cuts may use S times the work of the search so far,
                                          and at least 20 units. 0 is off (default 0.01)

Branching (MIP):
  --branch-score max|balanced|product|hybrid
                                          How a column's two gains make one score. hybrid adds
                                          conflict, cutoff and inference terms to the product
                                          (default hybrid)
  --[no-]balanced-branch-score            --branch-score balanced; with no-, --branch-score max
                                          (default off)
  --strong-branch-reliability N           Samples on each side from which a column needs no strong
                                          branching (default 4)
  --[no-]strong-branch-lp-budget          Hold strong branching to a share of the search's LP
                                          iterations (default on)
  --probe-start basis|factors|factors-and-weights
                                          What a strong branching LP takes over from the node's LP
                                          (default factors)
  --[no-]probe-until-best-reliable        Below the root, probe until the best column is reliable.
                                          Needs --strong-branch-lp-budget (default on)
  --[no-]probe-every-unreliable           Below the root, probe every unreliable column (default
                                          off)
  --[no-]probe-rivals                     Below the root, probe the columns whose past gains may
                                          still beat the best one's (default off)
  --[no-]tighten-refuted-sides            When a probe refutes a side, tighten the bound and solve
                                          the node again (default off)
  --[no-]tree-pseudocosts                 Learn pseudocosts from solved child nodes (default on)
  --tree-branch-lookahead-probes N        LPs to look one level further at close candidates. Serial
                                          tree (default 0)
  --[no-]conflict-branch-override         Branch on the column of highest conflict activity. No
                                          effect with --branch-score hybrid (default on)
  --[no-]conflict-activity-branching      Weigh the scores by conflict activity instead. Serial tree
                                          (default off)
  --inference-branch-score                Prefer a near-best column whose branchings propagate more.
                                          Serial tree (default off)
  --branch-cutoff-score off|record|on     Prefer a near-best column whose branchings are cut off
                                          more. Serial tree (default off)
  --sos1-native-branching                 Branch on SOS1 sets directly (default off)
  --sos2-native-branching                 Branch on SOS2 sets directly (default off)
  --sos2-adjacent-intervals               Model SOS2 sets with one binary per interval (default off)
  --sos2-propagation                      Fix columns outside a native SOS2 set's support (default
                                          off)

Tree search (MIP):
  --search-stable, --search-default, --search-aggressive
                                          How far the search leans on strong branching, estimates
                                          and restarts (default default on one thread, else
                                          aggressive)
  --serial-node-policy best-first|best-estimate|depth-biased|hybrid-estimate
                                          Order of the serial tree's queue (default the search
                                          profile's)
  --best-bound-interval N                 Take a best-bound node at least once in N picks. 0 is off.
                                          Serial tree (default 0)
  --plunge-depth N                        Nodes to dive after a branching, once there is an
                                          incumbent or with --no-incumbent-dive. 0 is off. Serial
                                          tree (default 0)
  --no-plunge                             --plunge-depth 0
  --plunge-bound-quotient Q               Do not dive into a node whose bound is this far behind the
                                          best, relatively (default 0.05)
  --plunge-gap-quotient Q                 Measure that as a share of the gap instead, once there is
                                          an incumbent (default off)
  --incumbent-dive NODES                  Until there is an incumbent, dive for about this many
                                          nodes at a time. Serial tree (default 100)
  --no-incumbent-dive                     --incumbent-dive 0
  --compact-node-queue                    A node queue that takes less memory (default off)
  --[no-]inherit-bounds                   Start a node from the bounds its parent tightened (default
                                          on)
  --[no-]lp-objective-cutoff              Stop a node's LP once its bound is no better than the
                                          incumbent (default on)
  --[no-]objective-integrality            Where the objective's values form a grid, prune at the
                                          next of them and round the final bound to the grid
                                          (default on)
  --[no-]objective-propagation            Propagate the incumbent's cutoff as a row (default on)
  --[no-]pre-lp-propagation               Propagate rows to prune nodes before their LP (default
                                          off)
  --[no-]pre-lp-propagation-bounds        Keep the bounds of integer columns that propagating rows
                                          before a node's LP finds (default off)
  --[no-]implied-integer-bounds           Round the bounds of a continuous column if an equation
                                          makes it whole (default off)
  --[no-]implied-integer-branching        Branch also on a continuous column if an equation makes it
                                          whole (default off)
  --[no-]tree-presolve                    Presolve at some tree nodes of models with integer columns
                                          only (default on)
  --[no-]tree-presolve-auto               Set its controls from the model (default on)
  --tree-presolve-max-depth N             Deepest node it runs at (default 24)
  --tree-presolve-min-frac N              Run it also at a node with this many fractional columns.
                                          No effect on small binary models with --tree-presolve-auto
                                          (default 8)
  --tree-presolve-depth-frequency N       Run it at every Nth depth (default 3)
  --no-symmetry                           Turn symmetry handling off. It is on by default
  --symmetry-detect                       Detect general symmetry on the presolved model and print
                                          what it finds. The solve does not use it; its time counts
                                          against --time-limit (default off)
  --[no-]orbital-fixing                   Detect general symmetry on the presolved model and use it
                                          in the tree: at each node, fix the columns that symmetry
                                          maps onto a column branched to its lower bound. When on,
                                          it replaces the symmetry handling that --no-symmetry turns
                                          off, and runs with or without --no-symmetry. No effect
                                          with both --portfolio-arms and --parallel-conflicts
                                          (default off)
  --[no-]auto-orbital-fixing              Use orbital fixing where the symmetry handling that
                                          --no-symmetry turns off has added no symmetry cut by the
                                          start of the root LP, and general symmetry beyond full
                                          orbitopes is found. Decided once, before the tree starts,
                                          and never in a sub-MIP. No effect with --no-symmetry, or
                                          with both --portfolio-arms and --parallel-conflicts
                                          (default on)
  --[no-]orbitopal-fixing                 Detect full orbitopes on the presolved model and use them
                                          in the tree: at each node, fix what keeps each orbitope's
                                          columns sorted on the rows branched on. With
                                          --orbital-fixing, that handles the rest of the symmetry.
                                          Like it, it replaces the symmetry handling that
                                          --no-symmetry turns off, and has no effect with both
                                          --portfolio-arms and --parallel-conflicts (default off)
  --[no-]symmetry-fixing                  Detect general symmetry on the presolved model and fix
                                          columns by it before the root LP: of columns that symmetry
                                          maps onto each other, the first is one or all are zero.
                                          Runs with or without the symmetry handling above (default
                                          off)

Conflicts and restarts in the tree (MIP):
  --[no-]conflicts                        Learn conflicts from infeasible nodes (default on)
  --[no-]conflict-watches                 Find the learned conflicts that act at a node by its
                                          changed bounds, once there are enough to be worth it. The
                                          same search, unless a work limit counts the conflicts
                                          read. One thread only (default on)
  --[no-]conflict-back-off                Learn conflicts at fewer nodes while they give little.
                                          Serial tree (default off)
  --[no-]bound-conflict-learning          Learn 1-UIP conflicts of bound changes. More than one
                                          thread needs --parallel-conflicts (default on)
  --[no-]conflict-replay                  Propagate a failed node again without the bounds of
                                          --inherit-bounds, if no 1-UIP conflict can be learned with
                                          them. More than one thread needs --parallel-conflicts
                                          (default off)
  --[no-]node-propagation-loop            Propagate rows and learned conflicts in turn before a
                                          node's LP, and keep the bounds. Needs
                                          --bound-conflict-learning, and --parallel-conflicts on
                                          more than one thread. No effect where --reconvergence-cuts
                                          works (default on)
  --conflict-max-age N                    Drop a learned conflict after more than N nodes without
                                          use; none for no limit (default 64)
  --conflict-pool-size N                  Hold at most N learned conflicts. A large pool costs time
                                          at every node, less with --conflict-watches (default 512)
  --[no-]conflict-ray-shortening          Shorten conflicts with the LP's infeasibility proof
                                          (default off)
  --[no-]conflict-lp-proofs               Learn from LP proofs of infeasibility and cutoff. Serial
                                          tree (default off)
  --conflict-lp-proof-budget S            Cap the work of those LP proofs at share S of the nodes'
                                          work, per kind; none for no cap (default 0.1)
  --[no-]reconvergence-cuts               Add reconvergence cuts of binary conflicts. Serial tree
                                          (default off)
  --conflict-restart-threshold N          Restart the serial tree at this much conflict activity. 0
                                          is off (default 0)
  --[no-]geometric-restarts               Double the nodes between restarts each time (default off)
  --[no-]incumbent-guided-restarts        After a restart, first take a node that holds the
                                          incumbent (default off)
  --[no-]restart-branch-diversification   After a restart, perturb the branching scores by --seed
                                          (default off)
  --restart-overhead-allowance FRACTION WORK
                                          Let restarts take this share of the time limit, or this
                                          work without a limit (default off)

Parallel search (MIP):
  --parallel-mode deterministic|opportunistic
                                          deterministic repeats its search run to run, unless a time
                                          limit ends it or one of its stages (default deterministic)
  --heur-deterministic, --heur-opportunistic
                                          Same as --parallel-mode
  --[no-]deterministic-batch-branching    Branch by the pseudocosts at a batch's start. Off, more
                                          than one thread does not repeat (default on)
  --persistent-tree-workers               Keep idle workers waiting, in opportunistic mode (default
                                          off)
  --deterministic-tree-presolve           --tree-presolve in the deterministic mode too (default
                                          off)
  --parallel-conflicts                    Learn conflicts on more than one thread (default off)
  --parallel-tree-cuts                    Share --tree-cuts between the threads (default off)
  --parallel-root-cuts                    Start each thread's LP with the root's cuts (default off)
  --parallel-strong-branching             Strong branching on idle threads (default off)
  --portfolio-arms K                      Split the threads into K searches of the tree that differ
                                          in their settings. 0 is off (default 0)

Refinement of the root LP's solution (MIP):
  --exact-refine-off, --exact-refine-auto, --exact-refine-on
                                          Check the solution in higher precision and repair it:
                                          never, when it misses --exact-warning-tol, or always
                                          (default off)
  --exact-rational-check, --exact-no-rational-check
                                          Also check it with every number rounded to a common
                                          denominator (default off)
  --exact-warning-tol T                   Violation from which auto refines (default 1e-07)
  --exact-cert-tol T                      Violation at which the repair stops (default 1e-08)
  --exact-max-rounds N                    Refinement rounds (default 2)
  --exact-repair-passes N                 Repair passes per round (default 2)
  --exact-rational-scale S                That denominator (default 1000000)

Dual simplex (LPs; on a MIP only --dual-option, --dual-retain-dse-weights and --dual-devex-stall-switch):
  --dual-option NAME=VALUE                Set a DualSimplexOptions field by its name, after every
                                          other --dual option. Repeatable
  --dual-pricing auto|dse|devex           Row pricing: auto is dual steepest edge with a fallback to
                                          Devex. A MIP prices on Devex unless --dual-option
                                          pricing=NAME is given (default auto)
  --dual-dse-fallback cost|highs          When auto pricing falls back: by the share of work
                                          steepest edge takes, or by HiGHS's density and
                                          weight-error rule (default highs)
  --dual-devex-stall-switch N             Under auto pricing, return to steepest edge after N pivots
                                          on Devex. 0 is never, -1 the larger of 50000 and 25 a row
                                          (default -1)
  --dual-[no-]retain-dse-weights          Keep the steepest edge weights across refactorizations and
                                          warm starts (default on)
  --dual-[no-]dse-exact-pivot-weight      Compute the leaving row's steepest edge weight exactly
                                          (default on)
  --dual-highs-devex-update               HiGHS's update of the Devex weights (default off)
  --dual-highs-devex-framework            Reset the Devex framework when a weight is far off, as
                                          HiGHS, not every 200 pivots (default off)
  --dual-scaling auto|equilibration|geomean|ruiz|pow2
                                          Scaling of the LP (default ruiz)
  --dual-[no-]box-phase1                  On a cold start that is dual infeasible, first solve the
                                          LP with every bound boxed (default on)
  --dual-box-perturbation-scale S         Scale of the cost perturbation in --dual-box-phase1
                                          (default 10)
  --dual-triangular-crash off|gub|network
                                          Start from a triangular basis over disjoint rows (gub) or
                                          rows that form a network (default off)
  --dual-[no-]idiot-crash                 Flip bounds by a heuristic before the first pivot (default
                                          off)
  --dual-[no-]primal-devex                Devex pricing in the primal pivots (default on)
  --dual-[no-]bfrt                        Bound flips in the ratio test (default on)
  --dual-bfrt-wide-only                   Bound flips on LPs with many more columns than rows only.
                                          Needs --dual-adaptive-bfrt under auto pricing (default
                                          off)
  --dual-[no-]adaptive-bfrt               Hold bound flips back until the primal infeasibility is
                                          high or stalls (default off)
  --dual-[no-]sparse-flip-update          Update the basic solution after bound flips with one
                                          sparse solve (default on)
  --dual-lu-update pf|ft                  Basis update: product form or Forrest-Tomlin (default ft)
  --dual-lu-update-limit N                Basis updates before a refactorization. 0 is automatic
                                          (default 0)
  --dual-lu-work-refactor R               Refactorize once the updates' solve work reaches R times
                                          the factors'. 0 turns it off, negative is the solver's
                                          choice (default -1)
  --dual-lu-ft-drop-tol T                 Drop entries below T from product form updates. 0 is the
                                          built-in tolerance (default 0)
  --dual-lu-dense-switch D                Finish the factorization with a dense kernel from this
                                          density on (default 0.7)
  --dual-lu-prepass on|off                Pivot singletons before the general factorization (default
                                          on)
  --dual-lu-logical-first on|off          Pivot the basis's unit columns first (default on)
  --dual-lu-threshold-search on|off       HiGHS's pivot search in factorizations of large bases
                                          (default on)
  --dual-dense-row-price                  Compute every pivot row by a dense scan (default off)
  --dual-[no-]row-price-nonbasic          Compute the pivot row over the nonbasic columns only
                                          (default on)
  --dual-final-dual-tol T                 Hold reduced costs to T at the final clean-up, below 1e-7.
                                          0 turns it off (default 1e-09)
  --dual-final-primal-tol T               Hold rows and bounds to T at the final clean-up, below
                                          1e-7. 0 turns it off (default 1e-09)
  --dual-path-stats                       Print counters of the pivots after the solve (default off)
  --dual-work-times                       --dual-path-stats, with the time of each phase (default
                                          off)
  --[no-]lp-folding                       Merge the rows and columns that colour refinement cannot
                                          tell apart (default on with the dual simplex, else off)
  --lp-folding-crossover                  --lp-folding, then a crossover to a basis of the unfolded
                                          LP (default off)
  --lazy-rows                             Leave out rows that look slack, then add the violated ones
                                          and solve again (default off)
  --sifting                               Solve over a subset of the columns, then add the best of
                                          the rest and solve again (default off)
  --sifting-give-up-share F               Give sifting up once it holds this share of the columns. 0
                                          turns the test off (default 0.5)
  --sifting-give-up-iters F               Give sifting up after this many iterations per row. 0
                                          turns the test off (default 50)
  --sifting-trace                         Print a line per sifting round (default off)

Barrier (LPs, unless an option says otherwise):
  --barrier-ordering auto|amd|nd|cudss|screened
                                          Fill-reducing ordering. screened compares amd and nd;
                                          cudss is for the GPU. Also on a MIP (default auto)
  --barrier-ne dense|sparse               Solve by the normal equations on the CPU only, factorized
                                          this way. By default the augmented system takes over if
                                          they fail (default sparse on the CPU)
  --barrier-augmented                     Solve by the augmented system on the CPU only (default
                                          off)
  --barrier-ne-lower-updates              Triangular BLAS updates in the sparse factorization
                                          (default off)
  --barrier-dualize off|on|auto           Solve the dual of the presolved LP. auto compares the
                                          estimated work. Also on a MIP (default off)
  --barrier-dense-cols N                  Most dense columns the sparse CPU normal equations handle
                                          apart (default 100)
  --barrier-gpu-dense-cols N              Most dense columns the GPU normal equations handle apart
                                          (default 0)
  --barrier-implicit-bounds               Keep upper bounds and row ranges out of the constraint
                                          matrix (default off)
  --barrier-hsd                           The homogeneous self-dual model, on the CPU (default off)
  --barrier-initial-point auto|mehrotra|hipo
                                          Starting point. auto is Mehrotra's, with a run from HiPO's
                                          if both systems fail (default auto)
  --barrier-gondzio N                     Most centrality correctors per iteration, on the CPU
                                          (default 0)
  --barrier-newton-refine N               Refinement steps on the Newton system. Negative is the
                                          solver's choice (default -1)
  --barrier-[no-]crossover-pushes         Push the solution towards a basis before the simplex
                                          clean-up (default on)
  --barrier-[no-]skip-probe               After a stop short of tolerance, skip the cold check for
                                          infeasibility where the clean-up's point meets each side
                                          to 1e-11 * max(1, |side|) (default on)

PDLP and the GPU:
  --pdlp-opt-norm l2|linf                 Norm of the optimality test (default l2)
  --pdlp-restart-gap-decay F              Also restart once the duality gap falls by this factor, in
                                          (0, 1) (default off)
  --pdlp-restart-kkt-decay F              Also restart once the KKT error falls by this factor, in
                                          (0, 1) (default off)
  --pdlp-restart-first-step-anchor        Measure restarts from the first step of an epoch, not its
                                          first check (default off)
  --pdlp-adaptive-eval-frequency          Check convergence more or less often as the error falls
                                          (default off)
  --[no-]gpu                              Let the barrier and PDLP use a GPU, where the build has
                                          one (default on)
  --gpu-min-rows N                        Rows from which PDLP uses the GPU (default 512)
  --gpu-min-nnz N                         Nonzeros from which PDLP uses the GPU (default 10000)

Output for experiments:
  --log-incumbents                        Log each new incumbent (default off)
  --print-backend                         Print the backend that solved the LP, under --quiet too
                                          (default off)
  --print-conflict-bench-stats            Print conflict counters. Serial tree (default off)
  --print-rapid-learning-bench-stats      Print counters of --root-rapid-learning. Serial tree
                                          (default off)
  --print-det-heur-gate                   Print how often the deterministic heuristics ran (default
                                          off)
  --directional-inference                 Measure the propagation of each child. Serial tree
                                          (default off)
  --branch-subtree-history                Record the size of closed subtrees. Serial tree (default
                                          off)
  --inference-branch-coverage             Measure how many candidates have propagation samples.
                                          Serial tree (default off)
  --branch-cutoff-stats                   Count the children that are cut off. Serial tree (default
                                          off)
  --branch-dual-degeneracy                Measure dual degeneracy at branchings. Serial tree
                                          (default off)

The presolve defaults of an LP are those under --dual. Under --barrier on the CPU: dual-implied-equations off, skip-bound-only-rounds off.
Under --pdlp, --concurrent-root or a --barrier that may use the GPU: aggregator off, dual-implied-equations off, aggregator-cancellation off, skip-bound-only-rounds off.
```
<!-- mipx-solve --help: end -->
