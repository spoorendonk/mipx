# Results

mipx against [HiGHS](https://highs.dev) on the benchmark set of
[MIPLIB 2017](https://doi.org/10.1007/s12532-020-00194-3).

- **Solvers:** mipx 0.1.0 as of 20 December 2026 and HiGHS 1.16.1, each on its defaults and one thread.
- **Runs:** 20 and 21 December 2026, one per solver and instance, with a time limit of 600 s. A run still going 30 s after it is killed.
- **Machine:** Apple M5 Pro with 18 cores, four runs at a time beside other work. An instance's two runs follow each other, and the solver that goes first alternates.
- **Solved:** the solver claims the optimum, its objective is within 0.01% of the known one, and its point satisfies the model to 1e-6; or it finds that an infeasible instance is infeasible.
- **Time:** the shifted geometric mean of the wall-clock time (shift 10 s). An unsolved run counts as 600 s.
- **Primal integral:** the gap |value − optimum| / max(|value|, |optimum|) of the best point so far, 1 before the first and where the signs differ, summed over the 600 s. Its mean is taken as that of the time, over the feasible instances.
- **Ratio:** mipx's mean divided by HiGHS's; below 1, mipx is ahead.
- **Rows:** [`miplib_benchmark_results.csv`](https://github.com/spoorendonk/mipx/blob/main/tests/perf/miplib_benchmark_results.csv), one per run. The table and the lines under it are generated from them.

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
<!-- endings:start -->
- **Failed checks, mipx:** none.
- **Failed checks, HiGHS:** leo2 (Time limit reached; solution violates the model by 6.7e-06).
- **Unsolved, not ended by the time limit, mipx:** dano3_3 (Error, 564 s), markshare2 (Node limit, 339 s), rail01 (killed, 630 s).
- **Unsolved, not ended by the time limit, HiGHS:** buildingenergy (killed, 630 s), neos-5114902-kasavu (killed, 630 s), square41 (killed, 630 s), square47 (killed, 630 s).
<!-- endings:end -->
- The check of a point is absolute on a row whose side is 0, so it also flags a miss of rounding size on a row with large terms.
- The set's known optimum of binkar10_1 uses a column slightly below its lower bound. Both solvers are checked against the optimum without that.
- With one run per instance and no permuted copies, small differences are noise.

## Known issues

- **Status `Error`:** a search that had to drop a node because its LP failed ends with it when nothing else is left, since the optimum is then not proven. An incumbent it reports is still a feasible point.
- **Status `Node limit`:** `--node-limit` has a default, which a small model can reach before the time limit.
- **Memory** has no limit: a long search keeps all its open nodes. `--compact-node-queue` takes less per node.

## Reproduce

In a clone, with `build/mipx-solve` built as in the README and a HiGHS binary. The
runner downloads the instances, and goes on where it stopped when it is started
again with the same `--out`.

```bash
# This page's numbers against the committed rows
python3 docs/update_results.py --check
# Both solvers on all instances: up to 80 hours of solves, four at a time
python3 tests/perf/run_miplib_benchmark.py --highs path/to/highs --out runs --jobs 4
# The report of the runs so far, and runs/rows.csv
python3 tests/perf/run_miplib_benchmark.py --report runs
```
