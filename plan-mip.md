# MIP plan

The plan is the tracking issue, [#135](https://github.com/spoorendonk/mipx/issues/135):
the objectives in order, the sequence of steps, the focus points with their
issues, and how a change is evaluated. This file states none of them, so that
there is one plan to keep current. The March 2026 plan it used to hold is in
its git history.

What follows is only what #135 does not hold: design notes that outlive any
one roadmap.

## Design notes

- **A restart never drops open nodes.** It resets the queue policy and keeps
  every unexplored node. Throwing queued nodes away turns the restart into a
  truncated search that can claim a false "optimal".
- **In-tree presolve runs only on models without continuous columns.** On
  mixed models it was unsound, so `MipSolver` fences it off there. Work that
  lifts the fence, or adds other propagation or presolve on mixed models, ships
  with checks against the `.solu` references (the instance gate, see
  `tests/perf/README.md`).
- **Do not widen the gate on the root portfolio's LP heuristics by default
  without new measurements.** The gate skips them at a root with more than 12
  fractional integer columns or more than 96 integer columns. In March 2026,
  raising it to 64/192 or 128/256 made MIPLIB `gen` materially worse.
- **Nodes, LP iterations and `work_units` are diagnostics.** They explain a
  result; a change is not judged by them alone.
- **Deterministic mode stays reproducible** from run to run at a fixed thread
  count, unless a time limit ends the solve or one of its stages. It is a tool
  for measuring and debugging, not a goal in itself.
