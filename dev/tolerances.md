# Tolerance policy

The MIP layer asks a few questions over and over: is this point feasible,
is this value integral, has this domain emptied, can this node beat the
incumbent. Three wrong answers (#234, #235) came from two components asking
the same question with different tolerances. This page names the tolerances,
says what each one means, and records where each one is used (#236).

## The tolerances

| Name | Value | Meaning | Where it is defined |
|---|---|---|---|
| Primal feasibility | 1e-6, absolute | A point is feasible when every row and bound holds to 1e-6. Heuristics, the root check and the LP-free search accept points by this. | `heuristics/common.h` `kFeasTol`, `MipSolver::isFeasibleLp` |
| LP primal tolerance | 1e-7, in the scaled LP | What the dual simplex accepts. A node LP point is an LP answer, not yet an incumbent: it must also pass the 1e-6 primal feasibility test (#240). | `DualSimplexSolver::kPrimalTol` |
| LP repair pivot | 1e-9, in the scaled LP | Below the 1e-7 pivot tolerance, the smallest entry either ratio test still takes when it decides the answer: it can repair the dual's leaving row (to within the 1e-7 primal tolerance: a repair that falls short of the violation by less does not prove infeasibility, #243), or it blocks the primal ray (or would be overshot by more than the primal tolerance). | `DualSimplexSolver::kRepairPivotTol` |
| LP repair step | 1e9, in the scaled LP | A repair that moves a column further than this does not count, so the row still proves infeasibility and the ray stays unbounded. Past it the column's value is round-off. | `DualSimplexSolver::kRepairMaxStep` |
| Integrality | 1e-6, absolute | A value is integral when it is within 1e-6 of an integer. | `MipSolver::kIntTol`, `isIntegral` |
| Bound crossing | 1e-8, absolute | A column whose lower bound passes its upper by at most 1e-8 is not empty; keep the swapped (or clamped) interval. | `DomainPropagator::kTol`, `keepCrossingWithinTolerance` |
| Row slack | 1e-8 times the row's magnitude | A row is violated only past 1e-8 times the largest of 1, its finite sides and its finite activity terms. Bounds derived from a row take the same slack. | `DomainPropagator::propagateRow`, `Presolver::rowTol` |
| Integer bound rounding | 1e-6 in node propagation; in presolve 1e-6, or `1e-8 / \|a\|` when larger, and 1e-8 (or `1e-8 / \|a\|`) where it drops the row | A bound derived for an integer column rounds to the nearest integer within this before it is compared. Node propagation (the domain and objective propagators) rounds at a plain 1e-6; the domain propagator first adds the row slack to the bound's numerator, the objective propagator adds none. Presolve divides by the coefficient `a` without that slack, which scales the sums' rounding by `1/\|a\|`, so it takes the larger of the two. A row presolve drops must still hold at the rounded bound, so there it rounds at no more than its own tolerance. | `DomainPropagator::kIntRoundTol`, `integerRoundTol` in presolve |
| Implied integer bound rounding | 1.1e-5, absolute | With `--implied-integer-bounds`, a bound of a continuous column that equations make whole rounds within this in node propagation and reduced-cost fixing: the 1e-5 that such a column may be off a whole number in a solution, through the 1e-6 of each equation in its chain, plus the 1e-6 of integer columns. | `DomainPropagator::kImpliedRoundTol`, `ImpliedIntegers::kMaxError` |
| Implied integer branching | more than 1e-4 from a whole number | With `--implied-integer-branching`, a continuous column that equations make whole is a branching candidate only at an LP value this far off: ten times the 1e-5 that it may be off in a solution, so both children exclude the LP point by more than any tolerance. Whether a node's point is integral goes by the integer columns alone. | `ReliabilityBranching::kImpliedMinDistance`, `ImpliedIntegers::kMaxError` |
| Row displacement in presolve | 5e-8 of each coefficient and 5e-9 of activity | Fixing a continuous column of width up to 1e-8, or a forcing row's columns, moves the sides of the other rows. In a MIP the moves of a row are summed, and a fixing that takes the sum past either limit, for any column left in the row, is not made (#944). A column whose bounds crossed is held to the same limits, and stays at the bound it had if a row dropped as redundant would miss by more than 1e-6 at the other (#1025). A substitution hands the pivot row's sum on, times its scale, and is not made where that takes another row past a limit; a row's own slack counts as a move where the row becomes an equation (#1082). Such an equation, and a row a column is fixed in, must also stay within the limits in the other rows of its continuous columns, which take the move on; what rows carry into one row that way is summed too (#1082). In a MIP, a doubleton row with a width bounds the column it keeps from both its sides, and is not substituted where that takes a row's sum past 5e-9, also if the row keeps no column, or the objective's past 1e-7 (#1093). A forcing row's fixings are not held to that, nor is a bound taken from a moved row, nor what a carried move goes on to do through a second row. Nor is a move within both limits safe where two rows combine and nearly cancel: -0.5 x0 + y = -0.5 + 4e-9 beside -0.49 x0 + y <= -0.5 left no point (#1093). Nor is a row's move held to the costs of its columns: 4e-9 in a row whose column costs 1e6 is 4e-3 of objective, and can pick the wrong integer point. Nor to a parallel row dropped for it: one 1000 times as large is missed by 1000 times the move, and past 1e-6 the MIP is solved again without presolve. | `movesRowTooFar`, `Presolver::foldMovesTooFar`, `Presolver::moveCarriesTooFar`, `Presolver::row_displacement_`, `Presolver::row_carried_`, `Presolver::objective_displacement_` |
| Continuous bound change | more than 1e-3 and at least 30% of the domain; snap within 1e-9 | A bound the domain propagator derives from a row for a continuous column is kept only if the old bound is infinite, or it tightens by more than 1e-3 (HiGHS's 1000 · feastol) and by at least 30% of the column's width (of the larger magnitude of the two bounds when the other side is infinite). A bound within 1e-9 of the opposite one snaps to it. As HiGHS's `HighsDomain::adjustedUb`/`adjustedLb`; without it continuous bounds crept a little per sweep (#911). | `DomainPropagator::acceptContinuousUpper`/`acceptContinuousLower` |
| Largest derived bound | 1e8, absolute | The domain propagator drops a bound that it derives from a row when its magnitude is above this, as HiGHS does (`abs(bound) * 1e-14 > feastol`). Without it, rows over unbounded integer columns raised each other's bounds until they overflowed (#1207). A bound of the model, a branching or the objective cutoff may be larger. | `DomainPropagator::kMaxDerivedBound` |
| Kept cutoff-probing bound | 1e-6, relative above 1 | With `--cutoff-probing-continuous-bounds`, a continuous column's bound from root cutoff probing is relaxed by this before it becomes the root's, and then goes out to a whole number where that is at most 1 % of what was gained and of the width left (#1179). A restarted run's presolve takes it for a bound of the model. | `keptUpper` in `cutoff_probing.cpp` |
| Prune | 1e-6, absolute | A node is pruned when its bound is within 1e-6 of the incumbent. | `ObjectivePropagator::kPruneTol`, the node queue |
| Improvement | 1e-6, absolute; 1e-9 in the local searches before the root | The solution pool keeps a solution only when it improves by more than 1e-6. The tree takes any strict improvement as its incumbent. LocalMIP and the set search take a point when it beats their best by more than 1e-9. | `SolutionPool::better`, `kObjectiveTol` in `pre_root_local_mip.cpp` and `set_local_search.cpp` |

## The rule

**A test that prunes, fixes or declares infeasible is never stricter than
the feasibility test it guards.** Bound propagation (DomainPropagator, and
through it probing, tree presolve and the cutoff bounds) and the node
search keep every point that holds each row to the row slack and each
bound to the crossing tolerance. Presolve's reductions that replace or drop
a row (singleton rows, forcing, implied equations, duplicate and parallel
rows) still test at an absolute 1e-8, which is stricter than the slack on
large rows, though never stricter than 1e-6; an emptied row, refuted only
past the row slack (#659), is the exception. Rounding
error of the row's own arithmetic is not a reason to remove a point.
Acceptance at 1e-6 is looser than that on rows of magnitude below 100. A
point that violates such a row by between the slack and 1e-6 is accepted
when a heuristic finds it, but the search does not promise to keep it. Nor
does presolve, so a MIP whose best point is such a one can end at a worse
objective with presolve than without (#1082).
Concretely:

- Infeasibility of a row is decided at the row slack, not at an absolute
  1e-8: at terms near 1e9 the activity sums round by more than 1e-8, and a
  point lying exactly on the row read as infeasible (#236).
- A bound crossing within 1e-8 is not a conflict anywhere. Node apply,
  symmetry enforcement, tree presolve, orbital fixing and the cutoff bounds
  all read it the same way (#234, #236). The one exception is presolve after
  it has dropped a singleton row into a column's bounds, or a doubleton
  equation that projects the eliminated column's onto it: fixed at the other
  of the crossed bounds, the column misses that row by up to the crossing
  times its coefficient (1e-9 through 1e4 is 1e-5), so past 1e-6 presolve
  treats it as an emptied row's miss, below: it proves the model infeasible
  or gives up (#863).
- A column whose bounds the model's own rows cross within 1e-8 may be at
  either bound or between. Presolve swaps the two, and fixes the column only
  where its width moves no other row too far (#1025). Where one column's
  crossings add up to more than 1e-8, rows ask for values that far apart, and
  presolve proves the model infeasible or gives up
  (`Presolver::absorbCrossing`). It promises no more than that. Where
  crossings of several rows, each within 1e-8, add up past the tolerance, it
  may prove infeasible a model that is solved without presolve. And bounds and
  coefficients it derived from the column's bound before the crossing are not
  loosened, so an optimum that needs the column past it by the crossing can
  still be lost, depending on the order of the rows.
- Integer bounds round at the integer bound rounding tolerance, never at the
  crossing tolerance (#235, and the objective propagator in #236).
- Slack added to a derived bound is safe only while the row stays in the
  model. Presolve, which drops rows, relaxes its infeasibility claims and,
  for emptied rows alone, its drops. It keeps its absolute tests for bounds
  that replace a row (#210, #215). An emptied row is infeasible past its
  row slack and dropped within 1e-6. Between the two, presolve gives up and
  hands on the model as loaded (`PresolveStats::gave_up_emptied_row`, as at
  its deadline: no postsolve steps, identity maps), unless it proves the
  model infeasible. Kept, the row has no entries for the LP to scale, and
  the LP would read the rounding of the terms folded into it (1e-2 at a
  scale of 3e9, an exactly feasible LP) as infeasible (#659). Dropped, it
  can hide a real miss: after a doubleton substitution the row's scale, and
  so its slack in original units, can be far above the original row's, and
  an exactly infeasible LP came back Optimal at a point 980 off (#679).
  Nothing in the row tells the two apart (#681). The end-of-round scan's
  drops count in `rows_removed` but under no rule.

## Known divergences left as they are

These answer the same question differently but were not reproduced as wrong
answers, and changing them alters behaviour on every model:

- Crossing tests in the reduced-cost fixer use 1e-9, and propagation
  completion uses 1e-6.
- Pruning is absolute 1e-6 and does not scale with the objective's size.
- The tree accepts any strict improvement as its incumbent, but the pool
  needs 1e-6. The pool's best can therefore lag the tree's incumbent by less
  than 1e-6.
- Every incumbent, a node's integral LP point included, must hold its
  rows and bounds to 1e-6 in model units (`heuristic_detail::isFeasiblePoint`,
  #240). The node LP holds them only to its scaled 1e-7, so an integral
  point can fail. It is then re-solved with its integers fixed, cold. If
  that point fails too, the node is branched on an unfixed integer column,
  split at the point's value, so the rest of its subtree is still searched.
  Only a node with every integer fixed, whose completion fails, is fathomed
  as a tolerance call, as for a model feasible only within tolerance.
- Presolve holds its reductions to its own tolerances, so the postsolved
  answer can miss a row of the model as loaded by far more than 1e-6: a
  row dropped as redundant while tight at its bounds turns 1.3e-8 of bound
  slack into 0.05 through a coefficient of 4e6 (#244). The final point is
  therefore checked against the model as loaded, by the same test as every
  incumbent (`pointHoldsModel`), wherever `Presolver` runs ahead of a solve:
  the LP path of `mipx-solve` (#257), `BasisStore::solve`, and
  `MipSolver::solveMinimization`, which solves models without integers
  too. The Python binding's `MipSolver`, `solve_file` and `BasisStore` go
  through these, so they check the same way (#673). The CLI and
  `BasisStore` do not repair a point that fails. A backend holds its rows
  only to its own tolerance (PDLP's is relative), so they blame presolve
  only when the postsolved point misses the loaded model by more than 1e-6
  beyond the presolved point's own worst miss (`pointViolation`). Then the
  model is solved again without presolve, in the CLI on the same backend in
  the time left (the barrier takes no time limit), and that answer stands
  as it would with `--no-presolve`; with no time left the CLI's status is
  `Time limit`. The barrier's own presolve (`BarrierPresolver`) is not
  covered; its answer holds what the barrier holds. `MipSolver`'s rule is
  stricter: every point that fails the test, an LP's included, is
  re-solved with its integers fixed, cold, by a dual simplex capped at
  max(1000, 2(m + n)) iterations and, without native SOS, by no time
  limit. For an LP that is a solve of the whole model without presolve.
  So it rejects every point the CLI's rule rejects, and also one that
  misses only by what the reduced point already missed. A MIP's repaired
  point keeps an `Optimal` status only within the gap tolerance of the
  bound, since its integers were optimal only for the reduced model. If
  the repair fails, or a MIP's misses the gap, the model is solved again
  without presolve in the time and nodes left, and that
  answer stands as it would with presolve off. With no limits left the
  status is the limit hit, with the repaired point or none. The observer
  sees the same gate (#245): an incumbent of the search, accepted against
  the reduced model, is postsolved and checked against the model as loaded
  before it is reported. If it fails, the observer gets its repair with the
  integers fixed, or no report. The search keeps the point it accepted.
- A doubleton equality `a_e x_e + a_k x_k = t` substitutes x_e out by
  HiGHS 1.16.0's rule: a singleton column first, else the sparser of two
  coefficients within a factor of 2, else the larger coefficient (#668).
  With fill-in on, a pick that would insert or leave an entry of at most
  1e-7 leaves the row rather than substituting the other column, which
  goes through the inverse ratio: large, unless the entry is small only
  because x_e's coefficient in that row is, or by cancellation (#686). x_e's bounds v live on as bounds of x_k (unless `a_e v` overflows),
  `(t - a_e v) / a_k` with the numerator exact, rounded outward and widened
  by 4 ulps of v times `|a_e / a_k|`, so a bound an earlier pass rounded
  does not cut off the optimum through a large ratio. The price: with x_k at such a bound,
  postsolve's clamp of x_e moves the row by about 1e-15 times
  `max(|a_e v|, |t - a_e v|)`, past 1e-6 once that nears 1e9; the check of
  the postsolved point above catches it. Presolve does not remove a forcing
  row while a live, unfixed column has a coefficient of at most 1e-8 in it,
  as that column is not pinned (#244); that used to lose a constraint.
- A root cut round whose LP does not solve to optimality is removed again,
  and the root LP goes back to the previous round's (#240). The cuts are
  valid, so such an LP is a numerical failure, not a proof of infeasibility.
- The dual simplex holds bounds to 1e-7 in its scaled space, and column
  scaling stretches that on a column of tiny coefficients. The LP audit
  (#237) saw basic columns past their bounds by up to 1e-3 in model units
  while every row held to its tolerance. The solver therefore checks an
  optimal point unscaled, to 1e-6, and solves on without scaling when it
  misses (`cleanUpUnscaled`, #304, #313). A warm optimum is checked whole
  before it is used, its multipliers and the gap to 1e-6 too
  (`optimalityHoldsUnscaled`, #241, #249). One that fails goes to the same
  clean-up, from the warm basis and with the final dual tolerance on (#1129),
  whose answer counts only if it passes that check too, or its ray proves the
  verdict; otherwise a cold solve answers. The CLI's check of a postsolved
  point (#257) re-solves only for a miss presolve added. `MipSolver`'s, with
  presolve on, re-solves cold for any miss; if that point misses too, the
  solve without presolve that follows stands as it is.
- Models that are feasible, or infeasible, only within that tolerance can
  be answered either way, and a warm and a cold solve of one model can
  disagree. The LP audit counts these as tolerance calls, not failures.

## Checking it

The validity audits in `tests/test_validity.cpp` enumerate small models and
check the solver against them. `tests/test_lp_validity.cpp` does the same for
the dual simplex, checking each answer with a certificate: a primal-dual
pair, or a Farkas ray. The `Regression #236` cases there are the
constructions that broke the rule: rows with terms near 1e9, and rows with a
coefficient near 1e-9 to 1e-6. Each incumbent the search submits goes through
`MipSolver::setIncumbentObserver` and is checked against the model as given.
