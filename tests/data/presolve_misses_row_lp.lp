\ An LP whose presolved answer misses a row. Doubleton aggregation of r1
\ substitutes the singleton column x2 = 1 + 1000000 x1, and projects x2's
\ upper bound onto x1 as x1 <= 9999.9999993, rounded outward by a few ulps of
\ x1 (#668) so that no point of the row is cut off. x1 goes to that bound, and
\ postsolve rebuilds x2 through the 1e6 coefficient: past its own bound by
\ about 1e-5, clamped back, and r1 misses by as much. (Issue #257's model
\ missed through a skipped projection, fixed by #325; the model before #668
\ through a substitution by the 1e-6 coefficient, which #668 no longer takes.)
\ The optimum is x1 = 9999.9999993, objective -9999.9999993.
Minimize
 obj: - x1
Subject To
 r0: x1 + x3 <= 20000
 r1: x2 - 1000000 x1 = 1
Bounds
 x1 free
 x2 <= 10000000000.3
 0 <= x3 <= 1
End
