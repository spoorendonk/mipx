\ Seed 118972 of #603's random LP generator: exactly infeasible, and called
\ so by presolve today. It guards the pending #668: with its
\ doubleton pivot, presolve substitutes the equality r1 into r2, which then
\ cancels to -99 x0 >= -98999.9995, and the forcing and empty-row tests
\ excuse the miss at the row's scale: presolve calls the LP feasible with a
\ point that misses the model as loaded. Every path that presolves an LP
\ must catch that point and answer Infeasible (#673).
Minimize
 obj: - x0 + 3 x1
Subject To
 r0: - 0.1 x0 + x1 <= -95
 r1: - x0 + x1 = -995
 r2: x0 - 100 x1 >= 500.0005
Bounds
 x0 >= 1000
 -inf <= x1 <= 5
End
