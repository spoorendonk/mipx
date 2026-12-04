\ presolve_misses_row_lp.lp at an activity of 1e9 (#673). Presolve removes
\ every row and column, and the postsolved point misses r0 by about 0.03,
\ an absolute miss past 1e-6 on a row whose activity is 1e9. Every path
\ that presolves an LP (the CLI, MipSolver and so the Python binding) must
\ catch it and solve again without presolve.
\ The optimum is x1 = 999999999 / 999999, objective 1000.000999000999.
Minimize
 obj: x1
Subject To
 r0: x2 - x1 = 1000000000
 r1: x2 - 1000000 x1 = 1
End
