\ An LP whose rows imply the upper bounds activity tightening gives x and y,
\ for the CLI's zero-cost test (#843): x has no cost and y has one. The fixed
\ z is there for presolve to remove, as mipx-solve drops a presolve that
\ removes nothing. The optimum is -5 at x = 1.5, y = 2.5.
Minimize
 obj: - 2 y
Subject To
 cap: x + y + z <= 5
 diff: x - y >= -1
Bounds
 z = 1
End
