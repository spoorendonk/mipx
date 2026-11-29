\ An LP on which mipx's aggregator (#348) fires, for mipx-solve's
\ --presolve-aggregator test (#574): x is free and implied free by e and the
\ rows it shares with w and v, so the aggregator substitutes it out of e into
\ r1 and r2, filling in y and z. The optimum is -7 at x = 1.
Minimize
 obj: x - w - v
Subject To
 e: x + y + z = 4
 r1: x + w <= 5
 r2: x - v >= -3
 r3: y + z <= 3
Bounds
 x free
 0 <= y <= 10
 0 <= z <= 10
 0 <= w <= 10
 0 <= v <= 10
End
