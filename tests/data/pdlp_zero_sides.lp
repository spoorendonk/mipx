\ A transport LP whose row sides are all 0: every supply and demand is a share
\ of the column total, fixed at 1e6. Presolve moves the fixed column into the
\ sides, so the presolved rows have sides near 1e5 and the model as loaded has
\ none (#813).
Minimize
 cost: 3 x11 + 7 x12 + 5 x13 + 9 x14 + 4 x15
     + 6 x21 + 2 x22 + 8 x23 + 5 x24 + 7 x25
     + 8 x31 + 6 x32 + 3 x33 + 4 x34 + 9 x35
     + 5 x41 + 8 x42 + 6 x43 + 7 x44 + 2 x45
Subject To
 s1: x11 + x12 + x13 + x14 + x15 - 0.31 total <= 0
 s2: x21 + x22 + x23 + x24 + x25 - 0.27 total <= 0
 s3: x31 + x32 + x33 + x34 + x35 - 0.24 total <= 0
 s4: x41 + x42 + x43 + x44 + x45 - 0.18 total <= 0
 d1: x11 + x21 + x31 + x41 - 0.12 total = 0
 d2: x12 + x22 + x32 + x42 - 0.21 total = 0
 d3: x13 + x23 + x33 + x43 - 0.16 total = 0
 d4: x14 + x24 + x34 + x44 - 0.28 total = 0
 d5: x15 + x25 + x35 + x45 - 0.18 total = 0
Bounds
 total = 1000000
End
