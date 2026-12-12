#pragma once

// Lifted covers of a base inequality (#757), translated from HiGHS 1.16.1's
// highs/mip/HighsCutGeneration.cpp: determineCover and the three superadditive
// liftings. HiGHS's licence is in src/presolve/presolve_clique_table.h.
//
// Not CutFamily::LiftedCover (lifted_cover.cpp), which takes a cover off a
// single model row: these work on whatever aggregation a separator built.

#include "cut_generation.h"

#include <cstdint>
#include <functional>

namespace mipx::cut_generation {

enum class CoverResult : std::uint8_t {
    None,
    Cut,          // in the base inequality's scale
    IntegralCut,  // on integer columns, with integral coefficients and side
};

/// Replace `base` by a lifted cover inequality valid for it. Every integer
/// column needs a finite upper bound and a positive coefficient, and every
/// continuous one a negative coefficient, as preprocessBase and
/// complementToPositive leave them. `tie_seed` orders equal columns, which
/// HiGHS does at random. On None `base` is unspecified; that includes
/// `past_deadline` saying so, which the mixed liftings ask per column, being
/// quadratic in the row.
CoverResult liftedCover(BaseInequality& base, std::uint64_t tie_seed,
                        const std::function<bool()>& past_deadline);

}  // namespace mipx::cut_generation
