#pragma once

#include "mipx/core.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>

namespace mipx {

/// The log line on nodes dropped without an LP verdict. The lowest bound among
/// them may lie past the optimum, as any one node's may, so the line ends on
/// the search's own: the lower of that and `open_bound`, the lowest of the
/// nodes still open (kInf for none). Both are of the minimization the solver
/// runs; `obj_sign` takes them to the model's sense (#998). The search is the
/// current run's: after a root restart the result may report the first root's
/// better bound.
inline std::string droppedNodesLine(Int no_verdict, Int time_limit, Real dropped_bound,
                                    Real open_bound, Real obj_sign) {
    std::array<char, 256> line{};
    std::snprintf(line.data(), line.size(),
                  "Search incomplete: %d node(s) dropped without an LP verdict, %d at the time "
                  "limit, the lowest at %.10g; search bound %.10g\n",
                  no_verdict, time_limit, obj_sign * dropped_bound,
                  obj_sign * std::min(dropped_bound, open_bound));
    return line.data();
}

}  // namespace mipx
