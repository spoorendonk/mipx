#pragma once

#include "mipx/core.h"
#include "mipx/lp_problem.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

/// HiGHS 1.16's lurking bounds (HighsRedcostFixing::addRootRedcost and
/// getLurkingBounds): what reduced-cost fixing at each root LP would tighten
/// an integer column to, and from which cutoff down it would. A column the rows
/// alone hold at a bound has an infinite reduced cost, so its cutoff is infinite.
class LurkingBounds {
public:
    /// Every solution with an objective below `cutoff` holds the bound.
    struct Change {
        Real cutoff = 0.0;
        Index col = -1;
        Real bound = 0.0;
        bool is_upper = false;
    };

    /// Add what an optimal root LP with these column bounds gives.
    void record(std::span<const VarType> types, std::span<const Real> lower,
                std::span<const Real> upper, std::span<const Real> reduced_costs, Real objective);
    [[nodiscard]] bool empty() const { return lower_.empty(); }
    /// The bounds tighter than the given ones, the highest cutoff first.
    [[nodiscard]] std::vector<Change> collect(std::span<const Real> lower,
                                              std::span<const Real> upper) const;

private:
    struct Step {
        Real cutoff = 0.0;
        std::int64_t bound = 0;
    };
    /// By rising cutoff. A later step is never as tight as an earlier one, also
    /// at an equal cutoff; `record` relies on it and keeps it.
    using Steps = std::vector<Step>;
    std::vector<Steps> lower_;
    std::vector<Steps> upper_;
    Steps merged_;  // `record`'s scratch.
};

}  // namespace mipx
