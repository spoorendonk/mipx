#pragma once

#include "mipx/core.h"
#include "mipx/deadline.h"

#include <cstdint>
#include <span>
#include <vector>

namespace mipx {

struct LpProblem;

struct CutoffProbingConfig {
    std::uint64_t work_limit = 0;  // Stop once CutoffProbingStats::work reaches it (0 = none).
    Deadline deadline;
};

struct CutoffProbingStats {
    Int variables_probed = 0;
    Int infeasible_up = 0;    // probes at 1 that failed
    Int infeasible_down = 0;  // probes at 0 that failed
    Int columns_fixed = 0;    // integer columns fixed, those behind a failed probe included
    Int implications = 0;
    // Matrix and objective entries read, implications followed and stored.
    std::uint64_t work = 0;
    bool stopped_at_work_limit = false;
    bool stopped_at_deadline = false;
    /// No point of the domain is better than the cutoff.
    bool infeasible = false;
};

/// Probe binaries under the objective cutoff (#763), as HiGHS does with the
/// fractional binaries of its root LP: fix each candidate to 1, then to 0,
/// and propagate the rows, the cutoff row c^T x + offset <= cutoff and the
/// implications that earlier probes found. A probe that fails fixes the
/// binary to its other value for all later probes.
///
/// `lower` and `upper` receive the problem's bounds with those of the integer
/// columns tightened. They hold for every solution better than the cutoff, and
/// for no other: the incumbent itself may lie outside them. The cutoff is the
/// one ObjectivePropagator takes. The implications hold no further than the
/// bounds do, so they are not handed out.
///
/// Semi-continuous and semi-integer columns are not supported: the problem is
/// then left as it is.
CutoffProbingStats probeUnderCutoff(const LpProblem& problem, std::span<const Index> candidates,
                                    Real cutoff, std::vector<Real>& lower, std::vector<Real>& upper,
                                    const CutoffProbingConfig& config = {});

}  // namespace mipx
