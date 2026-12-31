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
    /// Hand out the bounds found for continuous columns too.
    bool continuous_bounds = false;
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
/// columns tightened, and with `config.continuous_bounds` those of the
/// continuous ones, relaxed by the feasibility tolerance and then out to a
/// whole number where that is next to nothing. They hold for every solution
/// better than the cutoff, and for no other: the incumbent itself may lie
/// outside them. The cutoff is the one ObjectivePropagator takes. The
/// implications hold no further than the bounds do, so they are not handed out.
///
/// Semi-continuous and semi-integer columns are not supported: the problem is
/// then left as it is.
CutoffProbingStats probeUnderCutoff(const LpProblem& problem, std::span<const Index> candidates,
                                    Real cutoff, std::vector<Real>& lower, std::vector<Real>& upper,
                                    const CutoffProbingConfig& config = {});

/// What tighter bounds of the continuous columns do to the big-Ms.
struct BigMShrink {
    Int columns_narrowed = 0;     // Continuous columns with a tighter bound.
    Int columns_made_finite = 0;  // Of them, those whose width was infinite and no longer is.
    /// Mean share of the width that went, over the narrowed columns of finite width.
    Real width_share = 0.0;
    Int rows = 0;  // Rows whose big-M gets smaller.
    /// Sum over those rows of the share by which it does, divided by all rows.
    Real shrink = 0.0;
    /// False if the limits in the config cut it: rows and shrink are then 0.
    bool complete = true;
    std::uint64_t work = 0;  // Matrix entries read, as CutoffProbingStats::work has them.
};

/// Compares the problem's continuous bounds with those in `lower` and `upper`.
/// The big-M of a one-sided row is what presolve's coefficient strengthening
/// leaves of its largest integer coefficient: at most the row's largest activity
/// less its side. The integer columns have the bounds of `lower` and `upper` on
/// both sides of the comparison, so what fixing them gives does not count. The
/// continuous ones take what the rows give them on both sides, as presolve does
/// at a restart: a job shop's makespan bounds the starts, and those the big-Ms.
/// Of `config`, the limits count.
BigMShrink measureBigMShrink(const LpProblem& problem, std::span<const Real> lower,
                             std::span<const Real> upper, const CutoffProbingConfig& config = {});

}  // namespace mipx
