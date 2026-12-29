#pragma once

#include "mipx/deadline.h"
#include "mipx/heuristics.h"

#include <cstdint>
#include <optional>
#include <string>

namespace mipx::heuristic_detail {

/// Where the searches of gpu_jump_kernel.h run.
enum class JumpDevice {
    Metal,     ///< An Apple GPU, in a build with MIPX_USE_METAL.
    CpuLanes,  ///< One CPU thread, group after group: for tests and debugging, and slow.
};

struct GpuJumpOptions {
    JumpDevice device = JumpDevice::Metal;
    std::uint64_t seed = 1;
    Index searches = 256;  ///< At once; fewer when max_bytes does not hold them.
    /// Moves, and matrix entries of the busiest lane, of a search in one call of the kernel.
    /// A call ends when its last search does, so they bound how late a point is seen.
    Index steps_per_call = 1000;
    Index work_per_call = 40000;
    std::int64_t max_calls = 0;                    ///< 0: no limit but the deadline.
    std::size_t max_bytes = std::size_t{2} << 30;  ///< Of the searches' own memory.
    /// Go on after the first call with a point, for better ones, until a limit.
    bool keep_going = false;
};

struct GpuJumpResult {
    std::optional<HeuristicSolution> solution;  ///< The best point the CPU accepted.
    std::string device;                         ///< Empty: no such device, nothing ran.
    Index searches = 0;
    std::int64_t calls = 0;
    std::int64_t steps = 0;               ///< Of all searches.
    std::int64_t minima = 0;              ///< Local minima of all searches.
    std::int64_t accepted = 0;            ///< Points the kernel found that hold the model.
    std::int64_t refused = 0;             ///< Points the kernel found that the CPU's check refused.
    double setup_seconds = 0.0;           ///< Compiling the kernel and copying the model.
    double first_seconds = -1.0;          ///< From the start to the first accepted point.
    std::optional<Real> first_objective;  ///< The best of the first call with a point.
};

/// The feasibility jump as many searches at once on a GPU (#1104), each from its own
/// start: the bound nearest to 0 as in runPreRootFeasibilityJump, that start with a
/// tenth or half of the columns drawn anew, or each column at the bound its cost
/// prefers. The kernel's points are candidates: each is checked here in double
/// precision on `problem`, and one that fails counts as refused. A search that found
/// a point starts anew with other random numbers, and elsewhere if that point was its
/// start.
///
/// The result depends on the model, the seed and the options, and not on the device or
/// how fast it is, unless the deadline ends the search. Nothing calls this in a solve.
/// Without a device, or for a model with semicontinuous columns, SOS or indicator
/// constraints not yet lowered to rows, nothing runs. Throws std::runtime_error when the
/// device fails.
GpuJumpResult runGpuFeasibilityJump(const LpProblem& problem, const GpuJumpOptions& options,
                                    Deadline deadline);

}  // namespace mipx::heuristic_detail
