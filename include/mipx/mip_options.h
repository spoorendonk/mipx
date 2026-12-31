#pragma once

#include <cstdint>

namespace mipx {

/// The method that solves the root LP.
enum class RootLpPolicy {
    DualDefault,                 ///< The dual simplex.
    BarrierRoot,                 ///< The barrier, with crossover.
    PdlpRoot,                    ///< PDLP.
    ConcurrentRootExperimental,  ///< A race of the methods.
};

/// How far the search leans on strong branching, estimates and restarts.
enum class SearchProfile {
    Stable,
    Default,
    Aggressive,
};

/// How several threads share the search.
enum class ParallelMode {
    Deterministic,  ///< The search repeats run to run, unless a time limit ends it or one of its
                    ///< stages.
    Opportunistic,  ///< Threads go on as soon as they can; runs may differ.
};

enum class ExactRefinementMode {
    Off,
    Auto,
    On,
};

/// Finite solves use a fraction of the original solve limit, clipped to the
/// remaining solve time. Unlimited solves use the deterministic work limit.
struct MipOverheadLimit {
    double time_fraction = 0.0;
    std::uint64_t work_limit = 0;
};

/// Both counters are recorded when the allowance is enabled. Only the counter
/// corresponding to the solve's limit determines when the phase stops.
struct MipOverheadUsage {
    double seconds = 0.0;
    std::uint64_t work = 0;
};

}  // namespace mipx
