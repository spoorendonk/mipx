#pragma once

#include <atomic>
#include <cstdint>

namespace mipx {

/// Work units a second of root LP solving or cut separation comes to, for a
/// limit that must be the same on every run yet stand for a share of the time
/// limit. The root cut loops of #778's logs did 770 to 2250 of LP work, most
/// near 1000. Gomory and path separation came to 420 to 2430 on eight of its
/// models, 920 in the geometric mean (#808).
inline constexpr double kWorkUnitsPerSecond = 1000.0;

/// Work units of one step of symmetry detection or enforcement, the weight
/// WorkUnits gives a tick. Unscaled, the steps used up the budgets that other
/// work shares with them, such as a restarted root's cut loop (#955).
inline constexpr double kSymmetryWorkUnit = 1e-6;

/// Work units of one operation that BarrierSolver and PdlpSolver count in
/// LpResult::work_units. Unscaled, one root LP or analytic centre used up the
/// root cut loop's budget, and the root got no cuts (#1024).
inline constexpr double kLpOperationWorkUnit = 1e-6;

/// Deterministic work counter for platform-independent performance measurement.
///
/// Counts weighted units of work (nonzeros touched, candidates scanned, etc.)
/// instead of wall-clock time. The count is deterministic in serial mode and
/// approximately reproducible in parallel mode.
///
/// Overhead: one integer addition per instrumented operation.
class WorkUnits {
public:
    WorkUnits() = default;

    /// Add work units (e.g., number of nonzeros processed).
    void count(uint64_t work) { ticks_ += work; }

    /// Get raw tick count.
    [[nodiscard]] uint64_t ticks() const { return ticks_; }

    /// Get work in normalized units (roughly calibrated to seconds on modern hardware).
    [[nodiscard]] double units() const { return static_cast<double>(ticks_) * 1e-6; }

    /// Reset counter.
    void reset() { ticks_ = 0; }

    /// Accumulate from another counter.
    void add(const WorkUnits& other) { ticks_ += other.ticks_; }

private:
    uint64_t ticks_ = 0;
};

/// Thread-safe variant for parallel tree search.
class AtomicWorkUnits {
public:
    AtomicWorkUnits() = default;

    /// Atomically add work units.
    void count(uint64_t work) { ticks_.fetch_add(work, std::memory_order_relaxed); }

    /// Get raw tick count.
    [[nodiscard]] uint64_t ticks() const { return ticks_.load(std::memory_order_relaxed); }

    /// Get work in normalized units.
    [[nodiscard]] double units() const { return static_cast<double>(ticks()) * 1e-6; }

    /// Accumulate from a non-atomic counter.
    void add(const WorkUnits& other) { ticks_.fetch_add(other.ticks(), std::memory_order_relaxed); }

private:
    std::atomic<uint64_t> ticks_{0};
};

}  // namespace mipx
