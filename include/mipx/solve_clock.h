#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>

namespace mipx {

/// The clock behind every time limit, time budget and reported time of a
/// solve: wall-clock time, or the CPU time of the whole process once
/// useCpuTime(true) is called. CPU time does not run while other programs hold
/// the cores, so waiting for one cuts no solve short; a loaded machine may still
/// do less in a second of it. It adds up over the threads, and does not see time
/// spent on a GPU.
class SolveClock {
public:
    using duration = std::chrono::steady_clock::duration;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::steady_clock::time_point;
    static constexpr bool is_steady = true;

    [[nodiscard]] static time_point now() noexcept {
        const time_point wall = std::chrono::steady_clock::now();
        return usesCpuTime() ? cpuTime(wall) : wall;
    }

    /// Switches the clock of the whole process. The two clocks have no common
    /// origin, so call this before the first solve and never during one.
    static void useCpuTime(bool on) noexcept {
        cpu_.store(0, std::memory_order_relaxed);
        read_at_.store(0, std::memory_order_relaxed);
        cpu_time_.store(on, std::memory_order_relaxed);
    }
    [[nodiscard]] static bool usesCpuTime() noexcept {
        return cpu_time_.load(std::memory_order_relaxed);
    }

private:
    // A read of the CPU time is a syscall, and a solve asks for the time often:
    // read each time, it took 60 % more instructions on flugpl and 4 % on air05.
    // So it is read once per millisecond of wall-clock time, in which each thread
    // can add no more than that to it. It never goes back, whichever thread asks.
    static constexpr rep kReread = duration(std::chrono::milliseconds(1)).count();

    [[nodiscard]] static time_point cpuTime(time_point wall) noexcept {
        const rep at = wall.time_since_epoch().count();
        rep last = cpu_.load(std::memory_order_relaxed);
        if (at - read_at_.load(std::memory_order_relaxed) < kReread) {
            return time_point(duration(last));
        }
        timespec ts{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        const rep cpu = std::chrono::duration_cast<duration>(std::chrono::seconds(ts.tv_sec) +
                                                             std::chrono::nanoseconds(ts.tv_nsec))
                            .count();
        while (last < cpu && !cpu_.compare_exchange_weak(last, cpu, std::memory_order_relaxed)) {
        }
        read_at_.store(at, std::memory_order_relaxed);
        return time_point(duration(std::max(last, cpu)));
    }

    static inline std::atomic<bool> cpu_time_{false};
    static inline std::atomic<rep> cpu_{0};      // the last CPU time read
    static inline std::atomic<rep> read_at_{0};  // the wall-clock time of that read
};

}  // namespace mipx
