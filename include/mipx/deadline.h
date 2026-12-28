#pragma once

#include "mipx/solve_clock.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <optional>

namespace mipx {

/// A point in SolveClock's time a solve must stop by; none by default. Checked inside
/// long loops (the barrier's iterations and factorizations, #275), so it is
/// one comparison when unset and one clock read when set (see passed()).
class Deadline {
public:
    using Clock = SolveClock;

    Deadline() = default;
    /// seconds < 0 (or NaN): none; 0 or more: that long from now. Above
    /// kNever (an infinite limit included) also none: the clock's duration
    /// would overflow.
    [[nodiscard]] static Deadline after(double seconds,
                                        std::optional<Clock::time_point> start = std::nullopt) {
        constexpr double kNever = 1e9;  // ~32 years
        Deadline d;
        if (seconds >= 0.0 && seconds <= kNever) {
            d.set_ = true;
            d.at_ = (start ? *start : Clock::now()) + std::chrono::duration_cast<Clock::duration>(
                                                          std::chrono::duration<double>(seconds));
        }
        return d;
    }

    /// Keep this stop flag and use the earlier of the two time limits.
    [[nodiscard]] Deadline limitBy(const Deadline& other) const {
        Deadline d = *this;
        if (other.set_ && (!d.set_ || other.at_ < d.at_)) {
            d.set_ = true;
            d.at_ = other.at_;
        }
        return d;
    }

    /// This deadline, passed also once `*flag` is true: a caller's stop
    /// request (the MIP root race's), which the long loops then end on too.
    /// The flag must outlive the copy; nullptr adds none.
    [[nodiscard]] Deadline orStop(const std::atomic<bool>* flag) const {
        Deadline d = *this;
        d.stop_ = flag;
        return d;
    }

    /// Whether a time is set; a stop flag alone is not one.
    [[nodiscard]] bool isSet() const { return set_; }
    /// The time has passed, or the stop flag is raised. Never early; late only
    /// if the coarse clock lags by more than coarseMargin() (a stalled
    /// timekeeping CPU). On Linux it reads the coarse monotonic clock first
    /// and the precise one only within coarseMargin() of the deadline: where
    /// the kernel's clocksource is HPET (a host whose TSC it found unstable),
    /// each precise read is a syscall of about a microsecond, and the long
    /// loops call this often (#530).
    [[nodiscard]] bool passed() const { return (set_ && timePassed()) || stopped(); }
    [[nodiscard]] bool passed(Clock::time_point now) const {
        return (set_ && now >= at_) || stopped();
    }
    /// The stop flag is raised, whatever the time.
    [[nodiscard]] bool stopped() const {
        return stop_ != nullptr && stop_->load(std::memory_order_relaxed);
    }
    /// Seconds left, at least 0; -1 when none is set.
    [[nodiscard]] double remainingSeconds() const {
        if (!set_) {
            return -1.0;
        }
        const double left = std::chrono::duration<double>(at_ - Clock::now()).count();
        return left > 0.0 ? left : 0.0;
    }

    /// CLOCK_MONOTONIC_COARSE as a Clock time point: the same timeline as
    /// Clock (CLOCK_MONOTONIC), never ahead of it and usually about a tick
    /// behind (see coarseMargin()), read without touching the clocksource.
    /// Clock::now() where there is none, and when Clock is CPU time.
    [[nodiscard]] static Clock::time_point coarseNow() {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_COARSE)
        timespec ts{};
        if (!Clock::usesCpuTime() && clock_gettime(CLOCK_MONOTONIC_COARSE, &ts) == 0) {
            return Clock::time_point(std::chrono::duration_cast<Clock::duration>(
                std::chrono::seconds(ts.tv_sec) + std::chrono::nanoseconds(ts.tv_nsec)));
        }
#endif
        return Clock::now();
    }

    /// How far ahead of coarseNow() a deadline must be for passed() to say
    /// "not yet" without a precise read: eight ticks of the coarse clock, at
    /// least 20 ms. The coarse clock lags by about a tick, but up to about
    /// five when the timekeeping CPU stalls (a descheduled vCPU) before
    /// another takes over.
    [[nodiscard]] static Clock::duration coarseMargin() {
        static const Clock::duration margin = [] {
            Clock::duration tick = std::chrono::milliseconds(10);
#if defined(__linux__) && defined(CLOCK_MONOTONIC_COARSE)
            timespec res{};
            if (clock_getres(CLOCK_MONOTONIC_COARSE, &res) == 0) {
                tick = std::chrono::duration_cast<Clock::duration>(
                    std::chrono::seconds(res.tv_sec) + std::chrono::nanoseconds(res.tv_nsec));
            }
#endif
            return std::max<Clock::duration>(8 * tick, std::chrono::milliseconds(20));
        }();
        return margin;
    }

private:
    [[nodiscard]] bool timePassed() const {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_COARSE)
        const Clock::time_point coarse = coarseNow();
        if (coarse >= at_) {
            return true;  // the coarse clock never runs ahead of Clock
        }
        if (at_ - coarse > coarseMargin()) {
            return false;
        }
#endif
        return Clock::now() >= at_;
    }

    bool set_ = false;
    Clock::time_point at_{};
    const std::atomic<bool>* stop_ = nullptr;
};

/// A Deadline read by work done, for loops whose steps are too cheap to read
/// the clock on each: passed(work) adds `work` to a count and asks the
/// deadline only once the count reaches `stride` since the last time it did,
/// one subtraction and branch otherwise. The loop overshoots the deadline by
/// at most `stride` units of its work, so size the stride and the units so
/// that is microseconds. app1-1's factorizations read the clock once or twice
/// per elimination step, mostly singletons, at 17 % of its cycles (#907).
/// Local to one loop and one thread.
class DeadlinePoll {
public:
    DeadlinePoll(Deadline deadline, long long stride)
        : deadline_(deadline), stride_(stride), left_(stride) {}

    [[nodiscard]] bool passed(long long work = 1) {
        left_ -= work;
        if (left_ > 0) {
            return false;
        }
        left_ = stride_;
        ++asks_;
        return deadline_.passed();
    }

    /// How often it has asked the deadline.
    [[nodiscard]] int asks() const { return asks_; }

private:
    Deadline deadline_;  // a copy: a temporary may be passed in
    long long stride_;
    long long left_;
    int asks_ = 0;
};

}  // namespace mipx
