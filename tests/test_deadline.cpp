#include "mipx/deadline.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <thread>

using namespace mipx;
using Clock = Deadline::Clock;

namespace {
bool coarseLagsPastMargin() {
    return Clock::now() - Deadline::coarseNow() >= Deadline::coarseMargin();
}
}  // namespace

TEST_CASE("Deadline: none set never passes", "[deadline]") {
    const Deadline none;
    CHECK_FALSE(none.isSet());
    CHECK_FALSE(none.passed());
    CHECK_FALSE(Deadline::after(-1.0).passed());
    CHECK_FALSE(Deadline::after(1e12).isSet());
}

TEST_CASE("Deadline: zero seconds has passed at once", "[deadline]") {
    // Inside the coarse margin, so passed() must fall back to the precise
    // clock rather than wait for the coarse one to tick past.
    const bool passed = Deadline::after(0.0).passed();
    if (!coarseLagsPastMargin()) {
        CHECK(passed);
    }
}

TEST_CASE("Deadline: a past start has passed", "[deadline]") {
    const auto start = Clock::now() - std::chrono::seconds(5);
    CHECK(Deadline::after(1.0, start).passed());
}

TEST_CASE("Deadline: far ahead has not passed", "[deadline]") {
    CHECK_FALSE(Deadline::after(3600.0).passed());
}

TEST_CASE("Deadline: inside the coarse margin it is exact", "[deadline]") {
    // A deadline closer than the margin: not passed before it, passed once
    // the precise clock reaches it, without waiting on the coarse clock.
    // The deadline lies in [earliest, latest]; a check bracketed by precise
    // reads that both fall before earliest must say no, so a test thread
    // preempted past it on a loaded host skips that check, not fails it.
    const auto margin = Deadline::coarseMargin();
    const auto half = std::chrono::duration_cast<Clock::duration>(margin / 2);
    const auto earliest = Clock::now() + half;
    const Deadline d = Deadline::after(std::chrono::duration<double>(half).count());
    const auto latest = Clock::now() + half;
    const bool early = d.passed();
    if (Clock::now() + std::chrono::microseconds(1) < earliest) {
        CHECK_FALSE(early);
    }
    while (Clock::now() < latest) {
        std::this_thread::yield();
    }
    // The kernel does not bound the coarse clock's lag (a stalled timekeeping
    // CPU), and passed() may then be late; skip rather than fail there.
    if (!coarseLagsPastMargin()) {
        CHECK(d.passed());
    }
}

TEST_CASE("Deadline: the coarse clock never runs ahead of the precise one", "[deadline]") {
    const auto coarse = Deadline::coarseNow();
    const auto after = Clock::now();
    CHECK(coarse <= after);
}

TEST_CASE("Deadline: the stop flag passes it whatever the time", "[deadline]") {
    std::atomic<bool> stop{false};
    const Deadline d = Deadline::after(3600.0).orStop(&stop);
    CHECK_FALSE(d.passed());
    stop.store(true);
    CHECK(d.passed());
    CHECK(Deadline().orStop(&stop).passed());
}

TEST_CASE("Deadline: on the CPU clock only work brings it closer", "[deadline]") {
    struct CpuClock {
        CpuClock() { SolveClock::useCpuTime(true); }
        ~CpuClock() { SolveClock::useCpuTime(false); }
    } const cpu_clock;
    const Deadline d = Deadline::after(0.2);
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK_FALSE(d.passed());
    CHECK(d.remainingSeconds() > 0.0);
    while (!d.passed()) {  // ends once this loop has run up 0.2 s
    }
    CHECK(d.remainingSeconds() == 0.0);
}

TEST_CASE("DeadlinePoll: asks the deadline once a stride of work is done", "[deadline]") {
    // A raised stop flag makes the deadline passed whenever it is asked, so
    // the poll's answers show exactly when it asked.
    std::atomic<bool> stop{true};
    const Deadline d = Deadline().orStop(&stop);
    DeadlinePoll poll(d, 10);
    for (int i = 0; i < 9; ++i) {
        CHECK_FALSE(poll.passed());
    }
    CHECK(poll.passed());
    // Counted afresh after each ask.
    CHECK_FALSE(poll.passed(9));
    CHECK(poll.passed(1));
    // Work of a stride or more asks every time.
    CHECK(poll.passed(10));
    CHECK(poll.passed(25));
}

TEST_CASE("DeadlinePoll: asks a deadline not passed and says so", "[deadline]") {
    std::atomic<bool> stop{false};
    const Deadline d = Deadline::after(3600.0).orStop(&stop);
    DeadlinePoll poll(d, 4);
    for (int i = 0; i < 8; ++i) {
        CHECK_FALSE(poll.passed());
    }
    stop.store(true);
    CHECK_FALSE(poll.passed(3));
    CHECK(poll.passed(1));
}
