#include "mipx/deadline.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <thread>

using namespace mipx;
using Clock = Deadline::Clock;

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
    CHECK(Deadline::after(0.0).passed());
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
    CHECK(d.passed());
}

TEST_CASE("Deadline: the coarse clock trails the precise one by under the margin", "[deadline]") {
    const auto before = Clock::now();
    const auto coarse = Deadline::coarseNow();
    const auto after = Clock::now();
    CHECK(coarse <= after);
    CHECK(before - coarse < Deadline::coarseMargin());
}

TEST_CASE("Deadline: the stop flag passes it whatever the time", "[deadline]") {
    std::atomic<bool> stop{false};
    const Deadline d = Deadline::after(3600.0).orStop(&stop);
    CHECK_FALSE(d.passed());
    stop.store(true);
    CHECK(d.passed());
    CHECK(Deadline().orStop(&stop).passed());
}
