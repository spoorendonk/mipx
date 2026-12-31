#pragma once

#include "mipx/solve_clock.h"

namespace mipx::test {

/// Puts every solve's time limit on the CPU time of the test process, so that
/// other work on the machine does not move where a limit falls.
struct CpuClock {
    CpuClock() { SolveClock::useCpuTime(true); }
    ~CpuClock() { SolveClock::useCpuTime(false); }
    CpuClock(const CpuClock&) = delete;
    CpuClock& operator=(const CpuClock&) = delete;
};

}  // namespace mipx::test
