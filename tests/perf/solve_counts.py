"""A process with its CPU time, instructions and CPU cycles, read from outside it (#1057).

The counts come from the kernel counters that `perf stat` reads on Linux and
`/usr/bin/time -l` on macOS. They are read here and not by those tools, so that
the solver stays this process's own child: a signal reaches it, and its exit
code tells what ended it.

On Linux they are of user code only, as the kernel's work varies with the
machine's load, from the exec on and with threads and child processes. They need
`kernel.perf_event_paranoid` at 2 or less. macOS has only counts that include
the kernel's work, with threads but not child processes. A count that cannot be
read is None.
"""

from __future__ import annotations

import ctypes
import errno
import math
import os
import platform
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    import signal
    from pathlib import Path

LIBC = ctypes.CDLL(None, use_errno=True)
LINUX = platform.system() == "Linux"
MACOS = platform.system() == "Darwin"
HARD_LIMIT_AFTER = 30  # CPU seconds from the signal at the CPU limit to the kill

# waitid(2), which Python lacks on macOS before 3.13.
P_PID, WEXITED = 1, 4
WNOWAIT = 0x20 if MACOS else 0x01000000

# proc_pid_rusage(2): struct rusage_info_v4 is a UUID and 35 64-bit counts.
RUSAGE_INFO_V4 = 4
RUSAGE_V4 = struct.Struct("=16x35Q")
V4_INSTRUCTIONS, V4_CYCLES = 29, 30

# perf_event_open(2), with the first published size of struct perf_event_attr.
PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241}
PERF_ATTR = struct.Struct("=IIQQQQQIIQ")
PERF_CYCLES, PERF_INSTRUCTIONS = 0, 1  # of PERF_TYPE_HARDWARE, 0
PERF_TIMES = 1 | 2  # read the time enabled and the time running too
# disabled, inherit, exclude_kernel, exclude_hv, enable_on_exec
PERF_FLAGS = 1 << 0 | 1 << 1 | 1 << 5 | 1 << 6 | 1 << 12
PERF_CLOEXEC = 8


@dataclass(frozen=True)
class Usage:
    code: int  # negative: the signal that ended it
    cpu: float  # seconds, user and system
    instructions: int | None
    cycles: int | None
    multiplexed: bool = False  # a counter shared the hardware: scaled up, not exact


def open_event(pid: int, config: int) -> int | None:
    """A counter of the process, on from its next exec, or None where there is none."""
    number = PERF_EVENT_OPEN.get(platform.machine())
    if number is None:
        return None
    attr = PERF_ATTR.pack(0, PERF_ATTR.size, config, 0, 0, PERF_TIMES, PERF_FLAGS, 0, 0, 0)
    fd: int = LIBC.syscall(
        ctypes.c_long(number), attr, ctypes.c_int(pid), ctypes.c_int(-1), ctypes.c_int(-1),
        ctypes.c_ulong(PERF_CLOEXEC),
    )  # fmt: skip
    return None if fd < 0 else fd


def read_event(fd: int | None) -> tuple[int | None, bool]:
    """The counter's value, and whether it is scaled up from a part of the run, as
    where more counters are in use than the processor has."""
    if fd is None:
        return None, False
    value, enabled, running = struct.unpack("=QQQ", os.read(fd, 24))
    os.close(fd)
    if running == 0:
        return None, False
    return round(value * enabled / running) if running < enabled else value, running < enabled


def ended_counts(pid: int) -> tuple[int | None, int | None]:
    """Instructions and cycles of a macOS process that ended and was not waited for."""
    buffer = ctypes.create_string_buffer(RUSAGE_V4.size)
    if LIBC.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(RUSAGE_INFO_V4), buffer) != 0:
        return None, None
    counts = RUSAGE_V4.unpack(buffer.raw)
    return counts[V4_INSTRUCTIONS] or None, counts[V4_CYCLES] or None


class CountedProcess:
    """A process without input, its output going to `output`.

    At `cpu_limit` seconds of CPU time, rounded up, the kernel sends it
    SIGXCPU, which ends a program that does not handle it, here without a core dump.
    """

    def __init__(
        self,
        args: list[str],
        output: int | IO[bytes],
        cwd: Path,
        env: dict[str, str] | None = None,
        cpu_limit: float | None = None,
    ) -> None:
        script = ""
        if LINUX:  # it waits here until its counters are open
            script += "read -r _; exec </dev/null; "
        if cpu_limit is not None:
            soft = math.ceil(cpu_limit)
            script += f"ulimit -c 0; ulimit -St {soft}; ulimit -Ht {soft + HARD_LIMIT_AFTER}; "
        if script:
            args = ["/bin/sh", "-c", script + 'exec "$@"', "sh", *args]
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE if LINUX else subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            cwd=cwd,
            env={**os.environ, **(env or {})},
        )
        self.lock = threading.Lock()
        self.events: list[int | None] = [None, None]
        if self.process.stdin is not None:
            pid = self.process.pid
            self.events = [open_event(pid, PERF_INSTRUCTIONS), open_event(pid, PERF_CYCLES)]
            self.process.stdin.close()

    def send(self, sent: signal.Signals) -> None:
        """Sends the signal unless the process has been waited for."""
        with self.lock:
            if self.process.returncode is None:
                os.kill(self.process.pid, sent)

    def wait(self) -> Usage:
        """Waits for the process to end. Call it once."""
        pid = self.process.pid
        info = ctypes.create_string_buffer(256)  # a siginfo_t, not read
        while LIBC.waitid(P_PID, ctypes.c_uint(pid), info, WEXITED | WNOWAIT) != 0:
            if ctypes.get_errno() != errno.EINTR:
                raise OSError(ctypes.get_errno(), "waitid failed")
        counts = ended_counts(pid) if MACOS else (None, None)  # gone once it is reaped
        with self.lock:
            _, status, usage = os.wait4(pid, 0)
            self.process.returncode = code = os.waitstatus_to_exitcode(status)
        cpu = usage.ru_utime + usage.ru_stime
        if MACOS:
            return Usage(code, cpu, *counts)
        (instructions, shared), (cycles, also_shared) = map(read_event, self.events)
        return Usage(code, cpu, instructions, cycles, shared or also_shared)


def main(args: list[str]) -> int:
    """`solve_counts.py COMMAND ...` runs it and prints its counts, to hold them
    against those of `perf stat -e instructions:u,cycles:u` or `/usr/bin/time -l`."""
    from pathlib import Path

    usage = CountedProcess(args, sys.stdout.fileno(), Path.cwd()).wait()
    print(usage, file=sys.stderr)
    return 0 if usage.code == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
