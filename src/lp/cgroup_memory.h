#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace mipx::detail {

/// This process's cgroup v2 path, "/" for the root of its hierarchy; empty
/// without one (not Linux, or cgroup v1 only).
std::string processCgroupPath();

/// Bytes the cgroup at `path` can still take before a memory limit binds: the
/// least headroom of it and of every ancestor up to and including `root`, the
/// folder the hierarchy is mounted on. One cgroup's headroom is the lesser of
/// memory.high (above it the kernel throttles the cgroup) and memory.max
/// (above it the kernel kills), less memory.current without the file pages the
/// kernel reclaims first (inactive_file of memory.stat); 0 above the limit. A
/// missing file or "max" is no limit; nullopt when no cgroup has one.
std::optional<std::size_t> cgroupHeadroom(const std::string& root, std::string path);

}  // namespace mipx::detail
