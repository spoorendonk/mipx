#include "cgroup_memory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace mipx::detail {

namespace {

// First unsigned number in a one-line file, or nullopt (missing, or "max").
std::optional<unsigned long long> readNumberFile(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) {
        return std::nullopt;
    }
    unsigned long long v = 0;
    const bool ok = std::fscanf(f, "%llu", &v) == 1;
    std::fclose(f);
    return ok ? std::optional{v} : std::nullopt;
}

// inactive_file of a memory.stat file ("key value" lines); 0 when missing.
unsigned long long readInactiveFile(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) {
        return 0;
    }
    char line[256];
    unsigned long long v = 0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::sscanf(line, "inactive_file %llu", &v) == 1) {
            break;
        }
    }
    std::fclose(f);
    return v;
}

// Headroom of the one cgroup whose files are in `dir`.
std::optional<std::size_t> headroomOf(const std::string& dir) {
    const auto max = readNumberFile(dir + "/memory.max");
    const auto high = readNumberFile(dir + "/memory.high");
    const auto current = readNumberFile(dir + "/memory.current");
    if ((!max && !high) || !current) {
        return std::nullopt;
    }
    constexpr auto kNoLimit = std::numeric_limits<unsigned long long>::max();
    const auto limit = std::min(max.value_or(kNoLimit), high.value_or(kNoLimit));
    const auto used = *current - std::min(*current, readInactiveFile(dir + "/memory.stat"));
    return static_cast<std::size_t>(limit > used ? limit - used : 0);
}

}  // namespace

std::string processCgroupPath() {
    std::FILE* f = std::fopen("/proc/self/cgroup", "r");
    if (f == nullptr) {
        return {};
    }
    char line[4096];
    std::string path;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        // cgroup v2: the single line "0::/path".
        if (std::strncmp(line, "0::", 3) == 0) {
            path = line + 3;
            while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) {
                path.pop_back();
            }
            break;
        }
    }
    std::fclose(f);
    return path;
}

std::optional<std::size_t> cgroupHeadroom(const std::string& root, std::string path) {
    if (path.empty()) {
        return std::nullopt;
    }
    while (!path.empty() && path.back() == '/') {
        path.pop_back();
    }
    // The limit may sit on any ancestor (a slice above the process's scope).
    // The root counts too: in a cgroup namespace (a container) it is the
    // container's own cgroup, and a machine's real root has no limit files.
    std::optional<std::size_t> least;
    while (true) {
        if (const auto h = headroomOf(root + path)) {
            least = least ? std::min(*least, *h) : *h;
        }
        if (path.empty()) {
            return least;
        }
        const auto slash = path.rfind('/');
        path.resize(slash == std::string::npos ? 0 : slash);
    }
}

}  // namespace mipx::detail
