#include "lp/cgroup_memory.h"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <unistd.h>

using mipx::detail::cgroupHeadroom;

namespace {

// A folder of files that stands in for /sys/fs/cgroup, removed at the end.
class FakeCgroups {
public:
    FakeCgroups()
        : root_(std::filesystem::temp_directory_path() /
                ("mipx_cgroups_" + std::to_string(::getpid()))) {
        std::filesystem::remove_all(root_);
        std::filesystem::create_directories(root_);
    }
    ~FakeCgroups() {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    FakeCgroups(const FakeCgroups&) = delete;
    FakeCgroups& operator=(const FakeCgroups&) = delete;

    // Writes `text` to the file `name` of the cgroup `path` ("" the root).
    void write(const std::string& path, const std::string& name, const std::string& text) const {
        const std::filesystem::path dir = root_.string() + path;
        std::filesystem::create_directories(dir);
        std::ofstream(dir / name) << text << '\n';
    }

    std::optional<std::size_t> headroom(const std::string& path) const {
        return cgroupHeadroom(root_.string(), path);
    }

private:
    std::filesystem::path root_;
};

}  // namespace

TEST_CASE("Cgroup headroom: no limit without files or with max", "[barrier][cgroup]") {
    const FakeCgroups fs;
    CHECK(fs.headroom("") == std::nullopt);
    CHECK(fs.headroom("/") == std::nullopt);
    CHECK(fs.headroom("/a/b") == std::nullopt);

    fs.write("/a/b", "memory.max", "max");
    fs.write("/a/b", "memory.high", "max");
    fs.write("/a/b", "memory.current", "100");
    CHECK(fs.headroom("/a/b") == std::nullopt);

    // A limit without the use says nothing.
    fs.write("/c", "memory.max", "1000");
    CHECK(fs.headroom("/c") == std::nullopt);
}

TEST_CASE("Cgroup headroom: the lesser of high and max binds", "[barrier][cgroup]") {
    const FakeCgroups fs;
    fs.write("/a", "memory.current", "100");
    fs.write("/a", "memory.max", "1000");
    CHECK(fs.headroom("/a") == 900U);

    fs.write("/a", "memory.high", "max");
    CHECK(fs.headroom("/a") == 900U);
    fs.write("/a", "memory.high", "700");
    CHECK(fs.headroom("/a") == 600U);
    fs.write("/a", "memory.high", "2000");
    CHECK(fs.headroom("/a") == 900U);

    fs.write("/a", "memory.max", "max");
    fs.write("/a", "memory.high", "700");
    CHECK(fs.headroom("/a") == 600U);

    // Above the limit already.
    fs.write("/a", "memory.current", "800");
    CHECK(fs.headroom("/a") == 0U);
}

TEST_CASE("Cgroup headroom: a limit on an ancestor binds", "[barrier][cgroup]") {
    const FakeCgroups fs;
    fs.write("/slice/scope", "memory.current", "100");
    fs.write("/slice/scope", "memory.max", "1000");
    fs.write("/slice/scope", "memory.high", "max");
    fs.write("/slice", "memory.current", "500");
    fs.write("/slice", "memory.max", "900");
    fs.write("/slice", "memory.high", "800");
    CHECK(fs.headroom("/slice/scope") == 300U);
    CHECK(fs.headroom("/slice/scope/") == 300U);

    // A level in between without files is passed over.
    CHECK(fs.headroom("/slice/gone/scope") == 300U);

    // The root's own limit: a container sees its cgroup as the root.
    fs.write("", "memory.current", "600");
    fs.write("", "memory.max", "800");
    CHECK(fs.headroom("/slice/scope") == 200U);
    CHECK(fs.headroom("/") == 200U);
}

TEST_CASE("Cgroup headroom: reclaimable page cache counts as free", "[barrier][cgroup]") {
    const FakeCgroups fs;
    fs.write("/a", "memory.current", "900");
    fs.write("/a", "memory.max", "1000");
    fs.write("/a", "memory.stat", "anon 200\nfile 700\nactive_file 100\ninactive_file 600");
    CHECK(fs.headroom("/a") == 700U);

    // Over memory.high by its cache alone.
    fs.write("/a", "memory.high", "800");
    CHECK(fs.headroom("/a") == 500U);

    // The two files are read at different times: never more than the limit.
    fs.write("/a", "memory.stat", "inactive_file 950");
    CHECK(fs.headroom("/a") == 800U);
}
