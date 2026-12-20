#pragma once

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdio>
#include <string>
#include <unistd.h>

namespace mipx::test {

/// What `run` writes to stdout, where the solver logs.
template <typename Run>
std::string loggedBy(Run&& run) {
    std::FILE* file = std::tmpfile();
    REQUIRE(file != nullptr);
    std::fflush(stdout);
    const int console = dup(STDOUT_FILENO);
    dup2(fileno(file), STDOUT_FILENO);
    run();
    std::fflush(stdout);
    dup2(console, STDOUT_FILENO);
    close(console);
    std::rewind(file);
    std::string text;
    std::array<char, 4096> buffer{};
    while (const std::size_t n = std::fread(buffer.data(), 1, buffer.size(), file)) {
        text.append(buffer.data(), n);
    }
    std::fclose(file);
    return text;
}

}  // namespace mipx::test
