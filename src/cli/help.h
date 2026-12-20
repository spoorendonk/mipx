#pragma once

/// @file help.h
/// The options of mipx-solve, as `--help` prints them and as the parser
/// accepts them: an option missing here is refused as unknown.

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace mipx::cli {

/// One entry of `--help`.
struct HelpEntry {
    /// The spellings, separated by ", ". "[no-]" in one stands for both the
    /// option that turns a feature on and the one that turns it off.
    std::string names;
    /// The values it takes, one word each; empty for a flag.
    std::string value;
    std::string text;
    /// Empty where no default says anything, as on a flag that asks for output.
    std::string default_value;
};

struct HelpGroup {
    std::string title;
    std::vector<HelpEntry> entries;
};

/// Every option, with the defaults read from the option structs.
std::vector<HelpGroup> helpGroups();

/// The number of values `arg` takes, or -1 when `groups` does not list it.
int optionValueCount(const std::vector<HelpGroup>& groups, std::string_view arg);

void printHelp(std::FILE* out, const std::vector<HelpGroup>& groups);

}  // namespace mipx::cli
