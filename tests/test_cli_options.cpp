// Tests over the whole table of mipx-solve's options (src/cli/options/), in
// process: each entry is parsed, holds what it was given, reaches its target and
// is in the help. A new option needs a line here only where it has no setter or
// shares its field (kWithoutSetter, kShared).
//
// Compiled out with the CLI, as test_cli.cpp is.

#if defined(MIPX_HAS_SOLVE_BINARY)

#include "cli/help.h"
#include "cli/options.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using mipx::cli::CliOptions;
using mipx::cli::OptionBase;
using mipx::cli::OptionGroup;
using Args = std::vector<const char*>;

std::vector<OptionBase*> entriesOf(const CliOptions& options) {
    std::vector<OptionBase*> entries;
    for (const OptionGroup* group : options.groups) {
        entries.insert(entries.end(), group->entries().begin(), group->entries().end());
    }
    return entries;
}

std::vector<std::string> split(const std::string& text, char at) {
    std::vector<std::string> parts(1);
    for (const char c : text) {
        if (c == at) {
            parts.emplace_back();
        } else {
            parts.back() += c;
        }
    }
    return parts;
}

/// Words to try after an option that shows `placeholder`.
std::vector<std::vector<std::string>> wordsFor(const std::string& placeholder) {
    if (placeholder.empty()) {
        return {{}};
    }
    if (placeholder == "NAME=VALUE") {
        return {{"lu_update_limit=7"}};
    }
    if (placeholder.find(' ') != std::string::npos) {
        return {{"0.5", "7"}};
    }
    std::vector<std::vector<std::string>> words;
    if (placeholder.find('|') != std::string::npos) {
        for (auto& choice : split(placeholder, '|')) {
            words.push_back({choice});
        }
        return words;
    }
    return {{"7"}, {"0.25"}, {"3"}, {"1e-8"}};
}

/// Bytes of the targets, each after the name of its target.
using Bytes = std::set<std::pair<std::string, std::size_t>>;

/// Call `f` once for each target, with its name.
template <typename F>
void eachTarget(F f) {
    f.template operator()<mipx::MipSolver>("mip");
    f.template operator()<mipx::DualSimplexOptions>("dual");
    f.template operator()<mipx::BarrierOptions>("barrier");
    f.template operator()<mipx::PdlpOptions>("pdlp");
    f.template operator()<mipx::PresolveOptions>("presolve");
    f.template operator()<mipx::SiftingOptions>("sifting");
}

/// The bytes that `change` changes in `target`.
template <typename Target, typename F>
void addChangedBytes(Target& target, const std::string& name, F change, Bytes& changed) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(&target);
    const std::vector<unsigned char> before(bytes, bytes + sizeof(Target));
    change(target);
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (bytes[i] != before[i]) {
            changed.emplace(name, i);
        }
    }
}

/// The bytes that change in targets with the `defaults` as `options` are applied.
void addWrittenBytes(const CliOptions& defaults, const CliOptions& options, Bytes& written) {
    eachTarget([&]<typename Target>(const char* name) {
        Target target;
        defaults.applyTo(target);
        if constexpr (std::is_same_v<Target, mipx::MipSolver>) {
            // The first limit set replaces the default of all of them.
            target.setRootCutLimits(target.getRootCutLimits());
        }
        addChangedBytes(target, name, [&](Target& t) { options.applyTo(t); }, written);
    });
}

/// The entries that no setter takes to a target: main.cpp and the solves read
/// their value. Any other one must change its target, so a new option belongs
/// here only where it has no setter.
const std::set<std::string> kWithoutSetter = {
    "--barrier-augmented",
    "--barrier-ne",
    "--clock",
    "--format",
    "--lazy-rows",
    "--lp-folding",
    "--lp-folding-crossover",
    "--presolve-aggregator-refusals",
    "--print-backend",
    "--print-conflict-bench-stats",
    "--print-det-heur-gate",
    "--print-rapid-learning-bench-stats",
    "--relax-integrality",
    "--search-stable",
    "--sifting",
    "--sifting-trace",
    "--write-solution",
};

/// The pairs that rightly write the same field: the second stands for a value of
/// the first, or turns it on.
const std::set<std::string> kShared = {
    "--branch-score --balanced-branch-score",
    "--dual-path-stats --dual-work-times",
    "--parallel-mode --heur-deterministic",
};

/// Options after `args`, which must be taken.
std::unique_ptr<CliOptions> parsed(const Args& args) {
    auto options = std::make_unique<CliOptions>();
    const auto done = options->parse(args);
    INFO((done ? std::string() : done.error().text));
    REQUIRE(done);
    return options;
}

/// `text` with one space for each run of white space.
std::string unwrapped(const std::string& text) {
    std::istringstream in(text);
    std::string out;
    for (std::string word; in >> word;) {
        out += word + ' ';
    }
    return out;
}

/// An entry as `--help` shows it, unwrapped.
std::string helpEntry(const OptionBase& entry) {
    const std::string shown = entry.defaultText();
    return unwrapped(entry.doc().names + ' ' + entry.placeholder() + ' ' + entry.doc().text +
                     (shown.empty() ? "" : " (default " + shown + ")"));
}

std::string helpText() {
    const std::unique_ptr<FILE, int (*)(FILE*)> file(std::tmpfile(), &std::fclose);
    REQUIRE(file);
    printHelp(file.get(), CliOptions{});
    std::rewind(file.get());
    std::string text;
    std::array<char, 4096> buffer{};
    while (const std::size_t n = std::fread(buffer.data(), 1, buffer.size(), file.get())) {
        text.append(buffer.data(), n);
    }
    return text;
}

}  // namespace

TEST_CASE("CLI options: every entry is parsed and reaches its target", "[cli]") {
    const CliOptions defaults;
    const auto default_entries = entriesOf(defaults);
    std::set<std::string> without_setter;
    std::set<std::string> without_effect;
    std::set<std::string> shared;
    std::map<Bytes::value_type, std::string> writers;
    for (std::size_t i = 0; i < default_entries.size(); ++i) {
        const OptionBase& fresh = *default_entries[i];
        CAPTURE(fresh.doc().names);
        CHECK_FALSE(fresh.given());
        if (dynamic_cast<const mipx::cli::Action*>(&fresh) != nullptr) {
            continue;  // These hold nothing: the next test.
        }
        eachTarget([&]<typename Target>(const char* name) {
            Target target;
            Bytes bytes;
            addChangedBytes(target, name, [&](Target& t) { fresh.applyTo(t); }, bytes);
            // A default is the library's own, so a setter that changes the
            // target garbles its value.
            CAPTURE(name);
            CHECK(bytes.empty());
        });
        bool taken = false;
        bool changed = false;
        bool read_back = false;
        Bytes written;
        for (std::size_t at = 0; at < fresh.spellings().size(); ++at) {
            for (const auto& words : wordsFor(fresh.placeholder())) {
                CliOptions options;
                OptionBase& entry = *entriesOf(options)[i];
                Args args{entry.spellings()[at].c_str()};
                for (const auto& word : words) {
                    args.push_back(word.c_str());
                }
                CAPTURE(args.front(), words);
                if (!options.parse(args)) {
                    continue;  // No value of its own; another one is.
                }
                taken = true;
                CHECK(entry.given());
                const std::optional<bool> reaches = entry.reachesTarget();
                CHECK(reaches.value_or(true));
                read_back |= reaches.has_value();
                addWrittenBytes(defaults, options, written);
                changed |= entry.valueText().empty() || entry.valueText() != fresh.valueText();
            }
        }
        CHECK(taken);
        // A flag with one spelling may ask for the default.
        CHECK((changed || (fresh.placeholder().empty() && fresh.spellings().size() == 1)));
        eachTarget([&]<typename Target>(const char* name) {
            const bool reached =
                std::ranges::any_of(written, [&](const auto& byte) { return byte.first == name; });
            if (changed && !reached && fresh.hasSetter<Target>()) {
                without_effect.insert(name + (" " + fresh.spellings().front()));
            }
        });
        // A byte that another entry writes too is the wrong field for one of them.
        for (const auto& byte : written) {
            const auto [other, is_new] = writers.emplace(byte, fresh.spellings().front());
            if (!is_new) {
                shared.insert(other->second + " " + fresh.spellings().front());
            }
        }
        if (written.empty() && !read_back) {
            without_setter.insert(fresh.spellings().front());
        }
    }
    CHECK(without_setter == kWithoutSetter);
    CHECK(without_effect == std::set<std::string>{});  // No option is silently ignored.
    CHECK(shared == kShared);
}

TEST_CASE("CLI options: every spelling is one entry's and in the help", "[cli]") {
    const std::string help = helpText();
    const std::string unwrapped_help = unwrapped(help);
    std::set<std::string> seen;
    const CliOptions options;
    for (const OptionGroup* group : options.groups) {
        CHECK(help.find("\n" + group->title() + ":\n") != std::string::npos);
        for (const OptionBase* entry : group->entries()) {
            CAPTURE(entry->doc().names);
            CHECK(unwrapped_help.find(' ' + helpEntry(*entry)) != std::string::npos);
            CHECK_FALSE(entry->doc().text.empty());
            for (const auto& spelling : entry->spellings()) {
                CAPTURE(spelling);
                CHECK(spelling.starts_with("-"));
                CHECK(seen.insert(spelling).second);
            }
        }
    }
}

TEST_CASE("CLI options: an entry that stands for another sets it", "[cli]") {
    using mipx::BranchScoreMode;
    using mipx::ParallelMode;
    using mipx::cli::LpMode;

    CHECK(CliOptions{}.method.lp_mode == LpMode::Dual);
    CHECK(parsed({"--barrier"})->method.lp_mode == LpMode::Barrier);
    CHECK(parsed({"--pdlp"})->method.lp_mode == LpMode::Pdlp);
    CHECK(parsed({"--concurrent-root"})->method.lp_mode == LpMode::Concurrent);
    CHECK(parsed({"--barrier", "--dual"})->method.lp_mode == LpMode::Dual);

    CHECK(*parsed({"--no-plunge"})->tree.plunge_depth == 0);
    CHECK(*parsed({"--no-plunge", "--plunge-depth", "3"})->tree.plunge_depth == 3);
    CHECK(*parsed({"--no-incumbent-dive"})->tree.incumbent_dive == 0);
    CHECK(*parsed({"--balanced-branch-score"})->branching.branch_score_mode ==
          BranchScoreMode::Balanced);
    CHECK(*parsed({"--no-balanced-branch-score"})->branching.branch_score_mode ==
          BranchScoreMode::LargerGain);
    CHECK(*parsed({"--heur-deterministic"})->parallel.parallel_mode == ParallelMode::Deterministic);
    CHECK(*parsed({"--heur-opportunistic"})->parallel.parallel_mode == ParallelMode::Opportunistic);

    using BoundFlips = mipx::cli::DualSimplexGroup::BoundFlips;
    CHECK(*parsed({"--dual-bfrt-wide-only"})->dual_simplex.dual_bfrt == BoundFlips::WideOnly);
    CHECK(*parsed({"--dual-work-times"})->dual_simplex.dual_path_stats);
    CHECK(*parsed({"--lp-folding-crossover"})->dual_simplex.lp_folding);
    CHECK_FALSE(
        *parsed({"--lp-folding-crossover", "--no-lp-folding"})->dual_simplex.lp_folding_crossover);
    CHECK(parsed({"--dual-option", "lu_update_limit=7", "--dual-option", "lu_update_limit=9"})
              ->dual_simplex.dual_option_assignments ==
          std::vector<std::string>{"lu_update_limit=7", "lu_update_limit=9"});
}

TEST_CASE("CLI options: a negative refinement count stays the solver's choice", "[cli]") {
    mipx::BarrierOptions barrier;
    barrier.newton_refine_steps = 7;
    parsed({"--barrier-newton-refine", "-5"})->applyTo(barrier);
    CHECK(barrier.newton_refine_steps == mipx::BarrierOptions{}.newton_refine_steps);
    parsed({"--barrier-newton-refine", "0"})->applyTo(barrier);
    CHECK(barrier.newton_refine_steps == 0);
}

TEST_CASE("CLI options: a line that cannot be used is refused", "[cli]") {
    const auto refusal = [](const Args& args) {
        CliOptions options;
        const auto done = options.parse(args);
        REQUIRE_FALSE(done);
        return done.error().text;
    };
    CHECK(refusal({"--nosuch"}) == "Unknown argument: --nosuch");
    CHECK(refusal({"--verbose", "7"}) == "Unknown argument: 7");
    CHECK(refusal({"--threads"}) == "Error: --threads needs a value");
    CHECK(refusal({"--root-learning-allowance", "0.5"}) ==
          "Error: --root-learning-allowance needs two values");
    CHECK(refusal({"--dual-option", "nosuch=1"}).find("nosuch") != std::string::npos);
}

#endif  // MIPX_HAS_SOLVE_BINARY
