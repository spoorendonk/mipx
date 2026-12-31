#include "options.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace mipx::cli {

Reader<MipOverheadLimit> overheadLimit() {
    return {"FRACTION WORK",
            [](const std::string& name, Words words) -> std::expected<MipOverheadLimit, Refusal> {
                char* fraction_end = nullptr;
                const double fraction = std::strtod(words[0], &fraction_end);
                const std::string_view work_text = words[1];
                const char* end = work_text.data() + work_text.size();
                std::uint64_t work = 0;
                const auto [parsed, ec] = std::from_chars(work_text.data(), end, work);
                if (fraction_end == words[0] || *fraction_end != '\0' || !std::isfinite(fraction) ||
                    fraction < 0.0 || fraction > 1.0 || ec != std::errc{} || parsed != end) {
                    return std::unexpected(Refusal{
                        name + " requires a fraction in [0, 1] and an unsigned work limit"});
                }
                return MipOverheadLimit{fraction, work};
            }};
}

CliOptions::CliOptions() = default;

std::expected<void, Refusal> CliOptions::parse(std::span<const char* const> args) {
    while (!args.empty()) {
        const std::string name = args.front();
        args = args.subspan(1);
        OptionBase* option = nullptr;
        std::size_t spelling = 0;
        for (const OptionGroup* group : groups) {
            for (OptionBase* entry : group->entries()) {
                const auto& spellings = entry->spellings();
                if (const auto found = std::ranges::find(spellings, name);
                    found != spellings.end()) {
                    option = entry;
                    spelling = static_cast<std::size_t>(found - spellings.begin());
                }
            }
        }
        if (option == nullptr) {
            return std::unexpected(Refusal{"Unknown argument: " + name});
        }
        const auto words = static_cast<std::size_t>(option->wordCount());
        if (words > args.size()) {
            return std::unexpected(
                Refusal{"Error: " + name + " needs " + (words == 1 ? "a value" : "two values")});
        }
        if (auto done = option->parse(spelling, args.data()); !done) {
            return done;
        }
        args = args.subspan(words);
    }
    return {};
}

}  // namespace mipx::cli
