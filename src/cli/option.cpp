#include "option.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>

namespace mipx::cli {

namespace {

/// The spellings in `names`, each "[no-]" as two.
std::vector<std::string> spelledOut(std::string_view names) {
    std::vector<std::string> out;
    while (!names.empty()) {
        const std::size_t comma = names.find(", ");
        const std::string name(names.substr(0, comma));
        names = comma == std::string_view::npos ? std::string_view{} : names.substr(comma + 2);
        constexpr std::string_view kNo = "[no-]";
        const std::size_t at = name.find(kNo);
        if (at == std::string::npos) {
            out.push_back(name);
            continue;
        }
        out.push_back(name.substr(0, at) + name.substr(at + kNo.size()));
        out.push_back(name.substr(0, at) + "no-" + name.substr(at + kNo.size()));
    }
    return out;
}

void replaceAll(std::string& text, std::string_view from, std::string_view to) {
    for (std::size_t at = text.find(from); at != std::string::npos;
         at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
}

}  // namespace

std::string showValue(bool value) {
    return value ? "on" : "off";
}

std::string showValue(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.10g", value);
    return buffer;
}

std::string showValue(const std::string& value) {
    return value;
}

OptionBase::OptionBase(OptionGroup& group, Doc doc, std::string placeholder)
    : doc_(std::move(doc)),
      placeholder_(std::move(placeholder)),
      spellings_(spelledOut(doc_.names)) {
    group.entries_.push_back(this);
}

int OptionBase::wordCount() const {
    return placeholder_.empty() ? 0 : 1 + static_cast<int>(std::ranges::count(placeholder_, ' '));
}

Action::Action(OptionGroup& group, Doc doc, std::function<void()> act)
    : Action(group, std::move(doc), "",
             [act = std::move(act)](Words) -> std::expected<void, Refusal> {
                 act();
                 return {};
             }) {}

Action::Action(OptionGroup& group, Doc doc, std::string placeholder,
               std::function<std::expected<void, Refusal>(Words)> act)
    : OptionBase(group, std::move(doc), std::move(placeholder)), act_(std::move(act)) {
    default_text_ = this->doc().shown_default.value_or("");
}

std::expected<void, Refusal> Action::parse(std::size_t /*at*/, Words words) {
    given_ = true;
    return act_(words);
}

std::string fillIn(std::string text, std::string_view name, std::string_view value) {
    replaceAll(text, "{name}", name);
    // Last, so that a value that looks like a mark stays as it is.
    replaceAll(text, "{value}", value);
    return text;
}

Reader<Int> integer(std::string placeholder, std::string what, Int least, Int most) {
    return {std::move(placeholder),
            [what = std::move(what), least, most](const std::string& name,
                                                  Words words) -> std::expected<Int, Refusal> {
                const std::string_view text = words[0];
                const char* end = text.data() + text.size();
                Int value = 0;
                const auto [parsed, ec] = std::from_chars(text.data(), end, value);
                if (ec != std::errc{} || parsed != end || value < least || value > most) {
                    return std::unexpected(Refusal{name + " requires " + what});
                }
                return value;
            }};
}

Reader<Int> nonnegative(std::string placeholder) {
    return integer(std::move(placeholder), "a nonnegative integer", 0);
}

Reader<Real> number(std::string placeholder, bool (*accept)(Real), std::string refusal) {
    return {std::move(placeholder),
            [accept, refusal = std::move(refusal)](const std::string& name,
                                                   Words words) -> std::expected<Real, Refusal> {
                char* end = nullptr;
                const Real value = std::strtod(words[0], &end);
                if (end == words[0] || *end != '\0' || !accept(value)) {
                    return std::unexpected(Refusal{fillIn(refusal, name, words[0])});
                }
                return value;
            }};
}

Reader<bool> onOff() {
    return choice<bool>({{"on", true}, {"off", false}});
}

Reader<Int> lenientInteger(std::string placeholder, Int least) {
    return {std::move(placeholder),
            [least](const std::string&, Words words) -> std::expected<Int, Refusal> {
                return std::max(least, static_cast<Int>(std::atoll(words[0])));
            }};
}

Reader<Int> lenientInteger(std::string placeholder, Int least, Int most) {
    return {std::move(placeholder),
            [least, most](const std::string&, Words words) -> std::expected<Int, Refusal> {
                return static_cast<Int>(std::clamp<long long>(std::atoll(words[0]), least, most));
            }};
}

Reader<std::uint64_t> lenientUnsigned(std::string placeholder) {
    return {std::move(placeholder),
            [](const std::string&, Words words) -> std::expected<std::uint64_t, Refusal> {
                return std::strtoull(words[0], nullptr, 10);
            }};
}

Reader<Real> lenientNumber(std::string placeholder) {
    return {std::move(placeholder),
            [](const std::string&, Words words) -> std::expected<Real, Refusal> {
                return std::atof(words[0]);
            }};
}

Reader<Real> lenientNumber(std::string placeholder, Real least) {
    return {std::move(placeholder),
            [least](const std::string&, Words words) -> std::expected<Real, Refusal> {
                return std::max(least, std::atof(words[0]));
            }};
}

Reader<std::string> word(std::string placeholder) {
    return {std::move(placeholder),
            [](const std::string&, Words words) -> std::expected<std::string, Refusal> {
                return words[0];
            }};
}

}  // namespace mipx::cli
