#pragma once

/// @file option.h
/// An option of mipx-solve is one member of one group in options/: its names,
/// help text, default, reader and setters stand together, and the parser, the
/// help and the solves go over the table the groups make (options.h).
///
///     Option<bool> path_cuts{*this,
///                            {"--[no-]path-cuts", "Cuts from paths of rows"},
///                            &MipSolver::getPathCuts,   // its default
///                            &MipSolver::setPathCuts};  // where it goes
///     Option<Int> rounds{*this, {"--rounds", "Most rounds"}, nonnegative("N"), 24,
///                        &MipSolver::setRounds};

#include "mipx/barrier.h"
#include "mipx/dual_simplex.h"
#include "mipx/pdlp.h"
#include "mipx/presolve.h"
#include "mipx/sifting.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace mipx {
class MipSolver;
}

namespace mipx::cli {

/// The answer to a command line that cannot be used.
struct Refusal {
    std::string text;
    int exit_code = 1;
};

/// The words after an option's name, as many as it takes.
using Words = const char* const*;

/// What `--help` says of an option.
struct Doc {
    /// The spellings, separated by ", ". "[no-]" in one stands for two, the
    /// one without "no-" first.
    std::string names;
    std::string text;
    /// Set only where the default's own text does not say it; empty for none.
    std::optional<std::string> shown_default = std::nullopt;
};

std::string showValue(bool value);  ///< "on" or "off"
std::string showValue(double value);
std::string showValue(const std::string& value);
template <std::integral T>
    requires(!std::same_as<T, bool>)
std::string showValue(T value) {
    return std::to_string(value);
}

/// How an option reads the words after its name.
template <typename T>
struct Reader {
    /// The words as the help shows them, such as "N" or "off|on".
    std::string placeholder;
    std::function<std::expected<T, Refusal>(const std::string& name, Words words)> read;
    /// A value as the help shows it; without one, showValue().
    std::function<std::string(const T&)> show = nullptr;
};

/// The values of an option that takes no word, one for each spelling.
template <typename T>
struct BySpelling {
    std::vector<T> values;
};

/// The default of an option that has none: it goes nowhere unless given.
struct Unset {};
inline constexpr Unset kUnset;

/// Where the options go.
using Setters = std::tuple<std::vector<std::function<void(MipSolver&)>>,
                           std::vector<std::function<void(DualSimplexOptions&)>>,
                           std::vector<std::function<void(BarrierOptions&)>>,
                           std::vector<std::function<void(PdlpOptions&)>>,
                           std::vector<std::function<void(PresolveOptions&)>>,
                           std::vector<std::function<void(SiftingOptions&)>>>;

/// A target as its library makes it, which defaults are read from.
template <typename Target>
const Target& defaultsOf() {
    static const Target defaults;
    return defaults;
}

class OptionGroup;

/// An entry of the table. It stays where it is made: its group and its setters
/// point to it.
class OptionBase {
public:
    OptionBase(const OptionBase&) = delete;
    OptionBase& operator=(const OptionBase&) = delete;
    virtual ~OptionBase() = default;

    [[nodiscard]] const Doc& doc() const { return doc_; }
    /// Every spelling, "[no-]" written out as two.
    [[nodiscard]] const std::vector<std::string>& spellings() const { return spellings_; }
    /// The words after the name; empty for a flag.
    [[nodiscard]] const std::string& placeholder() const { return placeholder_; }
    [[nodiscard]] int wordCount() const;
    /// The default as the help shows it; empty where none says anything.
    [[nodiscard]] const std::string& defaultText() const { return default_text_; }
    [[nodiscard]] bool given() const { return given_; }

    /// Take the option in, as its spelling `at`, followed by `words`.
    virtual std::expected<void, Refusal> parse(std::size_t at, Words words) = 0;
    /// The value it holds, as text.
    [[nodiscard]] virtual std::string valueText() const = 0;
    /// Whether fresh targets it is applied to then read as the value it holds,
    /// in each field it sets and through the getter its default comes from;
    /// nothing where it has neither. For the test.
    [[nodiscard]] std::optional<bool> reachesTarget() const {
        if (reads_.empty()) {
            return std::nullopt;
        }
        return std::ranges::all_of(reads_, [](const auto& read) { return read(); });
    }

    /// Whether applyTo() has anything to do on a Target.
    template <typename Target>
    [[nodiscard]] bool hasSetter() const {
        return !std::get<std::vector<std::function<void(Target&)>>>(setters_).empty();
    }

    /// Pass the value on to `target`.
    template <typename Target>
    void applyTo(Target& target) const {
        for (const auto& set : std::get<std::vector<std::function<void(Target&)>>>(setters_)) {
            set(target);
        }
    }

protected:
    OptionBase(OptionGroup& group, Doc doc, std::string placeholder);

    // NOLINTBEGIN(*-non-private-member-variables-in-classes)
    Setters setters_;
    std::string default_text_;
    /// Each applies the option to a fresh target and reads it back.
    std::vector<std::function<bool()>> reads_;
    bool given_ = false;
    // NOLINTEND(*-non-private-member-variables-in-classes)

private:
    Doc doc_;
    std::string placeholder_;
    std::vector<std::string> spellings_;
};

/// Options under one heading of the help, in its order. Each group is a struct
/// whose members are the options.
class OptionGroup {
public:
    explicit OptionGroup(std::string title) : title_(std::move(title)) {}
    OptionGroup(const OptionGroup&) = delete;
    OptionGroup& operator=(const OptionGroup&) = delete;

    [[nodiscard]] const std::string& title() const { return title_; }
    [[nodiscard]] const std::vector<OptionBase*>& entries() const { return entries_; }

private:
    friend class OptionBase;
    std::string title_;
    std::vector<OptionBase*> entries_;
};

/// An option that holds a T.
///
/// After the doc and, unless it is a flag, the reader comes the default: a T,
/// kUnset, or what reads it from the target that has it (a getter, a field or
/// a function of the target). A field is where the option goes, too.
///
/// Then the setters: each a member function or a field of a target, or a
/// function of a target and the value. A function of the value alone is called
/// as the option is parsed. The target the default was read from is set only
/// when the option is given; the others always are.
template <typename T>
class Option final : public OptionBase {
public:
    template <typename Default, typename... Set>
    Option(OptionGroup& group, Doc doc, Reader<T> reader, Default fallback, Set... set)
        : OptionBase(group, std::move(doc), reader.placeholder), reader_(std::move(reader)) {
        init(fallback, set...);
    }

    template <typename Default, typename... Set>
    Option(OptionGroup& group, Doc doc, BySpelling<T> by_spelling, Default fallback, Set... set)
        : OptionBase(group, std::move(doc), ""), by_spelling_(std::move(by_spelling)) {
        init(fallback, set...);
    }

    /// A flag: on, or off where its second spelling is used.
    template <typename Default, typename... Set>
        requires(std::same_as<T, bool> && !std::same_as<Default, Reader<T>> &&
                 !std::same_as<Default, BySpelling<T>>)
    Option(OptionGroup& group, Doc doc, Default fallback, Set... set)
        : Option(group, std::move(doc), BySpelling<T>{{true, false}}, fallback, set...) {}

    /// The value given, else the default; T{} where that is kUnset.
    [[nodiscard]] const T& operator*() const { return value_; }

    /// As if given.
    void set(T value) {
        value_ = std::move(value);
        given_ = true;
        if (on_set_) {
            on_set_(value_);
        }
    }

    std::expected<void, Refusal> parse(std::size_t at, Words words) override {
        if (!reader_.read) {
            set(by_spelling_.values.at(at));
            return {};
        }
        auto value = reader_.read(spellings()[at], words);
        if (!value) {
            return std::unexpected(std::move(value.error()));
        }
        set(std::move(*value));
        return {};
    }

    [[nodiscard]] std::string valueText() const override {
        if (reader_.show) {
            return reader_.show(value_);
        }
        if constexpr (requires { showValue(value_); }) {
            return showValue(value_);
        } else {
            return "";
        }
    }

private:
    template <typename Default, typename... Set>
    void init(Default fallback, Set... set) {
        static_assert((setsSomething<Set>() && ...),
                      "a setter takes no target and this option's type: wrap one with more "
                      "parameters, defaulted ones too, in a lambda");
        bool found = false;
        eachTarget([&]<typename Target>(std::type_identity<Target>) {
            if constexpr (std::is_invocable_v<Default, const Target&>) {
                found = true;
                value_ = static_cast<T>(std::invoke(fallback, defaultsOf<Target>()));
                if constexpr (std::is_member_object_pointer_v<Default>) {
                    addSetter<Target, Target>(fallback);
                }
                (addSetter<Target, Target>(set), ...);
                if constexpr (std::equality_comparable<T> &&
                              !std::is_member_object_pointer_v<Default>) {
                    if (!std::get<std::vector<std::function<void(Target&)>>>(setters_).empty()) {
                        reads_.push_back([this, fallback] {
                            Target target;
                            applyTo(target);
                            return static_cast<T>(std::invoke(fallback, target)) == value_;
                        });
                    }
                }
            }
        });
        if constexpr (std::is_same_v<Default, Unset>) {
            eachTarget([&]<typename Target>(std::type_identity<Target>) {
                (addSetter<Target, Target>(set), ...);
            });
        } else {
            if (!found) {
                setValue(fallback);
            }
            eachTarget([&]<typename Target>(std::type_identity<Target>) {
                if constexpr (!std::is_invocable_v<Default, const Target&>) {
                    (addSetter<Target, void>(set), ...);
                }
            });
        }
        (addOnSet(set), ...);
        if (doc().shown_default) {
            default_text_ = *doc().shown_default;
        } else if constexpr (!std::is_same_v<Default, Unset>) {
            default_text_ = valueText();
        }
    }

    template <typename Default>
    void setValue(const Default& fallback) {
        if constexpr (std::is_convertible_v<Default, T>) {
            value_ = static_cast<T>(fallback);
        }
    }

    /// Call `f` once for each target of Setters.
    template <typename F>
    static void eachTarget(F f) {
        [&]<typename... Target>(
            std::type_identity<std::tuple<std::vector<std::function<void(Target&)>>...>>) {
            (f(std::type_identity<Target>{}), ...);
        }(std::type_identity<Setters>{});
    }

    template <typename Set, typename Target>
    static constexpr bool sets_target =
        std::is_invocable_v<Set, Target&, const T&> ||
        requires(Set set, Target& target, const T& value) { target.*set = value; };

    /// Whether `Set` is one of the setters the class comment names.
    template <typename Set>
    static consteval bool setsSomething() {
        return []<typename... Target>(
                   std::type_identity<std::tuple<std::vector<std::function<void(Target&)>>...>>) {
            return std::is_invocable_v<Set, const T&> || (sets_target<Set, Target> || ...);
        }(std::type_identity<Setters>{});
    }

    /// Whether to set a Target: always, or only when the option is given where
    /// Source, the default's, is Target.
    template <typename Target, typename Source>
    [[nodiscard]] bool applies() const {
        return !std::is_same_v<Source, Target> || given_;
    }

    /// Have applyTo(Target&) call `set`, if it sets a Target and applies().
    template <typename Target, typename Source, typename Set>
    void addSetter(Set set) {
        auto& setters = std::get<std::vector<std::function<void(Target&)>>>(setters_);
        if constexpr (std::is_invocable_v<Set, Target&, const T&>) {
            setters.push_back([this, set](Target& target) {
                if (applies<Target, Source>()) {
                    std::invoke(set, target, value_);
                }
            });
        } else if constexpr (requires(Target& target, const T& value) { target.*set = value; }) {
            setters.push_back([this, set](Target& target) {
                if (applies<Target, Source>()) {
                    target.*set = value_;
                }
            });
            if constexpr (requires(const Target& target, const T& value) {
                              { target.*set == value } -> std::convertible_to<bool>;
                          }) {
                // Not cast to T: an optional field that holds false is not false.
                reads_.push_back([this, set] {
                    Target target;
                    applyTo(target);
                    return target.*set == value_;
                });
            }
        }
    }

    template <typename Set>
    void addOnSet(Set set) {
        if constexpr (std::is_invocable_v<Set, const T&>) {
            on_set_ = set;
        }
    }

    Reader<T> reader_;
    BySpelling<T> by_spelling_;
    T value_{};
    std::function<void(const T&)> on_set_;
};

/// An entry that holds nothing itself: it calls a function, such as one that
/// sets another option.
class Action final : public OptionBase {
public:
    Action(OptionGroup& group, Doc doc, std::function<void()> act);
    Action(OptionGroup& group, Doc doc, std::string placeholder,
           std::function<std::expected<void, Refusal>(Words)> act);

    std::expected<void, Refusal> parse(std::size_t at, Words words) override;
    [[nodiscard]] std::string valueText() const override { return ""; }

private:
    std::function<std::expected<void, Refusal>(Words)> act_;
};

/// `text` with every "{name}" and "{value}" filled in.
std::string fillIn(std::string text, std::string_view name, std::string_view value);

// Readers. A new option takes one that refuses what is no value of its own:
// choice(), integer(), nonnegative(), number() or a Reader made in place.

/// An integer from `least` to `most`, else "<name> requires <what>".
Reader<Int> integer(std::string placeholder, std::string what, Int least,
                    Int most = std::numeric_limits<Int>::max());
/// "a nonnegative integer".
Reader<Int> nonnegative(std::string placeholder);
/// A number that `accept` takes, else `refusal`, which fillIn() fills in.
Reader<Real> number(std::string placeholder, bool (*accept)(Real), std::string refusal);

/// A name out of `values`, else `refusal`, which fillIn() fills in; by default
/// it lists the names.
template <typename T>
Reader<T> choice(std::vector<std::pair<std::string, T>> values, Refusal refusal = {}) {
    std::string placeholder;
    std::string listed;
    for (std::size_t i = 0; i < values.size(); ++i) {
        placeholder += (i == 0 ? "" : "|") + values[i].first;
        listed += (i == 0 ? "" : i + 1 == values.size() ? " or " : ", ") + values[i].first;
    }
    if (refusal.text.empty()) {
        refusal.text = "Invalid {name} value: {value} (expected " + listed + ")";
    }
    auto read = [values, refusal](const std::string& name,
                                  Words words) -> std::expected<T, Refusal> {
        for (const auto& [text, value] : values) {
            if (text == words[0]) {
                return value;
            }
        }
        return std::unexpected(Refusal{fillIn(refusal.text, name, words[0]), refusal.exit_code});
    };
    auto show = [values](const T& shown) -> std::string {
        for (const auto& [text, value] : values) {
            if (value == shown) {
                return text;
            }
        }
        return "?";
    };
    return {std::move(placeholder), std::move(read), std::move(show)};
}

/// "on" or "off".
Reader<bool> onOff();

// The lenient readers take any word, as the C library reads it, and raise or
// cut the value to their range.

Reader<Int> lenientInteger(std::string placeholder, Int least = std::numeric_limits<Int>::min());
/// Cut to the range before it becomes an Int, not after.
Reader<Int> lenientInteger(std::string placeholder, Int least, Int most);
Reader<std::uint64_t> lenientUnsigned(std::string placeholder);
Reader<Real> lenientNumber(std::string placeholder);
Reader<Real> lenientNumber(std::string placeholder, Real least);

/// Any word.
Reader<std::string> word(std::string placeholder);

}  // namespace mipx::cli
