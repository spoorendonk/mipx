#pragma once

#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace mipx {

struct DualSimplexOptions;

/// Set the DualSimplexOptions field `name`, spelled as its member, from the
/// text `value` (#779), so a bench tool can reach every option without a flag
/// of its own. A bool takes true|false|on|off|1|0; an optional bool also
/// takes unset (the pricing decides); integers and reals take a number
/// (finite, not range checked: what a tool's own flag refuses is taken); the
/// enums take pricing auto|dse|devex, dse_fallback_rule cost|highs,
/// scaling_strategy auto|equilibration|geomean|ruiz|pow2,
/// cost_perturbation_shape highs|by-the-book and triangular_crash
/// off|gub|network. stop_flag and deadline are not named. On an unknown name
/// or a value that does not parse, `options` is unchanged and the error says
/// why.
[[nodiscard]] std::expected<void, std::string> setDualSimplexOption(DualSimplexOptions& options,
                                                                    std::string_view name,
                                                                    std::string_view value);

/// The same from one `NAME=VALUE` argument.
[[nodiscard]] std::expected<void, std::string> setDualSimplexOption(DualSimplexOptions& options,
                                                                    std::string_view assignment);

/// The names setDualSimplexOption takes, in the struct's order.
[[nodiscard]] std::vector<std::string_view> dualSimplexOptionNames();

}  // namespace mipx
