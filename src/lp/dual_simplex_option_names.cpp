#include "mipx/dual_simplex_option_names.h"

#include "mipx/dual_simplex.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace mipx {

namespace {

using O = DualSimplexOptions;

/// A member of DualSimplexOptions, by type. The enums each have their own
/// alternative so the parse knows their names.
using Member =
    std::variant<bool O::*, std::optional<bool> O::*, Int O::*, Real O::*, std::uint64_t O::*,
                 PricingStrategy O::*, DseFallbackRule O::*, ScalingStrategy O::*,
                 O::CostPerturbationShape O::*, TriangularCrash O::*>;

struct Field {
    std::string_view name;
    Member member;
};

#define MIPX_FIELD(f) \
    Field {           \
        #f, &O::f     \
    }

// Every field of DualSimplexOptions but stop_flag and deadline, in the
// struct's order. A field added there and not here cannot be set by name.
constexpr auto kFields = std::to_array<Field>({
    MIPX_FIELD(pricing),
    MIPX_FIELD(dse_warmup_window),
    MIPX_FIELD(dse_fallback_window),
    MIPX_FIELD(dse_fallback_cost_ratio),
    MIPX_FIELD(dse_fallback_rule),
    MIPX_FIELD(dse_weight_log_error_threshold),
    MIPX_FIELD(devex_stall_dse_switch_pivots),
    MIPX_FIELD(auto_dse_each_solve),
    MIPX_FIELD(dse_exact_init),
    MIPX_FIELD(dse_exact_init_max_dim),
    MIPX_FIELD(devex_highs_update),
    MIPX_FIELD(devex_highs_framework),
    MIPX_FIELD(enable_primal_devex),
    MIPX_FIELD(box_phase1),
    MIPX_FIELD(box_phase1_cost_perturbation_scale),
    MIPX_FIELD(warm_box_phase1),
    MIPX_FIELD(warm_exact_dse_init),
    MIPX_FIELD(warm_exact_dse_reuse),
    MIPX_FIELD(enable_bfrt),
    MIPX_FIELD(enable_adaptive_bfrt),
    MIPX_FIELD(adaptive_bfrt_max_pinf),
    MIPX_FIELD(adaptive_bfrt_progress_window),
    MIPX_FIELD(enable_auto_bfrt_wide),
    MIPX_FIELD(auto_bfrt_min_cols),
    MIPX_FIELD(auto_bfrt_min_col_row_ratio),
    MIPX_FIELD(bfrt_sparse_flip_update),
    MIPX_FIELD(enable_adaptive_harris),
    MIPX_FIELD(harris_tight_tol),
    MIPX_FIELD(harris_expand_factor),
    MIPX_FIELD(harris_max_tol),
    MIPX_FIELD(harris_min_relative_pivot),
    MIPX_FIELD(bfrt_max_accumulated_change),
    MIPX_FIELD(bfrt_max_flips),
    MIPX_FIELD(bfrt_high_flip_refactor_threshold),
    MIPX_FIELD(enable_adaptive_refactorization),
    MIPX_FIELD(lu_update_limit),
    MIPX_FIELD(lu_forrest_tomlin),
    MIPX_FIELD(lu_ft_drop_tolerance),
    MIPX_FIELD(lu_dense_switch_density),
    MIPX_FIELD(lu_singleton_prepass),
    MIPX_FIELD(lu_row_singletons_first),
    MIPX_FIELD(singular_backtrack),
    MIPX_FIELD(lu_batched_bucket_moves),
    MIPX_FIELD(lu_fast_setup),
    MIPX_FIELD(lu_skip_empty_buckets),
    MIPX_FIELD(lu_threshold_pivot_search),
    MIPX_FIELD(lu_logical_first),
    MIPX_FIELD(lu_ltranspose_by_row),
    MIPX_FIELD(lu_solve_drop_tolerance),
    MIPX_FIELD(lu_work_refactor_ratio),
    MIPX_FIELD(adaptive_refactor_min_updates),
    MIPX_FIELD(adaptive_refactor_stall_pivots),
    MIPX_FIELD(adaptive_refactor_degenerate_pivot_tol),
    MIPX_FIELD(primal_feasible_adaptive_refactor_stall_pivots),
    MIPX_FIELD(primal_feasible_adaptive_refactor_min_updates),
    MIPX_FIELD(primal_feasible_dual_progress_window),
    MIPX_FIELD(primal_feasible_refactor_cooldown),
    MIPX_FIELD(primal_feasible_dual_progress_improve_rel_tol),
    MIPX_FIELD(enable_simd_kernels),
    MIPX_FIELD(simd_min_length),
    MIPX_FIELD(enable_scaling),
    MIPX_FIELD(scaling_strategy),
    MIPX_FIELD(scaling_round_pow2),
    MIPX_FIELD(scaling_max_passes),
    MIPX_FIELD(scaling_max_pow2),
    MIPX_FIELD(max_solve_seconds),
    MIPX_FIELD(enable_cost_perturbation),
    MIPX_FIELD(cost_perturbation_multiplier),
    MIPX_FIELD(cost_perturbation_shape),
    MIPX_FIELD(cost_perturbation_seeded_random),
    MIPX_FIELD(cost_perturbation_seed),
    MIPX_FIELD(cost_perturbation_logical_jitter),
    MIPX_FIELD(cost_perturbation_degenerate_factor),
    MIPX_FIELD(cost_perturbation_remove_on_leave),
    MIPX_FIELD(warm_cost_perturbation),
    MIPX_FIELD(enable_stall_cost_perturbation),
    MIPX_FIELD(stall_cost_perturbation_logicals),
    MIPX_FIELD(cost_perturbation_stall_pivots),
    MIPX_FIELD(cost_perturbation_stall_max_activations),
    MIPX_FIELD(cost_perturbation_hard_stall_pivots),
    MIPX_FIELD(enable_dual_perturbation),
    MIPX_FIELD(dual_perturbation_stall_pivots),
    MIPX_FIELD(dual_perturbation_magnitude),
    MIPX_FIELD(enable_bound_perturbation),
    MIPX_FIELD(bound_perturbation_stall_pivots),
    MIPX_FIELD(bound_perturbation_magnitude),
    MIPX_FIELD(bound_perturbation_max_activations),
    MIPX_FIELD(bound_perturbation_initial_scale),
    MIPX_FIELD(bound_perturbation_expand_factor),
    MIPX_FIELD(bound_perturbation_max_level),
    MIPX_FIELD(bound_perturbation_outward),
    MIPX_FIELD(bound_perturbation_cleanup_iter_limit),
    MIPX_FIELD(final_dual_tolerance),
    MIPX_FIELD(final_dual_tolerance_iter_limit),
    MIPX_FIELD(final_primal_tolerance),
    MIPX_FIELD(final_primal_tolerance_iter_limit),
    MIPX_FIELD(enable_primal_bound_perturbation),
    MIPX_FIELD(primal_bound_perturbation_base),
    MIPX_FIELD(primal_stall_perturbation_pivots),
    MIPX_FIELD(enable_stall_restart),
    MIPX_FIELD(stall_restart_pivots),
    MIPX_FIELD(stall_restart_max_restarts),
    MIPX_FIELD(enable_idiot_crash),
    MIPX_FIELD(idiot_crash_passes),
    MIPX_FIELD(idiot_crash_max_flips),
    MIPX_FIELD(idiot_crash_min_gain),
    MIPX_FIELD(enable_structural_crash),
    MIPX_FIELD(structural_crash_max_swaps),
    MIPX_FIELD(structural_crash_min_pivot),
    MIPX_FIELD(triangular_crash),
    MIPX_FIELD(triangular_crash_min_pivot),
    MIPX_FIELD(enable_sip_parallel_candidates),
    MIPX_FIELD(enable_sip_parallel_dual_scan),
    MIPX_FIELD(sip_parallel_min_nonbasic),
    MIPX_FIELD(sip_parallel_grain),
    MIPX_FIELD(sip_parallel_min_threads),
    MIPX_FIELD(sip_parallel_disable_on_stall),
    MIPX_FIELD(sip_parallel_stall_pivots),
    MIPX_FIELD(enable_sip_parallel_candidate_sort),
    MIPX_FIELD(sip_parallel_sort_min_candidates),
    MIPX_FIELD(enable_sip_parallel_chuzr),
    MIPX_FIELD(sip_parallel_min_rows),
    MIPX_FIELD(sip_parallel_row_grain),
    MIPX_FIELD(force_dense_pivot_row),
    MIPX_FIELD(row_price_actual_work),
    MIPX_FIELD(actual_work_counter),
    MIPX_FIELD(actual_work_times),
    MIPX_FIELD(row_price_nonbasic_only),
    MIPX_FIELD(row_price_simd),
    MIPX_FIELD(row_price_untracked),
    MIPX_FIELD(retain_dse_weights),
    MIPX_FIELD(dse_exact_pivot_weight),
    MIPX_FIELD(fused_update_passes),
    MIPX_FIELD(chuzr_division_free),
    MIPX_FIELD(chuzr_short_list),
    MIPX_FIELD(fused_chuzc),
    MIPX_FIELD(keep_basis_on_row_removal),
    MIPX_FIELD(column_removal_dual_ratio),
    MIPX_FIELD(warm_verdict_as_cold),
    MIPX_FIELD(keep_start_factors),
});

#undef MIPX_FIELD

template <typename E>
struct EnumName {
    std::string_view name;
    E value;
};

constexpr auto kPricing = std::to_array<EnumName<PricingStrategy>>({
    {"auto", PricingStrategy::Auto},
    {"dse", PricingStrategy::SteepestEdge},
    {"devex", PricingStrategy::Devex},
});
constexpr auto kFallbackRule = std::to_array<EnumName<DseFallbackRule>>({
    {"cost", DseFallbackRule::Cost},
    {"highs", DseFallbackRule::HiGHS},
});
constexpr auto kScaling = std::to_array<EnumName<ScalingStrategy>>({
    {"auto", ScalingStrategy::Auto},
    {"equilibration", ScalingStrategy::Equilibration},
    {"geomean", ScalingStrategy::GeometricMean},
    {"ruiz", ScalingStrategy::Ruiz},
    {"pow2", ScalingStrategy::Pow2Equilibration},
});
constexpr auto kShape = std::to_array<EnumName<O::CostPerturbationShape>>({
    {"highs", O::CostPerturbationShape::HiGHS},
    {"by-the-book", O::CostPerturbationShape::ByTheBook},
});
constexpr auto kCrash = std::to_array<EnumName<TriangularCrash>>({
    {"off", TriangularCrash::Off},
    {"gub", TriangularCrash::Gub},
    {"network", TriangularCrash::Network},
});

std::optional<bool> parseBool(std::string_view v) {
    if (v == "true" || v == "on" || v == "1") {
        return true;
    }
    if (v == "false" || v == "off" || v == "0") {
        return false;
    }
    return std::nullopt;
}

template <typename T>
std::optional<T> parseNumber(std::string_view v) {
    T out{};
    const char* end = v.data() + v.size();
    const auto [ptr, ec] = std::from_chars(v.data(), end, out);
    if (v.empty() || ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    if constexpr (std::is_floating_point_v<T>) {
        // from_chars takes nan and inf; no option means either.
        if (!std::isfinite(out)) {
            return std::nullopt;
        }
    }
    return out;
}

template <typename E, std::size_t N>
std::optional<E> parseEnum(std::string_view v, const std::array<EnumName<E>, N>& names) {
    for (const auto& n : names) {
        if (n.name == v) {
            return n.value;
        }
    }
    return std::nullopt;
}

/// Parse `value` for the member's type into `options`; false when it does not
/// parse, leaving `options` alone.
bool assign(O& options, const Member& member, std::string_view value) {
    return std::visit(
        [&](auto ptr) -> bool {
            using T = std::remove_reference_t<decltype(options.*ptr)>;
            std::optional<T> parsed;
            if constexpr (std::is_same_v<T, bool>) {
                parsed = parseBool(value);
            } else if constexpr (std::is_same_v<T, std::optional<bool>>) {
                if (value == "unset") {
                    parsed = T{};
                } else if (auto b = parseBool(value)) {
                    parsed = T{*b};
                }
            } else if constexpr (std::is_same_v<T, PricingStrategy>) {
                parsed = parseEnum(value, kPricing);
            } else if constexpr (std::is_same_v<T, DseFallbackRule>) {
                parsed = parseEnum(value, kFallbackRule);
            } else if constexpr (std::is_same_v<T, ScalingStrategy>) {
                parsed = parseEnum(value, kScaling);
            } else if constexpr (std::is_same_v<T, O::CostPerturbationShape>) {
                parsed = parseEnum(value, kShape);
            } else if constexpr (std::is_same_v<T, TriangularCrash>) {
                parsed = parseEnum(value, kCrash);
            } else {
                parsed = parseNumber<T>(value);
            }
            if (!parsed) {
                return false;
            }
            options.*ptr = *parsed;
            return true;
        },
        member);
}

}  // namespace

std::expected<void, std::string> setDualSimplexOption(DualSimplexOptions& options,
                                                      std::string_view name,
                                                      std::string_view value) {
    for (const auto& field : kFields) {
        if (field.name != name) {
            continue;
        }
        if (!assign(options, field.member, value)) {
            return std::unexpected("bad value '" + std::string(value) + "' for dual option " +
                                   std::string(name));
        }
        return {};
    }
    return std::unexpected("unknown dual option " + std::string(name));
}

std::expected<void, std::string> setDualSimplexOption(DualSimplexOptions& options,
                                                      std::string_view assignment) {
    const auto eq = assignment.find('=');
    if (eq == std::string_view::npos) {
        return std::unexpected("dual option '" + std::string(assignment) + "' is not NAME=VALUE");
    }
    return setDualSimplexOption(options, assignment.substr(0, eq), assignment.substr(eq + 1));
}

std::vector<std::string_view> dualSimplexOptionNames() {
    std::vector<std::string_view> names;
    names.reserve(kFields.size());
    for (const auto& field : kFields) {
        names.push_back(field.name);
    }
    return names;
}

}  // namespace mipx
