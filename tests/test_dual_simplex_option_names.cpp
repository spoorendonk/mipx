#include "mipx/dual_simplex.h"
#include "mipx/dual_simplex_option_names.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <string>
#include <string_view>

using namespace mipx;

TEST_CASE("setDualSimplexOption sets a bool, an int and a real by name", "[dual_option]") {
    DualSimplexOptions o;
    REQUIRE(setDualSimplexOption(o, "warm_box_phase1", "off"));
    CHECK_FALSE(o.warm_box_phase1);
    REQUIRE(setDualSimplexOption(o, "warm_exact_dse_init=false"));
    CHECK_FALSE(o.warm_exact_dse_init);
    REQUIRE(setDualSimplexOption(o, "enable_primal_devex=false"));
    CHECK_FALSE(o.enable_primal_devex);
    REQUIRE(setDualSimplexOption(o, "lu_update_limit=120"));
    CHECK(o.lu_update_limit == 120);
    REQUIRE(setDualSimplexOption(o, "lu_dense_switch_density", "0.5"));
    CHECK(o.lu_dense_switch_density == 0.5);
    REQUIRE(setDualSimplexOption(o, "cost_perturbation_seed=42"));
    CHECK(o.cost_perturbation_seed == 42U);
    REQUIRE(setDualSimplexOption(o, "devex_stall_dse_switch_pivots=-1"));
    CHECK(o.devex_stall_dse_switch_pivots == -1);
}

TEST_CASE("setDualSimplexOption sets the enums and optional bools", "[dual_option]") {
    DualSimplexOptions o;
    REQUIRE(setDualSimplexOption(o, "pricing=devex"));
    CHECK(o.pricing == PricingStrategy::Devex);
    REQUIRE(setDualSimplexOption(o, "dse_fallback_rule=cost"));
    CHECK(o.dse_fallback_rule == DseFallbackRule::Cost);
    REQUIRE(setDualSimplexOption(o, "scaling_strategy=pow2"));
    CHECK(o.scaling_strategy == ScalingStrategy::Pow2Equilibration);
    REQUIRE(setDualSimplexOption(o, "cost_perturbation_shape=by-the-book"));
    CHECK(o.cost_perturbation_shape == DualSimplexOptions::CostPerturbationShape::ByTheBook);
    REQUIRE(setDualSimplexOption(o, "triangular_crash=network"));
    CHECK(o.triangular_crash == TriangularCrash::Network);
    REQUIRE(setDualSimplexOption(o, "cost_perturbation_logical_jitter=1"));
    CHECK(o.cost_perturbation_logical_jitter == std::optional<bool>{true});
    REQUIRE(setDualSimplexOption(o, "cost_perturbation_logical_jitter=unset"));
    CHECK_FALSE(o.cost_perturbation_logical_jitter.has_value());
}

TEST_CASE("setDualSimplexOption leaves the options alone on an error", "[dual_option]") {
    DualSimplexOptions o;
    const auto before = o.lu_update_limit;
    CHECK_FALSE(setDualSimplexOption(o, "no_such_option=1"));
    CHECK_FALSE(setDualSimplexOption(o, "lu_update_limit=12x"));
    CHECK_FALSE(setDualSimplexOption(o, "lu_update_limit="));
    CHECK_FALSE(setDualSimplexOption(o, "lu_update_limit"));
    CHECK_FALSE(setDualSimplexOption(o, "warm_box_phase1=yes"));
    CHECK_FALSE(setDualSimplexOption(o, "pricing=steepest"));
    CHECK_FALSE(setDualSimplexOption(o, "enable_primal_devex=unset"));
    CHECK_FALSE(setDualSimplexOption(o, "harris_tight_tol=nan"));
    CHECK_FALSE(setDualSimplexOption(o, "lu_ft_drop_tolerance=-inf"));
    CHECK_FALSE(setDualSimplexOption(o, "cost_perturbation_seed=-1"));
    CHECK_FALSE(setDualSimplexOption(o, "pricing==dse"));
    CHECK(o.lu_update_limit == before);
    CHECK(o.warm_box_phase1 == DualSimplexOptions{}.warm_box_phase1);
    CHECK(o.pricing == DualSimplexOptions{}.pricing);
    const auto error = setDualSimplexOption(o, "no_such_option", "1");
    REQUIRE_FALSE(error);
    CHECK(error.error().find("no_such_option") != std::string::npos);
}

TEST_CASE("dualSimplexOptionNames names each field once and every name sets", "[dual_option]") {
    const auto names = dualSimplexOptionNames();
    CHECK(names.size() > 100);
    const std::set<std::string_view> unique(names.begin(), names.end());
    CHECK(unique.size() == names.size());
    CHECK(std::ranges::find(names, std::string_view{"keep_basis_on_row_removal"}) != names.end());
    CHECK(std::ranges::find(names, std::string_view{"stop_flag"}) == names.end());
    // Every name takes one of these values, as its type parses it.
    for (const auto name : names) {
        DualSimplexOptions o;
        bool set = false;
        for (const std::string_view v : {"1", "auto", "highs", "off"}) {
            if (setDualSimplexOption(o, name, v)) {
                set = true;
                break;
            }
        }
        INFO(name);
        CHECK(set);
    }
}
