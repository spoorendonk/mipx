#include "mipx/cut_manager.h"

#include <catch2/catch_test_macros.hpp>
#include <limits>

using namespace mipx;

TEST_CASE("CutManager AUTO demotes low-ROI families", "[cuts][policy]") {
    CutManager manager;
    manager.setMode(CutEffortMode::Auto);
    manager.setBaseLimits(20, 20);
    manager.resetNodeState(true, 0);

    for (Int round = 0; round < 4; ++round) {
        auto policy = manager.beginRound(round, true, 0, 0.0, 0.0);
        REQUIRE(policy.run);

        CutSeparationStats stats;
        auto& cover = stats.at(CutFamily::Cover);
        cover.attempted = 8;
        cover.generated = 4;
        cover.accepted = 4;
        cover.efficacy_sum = 0.04;
        cover.work = 500'000'000;

        std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
        selected.fill(0);
        selected[static_cast<std::size_t>(CutFamily::Cover)] = 4;

        manager.recordRound(stats, selected, 1e-6, 0.1, 1e5, true, 0);
    }

    CHECK_FALSE(manager.familyEnabled(CutFamily::Cover));
}

TEST_CASE("CutManager AUTO promotes throttled families on positive ROI", "[cuts][policy]") {
    CutManager manager;
    manager.setMode(CutEffortMode::Auto);
    manager.setBaseLimits(20, 20);
    manager.resetNodeState(true, 0);
    manager.setFamilyEnabled(CutFamily::Clique, false);

    for (Int round = 0; round < 3; ++round) {
        CutSeparationStats stats;
        auto& clique = stats.at(CutFamily::Clique);
        clique.attempted = 4;
        clique.generated = 3;
        clique.accepted = 3;
        clique.efficacy_sum = 3.0;
        clique.work = 100'000;

        std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
        selected.fill(0);
        selected[static_cast<std::size_t>(CutFamily::Clique)] = 3;

        manager.recordRound(stats, selected, 1.0, 0.9, 1.0, true, 0);
    }

    CHECK(manager.familyEnabled(CutFamily::Clique));
}

TEST_CASE("CutManager's ROI reads separation work, not time (#808)", "[cuts][policy]") {
    const auto roi = [](std::uint64_t work, double seconds) {
        CutManager manager;
        manager.setMode(CutEffortMode::Auto);
        manager.setBaseLimits(20, 20);
        manager.resetNodeState(true, 0);
        CutSeparationStats stats;
        auto& gomory = stats.at(CutFamily::Gomory);
        gomory.attempted = 2;
        gomory.generated = 2;
        gomory.accepted = 2;
        gomory.efficacy_sum = 1.0;
        gomory.work = work;
        gomory.time_seconds = seconds;
        std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
        selected[static_cast<std::size_t>(CutFamily::Gomory)] = 2;
        manager.recordRound(stats, selected, 1.0, 1.0, 1.0, true, 0);
        return manager.kpis()[static_cast<std::size_t>(CutFamily::Gomory)].roi_ema;
    };
    CHECK(roi(1'000'000, 0.001) == roi(1'000'000, 10.0));
    CHECK(roi(1'000'000, 0.001) > roi(100'000'000, 0.001));
}

TEST_CASE("CutManager AUTO credits a productive carried cut in a root probe", "[cuts][policy]") {
    CutManager manager;
    manager.setFamilyEnabled(CutFamily::Cover, false);
    const auto cover = static_cast<std::size_t>(CutFamily::Cover);

    CutSeparationStats initial;
    initial.at(CutFamily::Cover).generated = 1;
    initial.at(CutFamily::Cover).accepted = 1;
    initial.at(CutFamily::Cover).efficacy_sum = 0.5;
    std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
    manager.recordRound(initial, selected, 0.0, 1.0, 1.0, true, 0, true);
    CHECK_FALSE(manager.familyEnabled(CutFamily::Cover));
    CHECK(manager.kpis()[cover].rejected == 0);

    selected[cover] = 1;
    manager.recordRound({}, selected, 1.0, 1.0, 1.0, true, 0, true);
    CHECK(manager.kpis()[cover].generated == 1);
    CHECK(manager.kpis()[cover].accepted == 1);
    CHECK(manager.kpis()[cover].rejected == 0);
    CHECK(manager.familyEnabled(CutFamily::Cover));

    CutSeparationStats rejected_candidate;
    rejected_candidate.at(CutFamily::Cover).generated = 1;
    manager.recordRound(rejected_candidate, selected, 1.0, 1.0, 1.0, true, 0, true);
    CHECK(manager.kpis()[cover].rejected == 1);
}

TEST_CASE("CutManager's attempted total saturates at Int's maximum", "[cuts][policy]") {
    // A long clique row reports Int max attempted in one round (#738); the
    // family's running total must stay there, not wrap negative.
    CutManager manager;
    const auto clique = static_cast<std::size_t>(CutFamily::Clique);
    CutSeparationStats stats;
    stats.at(CutFamily::Clique).attempted = 5;
    std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
    manager.recordRound(stats, selected, 0.0, 1.0, 1.0, true, 0);
    CHECK(manager.kpis()[clique].attempted == 5);

    stats.at(CutFamily::Clique).attempted = std::numeric_limits<Int>::max();
    manager.recordRound(stats, selected, 0.0, 1.0, 1.0, true, 0);
    CHECK(manager.kpis()[clique].attempted == std::numeric_limits<Int>::max());
    manager.recordRound(stats, selected, 0.0, 1.0, 1.0, true, 0);
    CHECK(manager.kpis()[clique].attempted == std::numeric_limits<Int>::max());
}

TEST_CASE("CutManager root limits each replace only their own auto limit", "[cuts][policy]") {
    const auto cover = static_cast<std::size_t>(CutFamily::Cover);
    const auto clique = static_cast<std::size_t>(CutFamily::Clique);
    const auto policyFor = [](const RootCutLimits& limits, Int round, bool is_root) {
        CutManager manager;
        manager.setRootLimits(limits);
        manager.setFamilyEnabled(CutFamily::Clique, false);
        return manager.beginRound(round, is_root, 0, 0.0, 0.0);
    };

    const auto base = policyFor({}, 0, true);
    CHECK(base.max_cuts_per_round == 25);
    CHECK(base.per_family_cap[cover] == 8);
    CHECK(policyFor({}, 5, true).run);
    CHECK_FALSE(policyFor({}, 6, true).run);

    const auto rounds = policyFor({.rounds = 30}, 29, true);
    CHECK(rounds.run);
    CHECK(rounds.max_cuts_per_round == 25);
    CHECK(rounds.per_family_cap[cover] == 8);
    CHECK_FALSE(policyFor({.rounds = 30}, 30, true).run);
    CHECK_FALSE(policyFor({.rounds = 2}, 2, true).run);

    const auto cuts = policyFor({.cuts_per_round = 100}, 0, true);
    CHECK(cuts.max_cuts_per_round == 100);
    CHECK(cuts.per_family_cap[cover] == 8);
    CHECK_FALSE(policyFor({.cuts_per_round = 100}, 6, true).run);

    // Round 0 probes the disabled clique family, whose cap stays at one.
    const auto family = policyFor({.cuts_per_family = 20}, 0, true);
    CHECK(family.max_cuts_per_round == 25);
    CHECK(family.per_family_cap[cover] == 20);
    REQUIRE(clique % 5 == 0);
    CHECK(family.family_enabled[clique]);
    CHECK(family.per_family_cap[clique] == 1);

    const auto tree = policyFor({}, 0, false);
    const auto limited_tree =
        policyFor({.rounds = 30, .cuts_per_round = 100, .cuts_per_family = 20}, 0, false);
    REQUIRE(tree.run);
    CHECK(limited_tree.max_cuts_per_round == tree.max_cuts_per_round);
    CHECK(limited_tree.per_family_cap == tree.per_family_cap);
    // The auto mode runs five rounds at a tree node, whatever the root's limit.
    for (const Int root_rounds : {0, 1, 30}) {
        CHECK(policyFor({.rounds = root_rounds}, 4, false).run);
        CHECK_FALSE(policyFor({.rounds = root_rounds}, 5, false).run);
    }
}

TEST_CASE("CutManager policy decisions are deterministic", "[cuts][policy]") {
    auto runScenario = []() {
        CutManager manager;
        manager.setMode(CutEffortMode::Auto);
        manager.setBaseLimits(12, 18);
        manager.setBudgets(1000.0, 300.0, 5000.0);
        manager.resetNodeState(true, 0);

        for (Int round = 0; round < 5; ++round) {
            auto policy = manager.beginRound(round, true, 0, 10.0 * round, 20.0 * round);
            if (!policy.run)
                break;

            CutSeparationStats stats;
            auto& gomory = stats.at(CutFamily::Gomory);
            gomory.attempted = 3;
            gomory.generated = 2;
            gomory.accepted = 2;
            gomory.efficacy_sum = 0.4;
            gomory.time_seconds = 0.001;

            std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
            selected.fill(0);
            selected[static_cast<std::size_t>(CutFamily::Gomory)] = 2;

            manager.recordRound(stats, selected, 0.01, 0.7, 5.0, true, 0);
        }
        return manager.summarizeState();
    };

    const auto a = runScenario();
    const auto b = runScenario();
    CHECK(a == b);
}
