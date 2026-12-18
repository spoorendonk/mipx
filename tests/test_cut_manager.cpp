#include "mipx/cut_manager.h"

#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <vector>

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

TEST_CASE("CutManager backs off from a demoted family's empty root retries (#874)",
          "[cuts][policy]") {
    const auto clique = static_cast<std::size_t>(CutFamily::Clique);
    REQUIRE(clique % 5 == 0);
    // The rounds in which the demoted clique family runs. It installs a cut
    // only in round `productive`, with too small a gain to be promoted.
    const auto retries = [&](bool backoff, Int productive, bool is_root = true) {
        CutManager manager;
        manager.setBaseLimits(400, 20);
        manager.setRootLimits({.rounds = 100});
        manager.setRootRetryBackoff(backoff);
        manager.resetNodeState(is_root, 0);
        manager.setFamilyEnabled(CutFamily::Clique, false);
        std::vector<Int> rounds;
        for (Int round = 0; round < 100; ++round) {
            const auto policy = manager.beginRound(round, is_root, 0, 0.0, 0.0);
            REQUIRE(policy.run);
            CutSeparationStats stats;
            std::array<Int, static_cast<std::size_t>(CutFamily::Count)> selected{};
            if (policy.family_enabled[clique]) {
                rounds.push_back(round);
                // The first retry finds no candidate, but takes work.
                stats.at(CutFamily::Clique).attempted = round == 0 ? 0 : 4;
                stats.at(CutFamily::Clique).work = 1000;
                selected[clique] = round == productive ? 1 : 0;
            }
            manager.recordRound(stats, selected, 0.0, 1.0, 1.0, is_root, 0);
            CHECK_FALSE(manager.familyEnabled(CutFamily::Clique));
        }
        return rounds;
    };

    std::vector<Int> every_fifth;
    for (Int round = 0; round < 100; round += 5) {
        every_fifth.push_back(round);
    }
    CHECK(retries(false, -1) == every_fifth);
    CHECK(retries(true, -1) == std::vector<Int>{0, 10, 30, 70});
    CHECK(retries(true, 30) == std::vector<Int>{0, 10, 30, 35, 45, 65});
    // A tree node keeps the fixed interval.
    CHECK(retries(true, -1, false) == every_fifth);
}

TEST_CASE("treeSizeRootRounds follows the integer columns' ranges (#874)", "[cuts][policy]") {
    LpProblem problem;
    const auto add = [&](VarType type, Real lower, Real upper) {
        ++problem.num_cols;
        problem.col_type.push_back(type);
        problem.col_lower.push_back(lower);
        problem.col_upper.push_back(upper);
    };
    add(VarType::Continuous, 0.0, 100.0);
    add(VarType::Integer, 2.0, 2.0);
    CHECK(treeSizeRootRounds(problem) == 1);
    for (int i = 0; i < 100; ++i) {
        add(VarType::Binary, 0.0, 1.0);
    }
    CHECK(treeSizeRootRounds(problem) == 20);
    // Five values take three bits, and an unbounded column ten.
    add(VarType::Integer, -2.0, 2.0);
    for (int i = 0; i < 2; ++i) {
        add(VarType::Integer, -kInf, kInf);
    }
    CHECK(treeSizeRootRounds(problem) == 22);  // 2 * sqrt(123)
}

TEST_CASE("RootCutStall stops after three rounds without progress (#874)", "[cuts][policy]") {
    const std::vector<Real> first{0.0, 0.0};
    const auto rounds_until_stall = [&](const auto& point, const auto& objective) {
        RootCutStall stall(first, 10.0);
        for (Int round = 1; round <= 50; ++round) {
            if (stall.record(point(round), objective(round))) {
                return round;
            }
        }
        return Int{0};
    };
    const auto still = [](Int) { return std::vector<Real>{1.0, 0.0}; };
    const auto moving = [](Int round) { return std::vector<Real>{Real(round), 0.0}; };
    const auto flat = [](Int) { return 11.0; };
    const auto rising = [](Int round) { return 10.0 + round; };

    // Round 1 only sets the point to compare with.
    CHECK(rounds_until_stall(still, flat) == 4);
    // Either kind of progress keeps the loop going.
    CHECK(rounds_until_stall(still, rising) == 0);
    CHECK(rounds_until_stall(moving, flat) == 0);
    // One round of progress starts the count again.
    CHECK(rounds_until_stall(still, [](Int round) { return round < 4 ? 11.0 : 12.0; }) == 7);
    // A total gain that grows by 0.1 % or less is none.
    CHECK(rounds_until_stall(still, [](Int round) { return 11.0 + 5e-4 * round; }) == 4);
    // A gain below 1e-10 a round is none, even as the first of any.
    CHECK(rounds_until_stall(still, [](Int round) { return 10.0 + 5e-11 * round; }) == 4);
    // The smoothed direction of a point that alternates between two unit steps
    // settles slowly: its progress by HiGHS's formula is 1, 0.707, 0.949, 0.919,
    // 0.968, 0.978, ... A plain mean of the directions would stall in round 4.
    const auto alternating = [](Int round) {
        return round % 2 == 1 ? std::vector<Real>{1.0, 0.0} : std::vector<Real>{0.0, 1.0};
    };
    CHECK(rounds_until_stall(alternating, flat) == 10);
    // A point that never leaves the first one stalls too.
    CHECK(rounds_until_stall([&](Int) { return first; }, [](Int) { return 10.0; }) == 4);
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
