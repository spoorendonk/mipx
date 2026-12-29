// End-to-end tests for the mipx-solve command line driver.
//
// These spawn the real binary because the bug they guard against (issue #198)
// is about what the process prints and what it exits with: reading an
// LP-format file as MPS produced a 0x0 model and reported "Optimal 0.0" with
// exit status 0. Only the process boundary shows that.
//
// The whole file is compiled out when the CLI is not built (MIPX_BUILD_CLI=OFF
// leaves no binary to run) or on platforms without popen().

#if defined(MIPX_HAS_SOLVE_BINARY) && !defined(_WIN32)

#include "mipx/barrier.h"
#include "mipx/io.h"
#include "mipx/mip_solver.h"
#include "mipx/pdlp.h"
#include "mipx/presolve.h"
#include "test_paths.hpp"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using mipx::test::testDataDir;

struct CliRun {
    int exit_code = -1;
    std::string output;  ///< stdout and stderr, interleaved.

    [[nodiscard]] bool mentions(std::string_view needle) const {
        return output.find(needle) != std::string::npos;
    }

    /// Whether the objective is `value` up to what columns off their integers
    /// by the integrality tolerance move it: which point a run ends with
    /// depends on the platform's rounding (#916).
    [[nodiscard]] bool hasMipObjective(double value) const {
        const std::string key = "\nObjective: ";
        const auto at = output.find(key);
        return at != std::string::npos &&
               std::abs(std::strtod(output.c_str() + at + key.size(), nullptr) - value) <= 1e-4;
    }
};

/// Run mipx-solve with `args` and capture its combined output.
///
/// Arguments are single-quoted, so paths with spaces survive; none of them
/// contain a single quote.
CliRun runSolver(const std::string& args) {
    const std::string command = "'" + mipx::test::solveBinary() + "' " + args + " 2>&1";

    CliRun run;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);

    std::array<char, 4096> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        run.output += buffer.data();
    }

    const int status = pclose(pipe);
    REQUIRE(status != -1);
    REQUIRE(WIFEXITED(status));
    run.exit_code = WEXITSTATUS(status);
    return run;
}

}  // namespace

TEST_CASE("CLI: an .lp file is solved by the LP reader", "[cli][io]") {
    // Issue #198's reproducer: maximize x + y subject to x + y <= 3.
    const auto run = runSolver("'" + testDataDir() + "/lp_format.lp'");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions("Objective: 3.0000000000e+00"));
    CHECK_FALSE(run.mentions("Objective: 0.0000000000e+00"));
}

TEST_CASE("CLI: the constants of an .lp file count in the objective (#1081)", "[cli][io]") {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_constants_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    for (const bool maximize : {true, false}) {
        for (const char* general : {"", "General\n x\n"}) {
            CAPTURE(maximize, general);
            std::ofstream(path, std::ios::trunc)
                << (maximize ? "Maximize" : "Minimize")
                << "\n obj: x + 10\nSubject To\n c1: x + 5 <= 8\n c2: x - 2 >= -1\n"
                << general << "End\n";
            const auto run = runSolver("'" + path + "' --quiet");
            CAPTURE(run.output);
            CHECK(run.exit_code == 0);
            CHECK(run.mentions("Status: Optimal"));
            CHECK(run.hasMipObjective(maximize ? 13.0 : 11.0));
        }
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --clock sets the clock of the solve", "[cli][mip]") {
    const std::string solve = "'" + testDataDir() + "/root_cuts_mip.lp' --clock ";
    const auto solved = runSolver(solve + "cpu --time-limit 60");
    CHECK(solved.exit_code == 0);
    CHECK(solved.mentions("Status: Optimal"));
    CHECK(solved.hasMipObjective(258.0));
    // The solver prints it from the clock itself; test_deadline.cpp tests that clock.
    CHECK(solved.mentions("clock=cpu"));
    CHECK_FALSE(runSolver(solve + "wall --time-limit 60").mentions("clock="));
    CHECK(runSolver(solve + "cpu --time-limit 0").mentions("Status: Time limit"));
    const auto refused = runSolver(solve + "sun");
    CHECK(refused.exit_code != 0);
    CHECK(refused.mentions("Invalid --clock value: sun (expected wall or cpu)"));
}

TEST_CASE("CLI: root propagation row budget reaches the solver", "[cli][mip]") {
    const auto run = runSolver("'" + testDataDir() +
                               "/knapsack4_bv.mps' --threads 1 --dual --no-presolve --verbose "
                               "--root-cut-propagation --root-cut-propagation-row-budget 1");
    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions(" row_visits=1 budget_exhaustions=1"));
}

TEST_CASE("CLI: root propagation row budget rejects invalid counts", "[cli][mip]") {
    for (const auto* value : {"-1", "2rows", "999999999999"}) {
        const auto run = runSolver("'" + testDataDir() +
                                   "/knapsack4_bv.mps' --root-cut-propagation-row-budget " + value);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("--root-cut-propagation-row-budget requires a nonnegative integer"));
    }
}

TEST_CASE("CLI: --conflict-lp-proof-budget takes a share or none", "[cli][mip][conflicts]") {
    const std::string solve = "'" + testDataDir() +
                              "/knapsack4_bv.mps' --threads 1 --verbose --conflict-lp-proofs "
                              "--conflict-lp-proof-budget ";
    for (const auto* value : {"none", "0", "0.1"}) {
        CAPTURE(value);
        const auto run = runSolver(solve + value);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Status: Optimal"));
        CHECK(run.mentions("conflict_lp_proofs=on"));
    }
    for (const auto* value : {"-0.1", "nan", "inf", "0.1x", "nones"}) {
        CAPTURE(value);
        const auto run = runSolver(solve + value);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("Invalid --conflict-lp-proof-budget value"));
    }
}

TEST_CASE("CLI: --probe-start reaches strong branching", "[cli][mip]") {
    const std::string solve =
        "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 --no-presolve --no-cuts --verbose ";
    const auto keptStarts = [](const CliRun& run) {
        const std::string key = " kept_starts=";
        const auto at = run.output.find(key);
        REQUIRE(at != std::string::npos);
        return std::atoi(run.output.c_str() + at + key.size());
    };
    for (const auto* value : {"basis", "factors", "factors-and-weights"}) {
        CAPTURE(value);
        const auto run = runSolver(solve + "--probe-start " + value);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Status: Optimal"));
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        CHECK((keptStarts(run) > 0) == (std::string_view(value) != "basis"));
    }
    const auto refused = runSolver(solve + "--probe-start weights");
    CHECK(refused.exit_code != 0);
    CHECK(refused.mentions("--probe-start requires basis, factors, or factors-and-weights"));
}

TEST_CASE("CLI: --strong-branch-lp-budget counts the search's and the probes' iterations",
          "[cli][mip]") {
    const std::string solve =
        "'" + testDataDir() + "/root_cuts_mip.lp' --no-presolve --no-cuts --verbose ";
    const auto number = [](const CliRun& run, const std::string& key) {
        const auto at = run.output.find(key);
        REQUIRE(at != std::string::npos);
        return std::atoll(run.output.c_str() + at + key.size());
    };
    for (const auto* threads :
         {"--threads 1 ", "--threads 2 ", "--threads 2 --parallel-mode opportunistic "}) {
        CAPTURE(threads);
        const auto run = runSolver(solve + threads);  // On by default (#915).
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        // The rule's own counts: the root LP's and the nodes' iterations, no
        // probe's and no heuristic's, and every probe's.
        const auto nodes = number(run, " node_lp_it=");
        const auto probes = number(run, "Strong branching: probe_lp_it=");
        const auto search = number(run, "Root LP (dual -> dual): obj = 2.6301539053e+02, ") + nodes;
        CHECK(nodes > 0);
        CHECK(probes > 0);
        CHECK(run.mentions("Strong branching budget: search_lp_it=" + std::to_string(search) +
                           " probe_lp_it=" + std::to_string(probes) +
                           " budget=" + std::to_string((100'000 + search / 2) / 4) + "\n"));
    }
    const auto off = runSolver(solve + "--threads 1 --no-strong-branch-lp-budget");
    CHECK(off.exit_code == 0);
    CHECK_FALSE(off.mentions("Strong branching budget:"));
}

TEST_CASE("CLI: a MIP branches by the hybrid score by default", "[cli][mip]") {
    const std::string solve = "'" + testDataDir() + "/root_cuts_mip.lp' --verbose ";
    const std::string line = "Reliability branch score: hybrid";
    CHECK(runSolver(solve).mentions(line));
    CHECK_FALSE(runSolver(solve + "--branch-score max").mentions(line));
}

TEST_CASE("CLI: --probe-until-best-reliable changes the probing, under the LP budget alone",
          "[cli][mip]") {
    const std::string solve = "'" + testDataDir() +
                              "/root_cuts_mip.lp' --no-presolve --no-cuts --verbose "
                              "--branch-score hybrid --strong-branch-lp-budget ";
    const auto probes = [](const CliRun& run) {
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        const std::string key = "Strong branching: probe_lp_it=";
        const auto at = run.output.find(key);
        REQUIRE(at != std::string::npos);
        return std::atoll(run.output.c_str() + at + key.size());
    };
    // Both deterministic, so the counts differ by the setting alone.
    for (const auto* threads : {"--threads 1 ", "--threads 2 "}) {
        CAPTURE(threads);
        // On by default (#1108).
        const auto on = probes(runSolver(solve + threads));
        CHECK(on == probes(runSolver(solve + threads + "--probe-until-best-reliable")));
        CHECK(on != probes(runSolver(solve + threads + "--no-probe-until-best-reliable")));
    }
    CHECK(probes(runSolver(
              solve + "--threads 2 --parallel-mode opportunistic --probe-until-best-reliable")) >
          0);
    const auto refused = runSolver(solve +
                                   "--no-strong-branch-lp-budget "
                                   "--probe-until-best-reliable");
    CHECK(refused.exit_code == 1);
    CHECK(refused.mentions("--probe-until-best-reliable needs --strong-branch-lp-budget"));
}

TEST_CASE("CLI: the switches on by default are silent where they do not apply", "[cli][mip]") {
    const std::string solve = "'" + testDataDir() + "/root_cuts_mip.lp' --verbose ";
    const auto warned = [&](const std::string& options) {
        const auto run = runSolver(solve + options);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        return run.mentions("--node-cuts") || run.mentions("--probe-until-best-reliable");
    };
    CHECK_FALSE(warned("--threads 2"));
    CHECK_FALSE(warned("--no-node-cuts"));
    CHECK_FALSE(warned("--no-strong-branch-lp-budget"));
    CHECK(warned("--no-node-cuts --node-tableau-cuts"));
    if (mipx::MipSolver::searchThreads(2) > 1) {
        CHECK(warned("--threads 2 --node-cuts"));
    }
    const std::string learning = "bound_conflict_learning_requested=";
    CHECK(runSolver(solve).mentions(learning + "on"));
    CHECK(runSolver(solve + "--no-bound-conflict-learning").mentions(learning + "off"));
}

TEST_CASE("CLI: --probe-every-unreliable and --strong-branch-reliability add probes",
          "[cli][mip]") {
    const std::string solve =
        "'" + testDataDir() + "/root_cuts_mip.lp' --no-presolve --no-cuts --verbose " +
        "--no-objective-integrality ";  // It leaves too few nodes to probe at (#999).
    const auto probes = [](const CliRun& run) {
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        const std::string key = " probes=";
        const auto line = run.output.find("\nBranching: ");
        REQUIRE(line != std::string::npos);
        const auto at = run.output.find(key, line);
        REQUIRE(at != std::string::npos);
        return std::atoll(run.output.c_str() + at + key.size());
    };
    for (const auto* threads : {"--threads 1 ", "--threads 2 "}) {
        CAPTURE(threads);
        const auto off = probes(runSolver(solve + threads));
        const auto every = probes(runSolver(solve + threads + "--probe-every-unreliable"));
        CHECK(every > off);
        CHECK(probes(runSolver(solve + threads +
                               "--probe-every-unreliable --strong-branch-reliability 8")) > every);
        CHECK(probes(runSolver(solve + threads +
                               "--probe-every-unreliable --no-probe-every-unreliable")) == off);
    }
    CHECK(probes(runSolver(
              solve + "--threads 2 --parallel-mode opportunistic --probe-every-unreliable")) > 0);
    const auto refused = runSolver(solve + "--no-strong-branch-lp-budget --probe-every-unreliable");
    CHECK(refused.exit_code == 1);
    CHECK(refused.mentions("--probe-every-unreliable needs --strong-branch-lp-budget"));
    const auto zero = runSolver(solve + "--strong-branch-reliability 0");
    CHECK(zero.exit_code == 1);
    CHECK(zero.mentions("--strong-branch-reliability must be at least 1"));
}

TEST_CASE("CLI: --tighten-refuted-sides reports the sides", "[cli][mip]") {
    const std::string solve =
        "'" + testDataDir() + "/root_cuts_mip.lp' --no-presolve --no-cuts --verbose ";
    for (const auto* threads :
         {"--threads 1 ", "--threads 2 ", "--threads 2 --parallel-mode opportunistic "}) {
        CAPTURE(threads);
        const auto on = runSolver(solve + threads + "--tighten-refuted-sides");
        CHECK(on.exit_code == 0);
        CHECK(on.mentions("Objective: 2.5800000000e+02"));
        CHECK(on.mentions("Refuted sides: propagation="));
        CHECK_FALSE(on.mentions("Refuted sides: propagation=0 infeasible_lp=0 cutoff=0\n"));
        const auto off = runSolver(solve + threads);
        CHECK(off.exit_code == 0);
        CHECK_FALSE(off.mentions("Refuted sides:"));
    }
}

TEST_CASE("CLI: --symmetry-detect prints what it finds and keeps the solve", "[cli][mip]") {
    const std::string solve = "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 ";
    const auto on = runSolver(solve + "--symmetry-detect");
    CHECK(on.exit_code == 0);
    CHECK(on.mentions("Objective: 2.5800000000e+02"));
    CHECK(std::regex_search(on.output, std::regex("\nSymmetry detection: [0-9]+ generators, [0-9]+ "
                                                  "column orbits, [0-9]+ columns moved, [0-9]+ "
                                                  "full orbitopes on [0-9]+ columns, ")));
    const auto off = runSolver(solve);
    CHECK(off.exit_code == 0);
    CHECK_FALSE(off.mentions("Symmetry detection:"));
}

TEST_CASE("CLI: --inherit-bounds reports the nodes", "[cli][mip]") {
    const std::string solve =
        "'" + testDataDir() + "/root_cuts_mip.lp' --no-presolve --no-cuts --verbose ";
    for (const auto* threads :
         {"--threads 1 ", "--threads 2 ", "--threads 2 --parallel-mode opportunistic "}) {
        CAPTURE(threads);
        // On by default (#929).
        for (const auto* flags : {"", "--no-inherit-bounds --inherit-bounds"}) {
            CAPTURE(flags);
            const auto on = runSolver(solve + threads + flags);
            CHECK(on.exit_code == 0);
            CHECK(on.mentions("Objective: 2.5800000000e+02"));
            CHECK(on.mentions("Inherited bounds: nodes="));
            CHECK_FALSE(on.mentions("Inherited bounds: nodes=0 "));
        }
        const auto off = runSolver(solve + threads + "--no-inherit-bounds");
        CHECK(off.exit_code == 0);
        CHECK_FALSE(off.mentions("Inherited bounds:"));
    }
}

TEST_CASE("CLI: an LP-format file forced to MPS is rejected", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/lp_format.lp' --format mps");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("lp_format.lp"));
    CHECK(run.mentions("MPS"));
    CHECK_FALSE(run.mentions("Status: Optimal"));
}

TEST_CASE("CLI: a malformed MPS file is rejected", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/malformed.mps'");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("malformed.mps"));
    CHECK(run.mentions("MPS"));
    CHECK_FALSE(run.mentions("Status: Optimal"));
}

TEST_CASE("CLI: an LP file with an unhelpful extension is rejected", "[cli][io]") {
    // Read as MPS, this file's BOUNDS section is a valid MPS header and its
    // bound records invent columns, so it solves to a nonsense answer unless
    // the format check looks for a header exclusive to MPS.
    const auto run = runSolver("'" + testDataDir() + "/lp_format_upper.txt'");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("lp_format_upper.txt"));
    CHECK_FALSE(run.mentions("Status: Optimal"));
}

TEST_CASE("CLI: a compressed LP file gets no --format hint", "[cli][io]") {
    // Neither reader can take a compressed LP file, so suggesting --format
    // would contradict the error's own advice to decompress it first.
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_compressed_" + std::to_string(::getpid()) + ".lp.gz"))
                                 .string();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "not really gzip";
    }
    const auto run = runSolver("'" + path + "'");
    std::filesystem::remove(path);

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("Decompress"));
    CHECK_FALSE(run.mentions("Hint:"));
}

TEST_CASE("CLI: a format error from a guessed reader keeps its hint", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/lp_format_upper.txt'");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("Hint:"));
}

TEST_CASE("CLI: an MPS file forced to LP is rejected", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/tiny.mps' --format lp");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("tiny.mps"));
    CHECK_FALSE(run.mentions("Status: Optimal"));
}

TEST_CASE("CLI: a valid MPS file describing an empty model still solves", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/empty_model.mps'");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
}

TEST_CASE("CLI: a valid MPS instance is unaffected", "[cli][io]") {
    // tiny.mps is infeasible as written (x2 is binary and x2 + x3 = 7 with
    // x3 <= 5), which is exactly the point: the file parses, the solver runs,
    // and the CLI reports the solver's verdict with exit status 0. Format
    // dispatch must not turn that into a read error.
    const auto run = runSolver("'" + testDataDir() + "/tiny.mps' --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Infeasible"));
    CHECK_FALSE(run.mentions("Error:"));
}

TEST_CASE("CLI: an MPS file's SOS sets reach the solver", "[cli][io]") {
    // Issue #254. The columns are continuous, so the CLI took the LP path and
    // reported 7 even once the reader kept the sets.
    const auto run = runSolver("'" + testDataDir() + "/mps_sos.mps' --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions("Objective: 4.0000000000e+00"));
}

TEST_CASE("CLI: SOS2 adjacent intervals still enforce SOS1 and SOS2", "[cli][io]") {
    const auto run =
        runSolver("'" + testDataDir() + "/mps_sos.mps' --quiet --sos2-adjacent-intervals");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions("Objective: 4.0000000000e+00"));
}

TEST_CASE("CLI: native SOS2 branching still enforces SOS1", "[cli][io]") {
    const auto run =
        runSolver("'" + testDataDir() + "/mps_sos.mps' --quiet --sos2-native-branching");
    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions("Objective: 4.0000000000e+00"));
}

TEST_CASE("CLI: native SOS2 propagation is opt-in", "[cli][io]") {
    const auto run =
        runSolver("'" + testDataDir() + "/mps_sos.mps' --sos2-native-branching --sos2-propagation");
    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Root SOS2 propagation:"));
    CHECK(run.mentions("Objective: 4.0000000000e+00"));
}

TEST_CASE("CLI: an MPS file's indicator constraints reach the solver", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/mps_indicators.mps' --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Optimal"));
    CHECK(run.mentions("Objective: 1.7000000000e+01"));
}

TEST_CASE("CLI: --relax-integrality drops SOS and indicator constraints", "[cli][io]") {
    // The LP relaxation keeps neither: 5 + 2 for the sets, 10 + 10 + 5 for
    // the indicators.
    const auto sos = runSolver("'" + testDataDir() + "/mps_sos.mps' --relax-integrality --quiet");
    CHECK(sos.exit_code == 0);
    CHECK(sos.mentions("Objective: 7.0000000000e+00"));
    const auto ind =
        runSolver("'" + testDataDir() + "/mps_indicators.mps' --relax-integrality --quiet");
    CHECK(ind.exit_code == 0);
    CHECK(ind.mentions("Objective: 2.5000000000e+01"));
}

TEST_CASE("CLI: an MPS file's OBJNAME picks the objective", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/mps_objname.mps' --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Objective: -4.0000000000e+00"));
}

TEST_CASE("CLI: an MPS section the reader cannot read is refused by name", "[cli][io]") {
    for (const auto& [file, section] :
         std::vector<std::pair<std::string, std::string>>{{"mps_quadobj.mps", "QUADOBJ"},
                                                          {"mps_qmatrix.mps", "QMATRIX"},
                                                          {"mps_qcmatrix.mps", "QCMATRIX"},
                                                          {"mps_unknown_section.mps", "FROBNICATE"},
                                                          {"mps_sos_marker.mps", "SOSORG"}}) {
        INFO(file);
        const auto run = runSolver("'" + testDataDir() + "/" + file + "' --quiet");
        CHECK(run.exit_code != 0);
        CHECK(run.mentions(section));
        CHECK_FALSE(run.mentions("Status:"));
    }
}

TEST_CASE("CLI: an LP that ends without an optimum reports no objective", "[cli]") {
    // Issue #206: time-limited LP runs printed the dual simplex's working
    // objective (1.4e14 on greenbeb) as though it were a result. Every
    // non-optimal exit shares the one reporting path; infeasibility reaches it
    // deterministically, where a time limit would not.
    const auto run = runSolver("'" + testDataDir() + "/infeasible_lp.lp' --dual --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Infeasible"));
    CHECK(run.mentions("Objective: none"));
}

TEST_CASE("CLI: --time-limit reaches the barrier", "[cli][barrier]") {
    // Issue #275: the barrier ran past --time-limit. A limit of 0 has passed
    // before the first factorization, so the status is deterministic. No
    // presolve: it would solve this model before the barrier ran.
    const auto run = runSolver("'" + testDataDir() +
                               "/lp_format.lp' --barrier --no-gpu --no-presolve --time-limit 0");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Time limit"));
    CHECK(run.mentions("Objective: none"));
}

TEST_CASE("CLI: activity bound tightening is skipped for barrier LPs", "[cli][barrier]") {
    const std::string model = "'" + testDataDir() + "/presolve_activity_bounds.lp'";
    // Dual implied equations, a --dual default, would leave no column here.
    const auto dual = runSolver(model + " --dual --no-presolve-dual-implied-equations");
    const auto barrier = runSolver(model + " --barrier --no-gpu");

    for (const auto* run : {&dual, &barrier}) {
        INFO(run->output);
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Presolve: 1 vars removed"));
        CHECK(run->mentions("Status: Optimal"));
        CHECK(run->mentions("Objective: -1.6000000000e+01"));
    }
    CHECK(dual.mentions("activity_bound_tightening="));
    CHECK_FALSE(barrier.mentions("activity_bound_tightening="));
}

TEST_CASE("CLI: an LP whose postsolved point misses a row is solved again", "[cli]") {
    // Issue #257: the LP path postsolved and printed Optimal unchecked. The
    // model's postsolve rebuilds x2 through a 1e6 coefficient from an x1 a
    // few ulps past its exact bound, so a row misses by 1e-5 (the data file
    // says how). It must be caught and the model solved again without
    // presolve, on every LP backend.
    for (const char* backend : {"--dual", "--barrier", "--pdlp"}) {
        INFO(backend);
        const auto run = runSolver("'" + testDataDir() + "/presolve_misses_row_lp.lp' " + backend +
                                   " --no-gpu --quiet");

        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Postsolved point misses the model as loaded"));
        CHECK(run.mentions("Status: Optimal"));
        const auto at = run.output.find("Objective: ");
        REQUIRE(at != std::string::npos);
        const double objective = std::stod(run.output.substr(at + 11));
        CHECK(std::abs(objective + 9999.9999993) <= 1e-6 * 1e4);
    }
}

TEST_CASE("CLI: the #673 LPs are checked as MipSolver and Python check them", "[cli]") {
    // The infeasible LP the MipSolver and Python tests take (#673), which
    // presolve calls feasible since #668's doubleton pivot, with a point the
    // check rejects. Their other model, a postsolved point that misses a row
    // of activity 1e10 by about 1e-5, is the previous test's.
    const auto seed =
        runSolver("'" + testDataDir() + "/presolve_infeasible_seed_lp.lp' --dual --quiet");
    CHECK(seed.exit_code == 0);
    CHECK(seed.mentions("Status: Infeasible"));
    CHECK_FALSE(seed.mentions("Status: Optimal"));
}

namespace {

/// What --write-solution wrote: its header lines and the point, by name.
struct SolutionFile {
    std::string status;
    std::string objective;
    std::vector<std::pair<std::string, double>> columns;
    std::string output;  ///< What the run printed.
};

/// Solve `model` with `args` and --write-solution, and read the file back.
SolutionFile solveToFile(const std::string& model, const std::string& args) {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_solution_" + std::to_string(::getpid()) + ".sol"))
                                 .string();
    std::filesystem::remove(path);
    const auto run = runSolver("'" + model + "' " + args + " --write-solution '" + path + "'");
    INFO(run.output);
    REQUIRE(run.exit_code == 0);
    SolutionFile file;
    file.output = run.output;
    std::ifstream in(path);
    REQUIRE(in.good());
    std::string label;
    int count = -1;
    in >> label >> file.status;
    CHECK(label == "Status:");
    // "Iteration limit", "Time limit", ... are two words.
    if (file.status == "Iteration" || file.status == "Time" || file.status == "Node" ||
        file.status == "Gap") {
        std::string rest;
        in >> rest;
        file.status += " " + rest;
    }
    in >> label >> file.objective;
    CHECK(label == "Objective:");
    in >> label >> count;
    CHECK(label == "Columns:");
    std::string name;
    std::string value;
    while (in >> name >> value) {
        file.columns.emplace_back(name, std::stod(value));
    }
    CHECK(static_cast<int>(file.columns.size()) == count);
    in.close();
    std::filesystem::remove(path);
    return file;
}

/// The point of `file` in `model`'s column order, by name.
std::vector<double> pointOf(const SolutionFile& file, const mipx::LpProblem& model) {
    REQUIRE(file.columns.size() == static_cast<std::size_t>(model.num_cols));
    std::vector<double> x;
    for (mipx::Index j = 0; j < model.num_cols; ++j) {
        const auto& [name, value] = file.columns[static_cast<std::size_t>(j)];
        CHECK(name == model.col_names[static_cast<std::size_t>(j)]);
        x.push_back(value);
    }
    return x;
}

double objectiveOf(const mipx::LpProblem& model, const std::vector<double>& x) {
    double obj = model.obj_offset;
    for (mipx::Index j = 0; j < model.num_cols; ++j) {
        obj += model.obj[j] * x[static_cast<std::size_t>(j)];
    }
    return obj;
}

}  // namespace

TEST_CASE("CLI: --write-solution writes the LP's point in the model as loaded", "[cli]") {
    // Issue #672: the sweep drivers judge an Optimal on an infeasible LP by
    // the returned point's miss of the model as loaded, so the file must hold
    // that point: postsolved when presolve reduced the LP, the re-solve's
    // when the postsolved point missed (#257's model), the solve's own with
    // presolve off.
    struct Case {
        const char* file;
        const char* args;
        double tol;        ///< The largest miss the point may have.
        const char* path;  ///< What the run must print to show its path.
    };
    for (const Case& c :
         {Case{"presolve_activity_bounds.lp", "--dual --no-presolve-dual-implied-equations", 1e-9,
               "Presolve: 1 vars removed"},
          Case{"presolve_activity_bounds.lp", "--dual", 1e-9, "Presolve: 4 vars removed"},
          Case{"presolve_activity_bounds.lp", "--dual --no-presolve", 1e-9, "Status: Optimal"},
          Case{"presolve_misses_row_lp.lp", "--dual", 1e-6,
               "Postsolved point misses the model as loaded"},
          Case{"lp_format.lp", "--barrier --no-gpu", 1e-6, "Status: Optimal"}}) {
        INFO(c.file << " " << c.args);
        const std::string model = testDataDir() + "/" + c.file;
        const auto file = solveToFile(model, c.args);
        const auto lp = mipx::readModel(model);
        CHECK(file.output.find(c.path) != std::string::npos);
        CHECK(file.status == "Optimal");
        const auto x = pointOf(file, lp);
        CHECK(mipx::pointViolation(lp, x) <= c.tol);
        // The file's objective is the summary's, and the point's.
        const double obj = std::stod(file.objective);
        CHECK(std::abs(obj - objectiveOf(lp, x)) <= 1e-9 * std::max(1.0, std::abs(obj)));
    }
}

TEST_CASE("CLI: PDLP's written point holds the rows of the model as loaded", "[cli][pdlp]") {
    // Issue #813: the model's row sides are all 0, and presolve moves a fixed
    // column of 1e6 into them. PDLP's tolerance is relative to the sides, so
    // on the presolved LP's it accepted a point that missed the loaded rows by
    // 3.5e-4 in the L2 norm, as it did on Netlib's tuff (3.0e-3). With sides
    // of 0 the tolerance is absolute.
    const std::string model = testDataDir() + "/pdlp_zero_sides.lp";
    const auto lp = mipx::readModel(model);
    for (const auto& [flag, norm] : {std::pair{"l2", mipx::PdlpOptimalityNorm::L2},
                                     std::pair{"linf", mipx::PdlpOptimalityNorm::LInf}}) {
        INFO(flag);
        REQUIRE(mipx::pdlpBoundNorm(lp, norm) == 0.0);
        const auto file =
            solveToFile(model, std::string("--pdlp --no-gpu --pdlp-opt-norm ") + flag);
        CHECK(file.output.find("Presolve: 1 vars removed") != std::string::npos);
        CHECK(file.status == "Optimal");
        const auto x = pointOf(file, lp);
        const double tol = mipx::PdlpOptions{}.primal_tol;
        CHECK(mipx::pdlpRowResidual(lp, x, norm) <= tol);
        CHECK(mipx::pointViolation(lp, x) <= tol);
        // PDLP's gap and dual residual tolerances allow about 900 here.
        CHECK(std::abs(std::stod(file.objective) - 3.08e6) <= 1e-3 * 3.08e6);
    }
}

TEST_CASE("CLI: PDLP's point holds rows that folding or presolve merged", "[cli][pdlp]") {
    // Issue #813: a row that stands for k of the model's counts once in the L2
    // norm of the LP that PDLP solves and k times in the model's. Copies of
    // pdlp_zero_sides.lp fold to one, and presolve keeps one of a demand row's
    // repeats. The totals are so large that rounding can keep PDLP's polishing
    // from its tolerance. On the machine this was written on the points read
    // back miss by 6.3e-5, 6.8e-5 and 1.0e-4, over the tolerance of 5e-5, and
    // the model is solved again. Another iteration path may not miss, so what
    // is tested is the point and not the second solve.
    struct Case {
        int copies;
        int repeats;
        const char* total;
        const char* args;
        const char* merged;
    };
    const std::vector<Case> cases = {
        {4, 1, "100000000", " --lp-folding --no-presolve", "Folding: 9 rows"},
        {4, 1, "30000000", " --lp-folding", "Folding: 9 rows"},
        {1, 16, "30000000", "", "75 rows removed"},
    };
    const int cost[4][5] = {{3, 7, 5, 9, 4}, {6, 2, 8, 5, 7}, {8, 6, 3, 4, 9}, {5, 8, 6, 7, 2}};
    const char* const supply[4] = {"0.31", "0.27", "0.24", "0.18"};
    const char* const demand[5] = {"0.12", "0.21", "0.16", "0.28", "0.18"};
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_pdlp_lift_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    for (const Case& k : cases) {
        INFO(k.copies << " copies, " << k.repeats << " repeats, " << k.total << k.args);
        std::ostringstream obj;
        std::ostringstream rows;
        std::ostringstream bounds;
        for (int c = 0; c < k.copies; ++c) {
            const auto x = [c](int i, int j) {
                return " + x" + std::to_string(i) + std::to_string(j) + "_" + std::to_string(c);
            };
            for (int i = 0; i < 4; ++i) {
                rows << " s" << i << "_" << c << ":";
                for (int j = 0; j < 5; ++j) {
                    obj << " + " << cost[i][j] << x(i, j).substr(2);
                    rows << x(i, j);
                }
                rows << " - " << supply[i] << " t" << c << " <= 0\n";
            }
            for (int d = 0; d < 5 * k.repeats; ++d) {
                const int j = d / k.repeats;
                rows << " d" << d << "_" << c << ":";
                for (int i = 0; i < 4; ++i) {
                    rows << x(i, j);
                }
                rows << " - " << demand[j] << " t" << c << " = 0\n";
            }
            bounds << " t" << c << " = " << k.total << "\n";
        }
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << "min\n obj:" << obj.str() << "\nst\n"
                << rows.str() << "bounds\n"
                << bounds.str() << "end\n";
        }
        const auto lp = mipx::readModel(path);
        REQUIRE(lp.num_rows == k.copies * (4 + 5 * k.repeats));
        const auto file = solveToFile(path, std::string("--pdlp --no-gpu --quiet") + k.args);
        CHECK(file.output.find(k.merged) != std::string::npos);
        CHECK(file.status == "Optimal");
        const auto x = pointOf(file, lp);
        // PDLP tests its scaled point; unscaling rounds each term to 1e-8.
        CHECK(mipx::pdlpRowResidual(lp, x, mipx::PdlpOptimalityNorm::L2) <=
              mipx::PdlpOptions{}.primal_tol * (1.0 + 1e-2));
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --write-solution writes no point without one", "[cli]") {
    for (const char* file : {"infeasible_lp.lp", "infeasible_mip.lp"}) {
        INFO(file);
        const auto sol = solveToFile(testDataDir() + "/" + file, "--quiet");
        CHECK(sol.status == "Infeasible");
        CHECK(sol.objective == "none");
        CHECK(sol.columns.empty());
    }
    // A limit before any optimum: the barrier has no point to give.
    const auto limit = solveToFile(testDataDir() + "/lp_format.lp",
                                   "--barrier --no-gpu --no-presolve --time-limit 0 --quiet");
    CHECK(limit.status == "Time limit");
    CHECK(limit.objective == "none");
    CHECK(limit.columns.empty());
}

TEST_CASE("CLI: --write-solution writes the MIP's incumbent", "[cli]") {
    const std::string model = testDataDir() + "/tiny.lp";
    const auto file = solveToFile(model, "--threads 1 --quiet");
    const auto lp = mipx::readModel(model);
    CHECK(file.status == "Optimal");
    const auto x = pointOf(file, lp);
    CHECK(mipx::pointViolation(lp, x) <= 1e-6);
    CHECK(std::abs(std::stod(file.objective) - objectiveOf(lp, x)) <= 1e-9);
}

TEST_CASE("CLI: --write-solution to a path it cannot write fails the run", "[cli]") {
    // Before the solve, on the LP and the MIP path alike.
    for (const char* file : {"lp_format.lp", "tiny.lp"}) {
        INFO(file);
        const auto run = runSolver("'" + testDataDir() + "/" + file +
                                   "' --quiet --write-solution '/nonexistent-dir/x.sol'");
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("cannot write the solution"));
        CHECK_FALSE(run.mentions("Status:"));
    }
}

TEST_CASE("CLI: --write-solution empties the file before the solve", "[cli]") {
    // A run that stops before writing (here, an unreadable model) must not
    // leave an earlier run's point to be read as its own.
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_stale_" + std::to_string(::getpid()) + ".sol"))
                                 .string();
    {
        std::ofstream out(path, std::ios::trunc);
        out << "Status: Optimal\nObjective: 1\nColumns: 1\nx 1\n";
    }
    const auto run =
        runSolver("'" + testDataDir() + "/malformed.mps' --write-solution '" + path + "'");
    CHECK(run.exit_code != 0);
    CHECK(std::filesystem::file_size(path) == 0);
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --write-solution refuses the model's own file", "[cli]") {
    // Emptying the file before the solve must not destroy the input, however
    // the path is spelled.
    const auto dir = std::filesystem::temp_directory_path();
    const std::string name = "mipx_cli_self_" + std::to_string(::getpid()) + ".lp";
    const auto model = dir / name;
    std::filesystem::copy_file(testDataDir() + "/lp_format.lp", model,
                               std::filesystem::copy_options::overwrite_existing);
    const auto size = std::filesystem::file_size(model);
    const auto run = runSolver("'" + model.string() + "' --quiet --write-solution '" +
                               (dir / "." / name).string() + "'");
    CHECK(run.exit_code != 0);
    CHECK(run.mentions("names the model file"));
    CHECK(std::filesystem::file_size(model) == size);
    std::filesystem::remove(model);
}

TEST_CASE("CLI: a MIP stopped before any incumbent reports no objective", "[cli]") {
    // Issue #224: MipResult::objective defaults to 0, and the MIP summary
    // printed it whether or not a solution existed. The model has no integer
    // point, so with presolve and cuts off one node cannot find or rule one out.
    const auto run = runSolver("'" + testDataDir() +
                               "/no_incumbent_mip.lp' --no-presolve --no-cuts --node-limit 1 "
                               "--threads 1 --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Node limit"));
    CHECK(run.mentions("Objective: none"));
    CHECK_FALSE(run.mentions("Objective: 0"));
}

TEST_CASE("CLI: the root feasibility-jump pass limit reaches the heuristic", "[cli][heuristics]") {
    const std::string base =
        "'" + testDataDir() + "/no_incumbent_mip.lp' --no-presolve --no-cuts --node-limit 1 ";
    const auto by_default = runSolver(base);
    const auto one = runSolver(base + "--root-feasjump-restarts 1");
    const auto disabled = runSolver(base + "--root-feasjump-restarts 0");

    for (const auto* run : {&by_default, &one, &disabled}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: none"));
    }
    CHECK(by_default.mentions("feasjump=1/0"));
    CHECK(one.mentions("feasjump=1/0"));
    CHECK(disabled.mentions("feasjump=0/0"));
    CHECK(by_default.mentions("feasjump_passes=4"));
    CHECK(one.mentions("feasjump_passes=1"));
    CHECK(disabled.mentions("feasjump_passes=0"));

    for (const char* invalid : {"-1", "5", "1x", "99999999999999999999"}) {
        INFO(invalid);
        const auto run = runSolver(base + "--root-feasjump-restarts " + invalid);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("--root-feasjump-restarts requires an integer from 0 to 4"));
    }
}

TEST_CASE("CLI: the root LP rounding limit reaches the heuristic", "[cli][heuristics]") {
    const std::string base =
        "'" + testDataDir() + "/no_incumbent_mip.lp' --no-presolve --no-cuts --node-limit 1 ";
    CHECK(runSolver(base).mentions("lpround=1/0"));
    CHECK(runSolver(base + "--root-lp-rounding-iterations 0").mentions("lpround=0/0"));
    for (const char* invalid : {"-1", "1x", "99999999999999999999"}) {
        INFO(invalid);
        const auto run = runSolver(base + "--root-lp-rounding-iterations " + invalid);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("--root-lp-rounding-iterations requires a non-negative integer"));
    }
}

TEST_CASE("CLI: the root rounds from the points before and after the cuts", "[cli][heuristics]") {
    // #759: the cuts move this model's root point and leave it fractional.
    const std::string base =
        "'" + testDataDir() + "/root_cuts_mip.lp' --no-presolve --node-limit 1 ";
    const auto with_cuts = runSolver(base);
    CHECK(with_cuts.mentions("zir=2/"));
    CHECK(with_cuts.mentions("lpround=2/"));
    const auto without = runSolver(base + "--no-cuts");
    CHECK(without.mentions("zir=1/"));
    CHECK(without.mentions("lpround=1/"));
}

TEST_CASE("CLI: --log-incumbents logs each improvement once", "[cli][mip]") {
    // #902: a maximization, so the values logged are in the model's own sense.
    const std::string base = "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 ";
    CHECK_FALSE(runSolver(base + "--verbose").mentions("Incumbent: "));
    for (const char* presolve : {"", "--no-presolve "}) {
        INFO(presolve);
        const auto run = runSolver(base + "--verbose --log-incumbents " + presolve);
        CHECK(run.exit_code == 0);
        double last = -std::numeric_limits<double>::infinity();
        const std::string key = "\nIncumbent: ";
        for (auto at = run.output.find(key); at != std::string::npos;
             at = run.output.find(key, at + 1)) {
            const double value = std::stod(run.output.substr(at + key.size()));
            CHECK(value > last);
            last = value;
        }
        CHECK(std::abs(last - 258.0) <= 1e-4);
        CHECK(run.hasMipObjective(258.0));
    }
}

TEST_CASE("CLI: --pre-root-fj-objective-work keeps the jump going", "[cli][heuristics]") {
    // #941: the model has an objective, so the search works on after its first point.
    const std::string base =
        "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 --verbose --no-presolve ";
    const auto work = [&](const std::string& option) {
        const auto run = runSolver(base + option);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        const std::string key = "Pre-root feasibility jump: work=";
        const auto found = run.output.find(key);
        REQUIRE(found != std::string::npos);
        return std::stoull(run.output.substr(found + key.size()));
    };
    const auto first_point = work("--pre-root-fj-objective-work 0");
    const auto some = work("--pre-root-fj-objective-work 16");
    CHECK(some > first_point);
    const auto most = work("--pre-root-fj-objective-work 256");
    CHECK(most > some);
    CHECK(work("") == most);  // On by default (#965).
    for (const char* bad : {"off", "-1", "3x"}) {
        CAPTURE(bad);
        const auto refused = runSolver(base + "--pre-root-fj-objective-work " + bad);
        CHECK(refused.exit_code == 1);
        CHECK(refused.mentions("--pre-root-fj-objective-work requires a non-negative integer"));
    }
}

TEST_CASE("CLI: --loaded-fj jumps before presolve and logs its point", "[cli][heuristics]") {
    const std::string base =
        "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 --verbose --log-incumbents ";
    const std::string line = "Pre-root feasibility jump (loaded model): ";
    CHECK_FALSE(runSolver(base).mentions(line));
    CHECK_FALSE(runSolver(base + "--loaded-fj --no-loaded-fj").mentions(line));
    CHECK_FALSE(runSolver(base + "--loaded-fj --no-presolve").mentions(line));
    const auto run = runSolver(base + "--loaded-fj");
    CHECK(run.exit_code == 0);
    CHECK(run.mentions(line));
    CHECK(run.mentions("(loaded_feasibility_jump)"));
    CHECK(run.hasMipObjective(258.0));
    // The jump on the presolved model starts from that point.
    CHECK(run.mentions(" start=loaded"));
    CHECK_FALSE(runSolver(base).mentions(" start=loaded"));

    // Presolve uses its objective, and a caller's cutoff it misses drops it.
    const std::string tiny = "'" + testDataDir() + "/tiny.lp' --threads 1 --verbose ";
    CHECK_FALSE(runSolver(tiny).mentions(" objective_cutoff="));
    CHECK(runSolver(tiny + "--loaded-fj").mentions(" objective_cutoff="));
    const auto missed = runSolver(tiny + "--loaded-fj --objective-cutoff 10");
    CHECK(missed.mentions("stop=cutoff objective="));
    CHECK_FALSE(missed.mentions(" objective_cutoff="));
}

TEST_CASE("CLI: an infeasible MIP reports no objective", "[cli]") {
    const auto run = runSolver("'" + testDataDir() + "/infeasible_mip.lp' --quiet");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Status: Infeasible"));
    CHECK(run.mentions("Objective: none"));
    CHECK_FALSE(run.mentions("Objective: 0"));
}

TEST_CASE("CLI: --objective-cutoff keeps only better points", "[cli][mip]") {
    // The optimum is -10, a minimum.
    const std::string model = "'" + testDataDir() + "/knapsack4_bv.mps' --threads 1 --gap-tol 0 ";
    const auto plain = runSolver(model);
    CHECK(plain.mentions("Status: Optimal"));
    CHECK_FALSE(plain.mentions("Objective cutoff"));

    const auto worse = runSolver(model + "--verbose --objective-cutoff -9");
    CHECK(worse.exit_code == 0);
    CHECK(worse.mentions("Objective cutoff: -9"));
    CHECK(worse.mentions("Status: Optimal"));

    const auto at = runSolver(model + "--objective-cutoff -10");
    CHECK(at.exit_code == 0);
    CHECK(at.mentions("Status: Infeasible"));
    CHECK(at.mentions("Objective: none"));
}

TEST_CASE("CLI: --objective-cutoff refuses what it cannot use", "[cli][mip]") {
    for (const char* invalid : {"abc", "1x", "nan", "inf"}) {
        INFO(invalid);
        const auto run =
            runSolver("'" + testDataDir() + "/no_incumbent_mip.lp' --objective-cutoff " +
                      std::string(invalid));
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("Invalid --objective-cutoff value"));
    }
    const auto lp = runSolver("'" + testDataDir() + "/lp_format.lp' --objective-cutoff 1");
    CHECK(lp.exit_code != 0);
    CHECK(lp.mentions("--objective-cutoff needs a MIP"));
}

TEST_CASE("CLI: --format lp forces the LP reader", "[cli][io]") {
    // The override has to work in both directions, not just as a rejection.
    const auto run = runSolver("'" + testDataDir() + "/lp_format.lp' --format lp");

    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Objective: 3.0000000000e+00"));
}

TEST_CASE("CLI: --format rejects an unknown value", "[cli][io]") {
    const auto run = runSolver("'" + testDataDir() + "/tiny.mps' --format xyz");

    CHECK(run.exit_code != 0);
    CHECK(run.mentions("Invalid --format value"));
}

// Issue #197: probing, presolve probing, the clique table and plunging were
// unreachable from the command line. cli_features.mps is built so that each
// one fires: a 3-clique of BV columns, an implication chain (x4 <= x5,
// x4 <= x6, x5 + x6 <= 1) that only probing fixes, and a knapsack that
// branches once cuts are off. Three MIP defaults get in the way of the probing
// and clique table runs, which switch them off (runFeaturesForProbing):
// enumeration (#733) fixes x4 too and shrinks the clique, the aggregator
// (#747) substitutes two of the columns, and presolve probing (#874) fixes x4.
namespace {

CliRun runFeatures(const std::string& flags) {
    return runSolver("'" + testDataDir() + "/cli_features.mps' --threads 1 " + flags);
}

CliRun runFeaturesForProbing(const std::string& flags) {
    return runFeatures("--no-presolve-enumeration --no-presolve-aggregator --no-presolve-probing " +
                       flags);
}

}  // namespace

namespace {

/// An option as `--help` lists it.
struct HelpOption {
    std::vector<std::string> names;   ///< Every spelling, "[no-]" written out as two.
    std::vector<std::string> values;  ///< The placeholders of the values it takes.
    std::string text;                 ///< Description and default, on one line.
};

/// The options in the text of `--help`: an entry starts two columns in, and its text
/// follows after two spaces or more, or on the next lines, further in.
std::vector<HelpOption> parseHelp(const std::string& help) {
    std::vector<HelpOption> options;
    std::istringstream lines(help);
    for (std::string line; std::getline(lines, line);) {
        if (line.starts_with("  -")) {
            const auto gap = line.find("  ", 2);
            std::istringstream left(line.substr(2, gap == std::string::npos ? gap : gap - 2));
            HelpOption option;
            for (std::string word; left >> word;) {
                if (!word.starts_with('-')) {
                    option.values.push_back(word);
                    continue;
                }
                if (word.ends_with(',')) {
                    word.pop_back();
                }
                const auto no = word.find("[no-]");
                if (no == std::string::npos) {
                    option.names.push_back(word);
                } else {
                    option.names.push_back(word.substr(0, no) + word.substr(no + 5));
                    option.names.push_back(word.substr(0, no) + "no-" + word.substr(no + 5));
                }
            }
            options.push_back(option);
            line = gap == std::string::npos ? "" : line.substr(gap);
        } else if (!line.starts_with("   ")) {
            continue;
        }
        if (const auto at = line.find_first_not_of(' '); at != std::string::npos) {
            REQUIRE_FALSE(options.empty());
            std::string& text = options.back().text;
            text += (text.empty() ? "" : " ") + line.substr(at);
        }
    }
    return options;
}

}  // namespace

TEST_CASE("CLI: --help and --version answer anywhere on the line", "[cli]") {
    const auto help = runSolver("--help");
    CHECK(help.exit_code == 0);
    CHECK(help.output.starts_with("Usage: mipx-solve"));
    for (const char* args : {"-h", "no_such_model.mps --threads --help"}) {
        INFO(args);
        const auto run = runSolver(args);
        CHECK(run.exit_code == 0);
        CHECK(run.output == help.output);
    }

    // The version is CMake's, and pyproject.toml holds the Python package's.
    std::ifstream pyproject(testDataDir() + "/../../pyproject.toml");
    REQUIRE(pyproject.is_open());
    const std::regex version_line("version = \"([0-9.]+)\"");
    std::smatch version;
    std::string line;
    while (std::getline(pyproject, line) && !std::regex_match(line, version, version_line)) {
    }
    REQUIRE(version.size() == 2);
    const auto run = runSolver("no_such_model.mps --version");
    CHECK(run.exit_code == 0);
    CHECK(run.output == "mipx-solve " + version[1].str() + "\n");
}

// The parser refuses what the help does not list, so an option cannot work
// without being documented; this is the reverse, and that the refusal is there.
TEST_CASE("CLI: the parser accepts every option --help lists, and no other", "[cli]") {
    const auto options = parseHelp(runSolver("--help").output);
    CHECK(options.size() > 200);

    // The parser runs before the reader, so a missing model keeps each run short.
    const std::string model = "/no_such_dir/no_such_model.mps ";
    const auto missing_model = runSolver(model);
    CHECK(missing_model.exit_code == 1);
    REQUIRE_FALSE(missing_model.output.empty());
    for (const auto& option : options) {
        for (const auto& name : option.names) {
            INFO(name);
            CHECK_FALSE(option.text.empty());
            if (option.values.empty()) {
                if (name == "--help" || name == "-h" || name == "--version") {
                    continue;
                }
                // Alone on the line, so a flag the parser takes a value for cannot pass.
                const auto run = runSolver(model + name);
                CHECK(run.exit_code == 1);
                CHECK(run.mentions(missing_model.output));
                continue;
            }
            // A bad value is an answer too: the option is known.
            std::string args = model + name;
            for (const auto& value : option.values) {
                args += value == "FILE" ? " /dev/null" : " 1";
            }
            const auto run = runSolver(args);
            CHECK(run.exit_code != 0);
            CHECK_FALSE(run.mentions("Unknown argument"));
            CHECK_FALSE(run.mentions("needs a value"));
            CHECK_FALSE(run.mentions("needs two values"));

            const auto bare = runSolver(model + name);
            CHECK(bare.exit_code == 1);
            CHECK(bare.mentions("Error: " + name + " needs "));
        }
    }

    const auto unknown = runSolver(model + "--no-such-option");
    CHECK(unknown.exit_code == 1);
    CHECK(unknown.mentions("Unknown argument: --no-such-option\n"));
}

TEST_CASE("CLI: pre-LP propagation is opt-in", "[cli]") {
    // With its objective phase the jump finds the optimum, and no node is left to propagate.
    const std::string flags = "--no-cuts --no-presolve --pre-root-fj-objective-work 0";
    const auto off = runFeatures(flags);
    const auto on = runFeatures(flags + " --pre-lp-propagation");
    const auto toggled = runFeatures(flags + " --pre-lp-propagation --no-pre-lp-propagation");

    for (const auto* result : {&off, &on, &toggled}) {
        CHECK(result->exit_code == 0);
        CHECK(result->mentions("Objective: -2.2000000000e+01"));
    }
    CHECK(on.mentions("Pre-LP propagation: calls="));
    CHECK(on.mentions("pre_lp_propagation=on"));
    CHECK_FALSE(off.mentions("Pre-LP propagation:"));
    CHECK_FALSE(toggled.mentions("Pre-LP propagation:"));
}

TEST_CASE("CLI: --probing reaches the solver", "[cli]") {
    const auto off = runFeaturesForProbing("");
    const auto on = runFeaturesForProbing("--probing");
    const auto toggled = runFeaturesForProbing("--probing --no-probing");

    CHECK(on.exit_code == 0);
    CHECK(on.mentions("Probing: "));
    CHECK(on.mentions("1 fixings"));
    CHECK_FALSE(off.mentions("Probing: "));
    CHECK_FALSE(toggled.mentions("Probing: "));
    // The budget knobs are passed through: one round is all it gets, and one
    // probe per round probes far fewer variables than the default budget.
    CHECK(runFeaturesForProbing("--probing --probing-rounds 1").mentions(" 1 rounds"));
    CHECK(on.mentions("Probing: 21 vars probed"));
    CHECK(runFeaturesForProbing("--probing --probing-probes 1").mentions("Probing: 1 vars probed"));
    // The work limit is checked between probes, so a limit of 1 allows one.
    CHECK_FALSE(on.mentions("(limit)"));
    const auto limited = runFeaturesForProbing("--probing --probing-work 1");
    CHECK(limited.mentions("Probing: 1 vars probed"));
    CHECK(limited.mentions("(limit)"));
    CHECK_FALSE(on.mentions(" 0 implications"));
    CHECK(runFeaturesForProbing("--probing --no-probing-implications").mentions(" 0 implications"));
}

TEST_CASE("CLI: --presolve-probing reaches presolve", "[cli]") {
    // On by default on a MIP since #874.
    CHECK(runFeatures("--no-presolve-enumeration --no-presolve-aggregator").mentions(" probing="));
    const auto off = runFeaturesForProbing("");
    const auto on = runFeaturesForProbing("--presolve-probing");
    const auto toggled = runFeaturesForProbing("--presolve-probing --no-presolve-probing");

    CHECK(on.exit_code == 0);
    // It fixes x4 (and its clique table deletes and lifts rows).
    CHECK(on.mentions(" probing="));
    CHECK(on.mentions("fixed_var=1 "));
    CHECK_FALSE(off.mentions("fixed_var="));
    CHECK_FALSE(toggled.mentions("fixed_var="));
    // Without probing nothing in presolve fixes x4, so no reduction is logged
    // (a rule that changed nothing is not printed).
    CHECK_FALSE(off.mentions("probing="));
    CHECK_FALSE(toggled.mentions("probing="));
    // No time for probing: nothing is fixed.
    CHECK_FALSE(
        runFeaturesForProbing("--presolve-probing --presolve-probing-time 0").mentions("probing="));
}

// Issue #574: the LP presolve rules, each with a --presolve-<rule> flag, and
// mipx-solve names the ones that differ from the defaults. Issue #609:
// dependent equations are on by default; #677: column-gap implied equations;
// #716: doubleton cancellation; #733: enumeration; #741: its clique
// merging. #737 moved forcing rows,
// dual fixing and coefficient tightening into the same table.
TEST_CASE("CLI: each opt-in presolve rule flag reaches the presolve options", "[cli]") {
    const std::string model = "'" + testDataDir() + "/presolve_aggregator.lp' --dual --threads 1 ";
    const auto off = runSolver(model);
    CHECK(off.exit_code == 0);
    CHECK_FALSE(off.mentions("Presolve opt-in rules:"));
    CHECK_FALSE(off.mentions("Presolve default rules off:"));
    for (const char* rule :
         {"forcing-rows", "dual-fixing", "dependent-equations", "implied-equations",
          "column-gap-implied-equations", "doubleton-cancellation", "enumeration",
          "enumeration-clique-merging", "aggregator", "aggregator-cancellation",
          "skip-bound-only-rounds", "dual-implied-equations"}) {
        INFO(rule);
        const std::string flag = std::string("--presolve-") + rule;
        const auto toggled = runSolver(model + "--no" + flag.substr(1));
        CHECK(toggled.exit_code == 0);
        CHECK(toggled.mentions(std::string("Presolve default rules off: ") + rule + "\n"));
        CHECK_FALSE(toggled.mentions("Presolve opt-in rules:"));
        const auto on = runSolver(model + "--no" + flag.substr(1) + " " + flag);
        CHECK(on.exit_code == 0);
        CHECK_FALSE(on.mentions("Presolve default rules off:"));
    }
    for (const char* rule :
         {"coeff-tightening", "free-col-substitution", "zero-cost-singletons", "dominated-columns",
          "proven-implied-equations", "parallel-cols", "doubleton-fill-in", "extended-dual-fixing",
          "single-equation-dual-fixing", "probing", "size-gate"}) {
        INFO(rule);
        const std::string flag = std::string("--presolve-") + rule;
        const auto on = runSolver(model + flag);
        CHECK(on.exit_code == 0);
        CHECK(on.mentions("Objective: -7.0000000000e+00"));
        CHECK(on.mentions(std::string("Presolve opt-in rules: ") + rule + "\n"));
        const auto toggled = runSolver(model + flag + " --no" + flag.substr(1));
        CHECK(toggled.exit_code == 0);
        CHECK_FALSE(toggled.mentions("Presolve opt-in rules:"));
    }
    // Two rules are named in table order, whatever the order of the flags.
    CHECK(runSolver(model + "--presolve-parallel-cols --presolve-coeff-tightening")
              .mentions("Presolve opt-in rules: coeff-tightening parallel-cols\n"));
    // No rule is named when presolve is off.
    CHECK_FALSE(runSolver(model + "--presolve-parallel-cols --no-presolve")
                    .mentions("Presolve opt-in rules:"));
}

// #846, #865: the aggregator is a default where the dual simplex or the CPU
// barrier solves the LP.
TEST_CASE("CLI: the aggregator is an LP default for --dual and --barrier", "[cli]") {
    const std::string model = "'" + testDataDir() + "/presolve_aggregator.lp' --threads 1 ";
    for (const char* method : {"", "--dual", "--barrier --no-gpu", "--barrier --barrier-hsd"}) {
        INFO(method);
        const auto run = runSolver(model + method);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("aggregator=1"));
        CHECK_FALSE(run.mentions("Presolve opt-in rules:"));
    }
    for (const char* flags :
         {"--pdlp", "--concurrent-root", "--dual --no-presolve-aggregator",
          "--dual --legacy-lp-defaults", "--barrier --no-gpu --no-presolve-aggregator",
          "--barrier --no-gpu --legacy-lp-defaults"}) {
        INFO(flags);
        const auto run = runSolver(model + flags);
        CHECK(run.exit_code == 0);
        CHECK_FALSE(run.mentions("aggregator="));
    }
    CHECK(runSolver(model + "--barrier").mentions("aggregator=1") == !mipx::barrierMayUseGpu({}));
    // The flag still turns it on for another method, as a rule that is not
    // its default.
    const auto pdlp = runSolver(model + "--pdlp --presolve-aggregator");
    CHECK(pdlp.mentions("aggregator=1"));
    CHECK(pdlp.mentions("Presolve opt-in rules: aggregator\n"));
    const auto help = runSolver("--help");
    CHECK(help.mentions(
        "Under --barrier on the CPU: dual-implied-equations off, skip-bound-only-rounds off.\n"));
    CHECK(
        help.mentions("Under --pdlp, --concurrent-root or a --barrier that may use the GPU: "
                      "aggregator off, dual-implied-equations off, aggregator-cancellation off, "
                      "skip-bound-only-rounds off.\n"));
}

TEST_CASE("CLI: a MIP does not report the LP-only default presolve rules", "[cli]") {
    // #609: dependent equations runs on LPs only, so on a MIP switching it
    // off changes nothing and is not reported.
    for (const char* flag : {"--no-presolve-dependent-equations", "--legacy-lp-defaults"}) {
        INFO(flag);
        const auto run = runFeatures(flag);
        CHECK(run.exit_code == 0);
        CHECK_FALSE(run.mentions("Presolve default rules off:"));
    }
    // Implied equations (#621) runs on MIPs too.
    CHECK(runFeatures("--no-presolve-implied-equations --no-presolve-dependent-equations")
              .mentions("Presolve default rules off: implied-equations\n"));
}

// #737: a MIP's presolve starts from PresolveOptions::mip(), where a rule can
// take another default than on an LP. The help names each such rule with its
// MIP default; on either problem type, only a flag that moves a rule from
// that type's default is reported, and the flags reach the MIP solver.
TEST_CASE("CLI: a MIP takes the MIP presolve rule defaults", "[cli]") {
    // "(default off, on for a MIP)": the rule, and its default on a MIP.
    std::vector<std::pair<std::string, bool>> differing;
    const std::string prefix = "--presolve-";
    for (const auto& option : parseHelp(runSolver("--help").output)) {
        const bool on = option.text.ends_with("(default off, on for a MIP)");
        if (option.names.front().starts_with(prefix) &&
            (on || option.text.ends_with("(default on, off for a MIP)"))) {
            differing.emplace_back(option.names.front().substr(prefix.size()), on);
        }
    }
    CHECK(differing.empty() ==
          (mipx::PresolveOptions::mip() == mipx::PresolveOptions::dualSimplex()));

    const auto mip_defaults = runFeatures("");
    CHECK(mip_defaults.exit_code == 0);
    CHECK_FALSE(mip_defaults.mentions("Presolve opt-in rules:"));
    CHECK_FALSE(mip_defaults.mentions("Presolve default rules off:"));
    const std::string lp = "'" + testDataDir() + "/presolve_aggregator.lp' --dual --threads 1 ";
    for (const auto& [rule, mip_on] : differing) {
        INFO(rule);
        const std::string on = "--presolve-" + rule;
        const std::string off = "--no-presolve-" + rule;
        const std::string opt_in = "Presolve opt-in rules: " + rule + "\n";
        const std::string turned_off = "Presolve default rules off: " + rule + "\n";
        // The flag naming the MIP default is no change on a MIP, and the
        // other one is; on an LP, the reverse.
        const auto mip_same = runFeatures(mip_on ? on : off);
        CHECK_FALSE(mip_same.mentions("Presolve opt-in rules:"));
        CHECK_FALSE(mip_same.mentions("Presolve default rules off:"));
        CHECK(runFeatures(mip_on ? off : on).mentions(mip_on ? turned_off : opt_in));
        CHECK(runSolver(lp + (mip_on ? on : off)).mentions(mip_on ? opt_in : turned_off));
        const auto lp_same = runSolver(lp + (mip_on ? off : on));
        CHECK_FALSE(lp_same.mentions("Presolve opt-in rules:"));
        CHECK_FALSE(lp_same.mentions("Presolve default rules off:"));
    }

    // The rules mipx-solve parsed apart before #737 still reach the MIP
    // solver, which names them in its settings line.
    const auto tightened = runFeatures("--presolve-coeff-tightening");
    CHECK(tightened.mentions("Presolve opt-in rules: coeff-tightening\n"));
    CHECK(tightened.mentions("presolve_coeff_tightening=on"));
    CHECK_FALSE(mip_defaults.mentions("presolve_coeff_tightening=on"));
    const auto plain = runFeatures("--no-presolve-forcing-rows --no-presolve-dual-fixing");
    CHECK(plain.mentions("Presolve default rules off: forcing-rows dual-fixing\n"));
    CHECK_FALSE(plain.mentions("presolve_forcing=on"));
    CHECK_FALSE(plain.mentions("presolve_dual_fixing=on"));
    CHECK(mip_defaults.mentions("presolve_forcing=on"));
    CHECK(mip_defaults.mentions("presolve_dual_fixing=on"));
}

TEST_CASE("CLI: --legacy-lp-defaults restores the old defaults under any flag", "[cli]") {
    // x is free, so the slack basis is dual infeasible: the box phase 1 of
    // the new defaults (#609) runs, and its line is printed.
    const std::string model =
        "'" + testDataDir() + "/presolve_aggregator.lp' --dual --threads 1 --no-presolve ";
    for (const char* flags :
         {"", "--legacy-lp-defaults --dual-box-phase1", "--dual-box-phase1 --legacy-lp-defaults"}) {
        INFO(flags);
        const auto run = runSolver(model + flags);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: -7.0000000000e+00"));
        CHECK(run.mentions("Box phase 1:"));
    }
    for (const char* flags : {"--legacy-lp-defaults", "--legacy-lp-defaults --dual-no-box-phase1",
                              "--dual-no-box-phase1"}) {
        INFO(flags);
        const auto run = runSolver(model + flags);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: -7.0000000000e+00"));
        CHECK_FALSE(run.mentions("Box phase 1:"));
    }
    // The presolve half, in either order.
    const std::string presolved =
        "'" + testDataDir() + "/presolve_aggregator.lp' --dual --threads 1 ";
    CHECK(runSolver(presolved + "--legacy-lp-defaults")
              .mentions("Presolve default rules off: aggregator dependent-equations "
                        "dual-implied-equations aggregator-cancellation "
                        "skip-bound-only-rounds\n"));
    for (const char* flags : {"--legacy-lp-defaults --presolve-dependent-equations",
                              "--presolve-dependent-equations --legacy-lp-defaults"}) {
        INFO(flags);
        CHECK(runSolver(presolved + flags)
                  .mentions("Presolve default rules off: aggregator dual-implied-equations "
                            "aggregator-cancellation skip-bound-only-rounds\n"));
    }
}

TEST_CASE("CLI: --presolve-aggregator reaches presolve", "[cli]") {
    const std::string model = "'" + testDataDir() + "/presolve_aggregator.lp' --dual --threads 1 ";
    const auto off = runSolver(model + "--no-presolve-aggregator");
    const auto on = runSolver(model + "--presolve-aggregator");
    for (const auto* run : {&off, &on}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: -7.0000000000e+00"));
    }
    // A rule that changed nothing is not printed.
    CHECK(on.mentions("aggregator=1"));
    CHECK_FALSE(off.mentions("aggregator="));
}

TEST_CASE("CLI: --presolve-aggregator-refusals reaches the MIP solver", "[cli]") {
    const auto plain = runFeatures("");
    const auto set = runFeatures("--presolve-aggregator-refusals 300");
    CHECK(set.exit_code == 0);
    CHECK(set.mentions("presolve_aggregator_refusals=300 "));
    CHECK_FALSE(plain.mentions("presolve_aggregator_refusals="));
    CHECK_FALSE(
        runFeatures("--presolve-aggregator-refusals 3").mentions("presolve_aggregator_refusals="));
    CHECK(runFeatures("--presolve-aggregator-refusals 0")
              .mentions("presolve_aggregator_refusals=1 "));
}

// The dual simplex keeps a zero-cost column's implied bounds with either of the
// two rules that stall it without them (#843), and only then: of the model's
// two implied upper bounds, presolve puts back the one with a cost.
TEST_CASE("CLI: the aggregator and doubleton fill-in keep zero-cost boxes for --dual", "[cli]") {
    const std::string model = "'" + testDataDir() + "/presolve_zero_cost_box.lp' --threads 1 ";
    const std::pair<const char*, int> cases[] = {
        {"--dual", 1},
        {"--dual --no-presolve-aggregator", 2},
        {"--dual --no-presolve-aggregator --presolve-doubleton-fill-in", 1},
        {"--dual --presolve-aggregator --legacy-lp-defaults", 2},
        {"--pdlp --presolve-aggregator", 2},
    };
    for (const auto& [flags, relaxed] : cases) {
        INFO(flags);
        const auto run = runSolver(model + flags);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("implied_bounds_relaxed=" + std::to_string(relaxed)));
    }
}

TEST_CASE("CLI: --clique-table reaches the solver", "[cli]") {
    // On by default (#182, #770); the last flag given wins.
    const auto by_default = runFeaturesForProbing("");
    const auto off = runFeaturesForProbing("--no-clique-table");
    const auto toggled = runFeaturesForProbing("--no-clique-table --clique-table");
    const auto capped = runFeaturesForProbing("--clique-max-binaries 10");

    for (const auto* run : {&by_default, &toggled}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Clique table: 11 binaries"));
        CHECK(run->mentions(" clique_table=on "));
    }
    CHECK(off.exit_code == 0);
    CHECK(off.mentions(" clique_table=off "));
    CHECK_FALSE(off.mentions("Clique table:"));
    CHECK(capped.mentions("Clique table: skipped, 11 binaries exceeds cap 10"));
}

TEST_CASE("CLI: --root-cut-removal warns that more threads ignore it", "[cli]") {
    // The solver removes root cuts with one thread only (#766, #770).
    const std::string warning =
        "Warning: --root-cut-removal applies to one thread only; "
        "ignored with --threads 2";
    const auto asked = runFeatures("--root-cut-removal --threads 2");
    CHECK(asked.exit_code == 0);
    // Without oneTBB two threads are one, and the option applies.
    CHECK(asked.mentions(warning) == (mipx::MipSolver::searchThreads(2) > 1));
    for (const char* flags :
         {"--root-cut-removal", "--threads 2", "--no-root-cut-removal --threads 2",
          "--root-cut-removal --no-root-cut-removal --threads 2"}) {
        INFO(flags);
        const auto run = runFeatures(flags);
        CHECK(run.exit_code == 0);
        CHECK_FALSE(run.mentions("Warning: --root-cut-removal"));
    }
}

#ifndef MIPX_HAS_TBB
TEST_CASE("CLI: more threads keep one thread's settings without oneTBB", "[cli]") {
    const auto run = runFeatures("--threads 4");
    CHECK(run.exit_code == 0);
    CHECK(run.mentions("Warning: the MIP search runs on one thread, not 4"));
    CHECK(run.mentions(" threads=1 search=default "));
}
#endif

TEST_CASE("CLI: a progress row counts every open node", "[cli][mip]") {
    // Rows written before a node's children were queued, or before the rest of
    // a batch was committed, read as a closed gap, and the bound fell back in
    // the next row (#887).
    //
    // A row comes once a work unit, so it takes a dense model, with nodes of
    // about a unit each, to write rows on neighbouring nodes of a small tree.
    const int threads = GENERATE(1, 2);
    constexpr int m = 80;
    constexpr int n = 160;
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_rows_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "min\n obj:";
        for (int j = 0; j < n; ++j) {
            out << " + " << 20 + (j * j * 5 + j) % 17 << " x" << j;
        }
        out << "\nst\n";
        for (int i = 0; i < m; ++i) {
            int total = 0;
            out << " r" << i << ":";
            for (int j = 0; j < n; ++j) {
                const int weight = 5 + (i * i * 7 + j * j * 3 + i * j * 11) % 41;
                out << " + " << weight << " x" << j;
                total += weight;
            }
            out << " >= " << total / 5 << "\n";
        }
        out << "binaries\n";
        for (int j = 0; j < n; ++j) {
            out << " x" << j << "\n";
        }
        out << "end\n";
    }
    const auto run = runSolver("'" + path + "' --threads " + std::to_string(threads) +
                               " --no-cuts --no-root-restart --no-cutoff-probing"
                               " --branch-score max --node-limit 20");
    std::filesystem::remove(path);
    INFO(run.output);
    REQUIRE(run.exit_code == 0);
    const auto header = run.output.find("BestSolution");
    REQUIRE(header != std::string::npos);
    std::istringstream table(run.output.substr(run.output.find('\n', header) + 1));
    int rows = 0;
    double last_bound = -std::numeric_limits<double>::infinity();
    std::string line;
    while (std::getline(table, line) && !line.starts_with("LP cutoff:")) {
        std::ranges::replace(line, '*', ' ');
        std::istringstream fields(line);
        int nodes = 0;
        int open = 0;
        std::string iters_per_node;
        std::string int_inf;
        double bound = 0.0;
        double solution = 0.0;
        if (!(fields >> nodes >> open >> iters_per_node >> int_inf >> bound >> solution)) {
            continue;
        }
        ++rows;
        CHECK(bound >= last_bound);
        CHECK(bound <= solution);
        CHECK((open > 0 || bound == solution));
        last_bound = bound;
    }
    CHECK(rows >= 2);
}

TEST_CASE("CLI: --root-lp-work-cap reaches the root LP", "[cli][mip]") {
    const std::string base = "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 --verbose ";
    CHECK(runSolver(base).mentions(" of 10000000000 after "));  // the default
    CHECK_FALSE(runSolver(base + "--root-lp-work-cap 0").mentions("Root LP work: "));
    // LP options the user gives hold for the whole root.
    CHECK_FALSE(runSolver(base + "--legacy-lp-defaults").mentions("Root LP work: "));
    const auto below = runSolver(base + "--root-lp-work-cap 1000000000000");
    CHECK(below.mentions("Root LP work: "));
    CHECK(below.mentions(" of 1000000000000 after "));
    CHECK_FALSE(below.mentions("Root LP at its work cap"));
    const auto at = runSolver(base + "--root-lp-work-cap 1");
    CHECK(at.mentions("Root LP at its work cap"));
    CHECK(at.mentions("2.5800000000e+02"));
}

TEST_CASE("CLI: --root-lp-folding reaches the root LP", "[cli][mip]") {
    const std::string base = "'" + testDataDir() + "/root_cuts_mip.lp' --threads 1 --verbose ";
    CHECK_FALSE(runSolver(base + "--root-lp-work-cap 1").mentions("Root LP folding: "));
    CHECK_FALSE(runSolver(base + "--root-lp-folding").mentions("Root LP folding: "));
    const auto on = runSolver(base + "--root-lp-folding --root-lp-work-cap 1");
    CHECK(on.mentions("Root LP folding: "));
    CHECK(on.mentions("2.5800000000e+02"));
}

TEST_CASE("CLI: --plunge-depth reaches the tree search", "[cli]") {
    // A root restart, cutoff probing or the objective's step (#999) closes the
    // model without a tree, and the default score leaves no plunge in it (#915).
    const std::string flags =
        "--no-cuts --no-root-restart --no-cutoff-probing --no-objective-integrality "
        "--branch-score max";
    const auto off = runFeatures(flags);
    const auto on = runFeatures(flags + " --plunge-depth 4");
    const auto toggled = runFeatures(flags + " --plunge-depth 4 --no-plunge");

    CHECK(on.exit_code == 0);
    CHECK(on.mentions("Plunge: nodes="));
    CHECK_FALSE(off.mentions("Plunge: nodes="));
    CHECK_FALSE(toggled.mentions("Plunge: nodes="));
    // All of them still solve the model.
    for (const auto* run : {&off, &on, &toggled}) {
        CHECK(run->mentions("Objective: -2.2000000000e+01"));
    }
}

TEST_CASE("CLI: the dual simplex flags are accepted and solve the LP", "[cli]") {
    for (const char* flag : {"--dual-primal-devex", "--dual-no-primal-devex",
                             "--dual-dense-row-price", "--dual-row-price-actual-work"}) {
        INFO(flag);
        const auto run =
            runSolver("'" + testDataDir() + "/lp_format.lp' --dual --quiet " + std::string(flag));
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 3.0000000000e+00"));
    }
}

TEST_CASE("CLI: --dual-triangular-crash takes a mode and keeps the optimum", "[cli]") {
    const std::string path = "'" + testDataDir() + "/cli_features.mps'";
    const auto base = runSolver(path + " --dual --relax-integrality --verbose");
    REQUIRE(base.exit_code == 0);
    CHECK_FALSE(base.mentions("Triangular crash:"));
    const auto objectiveLine = [](const std::string& out) {
        const auto at = out.find("Objective: ");
        return at == std::string::npos ? std::string{} : out.substr(at, out.find('\n', at) - at);
    };
    REQUIRE_FALSE(objectiveLine(base.output).empty());
    for (const char* mode : {"off", "gub", "network"}) {
        const auto run = runSolver(path + " --dual --relax-integrality --verbose " +
                                   "--dual-triangular-crash " + mode);
        CHECK(run.exit_code == 0);
        CHECK(objectiveLine(run.output) == objectiveLine(base.output));
        CHECK(run.mentions("Triangular crash:") == (std::string(mode) != "off"));
    }
    // The one row is infeasible at the slack basis: each mode pivots on it.
    const std::string one_row = (std::filesystem::temp_directory_path() /
                                 ("mipx_cli_crash_" + std::to_string(::getpid()) + ".lp"))
                                    .string();
    {
        std::ofstream out(one_row, std::ios::binary | std::ios::trunc);
        out << "min\n obj: x + 2 y\nst\n a: x + y >= 4\nend\n";
    }
    for (const char* mode : {"gub", "network"}) {
        const auto run = runSolver(
            "'" + one_row + "' --dual --no-presolve --verbose --dual-triangular-crash " + mode);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Triangular crash: 1 rows, 1 infeasible, 0 blocked, 1 pivots"));
    }
    std::filesystem::remove(one_row);
    CHECK(runSolver(path + " --dual-triangular-crash none").exit_code == 1);
}

TEST_CASE("CLI: --lp-folding folds, lifts and keeps the verdict", "[cli]") {
    // x and y are twins, and so are z and w.
    const std::string head = "min\n obj: x + y + 3 z + 3 w\nst\n a: x + y + z + w >= 4\n";
    struct Case {
        std::string text;
        std::string verdict;
    };
    const std::vector<Case> cases = {
        {head + " b: x + y <= 3\nbounds\n x <= 5\n y <= 5\nend\n", "Objective: 6.0000000000e+00"},
        {head + " b: x + y <= 3\n c: z + w <= 0.5\nend\n", "Status: Infeasible"},
        {"max\n obj: x + y\nst\n a: x + y - z - w <= 4\nend\n", "Status: Unbounded"},
    };
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_folding_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    for (const Case& c : cases) {
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << c.text;
        }
        for (const char* presolve : {"", " --no-presolve"}) {
            INFO(c.text << presolve);
            const auto plain =
                runSolver("'" + path + "' --dual --quiet --no-lp-folding" + presolve);
            const auto folded = runSolver("'" + path + "' --dual --quiet --lp-folding" + presolve);
            // The dual simplex folds by default (#826); the barrier does not,
            // and --legacy-lp-defaults keeps it off.
            const auto by_default = runSolver("'" + path + "' --dual --quiet" + presolve);
            const auto barrier = runSolver("'" + path + "' --barrier --quiet" + presolve);
            const auto legacy =
                runSolver("'" + path + "' --dual --quiet --legacy-lp-defaults" + presolve);
            CHECK(plain.exit_code == 0);
            CHECK(folded.exit_code == 0);
            CHECK(by_default.exit_code == 0);
            CHECK(plain.mentions(c.verdict));
            CHECK(folded.mentions(c.verdict));
            CHECK(by_default.mentions(c.verdict));
            CHECK_FALSE(plain.mentions("Folding:"));
            CHECK(folded.mentions("Folding:"));
            CHECK(by_default.mentions("Folding:"));
            CHECK_FALSE(barrier.mentions("Folding:"));
            CHECK_FALSE(legacy.mentions("Folding:"));
            // Crossover (#654) keeps the verdict, with lazy rows too, whose
            // reduced costs come from a solve of some of the rows.
            for (const char* lazy : {"", " --lazy-rows"}) {
                INFO(lazy);
                const auto crossed = runSolver("'" + path + "' --dual --quiet" + lazy +
                                               " --lp-folding-crossover" + presolve);
                CHECK(crossed.exit_code == 0);
                CHECK(crossed.mentions(c.verdict));
                CHECK(crossed.mentions("Crossover: optimal basis in") ==
                      (&c == &cases.front() && !crossed.mentions("Folding: none")));
                CHECK_FALSE(crossed.mentions("the lifted point stands"));
            }
        }
        // Without presolve every case folds.
        CHECK_FALSE(runSolver("'" + path + "' --dual --quiet --lp-folding --no-presolve")
                        .mentions("none,"));
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --lazy-rows keeps the verdict", "[cli]") {
    // Rows enough that a third can be left out; the LP is slack in most.
    std::string text = "max\n obj:";
    for (int j = 0; j < 12; ++j) {
        text += (j == 0 ? " " : " + ") + std::to_string(j + 1) + " x" + std::to_string(j);
    }
    text += "\nst\n";
    for (int i = 0; i < 12; ++i) {
        text += " a" + std::to_string(i) + ": x" + std::to_string(i) + " + x" +
                std::to_string((i + 5) % 12) + " <= " + std::to_string(i < 3 ? 1 : 500) + "\n";
    }
    text += "bounds\n";
    for (int j = 0; j < 12; ++j) {
        text += " x" + std::to_string(j) + " <= 10\n";
    }
    text += "end\n";
    struct Case {
        std::string text;
        std::string verdict;
    };
    const std::vector<Case> cases = {
        {text, "Status: Optimal"},
        {"min\n obj: x + y\nst\n a: x + y >= 4\n b: x + y <= 3\nend\n", "Status: Infeasible"},
        {"max\n obj: x + y\nst\n a: x - y <= 4\nend\n", "Status: Unbounded"},
    };
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_lazy_rows_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    const auto objective = [](const CliRun& run) {
        const auto at = run.output.find("Objective: ");
        return at == std::string::npos ? 0.0 : std::stod(run.output.substr(at + 11));
    };
    for (const Case& c : cases) {
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << c.text;
        }
        for (const char* presolve : {"", " --no-presolve"}) {
            INFO(c.text << presolve);
            // Unfolded (#826), so the row counts below are the LP's own.
            const auto plain =
                runSolver("'" + path + "' --dual --quiet --no-lp-folding" + presolve);
            const auto lazy =
                runSolver("'" + path + "' --dual --quiet --lazy-rows --no-lp-folding" + presolve);
            CHECK(plain.exit_code == 0);
            CHECK(lazy.exit_code == 0);
            CHECK(plain.mentions(c.verdict));
            CHECK(lazy.mentions(c.verdict));
            CHECK_FALSE(plain.mentions("Lazy rows:"));
            CHECK(lazy.mentions("Lazy rows:"));
            if (&c == &cases.front() && presolve[0] != '\0') {
                // Some of the 12 rows were left out, and the rounds answered.
                CHECK(lazy.mentions("of 12 rows at first"));
                CHECK_FALSE(lazy.mentions("Lazy rows: 12 of"));
                CHECK(lazy.mentions("; rounds;"));
            }
            if (c.verdict == "Status: Optimal") {
                CHECK(std::abs(objective(lazy) - objective(plain)) <= 1e-6);
            }
            const auto folded =
                runSolver("'" + path + "' --dual --quiet --lazy-rows --lp-folding" + presolve);
            CHECK(folded.mentions(c.verdict));
            const auto timed =
                runSolver("'" + path + "' --dual --quiet --lazy-rows --time-limit 0" + presolve);
            CHECK(timed.mentions("Status: Time limit"));
        }
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --sifting keeps the verdict", "[cli]") {
    // Far more columns than rows, so most are left out at first.
    std::string text = "min\n obj:";
    for (int j = 0; j < 40; ++j) {
        text += (j == 0 ? " " : " + ") + std::to_string(1 + j % 7) + " x" + std::to_string(j);
    }
    text += "\nst\n";
    for (int i = 0; i < 4; ++i) {
        text += " r" + std::to_string(i) + ":";
        bool first = true;
        for (int j = 0; j < 40; ++j) {
            if (j % 4 != i) {
                text += (first ? " x" : " + x") + std::to_string(j);
                first = false;
            }
        }
        text += " >= " + std::to_string(i + 2) + "\n";
    }
    text += "bounds\n";
    for (int j = 0; j < 40; ++j) {
        text += " x" + std::to_string(j) + " <= 1\n";
    }
    text += "end\n";
    struct Case {
        std::string text;
        std::string verdict;
    };
    const std::vector<Case> cases = {
        {text, "Status: Optimal"},
        {"min\n obj: x + y\nst\n a: x + y >= 4\n b: x + y <= 3\nend\n", "Status: Infeasible"},
        {"max\n obj: x + y\nst\n a: x - y <= 4\nend\n", "Status: Unbounded"},
    };
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_sifting_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    const auto objective = [](const CliRun& run) {
        const auto at = run.output.find("Objective: ");
        return at == std::string::npos ? 0.0 : std::stod(run.output.substr(at + 11));
    };
    for (const Case& c : cases) {
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << c.text;
        }
        for (const char* presolve : {"", " --no-presolve"}) {
            INFO(c.text << presolve);
            // Unfolded (#826), so the sifting counts are the LP's own.
            const auto plain =
                runSolver("'" + path + "' --dual --quiet --no-lp-folding" + presolve);
            const auto sift =
                runSolver("'" + path + "' --dual --quiet --sifting --no-lp-folding" + presolve);
            CHECK(plain.exit_code == 0);
            CHECK(sift.exit_code == 0);
            CHECK(plain.mentions(c.verdict));
            CHECK(sift.mentions(c.verdict));
            CHECK_FALSE(plain.mentions("Sifting:"));
            CHECK(sift.mentions("Sifting:"));
            CHECK_FALSE(sift.mentions("Sifting round"));
            if (&c == &cases.front() && presolve[0] != '\0') {
                // Some of the 40 columns were left out, and the rounds answered.
                CHECK(sift.mentions("of 40 columns at first"));
                CHECK_FALSE(sift.mentions("Sifting: 40 of"));
                CHECK(sift.mentions("; rounds\n"));
            }
            // Unguarded, with a trace, and the guard set to trip at once.
            const auto unguarded =
                runSolver("'" + path + "' --dual --quiet --sifting --sifting-give-up-share 0 " +
                          "--sifting-give-up-iters 0 --sifting-trace --no-lp-folding" + presolve);
            CHECK(unguarded.mentions(c.verdict));
            // The two-column LPs have no column to leave out: no rounds.
            CHECK(unguarded.mentions("Sifting round 1") == (&c == &cases.front()));
            const auto tight = runSolver("'" + path +
                                         "' --dual --quiet --sifting --sifting-give-up-share "
                                         "0.01 --no-lp-folding" +
                                         presolve);
            CHECK(tight.mentions(c.verdict));
            if (c.verdict == "Status: Optimal") {
                CHECK(std::abs(objective(sift) - objective(plain)) <= 1e-6);
                CHECK(std::abs(objective(unguarded) - objective(plain)) <= 1e-6);
                CHECK(std::abs(objective(tight) - objective(plain)) <= 1e-6);
                if (presolve[0] != '\0') {
                    CHECK(tight.mentions("gave up, solved in full"));
                }
            }
            const auto folded =
                runSolver("'" + path + "' --dual --quiet --sifting --lp-folding" + presolve);
            CHECK(folded.mentions(c.verdict));
            const auto timed =
                runSolver("'" + path + "' --dual --quiet --sifting --time-limit 0" + presolve);
            CHECK(timed.mentions("Status: Time limit"));
        }
    }
    std::filesystem::remove(path);
    CHECK(runSolver("'" + testDataDir() + "/cli_features.mps' --lazy-rows --sifting").exit_code ==
          1);
    CHECK(
        runSolver("'" + testDataDir() + "/cli_features.mps' --sifting-give-up-share x").exit_code ==
        1);
    CHECK(runSolver("'" + testDataDir() + "/cli_features.mps' --sifting-give-up-iters -1")
              .exit_code == 1);
}

TEST_CASE("CLI: --lp-folding lifts through presolve on every backend", "[cli]") {
    // A 5-cycle's fractional vertex cover (2.5) folds to one column; f, fixed
    // by its bounds at cost 4 each, is what presolve removes first.
    std::string text = "min\n obj: 4 f";
    for (int i = 0; i < 5; ++i) {
        text += " + x" + std::to_string(i);
    }
    text += "\nst\n";
    for (int i = 0; i < 5; ++i) {
        text += " r" + std::to_string(i) + ": x" + std::to_string(i) + " + x" +
                std::to_string((i + 1) % 5) + " >= 1\n";
    }
    text += " g: f + x0 >= 1\nbounds\n f = 3\nend\n";
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_folding_lift_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    }
    for (const char* backend : {"--dual", "--barrier", "--pdlp"}) {
        for (const char* presolve : {"", " --no-presolve"}) {
            // --lp-folding-crossover folds too, and crosses over from the
            // lifted point to a basis without a cold start (#654).
            for (const char* folding : {" --lp-folding", " --lp-folding-crossover"}) {
                INFO(backend << presolve << folding);
                const auto run = runSolver("'" + path + "' " + backend + " --no-gpu --quiet" +
                                           presolve + folding);
                CHECK(run.exit_code == 0);
                CHECK(run.mentions(*presolve == '\0' ? "Folding: 1 rows, 1 cols"
                                                     : "Folding: 4 rows, 4 cols"));
                CHECK_FALSE(run.mentions("solving again"));
                CHECK(run.mentions("Status: Optimal"));
                const bool crossover = std::string_view(folding) == " --lp-folding-crossover";
                CHECK(run.mentions("Crossover: optimal basis in") == crossover);
                CHECK_FALSE(run.mentions("from a cold start"));
                const auto at = run.output.find("Objective: ");
                REQUIRE(at != std::string::npos);
                CHECK(std::abs(std::stod(run.output.substr(at + 11)) - 14.5) <= 1e-5 * 14.5);
            }
        }
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: folding's crossover pushes the duals of each simplex path", "[cli]") {
    // An 8 by 8 assignment, costs 1 and 2 in a checkerboard, and a slack side
    // on each row, which lazy rows leave out. It folds to two rows and two
    // columns, and the rank screen's basis alone needs pivots.
    constexpr int kSize = 8;
    const auto x = [](int i, int j) { return " x" + std::to_string(i) + "_" + std::to_string(j); };
    std::string text = "min\n obj:";
    std::string rows;
    for (int i = 0; i < kSize; ++i) {
        std::string row;
        std::string column;
        for (int j = 0; j < kSize; ++j) {
            text += (i + j == 0 ? " " : " + ") + std::to_string(1 + (i + j) % 2) + x(i, j);
            row += (j == 0 ? "" : " +") + x(i, j);
            column += (j == 0 ? "" : " +") + x(j, i);
        }
        rows += " r" + std::to_string(i) + ":" + row + " = 1\n";
        rows += " c" + std::to_string(i) + ":" + column + " = 1\n";
        rows += " s" + std::to_string(i) + ":" + row + " <= 5\n";
    }
    text += "\nst\n" + rows + "end\n";
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_folding_pushes_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    }
    const std::vector<std::pair<std::string, std::string>> paths = {
        {"", "Folding: "}, {" --lazy-rows", "Lazy rows: "}, {" --sifting", "Sifting: "}};
    for (const auto& [option, line] : paths) {
        INFO(option);
        const auto run = runSolver("'" + path + "' --dual --quiet --no-presolve" + option +
                                   " --lp-folding-crossover");
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Folding: "));
        CHECK(run.mentions(line));
        CHECK(run.mentions("Crossover: optimal basis in 0 iterations"));
        CHECK(run.mentions("Objective: 8.0000000000e+00"));
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --lp-folding solves again for a verdict it does not take", "[cli]") {
    // Infeasible and unbounded verdicts come from the unfolded LP. The last
    // LP is twice one whose dual simplex Optimal misses a row by 3.8e-6, so a
    // lifted point is not taken: #602 leaves it so, as no ray proves it
    // infeasible (it is feasible, and its optimum is 2^17, not 0). A fix of
    // that Optimal needs another case here.
    struct Case {
        std::string text;
        std::string reason;
    };
    const std::vector<Case> cases = {
        {"min\n obj: x + y\nst\n a: x + y >= 4\n b: x + y <= 3\nend\n", "has no optimum"},
        {"max\n obj: x + y\nst\n a: x + y - z - w <= 4\nend\n", "has no optimum"},
        {"min\n obj: z + w\nst\n"
         " a: 1048576 x + 500000 z = 1048576\n"
         " b: 1048576 x + 500000.00000000006 z >= 1048576.0000038147\n"
         " c: 1048576 y + 500000 w = 1048576\n"
         " d: 1048576 y + 500000.00000000006 w >= 1048576.0000038147\n"
         "bounds\n x free\n y free\nend\n",
         "Lifted point misses"},
    };
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_folding_again_" + std::to_string(::getpid()) + ".lp"))
                                 .string();
    for (const Case& c : cases) {
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << c.text;
        }
        INFO(c.text);
        const std::string args = "'" + path + "' --dual --no-presolve --quiet";
        const auto plain = runSolver(args);
        const auto folded = runSolver(args + " --lp-folding");
        CHECK(folded.mentions("solving again without folding"));
        CHECK(folded.mentions(c.reason));
        const auto status = [](const CliRun& run) {
            return run.output.substr(run.output.find("\nStatus: "), 24);
        };
        CHECK(status(folded) == status(plain));
    }
    std::filesystem::remove(path);
}

TEST_CASE("CLI: --dual-dense-row-price reaches the dual simplex", "[cli]") {
    // Start from the slack basis to exercise row pricing.
    const std::string base = "'" + testDataDir() + "/grid2_master_0001.mps' --dual --no-presolve ";
    const auto adaptive = runSolver(base);
    const auto dense = runSolver(base + "--dual-dense-row-price");

    for (const auto* run : {&adaptive, &dense}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: 3.0407800000e+06"));
    }
    // The default takes the hyper-sparse row price on every pivot of this
    // model; the flag turns it off. Counts are left unpinned, so a change to
    // the pivot sequence does not fail a test about kernel choice.
    CHECK(adaptive.mentions("Row price: "));
    CHECK(adaptive.mentions(", 0 dense (0 after"));
    CHECK_FALSE(adaptive.mentions("Row price: 0 sparse"));
    CHECK(dense.mentions("Row price: 0 sparse, "));
    CHECK_FALSE(dense.mentions(", 0 dense ("));
}

namespace {

/// The value of the "Work units: " summary line, or -1 when it is missing.
double workUnits(const CliRun& run) {
    const std::string_view key = "Work units: ";
    const auto at = run.output.find(key);
    if (at == std::string::npos) {
        return -1.0;
    }
    return std::strtod(run.output.c_str() + at + key.size(), nullptr);
}

}  // namespace

TEST_CASE("CLI: --dual-row-price-actual-work reaches the dual simplex", "[cli]") {
    // Start from the slack basis to exercise work accounting on the pivots.
    const std::string base = "'" + testDataDir() + "/grid2_master_0001.mps' --dual --no-presolve ";
    const auto flat = runSolver(base);
    const auto actual = runSolver(base + "--dual-row-price-actual-work");

    for (const auto* run : {&flat, &actual}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: 3.0407800000e+06"));
        CHECK(run->mentions("DSE fallbacks: "));
    }
    // Every pivot of this model takes the hyper-sparse row price, which
    // touches far less than the whole matrix, so the actual charge is lower.
    CHECK(workUnits(flat) > 0.0);
    CHECK(workUnits(actual) > 0.0);
    CHECK(workUnits(actual) < workUnits(flat));
}

// That the LP options reach the root and the node LPs is in test_mip_solver.cpp.
TEST_CASE("CLI: --dual-option goes on a MIP's LP options last", "[cli][mip]") {
    // max c x over 8 packing rows and 24 general integers in [0, 3]: without
    // a restart, cutoff probing or cuts it needs a tree of a few hundred nodes.
    constexpr int kCols = 24;
    constexpr int kRows = 8;
    std::string model = "Maximize\n obj:";
    for (int j = 0; j < kCols; ++j) {
        model += " + " + std::to_string(5 + (7 * j) % 11) + " x" + std::to_string(j);
    }
    model += "\nSubject To\n";
    for (int i = 0; i < kRows; ++i) {
        model += " r" + std::to_string(i) + ":";
        for (int j = 0; j < kCols; ++j) {
            if ((i + 2 * j) % 3 != 0) {
                model += " + " + std::to_string(1 + (3 * i + 5 * j + i * j) % 9) + " x" +
                         std::to_string(j);
            }
        }
        model += " <= " + std::to_string(60 + 7 * i) + "\n";
    }
    std::string bounds = "Bounds\n";
    std::string generals = "Generals\n";
    for (int j = 0; j < kCols; ++j) {
        bounds += " 0 <= x" + std::to_string(j) + " <= 3\n";
        generals += " x" + std::to_string(j);
    }
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("mipx_cli_dual_option_" + std::to_string(getpid()) + ".lp"))
                                 .string();
    {
        std::ofstream out(path);
        out << model << bounds << generals << "\nEnd\n";
        REQUIRE(out.good());
    }

    struct Summary {
        std::string nodes;
        std::string iterations;
        double work = 0.0;

        bool operator==(const Summary&) const = default;
        [[nodiscard]] bool samePath(const Summary& o) const {
            return nodes == o.nodes && iterations == o.iterations;
        }
    };
    const auto solve = [&](const std::string& flags) {
        INFO(flags);
        const auto run = runSolver(
            "'" + path + "' --threads 1 --no-cuts --no-root-restart --no-cutoff-probing " + flags);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.8800000000e+02"));
        CHECK_FALSE(run.mentions("Warning"));
        const auto line = [&](std::string_view key) {
            const auto at = run.output.find(key);
            REQUIRE(at != std::string::npos);
            return run.output.substr(at, run.output.find('\n', at) - at);
        };
        return Summary{line("Nodes: "), line("LP iterations: "), workUnits(run)};
    };

    // A field that goes through the LP options alone. Over some 2000 LP
    // iterations another pricing cannot repeat the summary by chance.
    const auto plain = solve("");
    REQUIRE(plain.work > 0.0);
    CHECK(solve("--dual-option pricing=devex") != plain);
    // At its legacy() value it changes nothing, so the other fields are
    // legacy()'s too, not an LP's.
    CHECK(solve("--dual-option lu_forrest_tomlin=off") == plain);

    // MipSolver sets the next two fields over its LP options, from settings
    // of their own, and the option still goes last. Under pure DSE the charge
    // cannot change the path through the cost fallback.
    const std::string dse = "--dual-option pricing=dse ";
    const auto flat = solve(dse);
    const auto actual = solve(dse + "--dual-option row_price_actual_work=on");
    CHECK(actual.samePath(flat));
    CHECK(actual.work < flat.work);
    CHECK(solve(dse + "--dual-row-price-actual-work") == actual);
    CHECK(solve(dse + "--dual-row-price-actual-work --dual-option row_price_actual_work=off") ==
          flat);

    const auto retained = solve("--dual-option retain_dse_weights=on");
    CHECK(retained != plain);
    CHECK(solve("--dual-retain-dse-weights") == retained);
    CHECK(solve("--dual-retain-dse-weights --dual-option retain_dse_weights=off") == plain);

    std::filesystem::remove(path);
}

TEST_CASE("CLI: --dual-final-dual-tol reaches the dual simplex", "[cli]") {
    const std::string base = "'" + testDataDir() + "/grid2_master_0001.mps' --dual --no-presolve ";
    // On at 1e-9 by default (#685); 0 and --legacy-lp-defaults turn it off.
    const auto off = runSolver(base + "--dual-path-stats --dual-final-dual-tol 0");
    const auto legacy = runSolver(base + "--dual-path-stats --legacy-lp-defaults");
    const auto on = runSolver(base + "--dual-path-stats --dual-final-dual-tol 1e-9");
    const auto dflt = runSolver(base + "--dual-path-stats");
    const auto legacy_on =
        runSolver(base + "--dual-path-stats --legacy-lp-defaults --dual-final-dual-tol 1e-9");
    for (const auto* run : {&off, &legacy, &on, &dflt, &legacy_on}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: 3.0407800000e+06"));
    }
    CHECK_FALSE(off.mentions("Path clean-up:"));
    CHECK_FALSE(legacy.mentions("Path clean-up:"));
    CHECK(on.mentions("Path clean-up: final dual tolerance applied"));
    CHECK(dflt.mentions("Path clean-up: final dual tolerance applied"));
    CHECK(legacy_on.mentions("Path clean-up: final dual tolerance applied"));

    for (const char* invalid : {"-1e-9", "1e-7", "1e-9x", "x"}) {
        INFO(invalid);
        const auto run = runSolver(base + "--dual-final-dual-tol " + invalid);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("Invalid --dual-final-dual-tol value"));
    }
}

TEST_CASE("CLI: --dual-devex-stall-switch reaches the dual simplex", "[cli]") {
    const std::string base =
        "'" + testDataDir() +
        "/grid2_master_0001.mps' --dual --no-presolve --dual-dse-fallback cost ";
    // Under the cost rule Auto leaves DSE once on this model, in under the
    // default's 50000 pivots, so only a one-pivot threshold switches back.
    for (const auto& [pivots, switches] :
         {std::pair{"-1", "0"}, std::pair{"0", "0"}, std::pair{"1", "1"}}) {
        INFO(pivots);
        const auto run = runSolver(base + "--dual-devex-stall-switch " + pivots);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 3.0407800000e+06"));
        CHECK(run.mentions("DSE fallbacks: 1 on cost"));
        CHECK(run.mentions(std::string("; ") + switches + " back to DSE on a Devex stall"));
    }
    for (const char* invalid : {"-2", "1x", "x", "99999999999"}) {
        INFO(invalid);
        const auto run = runSolver(base + "--dual-devex-stall-switch " + invalid);
        CHECK(run.exit_code != 0);
        CHECK(run.mentions("Invalid --dual-devex-stall-switch value"));
    }
}

TEST_CASE("CLI: the dual simplex's answers on #599's seeds 157364 and 86633 (#689)", "[cli]") {
    // test_presolve.cpp has both LPs' stories. 157364's exact optimum is
    // -3.00000299999, which the CLI returns since #693. 86633's is
    // -48999999.99999993: without dual fixing and #695's final primal
    // tolerance the postsolved point misses r2, the row presolve drops as
    // dominated, by 0.0015, and the CLI solves again without presolve. It
    // drops r2 only after rounds that move nothing but bounds, so both 86633
    // cases keep those (#844).
    struct Case {
        std::string name;
        std::string mps;
        std::string flags;
        std::string objective;
        bool solved_again;
    };
    const std::vector<Case> cases = {
        {"157364",
         "NAME s157364\nROWS\n N obj\n G r0\n L r1\n E r2\n G r3\n L r4\nCOLUMNS\n"
         " x0 r0 -0.001\n x0 r1 -100.0\n x0 r3 7.0\n x1 obj 1.0\n x1 r0 1000000.0\n"
         " x1 r1 0.001\n x1 r2 100.0\n x1 r3 -1.0\n x1 r4 10000.0\n x2 r2 -3.0\n"
         " x2 r3 -3.0\n x2 r4 0.01\nRHS\n rhs r0 -3000002.99999\n rhs r1 -0.003\n"
         " rhs r2 -299.9993\n rhs r3 3.0\n rhs r4 -30000.0\nBOUNDS\n FR bnd x0\n"
         " LO bnd x1 -4.0\n UP bnd x1 -1.999\n FR bnd x2\nENDATA\n",
         "", "Objective: -3.0000030000e+00", false},
        {"86633",
         "NAME s86633\nROWS\n N obj\n L r0\n G r1\n G r2\nCOLUMNS\n x0 r0 1.0\n"
         " x0 r1 -0.1\n x0 r2 -1000.0\n x1 obj 1000000.0\n x1 r0 -0.001\n x1 r1 -1.0\n"
         " x1 r2 49.0\nRHS\n rhs r0 1.049\n rhs r1 48.899951099999996\n"
         " rhs r2 -3401.0033909999997\nBOUNDS\n LO bnd x0 1.0\n LO bnd x1 -49.0001\nENDATA\n",
         " --no-presolve-dual-fixing --no-presolve-skip-bound-only-rounds",
         "Objective: -4.9000000000e+07", false},
        {"86633-loose", "",
         " --no-presolve-dual-fixing --dual-final-primal-tol 0 "
         "--no-presolve-skip-bound-only-rounds",
         "Objective: -4.9000000000e+07", true},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        const std::string path =
            (std::filesystem::temp_directory_path() /
             ("mipx_cli_689_" + c.name + "_" + std::to_string(::getpid()) + ".mps"))
                .string();
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << (c.mps.empty() ? cases[1].mps : c.mps);  // 86633 again
        }
        const auto run = runSolver("'" + path + "' --dual --threads 1 --verbose" + c.flags);
        std::filesystem::remove(path);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Status: Optimal"));
        CHECK(run.mentions(c.objective));
        CHECK(run.mentions("solving again without presolve") == c.solved_again);
    }
}

TEST_CASE("CLI: an Infeasible of the final primal tolerance is checked unpresolved (#695)",
          "[cli]") {
    // Presolve's tolerances leave the reduced LP of #599's seed 45619
    // infeasible by 1.2e-9, under the aggregator too (#819), and the model is
    // feasible. 61824 is infeasible, and presolve changes nothing in it, so
    // there is nothing to check.
    // test_presolve.cpp has both.
    struct Case {
        std::string name;
        std::string mps;
        std::string flags;
        std::string answer;
        bool solved_again;
    };
    const std::vector<Case> cases = {
        {"45619",
         "NAME s45619\nROWS\n N obj\n E r0\n L r1\n E r2\n L r3\n G r4\nCOLUMNS\n"
         " x0 obj -0.01\n x0 r0 -10.0\n x0 r1 1.0\n x0 r2 10.0\n x0 r3 -0.01\n"
         " x1 r0 -49.0\n x1 r1 2.0\n x1 r2 -1.0\n x1 r3 -49.0\n x1 r4 1.0\n"
         " x2 r0 -2.0\n x2 r1 7.0\n x2 r2 -7.0\n x2 r3 -49.0\n x2 r4 10000.0\nRHS\n"
         " rhs r0 -10.0\n rhs r1 1.0\n rhs r2 10.0\n rhs r3 -0.00999999\nBOUNDS\n"
         " MI bnd x0\n UP bnd x0 1.0\n LO bnd x1 -100.0\n UP bnd x1 0.001\n"
         " LO bnd x2 -100.0\nENDATA\n",
         " --no-presolve-skip-bound-only-rounds", "Objective: -1.0000000000e-02", true},
        {"45619-aggregator", "", " --presolve-aggregator --no-presolve-skip-bound-only-rounds",
         "Objective: -1.0000000000e-02", true},
        // Without the rounds that only move bounds (#844) it solves at once.
        {"45619-default", "", "", "Objective: -1.0000000000e-02", false},
        {"61824",
         "NAME s61824\nROWS\n N obj\n G r0\n G r1\n L r2\n E r3\n G r4\nCOLUMNS\n"
         " x0 obj -10000.0\n x0 r1 -10000.0\n x0 r2 0.01\n x0 r3 0.001\n x0 r4 0.001\n"
         " x1 obj -49.0\n x1 r0 -1.0\n x1 r1 -0.01\n x1 r2 1.0\n x1 r3 1000000.0\n"
         " x1 r4 1000.0\n x2 r0 -10.0\n x2 r1 -1000000.0\n x2 r2 -0.3\n x2 r3 -7.0\n"
         " x2 r4 0.1\nRHS\n rhs r0 -1.0\n rhs r1 -49999.91\n rhs r2 1.05\n"
         " rhs r3 1000000.005\n rhs r4 1000.005\nBOUNDS\n FR bnd x0\n MI bnd x1\n"
         " UP bnd x1 2.001\n LO bnd x2 -1.0\n UP bnd x2 1.001\nENDATA\n",
         " --presolve-aggregator", "Status: Infeasible", false},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        const std::string path =
            (std::filesystem::temp_directory_path() /
             ("mipx_cli_695_" + c.name + "_" + std::to_string(::getpid()) + ".mps"))
                .string();
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << (c.mps.empty() ? cases[0].mps : c.mps);  // 45619 again
        }
        const auto run = runSolver("'" + path + "' --dual --threads 1 --verbose" + c.flags);
        std::filesystem::remove(path);
        INFO(run.output);
        CHECK(run.mentions(c.answer));
        CHECK(run.mentions("infeasible only past the primal tolerance; solving again") ==
              c.solved_again);
    }
}

TEST_CASE("CLI: --submip-rins reaches the tree search", "[cli]") {
    // A root restart or cutoff probing could close the model without a tree.
    const std::string base = "'" + testDataDir() +
                             "/root_cuts_mip.lp' --threads 1 --no-cuts --no-root-restart "
                             "--no-cutoff-probing --verbose ";
    const auto by_default = runSolver(base);
    const auto off = runSolver(base + "--no-submip-rins");
    const auto toggled = runSolver(base + "--no-submip-rins --submip-rins");
    // It is off without the root sub-MIPs.
    const auto no_root = runSolver(base + "--submip-rins --no-root-submip");

    // Logged only for a run whose dive started.
    for (const auto* run : {&by_default, &toggled}) {
        CHECK(run->mentions("Sub-MIP RINS: node="));
    }
    for (const auto* run : {&off, &no_root}) {
        CHECK_FALSE(run->mentions("Sub-MIP RINS:"));
    }
    for (const auto* run : {&by_default, &off, &toggled, &no_root}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: 2.5800000000e+02"));
    }
}

TEST_CASE("CLI: --submip-stall-nodes reaches the sub-MIPs", "[cli]") {
    // With a whole solve's defaults the sub-MIPs of this model close before they stall.
    const std::string base = "'" + testDataDir() +
                             "/root_cuts_mip.lp' --threads 1 --no-cuts --no-root-restart "
                             "--no-cutoff-probing --verbose --submip-rins "
                             "--submip-defaults-share 0 ";
    const auto off = runSolver(base + "--submip-stall-nodes 0");
    const auto on = runSolver(base + "--submip-stall-nodes 1");
    CHECK(off.mentions("stalled=0"));
    CHECK_FALSE(off.mentions("stalled=1"));
    CHECK(on.mentions("stalled=1"));
    for (const char* bad : {"off", "-1", "3x"}) {
        CAPTURE(bad);
        const auto refused = runSolver(base + "--submip-stall-nodes " + bad);
        CHECK(refused.exit_code == 1);
        CHECK(refused.mentions("--submip-stall-nodes requires a non-negative integer"));
    }
    for (const auto* run : {&off, &on}) {
        CHECK(run->exit_code == 0);
        CHECK(run->mentions("Objective: 2.5800000000e+02"));
    }
}

TEST_CASE("CLI: --submip-plunge-depth reaches the sub-MIPs", "[cli]") {
    const std::string base = "'" + testDataDir() +
                             "/root_cuts_mip.lp' --threads 1 --no-cuts --no-root-restart "
                             "--no-cutoff-probing --verbose --submip-rins ";
    const std::regex plunged(" plunge_nodes=[1-9]");
    for (const char* option : {"", "--submip-plunge-depth 100", "--submip-plunge-depth 0"}) {
        CAPTURE(option);
        const auto run = runSolver(base + option);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        CHECK(run.mentions(" plunge_nodes="));
        CHECK(std::regex_search(run.output, plunged) == !std::string_view(option).ends_with(" 0"));
    }
    for (const char* bad : {"off", "-1", "3x"}) {
        CAPTURE(bad);
        const auto refused = runSolver(base + "--submip-plunge-depth " + bad);
        CHECK(refused.exit_code == 1);
        CHECK(refused.mentions("--submip-plunge-depth requires a non-negative integer"));
    }
}

TEST_CASE("CLI: --nested-submip-cut-rounds reaches the sub-MIPs", "[cli]") {
    const std::string base = "'" + testDataDir() +
                             "/root_cuts_mip.lp' --threads 1 --no-cuts --no-root-restart "
                             "--no-cutoff-probing --verbose --submip-rins "
                             "--submip-defaults-share 0 ";
    const auto iterations = [&](const std::string& option) {
        CAPTURE(option);
        const auto run = runSolver(base + option);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        std::smatch total;
        REQUIRE(std::regex_search(run.output, total, std::regex("LP iterations: ([0-9]+)")));
        return total.str(1);
    };
    const std::string off = iterations("--nested-submip-cut-rounds 0");
    CHECK(iterations("") == off);
    CHECK(iterations("--nested-submip-cut-rounds 5") != off);
    for (const char* bad : {"off", "-1", "3x"}) {
        CAPTURE(bad);
        const auto refused = runSolver(base + "--nested-submip-cut-rounds " + bad);
        CHECK(refused.exit_code == 1);
        CHECK(refused.mentions("--nested-submip-cut-rounds requires a non-negative integer"));
    }
}

TEST_CASE("CLI: --submip-defaults-share reaches the sub-MIPs", "[cli]") {
    const std::string base = "'" + testDataDir() +
                             "/root_cuts_mip.lp' --threads 1 --no-cuts --no-root-restart "
                             "--no-cutoff-probing --verbose --submip-rins ";
    const auto iterations = [&](const std::string& option) {
        CAPTURE(option);
        const auto run = runSolver(base + option);
        CHECK(run.exit_code == 0);
        CHECK(run.mentions("Objective: 2.5800000000e+02"));
        std::smatch total;
        REQUIRE(std::regex_search(run.output, total, std::regex("LP iterations: ([0-9]+)")));
        return total.str(1);
    };
    const std::string off = iterations("--submip-defaults-share 0");
    const std::string by_default = iterations("");
    CHECK(by_default == iterations("--submip-defaults-share 0.01"));
    CHECK(by_default != off);
    CHECK(iterations("--submip-defaults-share 1") != off);
    for (const char* bad : {"off", "-1", "3x", "inf", "nan"}) {
        CAPTURE(bad);
        const auto refused = runSolver(base + "--submip-defaults-share " + bad);
        CHECK(refused.exit_code == 1);
        CHECK(refused.mentions("--submip-defaults-share requires a non-negative number"));
    }
}

#endif  // MIPX_HAS_SOLVE_BINARY && !_WIN32
