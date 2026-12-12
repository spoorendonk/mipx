// The GF(k) solver of the mod-k separator (src/cuts/gfk_solve.h, #756).

#include "cuts/gfk_solve.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

using mipx::GFkSolver;
using mipx::Index;

namespace {

using Solution = std::vector<GFkSolver::SolutionEntry>;

/// A dense system; entries and right-hand side may be any integers.
struct System {
    Index rows = 0;
    Index cols = 0;
    std::vector<std::int64_t> a;  // row-major
    std::vector<std::int64_t> b;

    std::int64_t at(Index i, Index j) const { return a[static_cast<std::size_t>(i) * cols + j]; }
};

std::int64_t mod(std::int64_t value, std::int64_t k) {
    return ((value % k) + k) % k;
}

bool satisfies(const System& system, const std::vector<std::int64_t>& x, std::int64_t k) {
    for (Index i = 0; i < system.rows; ++i) {
        std::int64_t activity = 0;
        for (Index j = 0; j < system.cols; ++j) {
            activity += mod(system.at(i, j), k) * x[j];
        }
        if (mod(activity, k) != mod(system.b[i], k)) {
            return false;
        }
    }
    return true;
}

/// Solve with a solver that may have solved another system before.
template <unsigned k>
std::vector<Solution> solve(GFkSolver& solver, const System& system) {
    std::vector<std::int64_t> values;
    std::vector<Index> row_indices;
    std::vector<Index> col_starts = {0};
    for (Index j = 0; j < system.cols; ++j) {
        for (Index i = 0; i < system.rows; ++i) {
            if (system.at(i, j) != 0) {
                values.push_back(system.at(i, j));
                row_indices.push_back(i);
            }
        }
        col_starts.push_back(static_cast<Index>(values.size()));
    }
    solver.fromCSC<k>(values, row_indices, col_starts, system.rows);
    for (Index i = 0; i < system.rows; ++i) {
        solver.setRhs<k>(i, system.b[i]);
    }
    std::vector<Solution> solutions;
    solver.solve<k>([&](Solution& solution) {
        std::ranges::sort(solution, {}, &GFkSolver::SolutionEntry::index);
        solutions.push_back(solution);
    });
    return solutions;
}

/// Every reported solution holds distinct columns with weights in [1, k) and
/// satisfies the system.
template <unsigned k>
bool allValid(const System& system, const std::vector<Solution>& solutions) {
    for (const Solution& solution : solutions) {
        std::vector<std::int64_t> x(system.cols, 0);
        for (const auto& entry : solution) {
            if (entry.weight == 0 || entry.weight >= k || x[entry.index] != 0) {
                return false;
            }
            x[entry.index] = entry.weight;
        }
        if (!satisfies(system, x, k)) {
            return false;
        }
    }
    return true;
}

template <unsigned k>
bool solvableByEnumeration(const System& system) {
    std::vector<std::int64_t> x(system.cols, 0);
    while (true) {
        if (satisfies(system, x, k)) {
            return true;
        }
        Index j = 0;
        while (j < system.cols && ++x[j] == k) {
            x[j] = 0;
            ++j;
        }
        if (j == system.cols) {
            return false;
        }
    }
}

/// How many solutions a consistent system must get: the first, and one for
/// each nonbasic column that is not zero mod k.
template <unsigned k>
std::size_t expectedSolutions(const System& system) {
    std::vector<std::vector<std::int64_t>> a(system.rows);
    for (Index i = 0; i < system.rows; ++i) {
        for (Index j = 0; j < system.cols; ++j) {
            a[i].push_back(mod(system.at(i, j), k));
        }
    }
    Index nonzero_cols = 0;
    for (Index j = 0; j < system.cols; ++j) {
        nonzero_cols += std::ranges::any_of(a, [&](const auto& row) { return row[j] != 0; });
    }
    // The rank, by dense elimination: cross-multiplying needs no inverse.
    Index rank = 0;
    for (Index j = 0; j < system.cols && rank < system.rows; ++j) {
        const auto pivot =
            std::find_if(a.begin() + rank, a.end(), [&](const auto& row) { return row[j] != 0; });
        if (pivot == a.end()) {
            continue;
        }
        std::iter_swap(a.begin() + rank, pivot);
        for (Index i = rank + 1; i < system.rows; ++i) {
            const std::int64_t factor = a[i][j];
            for (Index c = j; c < system.cols; ++c) {
                a[i][c] = mod(a[i][c] * a[rank][j] - factor * a[rank][c], k);
            }
        }
        ++rank;
    }
    return static_cast<std::size_t>(1 + nonzero_cols - rank);
}

System randomSystem(std::mt19937& rng, Index rows, Index cols, int density_percent) {
    System system{.rows = rows, .cols = cols, .a = {}, .b = {}};
    for (Index p = 0; p < rows * cols; ++p) {
        const bool nonzero = static_cast<int>(rng() % 100) < density_percent;
        system.a.push_back(nonzero ? static_cast<std::int64_t>(rng() % 41) - 20 : 0);
    }
    for (Index i = 0; i < rows; ++i) {
        system.b.push_back(static_cast<std::int64_t>(rng() % 41) - 20);
    }
    return system;
}

template <unsigned k>
void checkSmallSystems(Index max_cols) {
    std::mt19937 rng(756 + k);
    GFkSolver solver;
    int solvable = 0;
    int unsolvable = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const Index rows = 1 + static_cast<Index>(rng() % 4);
        const Index cols = 1 + static_cast<Index>(rng() % max_cols);
        const System system = randomSystem(rng, rows, cols, 60);
        const auto solutions = solve<k>(solver, system);
        const bool expected = solvableByEnumeration<k>(system);
        ++(expected ? solvable : unsolvable);
        CAPTURE(k, trial, rows, cols);
        REQUIRE(solutions.size() == (expected ? expectedSolutions<k>(system) : 0));
        REQUIRE(allValid<k>(system, solutions));
    }
    // Both outcomes are exercised.
    CHECK(solvable > 50);
    CHECK(unsolvable > 50);
}

/// Sparse systems with more columns than rows, made consistent by taking b
/// from a known x: elimination fills in, cancels and reuses freed entries.
template <unsigned k>
void checkLargerSystems() {
    std::mt19937 rng(1756 + k);
    GFkSolver solver;
    for (int trial = 0; trial < 10; ++trial) {
        System system = randomSystem(rng, 40, 60, 10);
        for (Index i = 0; i < system.rows; ++i) {
            system.b[i] = 0;
        }
        for (Index j = 0; j < system.cols; ++j) {
            const auto x = static_cast<std::int64_t>(rng() % k);
            for (Index i = 0; i < system.rows; ++i) {
                system.b[i] += system.at(i, j) * x;
            }
        }
        const auto solutions = solve<k>(solver, system);
        CAPTURE(k, trial);
        REQUIRE(solutions.size() == expectedSolutions<k>(system));
        REQUIRE(allValid<k>(system, solutions));
    }
}

}  // namespace

TEST_CASE("GFkSolver: reports valid solutions exactly when the system has one", "[cuts][gfk]") {
    checkSmallSystems<2>(6);
    checkSmallSystems<3>(5);
    checkSmallSystems<5>(4);
    checkSmallSystems<7>(4);
}

TEST_CASE("GFkSolver: solutions of larger sparse systems are valid", "[cuts][gfk]") {
    checkLargerSystems<2>();
    checkLargerSystems<3>();
    checkLargerSystems<5>();
    checkLargerSystems<7>();
}

TEST_CASE("GFkSolver: one solution per column through the basis swaps", "[cuts][gfk]") {
    // x0 + 2 x1 + 4 x2 = 1 (mod 5): each column is basic once, alone.
    const System system{.rows = 1, .cols = 3, .a = {1, 2, 4}, .b = {1}};
    GFkSolver solver;
    auto solutions = solve<5>(solver, system);
    REQUIRE(solutions.size() == 3);
    std::ranges::sort(solutions, {}, [](const Solution& s) { return s.at(0).index; });
    CHECK(solutions[0] == Solution{{0, 1}});
    CHECK(solutions[1] == Solution{{1, 3}});
    CHECK(solutions[2] == Solution{{2, 4}});
}

TEST_CASE("GFkSolver: combines rows whose sum has an odd right-hand side", "[cuts][gfk]") {
    // The separator's use: columns are constraints, rows their variables and
    // the last row their right-hand sides, which must combine to 1 mod 2.
    //   x + y <= 1, y + z <= 1, x + z <= 1 (the odd cycle), 2 x <= 2
    const System system{.rows = 4,
                        .cols = 4,
                        .a =
                            {
                                1,
                                0,
                                1,
                                2,  // x
                                1,
                                1,
                                0,
                                0,  // y
                                0,
                                1,
                                1,
                                0,  // z
                                1,
                                1,
                                1,
                                2,  // right-hand sides
                            },
                        .b = {0, 0, 0, 1}};
    GFkSolver solver;
    const auto solutions = solve<2>(solver, system);
    REQUIRE(solutions.size() == 1);
    CHECK(solutions[0] == Solution{{0, 1}, {1, 1}, {2, 1}});
}

TEST_CASE("GFkSolver: an inconsistent or an empty system", "[cuts][gfk]") {
    GFkSolver solver;
    // 2 x = 1 (mod 2).
    CHECK(solve<2>(solver, System{.rows = 1, .cols = 1, .a = {2}, .b = {1}}).empty());
    // 0 x = 0: the zero solution alone.
    const auto solutions = solve<3>(solver, System{.rows = 1, .cols = 1, .a = {0}, .b = {0}});
    REQUIRE(solutions.size() == 1);
    CHECK(solutions[0].empty());
}
