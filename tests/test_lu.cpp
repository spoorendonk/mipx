#include "mipx/deadline.h"
#include "mipx/lu.h"
#include "mipx/sparse_matrix.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <vector>

using namespace mipx;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

// Helper: build a dense column from a SparseMatrix column.
static std::vector<Real> denseColumn(const SparseMatrix& A, Index j) {
    std::vector<Real> col(A.numRows(), 0.0);
    auto sv = A.col(j);
    for (Index k = 0; k < sv.size(); ++k) {
        col[sv.indices[k]] = sv.values[k];
    }
    return col;
}

// Helper: dense matrix-vector product y = B*x where B is defined by basis columns.
static std::vector<Real> denseMultiply(const SparseMatrix& A, std::span<const Index> basis_cols,
                                       std::span<const Real> x) {
    Index m = static_cast<Index>(basis_cols.size());
    std::vector<Real> y(m, 0.0);
    for (Index j = 0; j < m; ++j) {
        auto col = denseColumn(A, basis_cols[j]);
        for (Index i = 0; i < m; ++i) {
            y[i] += col[i] * x[j];
        }
    }
    return y;
}

// Helper: dense B^T*x where B is defined by basis columns.
static std::vector<Real> denseMultiplyTranspose(const SparseMatrix& A,
                                                std::span<const Index> basis_cols,
                                                std::span<const Real> x) {
    Index m = static_cast<Index>(basis_cols.size());
    std::vector<Real> y(m, 0.0);
    for (Index j = 0; j < m; ++j) {
        auto col = denseColumn(A, basis_cols[j]);
        for (Index i = 0; i < m; ++i) {
            y[j] += col[i] * x[i];
        }
    }
    return y;
}

TEST_CASE("SparseLU: identity basis", "[lu]") {
    // 3x3 identity matrix.
    std::vector<Triplet> trips;
    for (Index i = 0; i < 3; ++i) {
        trips.push_back({i, i, 1.0});
    }
    SparseMatrix A(3, 3, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);

    CHECK(lu.dimension() == 3);
    CHECK(lu.numUpdates() == 0);

    SECTION("FTRAN returns input unchanged") {
        std::vector<Real> rhs = {1.0, 2.0, 3.0};
        std::vector<Real> expected = rhs;
        lu.ftran(rhs);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(rhs[i], WithinAbs(expected[i], 1e-10));
        }
    }

    SECTION("BTRAN returns input unchanged") {
        std::vector<Real> rhs = {4.0, 5.0, 6.0};
        std::vector<Real> expected = rhs;
        lu.btran(rhs);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(rhs[i], WithinAbs(expected[i], 1e-10));
        }
    }
}

TEST_CASE("SparseLU: small 3x3 system", "[lu]") {
    // B = [[2, 1, 0],
    //      [1, 3, 1],
    //      [0, 1, 2]]
    // Store as a 3x3 matrix with columns 0,1,2.
    std::vector<Triplet> trips = {{0, 0, 2.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 3.0},
                                  {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 2.0}};
    SparseMatrix A(3, 3, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2};
    CHECK_FALSE(lu.factorizeUntil(A, basis, Deadline::after(0.0)));
    REQUIRE(lu.factorizeUntil(A, basis, {}));

    // Solve Bx = b where b = [3, 5, 3].
    // The exact solution: x = [1, 1, 1] since B*[1,1,1] = [3, 5, 3].
    std::vector<Real> rhs = {3.0, 5.0, 3.0};
    lu.ftran(rhs);
    CHECK_THAT(rhs[0], WithinAbs(1.0, 1e-10));
    CHECK_THAT(rhs[1], WithinAbs(1.0, 1e-10));
    CHECK_THAT(rhs[2], WithinAbs(1.0, 1e-10));
}

TEST_CASE("SparseLU: FTRAN round-trip", "[lu]") {
    // B = [[4, 1],
    //      [2, 3]]
    std::vector<Triplet> trips = {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 3.0}};
    SparseMatrix A(2, 2, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    std::vector<Real> b = {5.0, 7.0};
    std::vector<Real> x = b;
    lu.ftran(x);

    // Verify B*x = b.
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 2; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
    }
}

TEST_CASE("SparseLU: BTRAN round-trip", "[lu]") {
    // B = [[4, 1],
    //      [2, 3]]
    std::vector<Triplet> trips = {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 3.0}};
    SparseMatrix A(2, 2, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    std::vector<Real> c = {3.0, 2.0};
    std::vector<Real> y = c;
    lu.btran(y);

    // Verify B^T * y = c.
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < 2; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
    }
}

TEST_CASE("SparseLU: sparse basis from larger matrix", "[lu]") {
    // 10x15 sparse matrix; select 10 basis columns.
    std::vector<Triplet> trips;
    // Start with a diagonal to ensure nonsingularity.
    for (Index i = 0; i < 10; ++i) {
        trips.push_back({i, i, 2.0 + static_cast<Real>(i)});
    }
    // Add some off-diagonal entries.
    trips.push_back({0, 3, 1.0});
    trips.push_back({1, 5, -0.5});
    trips.push_back({3, 7, 0.3});
    trips.push_back({5, 0, -1.0});
    trips.push_back({7, 2, 0.7});
    trips.push_back({9, 4, -0.2});
    // Add extra columns (10-14) with some entries.
    for (Index j = 10; j < 15; ++j) {
        trips.push_back({j - 10, j, 1.0});
    }

    SparseMatrix A(10, 15, trips);

    SparseLU lu;
    // Use columns 0..9 as basis.
    std::vector<Index> basis = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    lu.factorize(A, basis);
    CHECK(lu.dimension() == 10);

    // FTRAN round-trip.
    std::vector<Real> b = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0};
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 10; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
    }

    // BTRAN round-trip.
    std::vector<Real> c = {2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0};
    std::vector<Real> y = c;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < 10; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
    }
}

TEST_CASE("SparseLU: rank-1 update", "[lu]") {
    // B = [[3, 1],
    //      [1, 4]]
    std::vector<Triplet> trips = {{0, 0, 3.0}, {0, 1, 1.0}, {0, 2, 2.0},
                                  {1, 0, 1.0}, {1, 1, 4.0}, {1, 2, 5.0}};
    SparseMatrix A(2, 3, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    // Replace basis column 0 with column 2 of A: [2, 5].
    auto new_col = A.col(2);
    std::vector<Index> new_indices(new_col.indices.begin(), new_col.indices.end());
    std::vector<Real> new_values(new_col.values.begin(), new_col.values.end());

    // First FTRAN the entering column to get its representation in the current basis.
    lu.update(0, new_indices, new_values);

    CHECK(lu.numUpdates() == 1);

    // Now basis is columns {2, 1}: B_new = [[2, 1], [5, 4]].
    // Solve B_new * x = [3, 9] => x = [1, 1] since [2+1, 5+4] = [3, 9].
    std::vector<Real> rhs = {3.0, 9.0};
    lu.ftran(rhs);
    CHECK_THAT(rhs[0], WithinAbs(1.0, 1e-10));
    CHECK_THAT(rhs[1], WithinAbs(1.0, 1e-10));
}

TEST_CASE("SparseLU: updateFromFtranColumn matches update", "[lu]") {
    std::vector<Triplet> trips = {{0, 0, 4.0}, {1, 0, 1.0}, {2, 0, 0.5}, {0, 1, 1.0},
                                  {1, 1, 3.0}, {2, 1, 1.0}, {0, 2, 0.0}, {1, 2, 2.0},
                                  {2, 2, 5.0}, {0, 3, 2.0}, {1, 3, 1.0}, {2, 3, 3.0}};
    SparseMatrix A(3, 4, trips);

    std::vector<Index> basis = {0, 1, 2};
    SparseLU lu_ref;
    lu_ref.setMaxUpdates(100);
    lu_ref.factorize(A, basis);

    SparseLU lu_fast;
    lu_fast.setMaxUpdates(100);
    lu_fast.factorize(A, basis);

    auto c = A.col(3);
    std::vector<Index> idx(c.indices.begin(), c.indices.end());
    std::vector<Real> val(c.values.begin(), c.values.end());

    lu_ref.update(1, idx, val);

    std::vector<Real> d(3, 0.0);
    for (Index k = 0; k < c.size(); ++k) {
        d[c.indices[k]] = c.values[k];
    }
    lu_fast.ftran(d);
    lu_fast.updateFromFtranColumn(1, d);

    CHECK(lu_ref.numUpdates() == 1);
    CHECK(lu_fast.numUpdates() == 1);

    std::vector<Real> rhs = {1.0, -2.0, 3.0};
    std::vector<Real> x_ref = rhs;
    std::vector<Real> x_fast = rhs;
    lu_ref.ftran(x_ref);
    lu_fast.ftran(x_fast);
    for (Index i = 0; i < 3; ++i) {
        CHECK_THAT(x_fast[i], WithinAbs(x_ref[i], 1e-10));
    }
}

TEST_CASE("SparseLU: multiple updates", "[lu]") {
    // 3x6 matrix with enough columns for several basis swaps.
    std::vector<Triplet> trips = {// col 0: [2, 0, 1]
                                  {0, 0, 2.0},
                                  {2, 0, 1.0},
                                  // col 1: [1, 3, 0]
                                  {0, 1, 1.0},
                                  {1, 1, 3.0},
                                  // col 2: [0, 1, 4]
                                  {1, 2, 1.0},
                                  {2, 2, 4.0},
                                  // col 3: [1, 1, 1]
                                  {0, 3, 1.0},
                                  {1, 3, 1.0},
                                  {2, 3, 1.0},
                                  // col 4: [3, 0, 2]
                                  {0, 4, 3.0},
                                  {2, 4, 2.0},
                                  // col 5: [0, 2, 3]
                                  {1, 5, 2.0},
                                  {2, 5, 3.0}};
    SparseMatrix A(3, 6, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);

    // Current basis cols: {0, 1, 2}.
    auto verify_ftran = [&](std::vector<Index>& cur_basis) {
        std::vector<Real> b = {1.0, 2.0, 3.0};
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, cur_basis, x);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
        }
    };

    verify_ftran(basis);

    // Update 1: replace position 0 with column 3.
    {
        auto c = A.col(3);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(0, idx, val);
        basis[0] = 3;
        CHECK(lu.numUpdates() == 1);
        verify_ftran(basis);
    }

    // Update 2: replace position 1 with column 4.
    {
        auto c = A.col(4);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(1, idx, val);
        basis[1] = 4;
        CHECK(lu.numUpdates() == 2);
        verify_ftran(basis);
    }

    // Update 3: replace position 2 with column 5.
    {
        auto c = A.col(5);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(2, idx, val);
        basis[2] = 5;
        CHECK(lu.numUpdates() == 3);
        verify_ftran(basis);
    }
}

TEST_CASE("SparseLU: sparse entering-column updates stay consistent across repeated calls",
          "[lu][regression]") {
    // Initial basis columns (0..3) form a nonsingular, coupled matrix so that
    // B^{-1} * a_q can become dense even when a_q is sparse.
    //
    // Extra columns 4..6 are singleton (very sparse) entering columns.
    std::vector<Triplet> trips = {
        // col 0: [2, 1, 0, 0]
        {0, 0, 2.0},
        {1, 0, 1.0},
        // col 1: [0, 3, 1, 0]
        {1, 1, 3.0},
        {2, 1, 1.0},
        // col 2: [1, 0, 2, 1]
        {0, 2, 1.0},
        {2, 2, 2.0},
        {3, 2, 1.0},
        // col 3: [0, 1, 0, 2]
        {1, 3, 1.0},
        {3, 3, 2.0},
        // col 4: e0
        {0, 4, 1.0},
        // col 5: e3
        {3, 5, 1.0},
        // col 6: e2
        {2, 6, 1.0},
    };
    SparseMatrix A(4, 7, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1, 2, 3};
    lu.factorize(A, basis);

    auto verify_round_trip = [&](const std::vector<Index>& cur_basis) {
        std::vector<Real> b = {1.0, -2.0, 0.5, 3.0};
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, cur_basis, x);
        for (Index i = 0; i < 4; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-9));
        }

        std::vector<Real> c = {-1.0, 2.5, 1.25, -0.75};
        std::vector<Real> y = c;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, cur_basis, y);
        for (Index i = 0; i < 4; ++i) {
            CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-9));
        }
    };

    verify_round_trip(basis);

    // Repeated updates with sparse entering columns.
    // This is a regression guard for stale dense-update buffer state.
    {
        auto c = A.col(4);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(2, idx, val);
        basis[2] = 4;
        verify_round_trip(basis);
    }
    {
        auto c = A.col(5);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(0, idx, val);
        basis[0] = 5;
        verify_round_trip(basis);
    }
    {
        auto c = A.col(6);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(1, idx, val);
        basis[1] = 6;
        verify_round_trip(basis);
    }
}

TEST_CASE("SparseLU: refactorization tracking", "[lu]") {
    // Simple 2x2 identity.
    std::vector<Triplet> trips = {{0, 0, 1.0}, {1, 1, 1.0}, {0, 2, 2.0}, {1, 2, 3.0}};
    SparseMatrix A(2, 4, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    CHECK(lu.numUpdates() == 0);
    CHECK_FALSE(lu.needsRefactorization());

    // Keep swapping between columns to accumulate updates.
    // With a 100-update limit, after enough updates it should trigger.
    auto col2 = A.col(2);
    std::vector<Index> idx2(col2.indices.begin(), col2.indices.end());
    std::vector<Real> val2(col2.values.begin(), col2.values.end());

    auto col0 = A.col(0);
    std::vector<Index> idx0(col0.indices.begin(), col0.indices.end());
    std::vector<Real> val0(col0.values.begin(), col0.values.end());

    for (Index k = 0; k < 50; ++k) {
        // Swap position 0 between col 0 and col 2.
        if (k % 2 == 0) {
            lu.update(0, idx2, val2);
        } else {
            lu.update(0, idx0, val0);
        }
    }

    CHECK(lu.numUpdates() == 50);

    // Do 50 more to reach 100.
    for (Index k = 0; k < 50; ++k) {
        if (k % 2 == 0) {
            lu.update(0, idx0, val0);
        } else {
            lu.update(0, idx2, val2);
        }
    }

    CHECK(lu.numUpdates() == 100);
    CHECK(lu.needsRefactorization());
}

TEST_CASE("SparseLU: update workspace resets across refactorization", "[lu][regression]") {
    // Basis columns 0..3 form a coupled nonsingular matrix.
    // Extra sparse columns are used for updates before/after refactorization.
    std::vector<Triplet> trips = {{0, 0, 2.0}, {1, 0, 1.0}, {1, 1, 3.0}, {2, 1, 1.0},
                                  {0, 2, 1.0}, {2, 2, 2.0}, {3, 2, 1.0}, {1, 3, 1.0},
                                  {3, 3, 2.0}, {0, 4, 1.0},   // sparse entering col
                                  {3, 5, 1.0}, {2, 6, 1.0}};  // sparse entering col
    SparseMatrix A(4, 7, trips);
    std::vector<Index> basis = {0, 1, 2, 3};

    auto make_col = [&](Index col) {
        auto c = A.col(col);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        return std::pair<std::vector<Index>, std::vector<Real>>{std::move(idx), std::move(val)};
    };

    auto [idx4, val4] = make_col(4);
    auto [idx6, val6] = make_col(6);

    SparseLU lu_reuse;
    lu_reuse.setMaxUpdates(100);
    lu_reuse.factorize(A, basis);
    // Populate update workspace/touch list, then refactorize.
    lu_reuse.update(2, idx4, val4);
    lu_reuse.factorize(A, basis);
    lu_reuse.update(1, idx6, val6);

    SparseLU lu_fresh;
    lu_fresh.setMaxUpdates(100);
    lu_fresh.factorize(A, basis);
    lu_fresh.update(1, idx6, val6);

    CHECK(lu_reuse.numUpdates() == 1);
    CHECK(lu_fresh.numUpdates() == 1);

    std::vector<Real> rhs = {1.0, -2.0, 0.5, 3.0};
    std::vector<Real> x_reuse = rhs;
    std::vector<Real> x_fresh = rhs;
    lu_reuse.ftran(x_reuse);
    lu_fresh.ftran(x_fresh);
    for (Index i = 0; i < 4; ++i) {
        CHECK_THAT(x_reuse[i], WithinAbs(x_fresh[i], 1e-10));
    }

    std::vector<Real> cost = {-1.0, 2.5, 1.25, -0.75};
    std::vector<Real> y_reuse = cost;
    std::vector<Real> y_fresh = cost;
    lu_reuse.btran(y_reuse);
    lu_fresh.btran(y_fresh);
    for (Index i = 0; i < 4; ++i) {
        CHECK_THAT(y_reuse[i], WithinAbs(y_fresh[i], 1e-10));
    }
}

TEST_CASE("SparseLU: configurable update limit", "[lu]") {
    std::vector<Triplet> trips = {{0, 0, 1.0}, {1, 1, 1.0}, {0, 2, 2.0}, {1, 2, 3.0}};
    SparseMatrix A(2, 4, trips);

    SparseLU lu;
    lu.setMaxUpdates(3);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    auto col2 = A.col(2);
    std::vector<Index> idx2(col2.indices.begin(), col2.indices.end());
    std::vector<Real> val2(col2.values.begin(), col2.values.end());

    auto col0 = A.col(0);
    std::vector<Index> idx0(col0.indices.begin(), col0.indices.end());
    std::vector<Real> val0(col0.values.begin(), col0.values.end());

    lu.update(0, idx2, val2);
    CHECK_FALSE(lu.needsRefactorization());
    lu.update(0, idx0, val0);
    CHECK_FALSE(lu.needsRefactorization());
    lu.update(0, idx2, val2);
    CHECK(lu.needsRefactorization());
}

TEST_CASE("SparseLU: diagonal matrix", "[lu]") {
    // Diagonal matrix with varying entries.
    Index n = 5;
    std::vector<Triplet> trips;
    std::vector<Real> diag = {3.0, 1.0, 4.0, 1.5, 2.0};
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, diag[i]});
    }
    SparseMatrix A(n, n, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2, 3, 4};
    lu.factorize(A, basis);

    // FTRAN: solving diag(d)*x = b => x[i] = b[i]/d[i].
    std::vector<Real> b = {6.0, 2.0, 8.0, 3.0, 10.0};
    std::vector<Real> x = b;
    lu.ftran(x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(x[i], WithinAbs(b[i] / diag[i], 1e-10));
    }

    // BTRAN: B^T = B for diagonal, same result.
    std::vector<Real> y = b;
    lu.btran(y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(y[i], WithinAbs(b[i] / diag[i], 1e-10));
    }
}

TEST_CASE("SparseLU: permuted identity", "[lu]") {
    // Permuted identity: column j goes to row perm[j].
    // Matrix with columns arranged such that basis forms a permutation.
    // Column 0 = e_2, Column 1 = e_0, Column 2 = e_1
    // So B = [[0, 1, 0],
    //         [0, 0, 1],
    //         [1, 0, 0]]
    std::vector<Triplet> trips = {{2, 0, 1.0}, {0, 1, 1.0}, {1, 2, 1.0}};
    SparseMatrix A(3, 3, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);

    // Solve B*x = [1, 2, 3].
    // B = perm matrix, so x = B^{-1}*b = P^T*b.
    // B*[a,b,c] = [b, c, a], so B^{-1}*[1,2,3] = [3, 1, 2].
    std::vector<Real> rhs = {1.0, 2.0, 3.0};
    lu.ftran(rhs);
    CHECK_THAT(rhs[0], WithinAbs(3.0, 1e-10));
    CHECK_THAT(rhs[1], WithinAbs(1.0, 1e-10));
    CHECK_THAT(rhs[2], WithinAbs(2.0, 1e-10));

    // BTRAN: B^T*y = c => y = B^{-T}*c.
    // B^T = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    // B^T*[a,b,c] = [c, a, b], so B^{-T}*[1,2,3] = [2, 3, 1].
    std::vector<Real> rhs2 = {1.0, 2.0, 3.0};
    lu.btran(rhs2);
    CHECK_THAT(rhs2[0], WithinAbs(2.0, 1e-10));
    CHECK_THAT(rhs2[1], WithinAbs(3.0, 1e-10));
    CHECK_THAT(rhs2[2], WithinAbs(1.0, 1e-10));
}

TEST_CASE("SparseLU: hypersparse solve paths on large sparse rhs", "[lu]") {
    // Structured tridiagonal basis, large enough to trigger hyper-sparse gating.
    constexpr Index n = 300;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(3 * n));
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
        if (i > 0) {
            trips.push_back({i, i - 1, -1.0});
        }
        if (i + 1 < n) {
            trips.push_back({i, i + 1, 0.5});
        }
    }
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    for (Index i = 0; i < n; ++i) {
        basis[i] = i;
    }

    SparseLU lu;
    lu.factorize(A, basis);

    SECTION("FTRAN large sparse rhs round-trip") {
        std::vector<Real> b(n, 0.0);
        b[0] = 3.0;
        b[57] = -1.5;
        b[299] = 2.25;

        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-9));
        }
    }

    SECTION("BTRAN large sparse rhs round-trip") {
        std::vector<Real> c(n, 0.0);
        c[4] = 2.0;
        c[120] = -0.75;
        c[298] = 1.0;

        std::vector<Real> y = c;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-9));
        }
    }
}

// ---------------------------------------------------------------------------
//  BTRAN sparse support regression tests (issue #138)
// ---------------------------------------------------------------------------

// Helper: verify that every index in the support set is unique.
static bool supportHasNoDuplicates(std::span<const Index> support) {
    std::vector<Index> sorted(support.begin(), support.end());
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
}

// Helper: verify that the support set covers all truly nonzero entries in rhs.
// A position is "truly nonzero" if |rhs[i]| > tol.
static bool supportCoversNonzeros(std::span<const Real> rhs, std::span<const Index> support,
                                  Real tol = 1e-13) {
    // Build a set of supported indices.
    std::vector<bool> in_support(rhs.size(), false);
    for (Index i : support) {
        in_support[static_cast<std::size_t>(i)] = true;
    }
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        if (std::abs(rhs[i]) > tol && !in_support[i]) {
            return false;
        }
    }
    return true;
}

TEST_CASE("SparseLU: BTRAN support cancellation — two contributions summing to zero",
          "[lu][regression][support]") {
    // Construct a basis where BTRAN of e_0 produces cancellation: two intermediate
    // contributions to some row that sum to zero. The support should NOT list
    // that position.
    //
    // B = [[1, 1, 0],
    //      [1,-1, 0],
    //      [0, 0, 1]]
    // B^{-T} * e_0 = B^{-1}[0,:] as a column. B^{-1} = [[0.5, 0.5, 0], [0.5, -0.5, 0], [0, 0, 1]].
    // B^{-T} * e_0 = [0.5, 0.5, 0]. Row 2 cancels (was never touched) or is zero.
    //
    // Larger matrix to potentially trigger sparse path bookkeeping:
    // Embed a 2x2 coupling block in a 300-dim tridiagonal to get sparse BTRAN.
    constexpr Index n = 300;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(3 * n + 4));
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
        if (i > 0) {
            trips.push_back({i, i - 1, -1.0});
        }
        if (i + 1 < n) {
            trips.push_back({i, i + 1, 0.5});
        }
    }
    // Override rows 100,101 to create coupling that forces cancellation in BTRAN.
    // Replace diagonal and off-diagonal for rows 100,101 to create a cancellation pair.
    // Column 100 = [... 1 at row 100, 1 at row 101, ...] (off-diag adds)
    // Column 101 = [... 1 at row 100, -1 at row 101, ...] (off-diag subtracts)
    // After BTRAN of a unit vector at some position that propagates through these rows,
    // certain components should cancel.
    // For simplicity: override col 100,101 completely.
    // We'll add extra columns to the matrix and use those as basis columns 100,101.
    Index extra_base = n;
    // Extra column for basis pos 100: [1 at row 100, 1 at row 101]
    trips.push_back({100, extra_base, 1.0});
    trips.push_back({101, extra_base, 1.0});
    // Extra column for basis pos 101: [1 at row 100, -1 at row 101]
    trips.push_back({100, extra_base + 1, 1.0});
    trips.push_back({101, extra_base + 1, -1.0});

    SparseMatrix A(n, n + 2, trips);

    std::vector<Index> basis(n);
    for (Index i = 0; i < n; ++i) {
        basis[i] = i;
    }
    // Replace basis columns 100,101 with the extra columns.
    basis[100] = extra_base;
    basis[101] = extra_base + 1;

    SparseLU lu;
    lu.factorize(A, basis);

    // BTRAN of a vector with entry at row 100 only: rhs = e_{100}.
    // B^{-T} * e_{100} should have nonzeros that propagate through the tridiagonal
    // but the coupling block creates cancellation patterns.
    std::vector<Real> rhs(n, 0.0);
    rhs[100] = 1.0;
    std::vector<Index> support;

    lu.btran(rhs, support);

    // Verify support invariants.
    CHECK(supportHasNoDuplicates(support));
    CHECK(supportCoversNonzeros(rhs, support));

    // Verify that positions truly at zero are not in the support.
    std::vector<bool> in_support(n, false);
    for (Index i : support) {
        in_support[i] = true;
    }
    for (Index i = 0; i < n; ++i) {
        if (std::abs(rhs[i]) <= 1e-13) {
            CHECK_FALSE(in_support[i]);
        }
    }

    // Verify correctness against dense BTRAN (no support).
    std::vector<Real> rhs_dense(n, 0.0);
    rhs_dense[100] = 1.0;
    lu.btran(rhs_dense);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(rhs[i], WithinAbs(rhs_dense[i], 1e-10));
    }
}

TEST_CASE("SparseLU: BTRAN support re-touch — position written, cleared, written again",
          "[lu][regression][support]") {
    // After an update, BTRAN traverses both the FT etas and the original L/U factors.
    // A position could appear nonzero in the FT-transpose pass, then get zeroed out
    // by U^{-T}, then become nonzero again during L^{-T}. The support must list it
    // exactly once.
    //
    // Strategy: factorize a coupled basis, do a rank-1 update that shifts pivots
    // around, then BTRAN a sparse RHS. Verify support has no duplicates and covers
    // all nonzeros.
    std::vector<Triplet> trips = {// col 0: [3, 1, 0, 0]
                                  {0, 0, 3.0},
                                  {1, 0, 1.0},
                                  // col 1: [1, 4, 1, 0]
                                  {0, 1, 1.0},
                                  {1, 1, 4.0},
                                  {2, 1, 1.0},
                                  // col 2: [0, 1, 3, 1]
                                  {1, 2, 1.0},
                                  {2, 2, 3.0},
                                  {3, 2, 1.0},
                                  // col 3: [0, 0, 1, 4]
                                  {2, 3, 1.0},
                                  {3, 3, 4.0},
                                  // col 4 (entering): [2, 0, 0, 1]
                                  {0, 4, 2.0},
                                  {3, 4, 1.0},
                                  // col 5 (entering): [0, 1, 2, 0]
                                  {1, 5, 1.0},
                                  {2, 5, 2.0}};
    SparseMatrix A(4, 6, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1, 2, 3};
    lu.factorize(A, basis);

    // Update 1: replace position 0 with col 4.
    {
        auto c = A.col(4);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(0, idx, val);
        basis[0] = 4;
    }
    // Update 2: replace position 2 with col 5.
    {
        auto c = A.col(5);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(2, idx, val);
        basis[2] = 5;
    }

    // BTRAN each unit vector and verify support invariants.
    for (Index row = 0; row < 4; ++row) {
        std::vector<Real> rhs(4, 0.0);
        rhs[row] = 1.0;
        std::vector<Index> support;
        lu.btran(rhs, support);

        INFO("BTRAN e_" << row << " after two updates");
        CHECK(supportHasNoDuplicates(support));
        CHECK(supportCoversNonzeros(rhs, support));

        // Cross-check against dense BTRAN.
        std::vector<Real> rhs_dense(4, 0.0);
        rhs_dense[row] = 1.0;
        lu.btran(rhs_dense);
        for (Index i = 0; i < 4; ++i) {
            CHECK_THAT(rhs[i], WithinAbs(rhs_dense[i], 1e-10));
        }
    }
}

TEST_CASE("SparseLU: BTRAN support near-zero entries — consistent treatment",
          "[lu][regression][support]") {
    // Verify that entries below the drop tolerance (kZeroTol = 1e-13) are excluded
    // from the support set, and entries above it are included, with the dense values
    // matching in both cases.
    //
    // Use a well-conditioned diagonal with tiny off-diagonal perturbations that
    // produce near-zero BTRAN results in some positions.
    constexpr Index n = 300;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(2 * n));
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 1e6});  // large diagonal -> tiny B^{-T} entries
    }
    // Add a tiny off-diagonal coupling that creates near-zero propagation.
    trips.push_back({50, 51, 1e-8});
    trips.push_back({51, 50, 1e-8});
    SparseMatrix A(n, n, trips);

    std::vector<Index> basis(n);
    for (Index i = 0; i < n; ++i) {
        basis[i] = i;
    }

    SparseLU lu;
    lu.factorize(A, basis);

    // BTRAN of e_50: should produce a very small value at position 51 due to
    // the off-diagonal coupling, and vice versa.
    std::vector<Real> rhs(n, 0.0);
    rhs[50] = 1.0;
    std::vector<Index> support;
    lu.btran(rhs, support);

    // Verify support invariants.
    CHECK(supportHasNoDuplicates(support));
    CHECK(supportCoversNonzeros(rhs, support));

    // All support entries should have |value| > 1e-13.
    for (Index i : support) {
        CHECK(std::abs(rhs[i]) > 1e-13);
    }

    // All non-support entries should have |value| <= 1e-13.
    std::vector<bool> in_support(n, false);
    for (Index i : support) {
        in_support[i] = true;
    }
    for (Index i = 0; i < n; ++i) {
        if (!in_support[i]) {
            CHECK(std::abs(rhs[i]) <= 1e-13);
        }
    }

    // Cross-check values against dense BTRAN.
    std::vector<Real> rhs_dense(n, 0.0);
    rhs_dense[50] = 1.0;
    lu.btran(rhs_dense);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(rhs[i], WithinAbs(rhs_dense[i], 1e-10));
    }
}

TEST_CASE("SparseLU: BTRAN dense fallback matches sparse support path",
          "[lu][regression][support]") {
    // When the RHS is dense enough, BTRAN should skip hyper-sparse tracking
    // and produce the same result as when it uses the sparse path.
    // We compare results for the same system with sparse vs dense RHS.
    constexpr Index n = 300;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(3 * n));
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
        if (i > 0) {
            trips.push_back({i, i - 1, -1.0});
        }
        if (i + 1 < n) {
            trips.push_back({i, i + 1, 0.5});
        }
    }
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    for (Index i = 0; i < n; ++i) {
        basis[i] = i;
    }

    SparseLU lu;
    lu.factorize(A, basis);

    SECTION("Sparse RHS: support matches dense-only BTRAN") {
        // Very sparse RHS — triggers hyper-sparse path.
        std::vector<Real> rhs_sparse(n, 0.0);
        rhs_sparse[150] = 1.0;
        std::vector<Index> support;
        lu.btran(rhs_sparse, support);

        // Dense-only BTRAN (no support output).
        std::vector<Real> rhs_dense(n, 0.0);
        rhs_dense[150] = 1.0;
        lu.btran(rhs_dense);

        // Values must match.
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(rhs_sparse[i], WithinAbs(rhs_dense[i], 1e-10));
        }

        // Support must be valid.
        CHECK(supportHasNoDuplicates(support));
        CHECK(supportCoversNonzeros(rhs_sparse, support));
    }

    SECTION("Dense RHS: dense fallback produces correct result") {
        // Dense RHS — more than 10% nonzero, should trigger dense fallback.
        std::vector<Real> rhs_dense_in(n, 0.0);
        for (Index i = 0; i < n; i += 2) {
            rhs_dense_in[i] = static_cast<Real>(i + 1);
        }
        std::vector<Index> support;
        lu.btran(rhs_dense_in, support);

        // Verify round-trip: B^T * (B^{-T} * c) = c.
        auto Bty = denseMultiplyTranspose(A, basis, rhs_dense_in);
        std::vector<Real> orig(n, 0.0);
        for (Index i = 0; i < n; i += 2) {
            orig[i] = static_cast<Real>(i + 1);
        }
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bty[i], WithinAbs(orig[i], 1e-8));
        }

        // Support validity (may be empty if dense path was taken, which is fine).
        CHECK(supportHasNoDuplicates(support));
        CHECK(supportCoversNonzeros(rhs_dense_in, support));
    }
}

// --------------------------------------------------------------------------
//  Mixed-precision (FP32 factorization + FP64 iterative refinement) tests
// --------------------------------------------------------------------------

TEST_CASE("SparseLU mixed-precision: identity basis", "[lu][mixed-precision]") {
    std::vector<Triplet> trips;
    for (Index i = 0; i < 3; ++i) {
        trips.push_back({i, i, 1.0});
    }
    SparseMatrix A(3, 3, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);

    CHECK(lu.mixedPrecision());

    SECTION("FTRAN returns input unchanged") {
        std::vector<Real> rhs = {1.0, 2.0, 3.0};
        std::vector<Real> expected = rhs;
        lu.ftran(rhs);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(rhs[i], WithinAbs(expected[i], 1e-10));
        }
    }

    SECTION("BTRAN returns input unchanged") {
        std::vector<Real> rhs = {4.0, 5.0, 6.0};
        std::vector<Real> expected = rhs;
        lu.btran(rhs);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(rhs[i], WithinAbs(expected[i], 1e-10));
        }
    }
}

TEST_CASE("SparseLU mixed-precision: small 3x3 FTRAN round-trip", "[lu][mixed-precision]") {
    std::vector<Triplet> trips = {{0, 0, 2.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 3.0},
                                  {1, 2, 1.0}, {2, 1, 1.0}, {2, 2, 2.0}};
    SparseMatrix A(3, 3, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);

    CHECK(lu.mixedPrecision());

    std::vector<Real> b = {3.0, 5.0, 3.0};
    std::vector<Real> x = b;
    lu.ftran(x);

    // Verify B*x = b.
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 3; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
    }
}

TEST_CASE("SparseLU mixed-precision: BTRAN round-trip", "[lu][mixed-precision]") {
    std::vector<Triplet> trips = {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 3.0}};
    SparseMatrix A(2, 2, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    CHECK(lu.mixedPrecision());

    std::vector<Real> c = {3.0, 2.0};
    std::vector<Real> y = c;
    lu.btran(y);

    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < 2; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
    }
}

TEST_CASE("SparseLU mixed-precision: matches FP64 on larger sparse basis",
          "[lu][mixed-precision]") {
    // 10x15 sparse matrix.
    std::vector<Triplet> trips;
    for (Index i = 0; i < 10; ++i) {
        trips.push_back({i, i, 2.0 + static_cast<Real>(i)});
    }
    trips.push_back({0, 3, 1.0});
    trips.push_back({1, 5, -0.5});
    trips.push_back({3, 7, 0.3});
    trips.push_back({5, 0, -1.0});
    trips.push_back({7, 2, 0.7});
    trips.push_back({9, 4, -0.2});
    for (Index j = 10; j < 15; ++j) {
        trips.push_back({j - 10, j, 1.0});
    }
    SparseMatrix A(10, 15, trips);

    std::vector<Index> basis = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    // Solve with FP64.
    SparseLU lu64;
    lu64.factorize(A, basis);

    // Solve with mixed-precision.
    SparseLU lu_mp;
    lu_mp.setMixedPrecision(true);
    lu_mp.factorize(A, basis);
    CHECK(lu_mp.mixedPrecision());

    std::vector<Real> b = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0};

    // FTRAN comparison.
    std::vector<Real> x64 = b;
    std::vector<Real> x_mp = b;
    lu64.ftran(x64);
    lu_mp.ftran(x_mp);
    for (Index i = 0; i < 10; ++i) {
        CHECK_THAT(x_mp[i], WithinAbs(x64[i], 1e-8));
    }

    // BTRAN comparison.
    std::vector<Real> c = {2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0};
    std::vector<Real> y64 = c;
    std::vector<Real> y_mp = c;
    lu64.btran(y64);
    lu_mp.btran(y_mp);
    for (Index i = 0; i < 10; ++i) {
        CHECK_THAT(y_mp[i], WithinAbs(y64[i], 1e-8));
    }
}

TEST_CASE("SparseLU mixed-precision: updates maintain accuracy", "[lu][mixed-precision]") {
    std::vector<Triplet> trips = {// col 0: [2, 0, 1]
                                  {0, 0, 2.0},
                                  {2, 0, 1.0},
                                  // col 1: [1, 3, 0]
                                  {0, 1, 1.0},
                                  {1, 1, 3.0},
                                  // col 2: [0, 1, 4]
                                  {1, 2, 1.0},
                                  {2, 2, 4.0},
                                  // col 3: [1, 1, 1]
                                  {0, 3, 1.0},
                                  {1, 3, 1.0},
                                  {2, 3, 1.0},
                                  // col 4: [3, 0, 2]
                                  {0, 4, 3.0},
                                  {2, 4, 2.0},
                                  // col 5: [0, 2, 3]
                                  {1, 5, 2.0},
                                  {2, 5, 3.0}};
    SparseMatrix A(3, 6, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1, 2};
    lu.factorize(A, basis);
    CHECK(lu.mixedPrecision());

    auto verify = [&](std::vector<Index>& cur_basis) {
        std::vector<Real> b = {1.0, 2.0, 3.0};
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, cur_basis, x);
        for (Index i = 0; i < 3; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-8));
        }
    };

    verify(basis);

    // Update: replace position 0 with column 3.
    {
        auto c = A.col(3);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(0, idx, val);
        basis[0] = 3;
        verify(basis);
    }

    // Update: replace position 1 with column 4.
    {
        auto c = A.col(4);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(1, idx, val);
        basis[1] = 4;
        verify(basis);
    }
}

TEST_CASE("SparseLU mixed-precision: growth fallback to FP64", "[lu][mixed-precision]") {
    // Matrix with large entries that exceed the FP32 growth limit.
    // Growth limit is 1e4, so entries of 1e5 should trigger fallback.
    std::vector<Triplet> trips = {{0, 0, 1e5}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 1e5}};
    SparseMatrix A(2, 2, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);

    // Should have fallen back to FP64 due to growth.
    CHECK_FALSE(lu.mixedPrecision());

    // But solve should still work correctly (FP64 path).
    std::vector<Real> b = {1e5 + 1.0, 1e5 + 1.0};
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 2; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-5));
    }
}

TEST_CASE("SparseLU mixed-precision: BTRAN with nonzero tracking", "[lu][mixed-precision]") {
    std::vector<Triplet> trips = {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 3.0}};
    SparseMatrix A(2, 2, trips);

    SparseLU lu;
    lu.setMixedPrecision(true);
    std::vector<Index> basis = {0, 1};
    lu.factorize(A, basis);
    CHECK(lu.mixedPrecision());

    std::vector<Real> c = {3.0, 2.0};
    std::vector<Real> y = c;
    std::vector<Index> nonzeros;
    lu.btran(y, nonzeros);

    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < 2; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
    }

    // Nonzero tracking should report the correct indices.
    CHECK_FALSE(nonzeros.empty());
}

// --------------------------------------------------------------------------
//  BTF and supernodal tests
// --------------------------------------------------------------------------

TEST_CASE("SparseLU: block diagonal matrix triggers BTF", "[lu][btf]") {
    // Build a block-diagonal matrix: two 3x3 blocks.
    // Block 1: rows 0-2, cols 0-2; Block 2: rows 3-5, cols 3-5.
    // BTF should detect 2 blocks and factorize each independently.
    std::vector<Triplet> trips = {
        // Block 1
        {0, 0, 3.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {1, 1, 4.0},
        {1, 2, 1.0},
        {2, 1, 1.0},
        {2, 2, 2.0},
        // Block 2
        {3, 3, 5.0},
        {3, 4, 2.0},
        {4, 3, 1.0},
        {4, 4, 3.0},
        {4, 5, 1.0},
        {5, 4, 1.0},
        {5, 5, 4.0},
    };
    SparseMatrix A(6, 6, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2, 3, 4, 5};
    lu.factorize(A, basis);

    SECTION("FTRAN round-trip") {
        std::vector<Real> b = {1.0, -2.0, 3.0, 4.0, -1.0, 2.0};
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < 6; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
        }
    }

    SECTION("BTRAN round-trip") {
        std::vector<Real> c = {2.0, -1.0, 0.5, 3.0, -2.0, 1.0};
        std::vector<Real> y = c;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < 6; ++i) {
            CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
        }
    }
}

TEST_CASE("SparseLU: block upper-triangular matrix triggers BTF", "[lu][btf]") {
    // B = [[A11, A12],
    //      [0,   A22]]
    // Block A11 (rows 0-1, cols 0-1), A12 (rows 0-1, cols 2-3), A22 (rows 2-3, cols 2-3).
    std::vector<Triplet> trips = {
        // A11
        {0, 0, 3.0},
        {0, 1, 1.0},
        {1, 0, 1.0},
        {1, 1, 4.0},
        // A12 (off-diagonal coupling)
        {0, 2, 2.0},
        {1, 3, 1.0},
        // A22
        {2, 2, 5.0},
        {2, 3, 1.0},
        {3, 2, 2.0},
        {3, 3, 3.0},
    };
    SparseMatrix A(4, 4, trips);

    SparseLU lu;
    std::vector<Index> basis = {0, 1, 2, 3};
    lu.factorize(A, basis);

    SECTION("FTRAN round-trip") {
        std::vector<Real> b = {1.0, 2.0, 3.0, -1.0};
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < 4; ++i) {
            CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
        }
    }

    SECTION("BTRAN round-trip") {
        std::vector<Real> c = {-1.0, 3.0, 2.0, -2.0};
        std::vector<Real> y = c;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < 4; ++i) {
            CHECK_THAT(Bty[i], WithinAbs(c[i], 1e-10));
        }
    }
}

TEST_CASE("SparseLU: BTF with update", "[lu][btf]") {
    // Block diagonal + extra columns for updates.
    std::vector<Triplet> trips = {
        // Block 1
        {0, 0, 2.0},
        {1, 1, 3.0},
        // Block 2
        {2, 2, 4.0},
        {3, 3, 5.0},
        // Extra columns for swaps
        {0, 4, 1.0},
        {1, 4, 1.0},
        {2, 4, 1.0},
        {3, 4, 1.0},
        {0, 5, 2.0},
        {3, 5, 3.0},
    };
    SparseMatrix A(4, 6, trips);

    SparseLU lu;
    lu.setMaxUpdates(100);
    std::vector<Index> basis = {0, 1, 2, 3};
    lu.factorize(A, basis);

    // Verify initial factorization.
    std::vector<Real> b = {1.0, 2.0, 3.0, 4.0};
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 4; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
    }

    // Update: replace column 1 with column 4.
    auto c = A.col(4);
    std::vector<Index> idx(c.indices.begin(), c.indices.end());
    std::vector<Real> val(c.values.begin(), c.values.end());
    lu.update(1, idx, val);
    basis[1] = 4;

    // Verify after update.
    x = b;
    lu.ftran(x);
    Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 4; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-10));
    }
}

TEST_CASE("SparseLU: larger block structure for BTF", "[lu][btf]") {
    // 20x20 matrix with 4 diagonal blocks of size 5.
    constexpr Index n = 20;
    constexpr Index block_size = 5;
    std::vector<Triplet> trips;

    for (Index b = 0; b < n / block_size; ++b) {
        Index base = b * block_size;
        for (Index i = 0; i < block_size; ++i) {
            // Diagonal
            trips.push_back({base + i, base + i, 4.0 + static_cast<Real>(i)});
            // Off-diagonal within block
            if (i + 1 < block_size) {
                trips.push_back({base + i, base + i + 1, 1.0});
                trips.push_back({base + i + 1, base + i, -0.5});
            }
        }
    }

    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);

    std::vector<Real> rhs(n);
    for (Index i = 0; i < n; ++i) {
        rhs[i] = static_cast<Real>(i + 1);
    }

    // FTRAN round-trip.
    std::vector<Real> x = rhs;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(rhs[i], 1e-9));
    }

    // BTRAN round-trip.
    std::vector<Real> y = rhs;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(rhs[i], 1e-9));
    }
}

TEST_CASE("SparseLU: upper triangular matrix with BTF", "[lu][btf]") {
    // Upper triangular 20x20 matrix -- ideal case for BTF (n blocks of size 1).
    constexpr Index n = 20;
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 2.0 + static_cast<Real>(i)});
        for (Index j = i + 1; j < std::min(i + 3, n); ++j) {
            trips.push_back({i, j, 0.5});
        }
    }
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);

    std::vector<Real> b(n);
    for (Index i = 0; i < n; ++i) {
        b[i] = static_cast<Real>((i % 3) - 1);
    }

    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-9));
    }

    std::vector<Real> y = b;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(b[i], 1e-9));
    }
}

TEST_CASE("SparseLU: BTF with permuted block structure", "[lu][btf]") {
    // The rows and columns of a block-diagonal matrix are shuffled.
    // BTF should still detect the block structure.
    // Block 1: rows {0,2,4}, cols {1,3,5}
    // Block 2: rows {1,3,5}, cols {0,2,4}
    // (After BTF reordering, it should separate into two 3x3 blocks.)
    std::vector<Triplet> trips = {
        // Block 1: rows 0,2,4 with cols 1,3,5
        {0, 1, 3.0},
        {0, 3, 1.0},
        {2, 1, 1.0},
        {2, 3, 4.0},
        {2, 5, 1.0},
        {4, 3, 1.0},
        {4, 5, 2.0},
        // Block 2: rows 1,3,5 with cols 0,2,4
        {1, 0, 5.0},
        {1, 2, 2.0},
        {3, 0, 1.0},
        {3, 2, 3.0},
        {3, 4, 1.0},
        {5, 2, 1.0},
        {5, 4, 4.0},
    };
    SparseMatrix A(6, 6, trips);
    std::vector<Index> basis = {0, 1, 2, 3, 4, 5};

    SparseLU lu;
    lu.factorize(A, basis);

    std::vector<Real> b = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < 6; ++i) {
        CHECK_THAT(Bx[i], WithinAbs(b[i], 1e-9));
    }

    std::vector<Real> y = b;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < 6; ++i) {
        CHECK_THAT(Bty[i], WithinAbs(b[i], 1e-9));
    }
}

// --------------------------------------------------------------------------
//  BTF block-wise elimination and supernodal panels above the real thresholds
//
//  The guards inside SparseLU::factorize only fire on genuinely large bases
//  (SparseLU::kBtfMinDim for BTF, SparseLU::kSupernodeDetectMinDim for
//  supernodes), so the cases below are sized above those thresholds. They also
//  assert which path was taken, so a silent fallback cannot pass unnoticed.
// --------------------------------------------------------------------------

namespace {

// A basis whose pattern decomposes into `num_blocks` strongly connected
// components of `block_size` each, chained block-to-block so the matrix is
// block triangular but not block diagonal. Rows and columns are scattered by
// fixed coprime-stride permutations, so the block structure is only recoverable
// by an actual BTF decomposition and not from the input ordering.
//
// The fixture is deliberately adversarial for pivot confinement. Earlier blocks
// are dense and later blocks sparse, and the coupling entries are large enough
// to clear the |a_ij| >= kPivotTol * max|a_*j| threshold. A later block's rows
// are therefore both admissible and much cheaper by Markowitz count than the
// current block's own rows, so any search path that forgets to exclude inactive
// rows will happily pivot across blocks. A uniform-density fixture does not
// discriminate: the coupling either loses on Markowitz count or gets filtered
// out by the threshold, and cross-block pivots never appear.
struct BlockTriangularBasis {
    Index num_blocks = 0;
    Index block_size = 0;
    Index dim = 0;
    std::vector<Index> row_logical;  // matrix row -> logical index
    std::vector<Index> col_logical;  // matrix column -> logical index
    std::vector<Triplet> triplets;

    [[nodiscard]] Index blockOfRow(Index matrix_row) const {
        return row_logical[static_cast<std::size_t>(matrix_row)] / block_size;
    }
    [[nodiscard]] Index blockOfColumn(Index matrix_col) const {
        return col_logical[static_cast<std::size_t>(matrix_col)] / block_size;
    }
};

BlockTriangularBasis makeBlockTriangularBasis(Index num_blocks, Index block_size) {
    BlockTriangularBasis b;
    b.num_blocks = num_blocks;
    b.block_size = block_size;
    b.dim = num_blocks * block_size;

    // Fixed permutations; the strides are coprime with dim so both are bijections.
    std::vector<Index> row_pos(static_cast<std::size_t>(b.dim));
    std::vector<Index> col_pos(static_cast<std::size_t>(b.dim));
    b.row_logical.assign(static_cast<std::size_t>(b.dim), -1);
    b.col_logical.assign(static_cast<std::size_t>(b.dim), -1);
    for (Index l = 0; l < b.dim; ++l) {
        const Index rp = (7 * l + 13) % b.dim;
        const Index cp = (11 * l + 5) % b.dim;
        row_pos[static_cast<std::size_t>(l)] = rp;
        col_pos[static_cast<std::size_t>(l)] = cp;
        b.row_logical[static_cast<std::size_t>(rp)] = l;
        b.col_logical[static_cast<std::size_t>(cp)] = l;
    }

    auto emit = [&](Index logical_row, Index logical_col, Real v) {
        b.triplets.push_back({row_pos[static_cast<std::size_t>(logical_row)],
                              col_pos[static_cast<std::size_t>(logical_col)], v});
    };

    for (Index blk = 0; blk < num_blocks; ++blk) {
        const Index base = blk * block_size;
        // Diagonal block: a diagonally dominant directed cycle, plus a band
        // whose width shrinks with the block index. Block 0 is the densest and
        // the last block is a bare cycle, which is exactly the shape that
        // tempts Markowitz to reach forward into a later, sparser block.
        const Index band =
            1 + (block_size - 3) * (num_blocks - 1 - blk) / std::max<Index>(1, num_blocks - 1);
        for (Index i = 0; i < block_size; ++i) {
            emit(base + i, base + i, 11.0 + 0.01 * static_cast<Real>(i));
            for (Index d = 1; d <= band; ++d) {
                emit(base + ((i + d) % block_size), base + i, 0.9);
            }
        }
        // Coupling into the previous block: entries at (row in block blk,
        // column in block blk-1). This is the strictly block-lower part; it
        // carries no cycle back, so the blocks stay separate SCCs. The value is
        // above kPivotTol * 11.0, so these entries are admissible pivots on
        // stability grounds and only the block confinement rules them out.
        if (blk > 0) {
            for (Index i = 0; i < block_size; ++i) {
                emit(base + i, base - block_size + i, 2.0);
            }
        }
    }
    return b;
}

// Append a column formed as 3*B_p + B_q (p, q basis positions) to `trips`.
// Replacing basis position p with it keeps the basis nonsingular (the
// transformed column has the value 3 in position p).
void appendCombinationColumn(const SparseMatrix& A, std::span<const Index> basis, Index p, Index q,
                             std::vector<Triplet>& trips, Index new_col) {
    std::vector<Real> dense(static_cast<std::size_t>(A.numRows()), 0.0);
    auto cp = A.col(basis[static_cast<std::size_t>(p)]);
    for (Index k = 0; k < cp.size(); ++k) {
        dense[static_cast<std::size_t>(cp.indices[k])] += 3.0 * cp.values[k];
    }
    auto cq = A.col(basis[static_cast<std::size_t>(q)]);
    for (Index k = 0; k < cq.size(); ++k) {
        dense[static_cast<std::size_t>(cq.indices[k])] += cq.values[k];
    }
    for (Index i = 0; i < A.numRows(); ++i) {
        if (dense[static_cast<std::size_t>(i)] != 0.0) {
            trips.push_back({i, new_col, dense[static_cast<std::size_t>(i)]});
        }
    }
}

// Deterministic pseudo-random right-hand side.
std::vector<Real> makeRhs(Index n, Real seed) {
    std::vector<Real> b(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        b[static_cast<std::size_t>(i)] = std::sin(seed + 0.37 * static_cast<Real>(i)) * 2.0 + 0.5;
    }
    return b;
}

// A basis at dim >= kSupernodeDetectMinDim whose L etas nest: the first
// `panel` elimination steps are singleton rows whose pivot columns hit a
// growing suffix of the trailing rows, so each eta target set contains the
// previous one and the steps collapse into one dense panel.
std::vector<Triplet> makeNestedEtaBasis(Index n, Index panel) {
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
    }
    // Column j (j < panel) has entries in rows [n - panel + j, n).
    for (Index j = 0; j < panel; ++j) {
        for (Index i = n - panel + j; i < n; ++i) {
            trips.push_back({i, j, 0.5});
        }
    }
    // Cycle over the trailing rows/columns [panel, n) so none of them is a
    // singleton column; otherwise Markowitz would pivot them out first and the
    // nested etas would never form.
    for (Index j = panel; j < n; ++j) {
        const Index row = (j + 1 < n) ? j + 1 : panel;
        trips.push_back({row, j, 1.0});
    }
    return trips;
}

}  // namespace

TEST_CASE("SparseLU: BTF confines Markowitz pivoting to diagonal blocks", "[lu][btf]") {
    // dim 120 >= SparseLU::kBtfMinDim, 10 strongly connected blocks of 12.
    const Index num_blocks = 10;
    const Index block_size = 12;
    auto spec = makeBlockTriangularBasis(num_blocks, block_size);
    REQUIRE(spec.dim >= SparseLU::kBtfMinDim);

    SparseMatrix A(spec.dim, spec.dim, spec.triplets);
    std::vector<Index> basis(static_cast<std::size_t>(spec.dim));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.setBtfBlockElimination(true);
    lu.factorize(A, basis);

    SECTION("block structure was detected and used") {
        REQUIRE(lu.numBtfBlocks() == num_blocks);

        auto row_perm = lu.rowPermutation();
        auto col_perm = lu.colPermutation();
        REQUIRE(static_cast<Index>(row_perm.size()) == spec.dim);
        REQUIRE(static_cast<Index>(col_perm.size()) == spec.dim);

        // No cross-block pivot: at every elimination step the pivot row and the
        // pivot column belong to the same diagonal block.
        std::vector<Index> step_block(static_cast<std::size_t>(spec.dim));
        for (Index k = 0; k < spec.dim; ++k) {
            const Index rb = spec.blockOfRow(row_perm[static_cast<std::size_t>(k)]);
            const Index cb = spec.blockOfColumn(
                basis[static_cast<std::size_t>(col_perm[static_cast<std::size_t>(k)])]);
            CHECK(rb == cb);
            step_block[static_cast<std::size_t>(k)] = rb;
        }

        // Each block owns one contiguous run of exactly block_size steps, i.e.
        // a block is fully eliminated before the next one starts.
        std::vector<Index> first_step(static_cast<std::size_t>(num_blocks), -1);
        std::vector<Index> count(static_cast<std::size_t>(num_blocks), 0);
        for (Index k = 0; k < spec.dim; ++k) {
            const auto b = static_cast<std::size_t>(step_block[static_cast<std::size_t>(k)]);
            if (first_step[b] < 0) {
                first_step[b] = k;
            }
            ++count[b];
        }
        for (Index b = 0; b < num_blocks; ++b) {
            const auto bs = static_cast<std::size_t>(b);
            CHECK(count[bs] == block_size);
            for (Index k = first_step[bs]; k < first_step[bs] + block_size; ++k) {
                CHECK(step_block[static_cast<std::size_t>(k)] == b);
            }
        }
    }

    SECTION("FTRAN round-trip") {
        auto b = makeRhs(spec.dim, 0.3);
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < spec.dim; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
        }
    }

    SECTION("BTRAN round-trip") {
        auto c = makeRhs(spec.dim, 1.7);
        std::vector<Real> y = c;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < spec.dim; ++i) {
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(c[static_cast<std::size_t>(i)], 1e-9));
        }
    }
}

TEST_CASE("SparseLU: Forrest-Tomlin updates stay correct after a BTF factorization", "[lu][btf]") {
    const Index num_blocks = 10;
    const Index block_size = 12;
    auto spec = makeBlockTriangularBasis(num_blocks, block_size);

    // Three spare columns to swap in, built from the basis itself so every
    // intermediate basis stays nonsingular.
    const std::array<Index, 3> swap_pos = {5, 40, 100};
    std::vector<Triplet> trips = spec.triplets;
    {
        SparseMatrix base(spec.dim, spec.dim, spec.triplets);
        std::vector<Index> basis0(static_cast<std::size_t>(spec.dim));
        std::iota(basis0.begin(), basis0.end(), 0);
        for (std::size_t u = 0; u < swap_pos.size(); ++u) {
            appendCombinationColumn(base, basis0, swap_pos[u], (swap_pos[u] + 1) % spec.dim, trips,
                                    spec.dim + static_cast<Index>(u));
        }
    }

    SparseMatrix A(spec.dim, spec.dim + static_cast<Index>(swap_pos.size()), trips);
    std::vector<Index> basis(static_cast<std::size_t>(spec.dim));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.setBtfBlockElimination(true);
    lu.factorize(A, basis);
    REQUIRE(lu.numBtfBlocks() == num_blocks);

    // AC4 must fail if the factorization it updates was not block-confined, so
    // assert the confinement here too rather than only round-tripping.
    {
        auto row_perm = lu.rowPermutation();
        auto col_perm = lu.colPermutation();
        for (Index k = 0; k < spec.dim; ++k) {
            const Index rb = spec.blockOfRow(row_perm[static_cast<std::size_t>(k)]);
            const Index cb = spec.blockOfColumn(
                basis[static_cast<std::size_t>(col_perm[static_cast<std::size_t>(k)])]);
            CHECK(rb == cb);
        }
    }

    auto verify = [&](Real seed) {
        auto b = makeRhs(spec.dim, seed);
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < spec.dim; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-8));
        }
        std::vector<Real> y = b;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < spec.dim; ++i) {
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-8));
        }
    };

    verify(0.11);
    for (std::size_t u = 0; u < swap_pos.size(); ++u) {
        const Index entering = spec.dim + static_cast<Index>(u);
        auto c = A.col(entering);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(swap_pos[u], idx, val);
        basis[static_cast<std::size_t>(swap_pos[u])] = entering;
        CHECK(lu.numUpdates() == static_cast<Index>(u) + 1);
        verify(0.11 + 0.9 * static_cast<Real>(u + 1));
    }
}

TEST_CASE("SparseLU: irreducible basis above the BTF threshold falls back to Markowitz",
          "[lu][btf]") {
    // One 120-cycle: a single strongly connected component, so BTF finds no
    // usable decomposition and the standard global Markowitz path is used.
    const Index n = 120;
    REQUIRE(n >= SparseLU::kBtfMinDim);
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 5.0});
        trips.push_back({(i + 1) % n, i, 1.0});
    }
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.setBtfBlockElimination(true);
    lu.factorize(A, basis);

    CHECK(lu.numBtfBlocks() == 1);

    auto b = makeRhs(n, 2.5);
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }

    std::vector<Real> y = b;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
}

TEST_CASE("SparseLU: nested eta patterns form dense supernodal panels", "[lu][supernodal]") {
    // dim 80 >= SparseLU::kSupernodeDetectMinDim (and below kBtfMinDim, so BTF
    // stays out of the way).
    const Index n = 80;
    const Index panel = 30;
    REQUIRE(n >= SparseLU::kSupernodeDetectMinDim);
    auto trips = makeNestedEtaBasis(n, panel);
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);

    // The accelerated path must actually have been taken: supernodes are only
    // recorded when they reach SparseLU::kSupernodeMinWidth columns.
    REQUIRE(lu.numSupernodes() >= 1);
    CHECK(lu.numBtfBlocks() == 1);

    // Reference factorization forced onto the scalar eta path.
    SparseLU scalar_lu;
    scalar_lu.setSupernodalEnabled(false);
    scalar_lu.factorize(A, basis);
    REQUIRE(scalar_lu.numSupernodes() == 0);

    auto b = makeRhs(n, 0.9);

    SECTION("FTRAN round-trips and matches the scalar eta path") {
        std::vector<Real> x = b;
        lu.ftran(x);
        std::vector<Real> x_scalar = b;
        scalar_lu.ftran(x_scalar);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-10));
            CHECK_THAT(x[static_cast<std::size_t>(i)],
                       WithinRel(x_scalar[static_cast<std::size_t>(i)], 1e-13) ||
                           WithinAbs(x_scalar[static_cast<std::size_t>(i)], 1e-300));
        }
    }

    SECTION("BTRAN round-trips and matches the scalar eta path") {
        std::vector<Real> y = b;
        lu.btran(y);
        std::vector<Real> y_scalar = b;
        scalar_lu.btran(y_scalar);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-10));
            CHECK_THAT(y[static_cast<std::size_t>(i)],
                       WithinRel(y_scalar[static_cast<std::size_t>(i)], 1e-13) ||
                           WithinAbs(y_scalar[static_cast<std::size_t>(i)], 1e-300));
        }
    }

    SECTION("BTRAN with nonzero tracking matches the scalar eta path") {
        std::vector<Real> y = b;
        std::vector<Index> nz;
        lu.btran(y, nz);
        std::vector<Real> y_scalar = b;
        std::vector<Index> nz_scalar;
        scalar_lu.btran(y_scalar, nz_scalar);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(y[static_cast<std::size_t>(i)],
                       WithinRel(y_scalar[static_cast<std::size_t>(i)], 1e-13) ||
                           WithinAbs(y_scalar[static_cast<std::size_t>(i)], 1e-300));
        }
    }
}

TEST_CASE("SparseLU: Forrest-Tomlin updates stay correct after a supernodal factorization",
          "[lu][supernodal]") {
    const Index n = 80;
    const Index panel = 30;
    auto trips = makeNestedEtaBasis(n, panel);

    const std::array<Index, 3> swap_pos = {2, 35, 70};
    {
        SparseMatrix base(n, n, trips);
        std::vector<Index> basis0(static_cast<std::size_t>(n));
        std::iota(basis0.begin(), basis0.end(), 0);
        for (std::size_t u = 0; u < swap_pos.size(); ++u) {
            appendCombinationColumn(base, basis0, swap_pos[u], (swap_pos[u] + 1) % n, trips,
                                    n + static_cast<Index>(u));
        }
    }

    SparseMatrix A(n, n + static_cast<Index>(swap_pos.size()), trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);
    REQUIRE(lu.numSupernodes() >= 1);

    auto verify = [&](Real seed) {
        auto b = makeRhs(n, seed);
        std::vector<Real> x = b;
        lu.ftran(x);
        auto Bx = denseMultiply(A, basis, x);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
        }
        std::vector<Real> y = b;
        lu.btran(y);
        auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
        }
    };

    verify(0.2);
    for (std::size_t u = 0; u < swap_pos.size(); ++u) {
        const Index entering = n + static_cast<Index>(u);
        auto c = A.col(entering);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(swap_pos[u], idx, val);
        basis[static_cast<std::size_t>(swap_pos[u])] = entering;
        verify(0.2 + 0.8 * static_cast<Real>(u + 1));
    }
}

TEST_CASE("SparseLU: basis without nested etas takes the scalar L-solve", "[lu][supernodal]") {
    // Tridiagonal at dim 80: above kSupernodeDetectMinDim, but consecutive eta
    // patterns are single, disjoint targets, so no supernode reaches
    // kSupernodeMinWidth and the scalar eta path is used.
    const Index n = 80;
    REQUIRE(n >= SparseLU::kSupernodeDetectMinDim);
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 4.0});
        if (i + 1 < n) {
            trips.push_back({i + 1, i, 1.0});
            trips.push_back({i, i + 1, 1.0});
        }
    }
    SparseMatrix A(n, n, trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);

    CHECK(lu.numSupernodes() == 0);

    auto b = makeRhs(n, 3.1);
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }

    std::vector<Real> y = b;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
}

TEST_CASE("SparseLU: BTF block-wise elimination is off by default", "[lu][btf]") {
    // Same block-structured basis as the confinement test, but with the default
    // configuration. Block-wise elimination is opt-in pending the #179
    // benchmark (see SparseLU::setBtfBlockElimination), so the factorization
    // must take the single global Markowitz pass and still round-trip.
    auto spec = makeBlockTriangularBasis(10, 12);
    SparseMatrix A(spec.dim, spec.dim, spec.triplets);
    std::vector<Index> basis(static_cast<std::size_t>(spec.dim));
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    CHECK_FALSE(lu.btfBlockElimination());
    lu.factorize(A, basis);

    // Not confined: one global pass, even though the pattern has 10 blocks.
    CHECK(lu.numBtfBlocks() == 1);

    auto b = makeRhs(spec.dim, 0.44);
    std::vector<Real> x = b;
    lu.ftran(x);
    auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < spec.dim; ++i) {
        CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }

    std::vector<Real> y = b;
    lu.btran(y);
    auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < spec.dim; ++i) {
        CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
}

// ---------------------------------------------------------------------------
//  Pattern solves (#363): ftranSparse / btranSparse / updateFromFtranColumn
//  by pattern against the dense solves, each kernel forced.
// ---------------------------------------------------------------------------

namespace {

// A random sparse, diagonally dominant n x n basis (columns 0..n-1) plus
// `extra` entering columns n..n+extra-1, so updates have columns to bring in.
SparseMatrix randomSparseBasis(Index n, Index extra, unsigned seed, Real scale = 1.0) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n + extra; ++j) {
        const Index diag = j < n ? j : row_dist(rng);
        trips.push_back({diag, j, scale * (4.0 + val_dist(rng))});
        for (int e = 0; e < 2; ++e) {
            const Index r = row_dist(rng);
            if (r != diag) {
                trips.push_back({r, j, scale * 0.5 * val_dist(rng)});
            }
        }
    }
    return SparseMatrix(n, n + extra, trips);
}

// Checks one pattern solve result: no duplicates, every nonzero listed.
void checkPattern(std::span<const Real> x, std::span<const Index> pattern) {
    std::vector<char> listed(x.size(), 0);
    for (Index i : pattern) {
        REQUIRE(i >= 0);
        REQUIRE(static_cast<std::size_t>(i) < x.size());
        CHECK(listed[static_cast<std::size_t>(i)] == 0);
        listed[static_cast<std::size_t>(i)] = 1;
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (x[i] != 0.0) {
            CHECK(listed[i] == 1);
        }
    }
}

void checkClose(std::span<const Real> got, std::span<const Real> want) {
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK_THAT(got[i], WithinAbs(want[i], 1e-10 * std::max(1.0, std::abs(want[i]))));
    }
}

}  // namespace

TEST_CASE("SparseLU: pattern solves match the dense solves", "[lu][hypersparse]") {
    constexpr Index n = 400;
    constexpr Index extra = 40;
    const auto kernel = GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse,
                                 SparseLU::SolveKernel::AlwaysDense, SparseLU::SolveKernel::Auto);
    CAPTURE(static_cast<int>(kernel));

    const SparseMatrix A = randomSparseBasis(n, extra, 12345U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    // `lu` solves by pattern under the kernel tested; `ref` densely, scalar.
    // Both in FP64: the mixed-precision solves bypass the pattern kernels.
    SparseLU lu;
    lu.setSolveKernel(kernel);
    SparseLU ref;
    ref.setSolveKernel(SparseLU::SolveKernel::AlwaysDense);
    ref.setSupernodalEnabled(false);
    lu.factorize(A, basis);
    ref.factorize(A, basis);

    std::mt19937 rng(777U);
    std::uniform_int_distribution<Index> pos_dist(0, n - 1);

    auto checkSolves = [&]() {
        for (int trial = 0; trial < 8; ++trial) {
            // 1 to 4 nonzeros, one listed twice to check the input may repeat.
            std::vector<Real> x(n, 0.0);
            std::vector<Index> pattern;
            const int nnz = 1 + trial % 4;
            for (int e = 0; e < nnz; ++e) {
                const Index i = pos_dist(rng);
                if (x[static_cast<std::size_t>(i)] == 0.0) {
                    pattern.push_back(i);
                }
                x[static_cast<std::size_t>(i)] = 1.0 + e;
            }
            pattern.push_back(pattern.front());
            std::vector<Real> want = x;
            ref.ftran(want);
            std::vector<Real> got = x;
            std::vector<Index> got_pattern = pattern;
            lu.ftranSparse(got, got_pattern);
            checkPattern(got, got_pattern);
            checkClose(got, want);

            want = x;
            ref.btran(want);
            got = x;
            got_pattern = pattern;
            lu.btranSparse(got, got_pattern);
            checkPattern(got, got_pattern);
            checkClose(got, want);

            // The dense entry points go through the same engine.
            got = x;
            lu.ftran(got);
            ref.ftran(x);
            checkClose(got, x);
        }
    };

    checkSolves();
    // Updates: `lu` by the FTRAN column's pattern, `ref` from the dense column.
    for (Index u = 0; u < 30; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> col_pattern;
        for (Index i = 0; i < n; ++i) {
            if (col[static_cast<std::size_t>(i)] != 0.0) {
                col_pattern.push_back(i);
            }
        }
        std::vector<Real> ref_col = col;
        ref.ftran(ref_col);
        lu.ftranSparse(col, col_pattern);
        checkPattern(col, col_pattern);
        checkClose(col, ref_col);
        // The column's largest entry leaves, so the swap is well conditioned.
        const auto pivot_pos = static_cast<Index>(
            std::max_element(ref_col.begin(), ref_col.end(),
                             [](Real a, Real b) { return std::abs(a) < std::abs(b); }) -
            ref_col.begin());
        lu.updateFromFtranColumn(pivot_pos, col, col_pattern);
        ref.updateFromFtranColumn(pivot_pos, ref_col);
        basis[static_cast<std::size_t>(pivot_pos)] = entering;
    }
    REQUIRE(lu.numUpdates() > 5);
    checkSolves();

    // The updated factors still solve the updated basis.
    std::vector<Real> b(n, 0.0);
    b[3] = 1.0;
    b[200] = -2.0;
    std::vector<Index> b_pattern = {3, 200};
    std::vector<Real> x = b;
    lu.ftranSparse(x, b_pattern);
    const auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
    std::vector<Real> y = b;
    b_pattern = {3, 200};
    lu.btranSparse(y, b_pattern);
    checkPattern(y, b_pattern);
    const auto Bty = denseMultiplyTranspose(A, basis, y);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
}

TEST_CASE("SparseLU: pattern solves through dense-stored update etas", "[lu][hypersparse]") {
    // Entering columns that are full make FTRAN columns dense enough (past
    // kFtDenseThreshold of a dimension >= kFtDenseMinDim) to be stored dense.
    constexpr Index n = 600;
    constexpr Index extra = 6;
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse, SparseLU::SolveKernel::Auto);
    CAPTURE(static_cast<int>(kernel));
    std::mt19937 rng(4242U);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 4.0 + val_dist(rng)});
        if (j + 7 < n) {
            trips.push_back({j + 7, j, 0.5 * val_dist(rng)});
        }
    }
    for (Index j = n; j < n + extra; ++j) {
        for (Index i = 0; i < n; ++i) {
            trips.push_back({i, j, (i == j - n ? 8.0 : 0.0) + 0.1 * val_dist(rng)});
        }
    }
    const SparseMatrix A(n, n + extra, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setSolveKernel(kernel);
    lu.factorize(A, basis);
    for (Index u = 0; u < extra; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern(n);
        std::iota(pattern.begin(), pattern.end(), 0);
        lu.ftranSparse(col, pattern);
        checkPattern(col, pattern);
        REQUIRE(pattern.size() >= static_cast<std::size_t>(0.9 * n));
        lu.updateFromFtranColumn(u, col, pattern);
        basis[static_cast<std::size_t>(u)] = entering;
    }
    REQUIRE(lu.numUpdates() == extra);
    // Each unit right-hand side passes the dense etas both ways.
    for (Index k : {0, 3, 299, 599}) {
        std::vector<Real> b(n, 0.0);
        b[static_cast<std::size_t>(k)] = 1.0;
        std::vector<Real> x = b;
        std::vector<Index> pattern = {k};
        lu.ftranSparse(x, pattern);
        checkPattern(x, pattern);
        const auto Bx = denseMultiply(A, basis, x);
        std::vector<Real> y = b;
        pattern = {k};
        lu.btranSparse(y, pattern);
        checkPattern(y, pattern);
        const auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
        }
    }
}

TEST_CASE("SparseLU: BTRAN by the etas' rows matches by their columns on repeated pivots",
          "[lu][hypersparse]") {
    // Updates that keep replacing the same few positions, so values an eta
    // writes are read only down to the previous eta pivoting there, and some
    // full entering columns, so dense-stored etas sit among the sparse ones.
    // Two rounds of updates with a refactorization between them, so the
    // row-wise copy is rebuilt from a clean state.
    constexpr Index n = 600;
    constexpr Index num_updates = 40;
    constexpr Index num_entering = 2 * num_updates;
    constexpr std::array<Index, 5> kPivots = {5, 17, 99, 5, 300};
    std::mt19937 rng(2026U);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 4.0 + val_dist(rng)});
        for (int e = 0; e < 2; ++e) {
            const Index r = row_dist(rng);
            if (r != j) {
                trips.push_back({r, j, 0.5 * val_dist(rng)});
            }
        }
    }
    for (Index u = 0; u < num_entering; ++u) {
        const Index j = n + u;
        const Index p = kPivots[static_cast<std::size_t>(u % 5)];
        if (u % 10 == 3) {
            for (Index i = 0; i < n; ++i) {
                trips.push_back({i, j, (i == p ? 8.0 : 0.0) + 0.1 * val_dist(rng)});
            }
            continue;
        }
        trips.push_back({p, j, 4.0 + val_dist(rng)});
        for (int e = 0; e < 3; ++e) {
            const Index r = row_dist(rng);
            if (r != p) {
                trips.push_back({r, j, 0.5 * val_dist(rng)});
            }
        }
    }
    const SparseMatrix A(n, n + num_entering, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse, SparseLU::SolveKernel::Auto);
    CAPTURE(static_cast<int>(kernel));
    SparseLU lu;
    lu.setSolveKernel(kernel);
    SparseLU ref;
    ref.setSolveKernel(SparseLU::SolveKernel::AlwaysDense);

    // Brings in entering columns first..first+num_updates-1.
    auto applyUpdates = [&](Index first) {
        for (Index u = first; u < first + num_updates; ++u) {
            const Index entering = n + u;
            const Index p = kPivots[static_cast<std::size_t>(u % 5)];
            std::vector<Real> col = denseColumn(A, entering);
            std::vector<Index> col_pattern;
            for (Index i = 0; i < n; ++i) {
                if (col[static_cast<std::size_t>(i)] != 0.0) {
                    col_pattern.push_back(i);
                }
            }
            std::vector<Real> ref_col = col;
            ref.ftran(ref_col);
            REQUIRE(std::abs(ref_col[static_cast<std::size_t>(p)]) > 0.1);
            lu.ftranSparse(col, col_pattern);
            checkClose(col, ref_col);
            lu.updateFromFtranColumn(p, col, col_pattern);
            ref.updateFromFtranColumn(p, ref_col);
            basis[static_cast<std::size_t>(p)] = entering;
        }
        REQUIRE(lu.numUpdates() == num_updates);
    };

    std::uniform_int_distribution<Index> pos_dist(0, n - 1);
    auto checkBtran = [&]() {
        std::vector<std::vector<Index>> rhs_patterns = {{5}, {17}, {99, 300}, {0}, {599}};
        for (int trial = 0; trial < 10; ++trial) {
            rhs_patterns.push_back({pos_dist(rng), pos_dist(rng), pos_dist(rng)});
        }
        for (const auto& rhs_pattern : rhs_patterns) {
            std::vector<Real> b(n, 0.0);
            std::vector<Index> pattern;
            for (Index i : rhs_pattern) {
                if (b[static_cast<std::size_t>(i)] == 0.0) {
                    pattern.push_back(i);
                }
                b[static_cast<std::size_t>(i)] = 1.5 + val_dist(rng);
            }
            // The input may list a position twice, and one holding zero.
            pattern.push_back(pattern.front());
            Index zero_pos = 1;
            while (b[static_cast<std::size_t>(zero_pos)] != 0.0) {
                ++zero_pos;
            }
            pattern.push_back(zero_pos);
            std::vector<Real> want = b;
            ref.btran(want);
            std::vector<Real> got = b;
            lu.btranSparse(got, pattern);
            checkPattern(got, pattern);
            checkClose(got, want);
            const auto Bty = denseMultiplyTranspose(A, basis, got);
            for (Index i = 0; i < n; ++i) {
                CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                           WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
            }
        }
    };

    lu.factorize(A, basis);
    ref.factorize(A, basis);
    applyUpdates(0);
    checkBtran();
    lu.factorize(A, basis);
    ref.factorize(A, basis);
    applyUpdates(num_updates);
    checkBtran();
}

TEST_CASE("SparseLU: hyper-sparse stage falls back to the dense kernel past its reach limit",
          "[lu][hypersparse]") {
    // A bidiagonal basis: FTRAN of e_0 and BTRAN of e_{n-1} fill every
    // position, so the reach from one seed (which Auto starts hyper-sparse on)
    // outgrows the limit and the stage finishes on the dense kernel.
    constexpr Index n = 400;
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 2.0});
        if (j + 1 < n) {
            trips.push_back({j + 1, j, -1.0});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.factorize(A, basis);
    REQUIRE(lu.solveKernel() == SparseLU::SolveKernel::Auto);
    for (Index k : {Index{0}, n - 1}) {
        std::vector<Real> b(n, 0.0);
        b[static_cast<std::size_t>(k)] = 1.0;
        std::vector<Real> x = b;
        std::vector<Index> pattern = {k};
        lu.ftranSparse(x, pattern);
        checkPattern(x, pattern);
        const auto Bx = denseMultiply(A, basis, x);
        std::vector<Real> y = b;
        std::vector<Index> y_pattern = {k};
        lu.btranSparse(y, y_pattern);
        checkPattern(y, y_pattern);
        const auto Bty = denseMultiplyTranspose(A, basis, y);
        for (Index i = 0; i < n; ++i) {
            CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
            CHECK_THAT(Bty[static_cast<std::size_t>(i)],
                       WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
        }
    }
    std::vector<Real> x(n, 0.0);
    x[0] = 1.0;
    std::vector<Index> pattern = {0};
    lu.ftranSparse(x, pattern);
    CHECK(pattern.size() > static_cast<std::size_t>(n / 2));
}

TEST_CASE("SparseLU: hyper-sparse solves stay correct when the mark epoch wraps",
          "[lu][hypersparse]") {
    // Two chains that never meet. The first chain's marks stay from the first
    // solve while solves on the second use up the 16-bit epochs (one per
    // stage); the first chain's next solves then run on the ids those marks
    // carry, and would skip its nodes had the wrap not cleared them.
    constexpr Index half = 8;
    constexpr Index n = 2 * half;
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 2.0});
        if (j % half + 1 < half) {
            trips.push_back({j + 1, j, -1.0});
            trips.push_back({j, j + 1, 0.5});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setSolveKernel(SparseLU::SolveKernel::AlwaysHyperSparse);
    lu.factorize(A, basis);
    const auto solve = [&](Index k) {
        std::vector<Real> x(n, 0.0);
        x[static_cast<std::size_t>(k)] = 1.0;
        std::vector<Index> pattern = {k};
        lu.ftranSparse(x, pattern);
        return x;
    };
    const std::vector<Real> first = solve(0);
    const std::vector<Real> second = solve(half);
    constexpr int kSolvesPerWrap = 65536 / 2;
    int wrong = 0;
    for (int i = 0; i < kSolvesPerWrap - 8; ++i) {
        wrong += solve(half) == second ? 0 : 1;
    }
    for (int i = 0; i < 16; ++i) {
        // A copy each, so that no solve refreshes the first chain's marks.
        const SparseLU before = lu;
        wrong += solve(0) == first ? 0 : 1;
        lu = before;
        wrong += solve(half) == second ? 0 : 1;
    }
    CHECK(wrong == 0);
}

TEST_CASE("SparseLU: update() by pattern matches the dense FTRAN column", "[lu][hypersparse]") {
    constexpr Index n = 300;
    const SparseMatrix A = randomSparseBasis(n, 20, 99U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setSolveKernel(SparseLU::SolveKernel::AlwaysHyperSparse);
    SparseLU ref;
    ref.setSolveKernel(SparseLU::SolveKernel::AlwaysDense);
    lu.factorize(A, basis);
    ref.factorize(A, basis);
    for (Index u = 0; u < 20; ++u) {
        const Index entering = n + u;
        std::vector<Real> d = denseColumn(A, entering);
        ref.ftran(d);
        const auto pivot_pos = static_cast<Index>(
            std::max_element(d.begin(), d.end(),
                             [](Real a, Real b) { return std::abs(a) < std::abs(b); }) -
            d.begin());
        auto c = A.col(entering);
        std::vector<Index> idx(c.indices.begin(), c.indices.end());
        std::vector<Real> val(c.values.begin(), c.values.end());
        lu.update(pivot_pos, idx, val);
        ref.updateFromFtranColumn(pivot_pos, d);
        basis[static_cast<std::size_t>(pivot_pos)] = entering;
    }
    REQUIRE(lu.numUpdates() > 5);
    for (Index i = 0; i < n; i += 37) {
        std::vector<Real> want(n, 0.0);
        want[static_cast<std::size_t>(i)] = 1.0;
        std::vector<Real> got = want;
        std::vector<Index> pattern = {i};
        ref.btran(want);
        lu.btranSparse(got, pattern);
        checkPattern(got, pattern);
        checkClose(got, want);
    }
}

TEST_CASE("SparseLU: spare room in U's rows changes no solve result", "[lu][hypersparse]") {
    // The row-wise copy (dense FTRAN, every BTRAN) is read with and without
    // gaps between its rows (#542); the column-wise copy (hyper-sparse FTRAN)
    // stays packed but is built from the gapped rows. The arithmetic is the
    // same, so the results match exactly. Under mixed precision the pattern
    // solves take the FP32 dense path whatever the kernel.
    constexpr Index n = 300;
    constexpr Index extra = 30;
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse, SparseLU::SolveKernel::AlwaysDense);
    const bool mixed = GENERATE(false, true);
    const bool lookup = GENERATE(false, true);
    CAPTURE(static_cast<int>(kernel), mixed, lookup);

    const SparseMatrix A = randomSparseBasis(n, extra, 4242U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    SparseLU ref;
    lu.setURowSpare(5);
    REQUIRE(lu.uRowSpare() == 5);
    REQUIRE(ref.uRowSpare() == 0);
    for (SparseLU* f : {&lu, &ref}) {
        f->setSolveKernel(kernel);
        f->setMixedPrecision(mixed);
        f->factorize(A, basis);
    }
    // `ref` is packed, so its capacity is U's nonzeros; `lu` has 5 more per row.
    REQUIRE(lu.uRowCapacityForTesting() == ref.uRowCapacityForTesting() + 5U * n);
    if (lookup) {
        lu.forceUOrderLookupForTesting();
    }

    std::mt19937 rng(99U);
    std::uniform_int_distribution<Index> pos_dist(0, n - 1);
    auto checkSame = [&]() {
        for (int trial = 0; trial < 6; ++trial) {
            std::vector<Real> x(n, 0.0);
            std::vector<Index> pattern;
            for (int e = 0; e < 1 + trial; ++e) {
                const Index i = pos_dist(rng);
                if (x[static_cast<std::size_t>(i)] == 0.0) {
                    pattern.push_back(i);
                }
                x[static_cast<std::size_t>(i)] = 1.0 + e;
            }
            std::vector<Real> got = x;
            std::vector<Real> want = x;
            lu.ftran(got);
            ref.ftran(want);
            CHECK(got == want);
            got = x;
            want = x;
            lu.btran(got);
            ref.btran(want);
            CHECK(got == want);
            got = x;
            want = x;
            std::vector<Index> got_pattern = pattern;
            std::vector<Index> want_pattern = pattern;
            lu.ftranSparse(got, got_pattern);
            ref.ftranSparse(want, want_pattern);
            CHECK(got == want);
            CHECK(got_pattern == want_pattern);
            got = x;
            want = x;
            got_pattern = pattern;
            want_pattern = pattern;
            lu.btranSparse(got, got_pattern);
            ref.btranSparse(want, want_pattern);
            CHECK(got == want);
            CHECK(got_pattern == want_pattern);
        }
    };

    checkSame();
    for (Index u = 0; u < 20; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        lu.ftran(col);
        const auto pivot_pos = static_cast<Index>(
            std::max_element(col.begin(), col.end(),
                             [](Real a, Real b) { return std::abs(a) < std::abs(b); }) -
            col.begin());
        lu.updateFromFtranColumn(pivot_pos, col);
        ref.updateFromFtranColumn(pivot_pos, col);
        basis[static_cast<std::size_t>(pivot_pos)] = entering;
    }
    checkSame();

    // Refactorize the updated basis: the row-wise copy is laid out again
    // over arrays that already hold the first factorization's gaps.
    lu.factorize(A, basis);
    ref.factorize(A, basis);
    REQUIRE(lu.uRowCapacityForTesting() == ref.uRowCapacityForTesting() + 5U * n);
    if (lookup) {
        lu.forceUOrderLookupForTesting();
    }
    checkSame();
    std::vector<Real> b(n, 0.0);
    b[7] = 1.0;
    b[150] = -3.0;
    std::vector<Real> x = b;
    lu.ftran(x);
    const auto Bx = denseMultiply(A, basis, x);
    for (Index i = 0; i < n; ++i) {
        CHECK_THAT(Bx[static_cast<std::size_t>(i)],
                   WithinAbs(b[static_cast<std::size_t>(i)], 1e-9));
    }
}

namespace {

// Every solve of `lu` against a fresh factorization of `basis`: the dense
// and pattern FTRAN and BTRAN of a few sparse right-hand sides.
void checkAgainstFresh(const SparseLU& lu, const SparseMatrix& A, std::span<const Index> basis,
                       std::mt19937& rng) {
    const auto n = static_cast<Index>(basis.size());
    SparseLU ref;
    ref.factorize(A, basis);
    std::uniform_int_distribution<Index> pos_dist(0, n - 1);
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<Real> x(static_cast<std::size_t>(n), 0.0);
        std::vector<Index> pattern;
        for (int e = 0; e < 1 + 2 * trial; ++e) {
            const Index i = pos_dist(rng);
            if (x[static_cast<std::size_t>(i)] == 0.0) {
                pattern.push_back(i);
            }
            x[static_cast<std::size_t>(i)] = 1.0 + e;
        }
        for (const bool transpose : {false, true}) {
            std::vector<Real> want = x;
            transpose ? ref.btran(want) : ref.ftran(want);
            std::vector<Real> got = x;
            transpose ? lu.btran(got) : lu.ftran(got);
            checkClose(got, want);
            got = x;
            std::vector<Index> got_pattern = pattern;
            transpose ? lu.btranSparse(got, got_pattern) : lu.ftranSparse(got, got_pattern);
            checkPattern(got, got_pattern);
            checkClose(got, want);
        }
    }
}

Index largestEntry(std::span<const Real> col) {
    return static_cast<Index>(
        std::max_element(col.begin(), col.end(),
                         [](Real a, Real b) { return std::abs(a) < std::abs(b); }) -
        col.begin());
}

}  // namespace

TEST_CASE("SparseLU: Forrest-Tomlin updates match a fresh factorization", "[lu][forrest_tomlin]") {
    // B^-1 after many updates against a factorization of the updated basis,
    // for each way an update gets its spike and row ep: kept from the
    // FTRAN of the column and the BTRAN of the pivot row (the dual simplex),
    // from update() (spike kept, ep computed), or computed from the FTRAN'd
    // column alone (updateFromFtranColumn without Spike::Keep).
    constexpr Index n = 300;
    constexpr Index extra = 200;
    constexpr Index num_updates = 150;
    enum class Source : uint8_t { Kept, Update, Computed };
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::Auto, SparseLU::SolveKernel::AlwaysHyperSparse,
                 SparseLU::SolveKernel::AlwaysDense);
    const auto source = GENERATE(Source::Kept, Source::Update, Source::Computed);
    CAPTURE(static_cast<int>(kernel), static_cast<int>(source));

    const SparseMatrix A = randomSparseBasis(n, extra, 777U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.setMaxUpdates(1000);
    lu.setSolveKernel(kernel);
    // Mixed precision is asked for but stays off under Forrest-Tomlin.
    lu.setMixedPrecision(true);
    lu.factorize(A, basis);
    REQUIRE(lu.forrestTomlin());
    REQUIRE_FALSE(lu.mixedPrecision());
    // At least kFtURowSpare spare slots per row.
    SparseLU packed;
    packed.factorize(A, basis);
    REQUIRE(lu.uRowCapacityForTesting() ==
            packed.uRowCapacityForTesting() + static_cast<std::size_t>(SparseLU::kFtURowSpare * n));

    std::mt19937 rng(31U);
    for (Index u = 0; u < num_updates; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern;
        for (Index i = 0; i < n; ++i) {
            if (col[static_cast<std::size_t>(i)] != 0.0) {
                pattern.push_back(i);
            }
        }
        const std::vector<Real> a = col;
        const std::vector<Index> a_pattern = pattern;
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index p = largestEntry(col);
        if (source == Source::Kept) {
            // The pivot row's BTRAN keeps U^-T e_p; FTRANs and BTRANs of
            // other right-hand sides between must not disturb what is kept.
            std::vector<Real> row(static_cast<std::size_t>(n), 0.0);
            row[static_cast<std::size_t>(p)] = 2.0;
            std::vector<Index> row_pattern{p};
            lu.btranSparse(row, row_pattern);
            std::vector<Real> other(static_cast<std::size_t>(n), 0.0);
            other[static_cast<std::size_t>((p + 1) % n)] = 1.0;
            std::vector<Index> other_pattern{(p + 1) % n};
            lu.ftranSparse(other, other_pattern);
            lu.updateFromFtranColumn(p, col, pattern, SparseLU::Spike::Keep);
        } else if (source == Source::Update) {
            std::vector<Index> idx;
            std::vector<Real> val;
            for (Index i : a_pattern) {
                idx.push_back(i);
                val.push_back(a[static_cast<std::size_t>(i)]);
            }
            lu.update(p, idx, val);
        } else {
            lu.updateFromFtranColumn(p, col, pattern);
        }
        basis[static_cast<std::size_t>(p)] = entering;
        REQUIRE(lu.numUpdates() == u + 1);
        // No instability or growth. The update-cost trigger, which acts at
        // every dim under FT (#544), may ask for a refactorization; the
        // factors stay exact all the same, which is what this test checks.
        const SparseLU::RefactorReason reason = lu.refactorReason();
        REQUIRE((reason == SparseLU::RefactorReason::None ||
                 reason == SparseLU::RefactorReason::UpdateCost));
        if ((u + 1) % 25 == 0) {
            checkAgainstFresh(lu, A, basis, rng);
        }
    }
}

TEST_CASE("SparseLU: Forrest-Tomlin dense U stage skips the zero columns of the result",
          "[lu][forrest_tomlin]") {
    // A dense upper triangular basis: B x = e_0 has x = e_0 / B_00, so the
    // U stage's result has one nonzero. Under FT the dense U stage goes by
    // columns and skips the zero ones (#547); PF's row-oriented solveU pays
    // every row's dot product, all of U's entries. Same result either way.
    constexpr Index n = 60;
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 4.0});
        for (Index i = 0; i < j; ++i) {
            trips.push_back({i, j, 1.0 / static_cast<Real>(j - i + 1)});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    const auto solveCost = [&](bool ft, std::vector<Real>& x, std::vector<Index>& pattern) {
        SparseLU lu;
        lu.setForrestTomlin(ft);
        lu.setSolveKernel(SparseLU::SolveKernel::AlwaysDense);
        lu.factorize(A, basis);
        const uint64_t before = lu.workUnits().ticks();
        lu.ftranSparse(x, pattern);
        return lu.workUnits().ticks() - before;
    };
    std::vector<Real> x_ft(n, 0.0);
    x_ft[0] = 1.0;
    std::vector<Index> p_ft = {0};
    std::vector<Real> x_pf = x_ft;
    std::vector<Index> p_pf = p_ft;
    const uint64_t ft_ticks = solveCost(true, x_ft, p_ft);
    const uint64_t pf_ticks = solveCost(false, x_pf, p_pf);
    checkPattern(x_ft, p_ft);
    checkPattern(x_pf, p_pf);
    REQUIRE(p_ft == std::vector<Index>{0});
    REQUIRE(p_pf == std::vector<Index>{0});
    CHECK_THAT(x_ft[0], WithinAbs(0.25, 1e-15));
    CHECK(x_ft == x_pf);
    // U holds n(n-1)/2 off-diagonal entries; the column solve touches none.
    const auto u_off = static_cast<uint64_t>(n * (n - 1) / 2);
    CAPTURE(ft_ticks, pf_ticks);
    CHECK(ft_ticks + u_off <= pf_ticks);
}

TEST_CASE("SparseLU: Forrest-Tomlin update keeps spike entries below the drop tolerance",
          "[lu][forrest_tomlin]") {
    // A basis scaled to 1e-3 under a 0.1 eta drop tolerance puts the spike
    // entries below it. The tolerance is the product-form eta's, whose
    // entries (B^-1 a_q) do not scale with B; the spike does, and dropping
    // it left U without the new column (#544). The row eta's multipliers
    // do not scale with B either, but they are part of the factors, so
    // they too are kept.
    constexpr Index n = 60;
    constexpr Index extra = 40;
    const SparseMatrix A = randomSparseBasis(n, extra, 544U, 1e-3);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.setMaxUpdates(1000);
    lu.setFtDropTolerance(0.1);
    lu.factorize(A, basis);
    for (Index entering = n; entering < n + extra; ++entering) {
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern(static_cast<std::size_t>(n));
        std::iota(pattern.begin(), pattern.end(), 0);
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index p = largestEntry(col);
        lu.updateFromFtranColumn(p, col, pattern, SparseLU::Spike::Keep);
        basis[static_cast<std::size_t>(p)] = entering;
    }
    REQUIRE(lu.numUpdates() == extra);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: Forrest-Tomlin update stability check forces a refactorization",
          "[lu][forrest_tomlin]") {
    constexpr Index n = 300;
    constexpr Index extra = 20;
    const SparseMatrix A = randomSparseBasis(n, extra, 515U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.factorize(A, basis);

    auto updateWith = [&](Index entering) {
        std::vector<Real> col = denseColumn(A, entering);
        lu.ftran(col);
        const Index p = largestEntry(col);
        lu.updateFromFtranColumn(p, col);
        basis[static_cast<std::size_t>(p)] = entering;
    };
    updateWith(n);
    REQUIRE(lu.refactorReason() == SparseLU::RefactorReason::None);

    SECTION("a forced failure") {
        lu.failNextFtStabilityCheckForTesting();
        updateWith(n + 1);
        CHECK(lu.refactorReason() == SparseLU::RefactorReason::Unstable);
        // The update is applied all the same, so the factors stay usable
        // until the refactorization.
        std::mt19937 rng(5U);
        checkAgainstFresh(lu, A, basis, rng);
        lu.factorize(A, basis);
        CHECK(lu.refactorReason() == SparseLU::RefactorReason::None);
    }
    SECTION("a singular replacement") {
        // Replacing position p by a copy of another basis column gives
        // alpha_q = 0 at p.
        const Index copy_of = basis[0];
        std::vector<Real> col = denseColumn(A, copy_of);
        lu.ftran(col);
        const Index p = 1;
        REQUIRE(std::abs(col[static_cast<std::size_t>(p)]) < 1e-12);
        lu.updateFromFtranColumn(p, col);
        CHECK(lu.refactorReason() == SparseLU::RefactorReason::Unstable);
    }
}

TEST_CASE("SparseLU: Forrest-Tomlin cost trigger counts row etas and U growth",
          "[lu][forrest_tomlin]") {
    // A basis whose updates bring in dense columns: U and the row etas grow
    // past twice the base factors, as the product-form etas would. Under FT
    // the trigger acts at every dim, the product form's only below 256
    // (#544).
    const Index n = GENERATE(40, 300);
    const bool forrest_tomlin = GENERATE(true, false);
    CAPTURE(n, forrest_tomlin);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 1.0});
        if (j + 1 < n) {
            trips.push_back({j + 1, j, 0.5});
        }
    }
    for (Index j = n; j < 2 * n; ++j) {
        for (Index i = 0; i < n; ++i) {
            trips.push_back({i, j, (i == j - n) ? 10.0 : 0.1 * static_cast<Real>((i + j) % 7)});
        }
    }
    const SparseMatrix A(n, 2 * n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(forrest_tomlin);
    lu.setMaxUpdates(1000);
    lu.factorize(A, basis);
    SparseLU::RefactorReason reason = SparseLU::RefactorReason::None;
    for (Index u = 0; u < n && reason == SparseLU::RefactorReason::None; ++u) {
        std::vector<Real> col = denseColumn(A, n + u);
        lu.ftran(col);
        lu.updateFromFtranColumn(u, col);
        basis[static_cast<std::size_t>(u)] = n + u;
        reason = lu.refactorReason();
    }
    if (forrest_tomlin || n < 256) {
        CHECK(reason == SparseLU::RefactorReason::UpdateCost);
    } else {
        CHECK(reason == SparseLU::RefactorReason::None);
    }
    std::mt19937 rng(8U);
    checkAgainstFresh(lu, A, basis, rng);
}

TEST_CASE("SparseLU: opt-in work trigger fires on the update etas' solve work",
          "[lu][forrest_tomlin]") {
    // A bidiagonal basis whose updates bring in columns of the same shape,
    // so the cost trigger stays quiet, and each update is followed by a
    // ftran and a btran that pass through the etas (#556).
    const Index n = 300;
    const Index updates = 80;
    const bool forrest_tomlin = GENERATE(true, false);
    const Real ratio = GENERATE(0.0, 1e-9, 1e9);
    // A caller's overhead joins the factorization's work: 1e15 lifts even a
    // tiny ratio's threshold past what 80 updates add.
    const uint64_t overhead = GENERATE(uint64_t{0}, uint64_t{1'000'000'000'000'000});
    CAPTURE(forrest_tomlin, ratio, overhead);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 1.0});
        if (j + 1 < n) {
            trips.push_back({j + 1, j, 0.5});
        }
    }
    for (Index u = 0; u < updates; ++u) {
        trips.push_back({u, n + u, 2.0});
        trips.push_back({u + 1, n + u, 0.25});
    }
    const SparseMatrix A(n, n + updates, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(forrest_tomlin);
    lu.setMaxUpdates(1000);
    lu.setWorkRefactorRatio(ratio);
    lu.setRefactorOverheadWork(overhead);
    lu.factorize(A, basis);
    // The basis's 2n - 1 entries, L's n - 1 and U's diagonal, plus what the
    // eliminations touched.
    CHECK(lu.lastRefactorWork() >= static_cast<uint64_t>(4 * n - 2));
    CHECK(lu.updateSolveWork() == 0);
    SparseLU::RefactorReason reason = SparseLU::RefactorReason::None;
    Index fired_at = -1;
    for (Index u = 0; u < updates; ++u) {
        const uint64_t before = lu.updateSolveWork();
        std::vector<Real> col = denseColumn(A, n + u);
        lu.ftran(col);
        std::vector<Real> row(static_cast<std::size_t>(n), 0.0);
        row[static_cast<std::size_t>(u)] = 1.0;
        lu.btran(row);
        if (u > 0) {
            CHECK(lu.updateSolveWork() > before);
        }
        lu.updateFromFtranColumn(u, col);
        basis[static_cast<std::size_t>(u)] = n + u;
        reason = lu.refactorReason();
        if (reason != SparseLU::RefactorReason::None) {
            fired_at = lu.numUpdates();
            break;
        }
    }
    if (ratio == 1e-9 && overhead == 0) {
        CHECK(reason == SparseLU::RefactorReason::UpdateWork);
        CHECK(fired_at == SparseLU::kMinUpdatesForWorkRefactor);
    } else {
        CHECK(reason == SparseLU::RefactorReason::None);
    }
    std::mt19937 rng(9U);
    checkAgainstFresh(lu, A, basis, rng);
    // A factorization restarts the count.
    lu.factorize(A, basis);
    CHECK(lu.updateSolveWork() == 0);
    CHECK(lu.refactorReason() == SparseLU::RefactorReason::None);
}

TEST_CASE("SparseLU: work trigger fires where the work first reaches its threshold",
          "[lu][forrest_tomlin]") {
    // A run with the trigger off records the work after each update; a
    // ratio set so that the threshold is the work after update 65 must then
    // fire at update 65, not before, with and without an overhead.
    const Index n = 300;
    const Index updates = 80;
    const Index target = 65;
    const bool forrest_tomlin = GENERATE(true, false);
    const uint64_t overhead = GENERATE(uint64_t{0}, uint64_t{5000});
    CAPTURE(forrest_tomlin, overhead);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 1.0});
        if (j + 1 < n) {
            trips.push_back({j + 1, j, 0.5});
        }
    }
    for (Index u = 0; u < updates; ++u) {
        trips.push_back({u, n + u, 2.0});
        trips.push_back({u + 1, n + u, 0.25});
    }
    const SparseMatrix A(n, n + updates, trips);
    // Runs the updates; returns the update count at which the trigger fired
    // (-1 if never), and the work after each update in `work`.
    const auto run = [&](Real ratio, std::vector<uint64_t>& work, uint64_t& refactor_work) {
        std::vector<Index> basis(n);
        std::iota(basis.begin(), basis.end(), 0);
        SparseLU lu;
        lu.setForrestTomlin(forrest_tomlin);
        lu.setMaxUpdates(1000);
        lu.setWorkRefactorRatio(ratio);
        lu.setRefactorOverheadWork(overhead);
        lu.factorize(A, basis);
        refactor_work = lu.lastRefactorWork();
        work.assign(1, 0);
        for (Index u = 0; u < updates; ++u) {
            std::vector<Real> col = denseColumn(A, n + u);
            lu.ftran(col);
            std::vector<Real> row(static_cast<std::size_t>(n), 0.0);
            row[static_cast<std::size_t>(u)] = 1.0;
            lu.btran(row);
            lu.updateFromFtranColumn(u, col);
            work.push_back(lu.updateSolveWork());
            if (lu.refactorReason() == SparseLU::RefactorReason::UpdateWork) {
                return lu.numUpdates();
            }
        }
        return Index{-1};
    };
    std::vector<uint64_t> work;
    uint64_t refactor_work = 0;
    REQUIRE(run(0.0, work, refactor_work) == -1);
    REQUIRE(work[static_cast<std::size_t>(target)] > work[static_cast<std::size_t>(target - 1)]);
    // Half a unit below the target's work, so rounding cannot move it past.
    const Real ratio = (static_cast<Real>(work[static_cast<std::size_t>(target)]) - 0.5) /
                       static_cast<Real>(refactor_work + overhead);
    std::vector<uint64_t> work_on;
    uint64_t refactor_work_on = 0;
    CHECK(run(ratio, work_on, refactor_work_on) == target);
}

TEST_CASE("SparseLU: Forrest-Tomlin cost trigger counts U's diagonal in its base",
          "[lu][forrest_tomlin]") {
    // A near-slack basis: the identity with one off-diagonal entry, so the
    // base without the diagonal is 1. Sparse updates add one U entry each;
    // against 1 they would reach 2x at the 8th, every 8 updates, the storm
    // the product form's dim gate is for. Against 1 + n they do not (#544).
    constexpr Index n = 300;
    constexpr Index num_updates = 20;
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 1.0});
    }
    trips.push_back({1, 0, 0.5});
    for (Index k = 0; k < num_updates; ++k) {
        trips.push_back({10 + k, n + k, 2.0});
        trips.push_back({11 + k, n + k, 0.5});
    }
    const SparseMatrix A(n, n + num_updates, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.setMaxUpdates(1000);
    lu.factorize(A, basis);
    for (Index k = 0; k < num_updates; ++k) {
        std::vector<Real> col = denseColumn(A, n + k);
        lu.ftran(col);
        lu.updateFromFtranColumn(10 + k, col);
        basis[static_cast<std::size_t>(10 + k)] = n + k;
        CAPTURE(k);
        REQUIRE(lu.refactorReason() == SparseLU::RefactorReason::None);
    }
    std::mt19937 rng(9U);
    checkAgainstFresh(lu, A, basis, rng);
}

TEST_CASE("SparseLU: heavy fill outgrows the packed row segments", "[lu]") {
    // Twelve off-diagonals per column fill most of the active submatrix, so
    // rows outgrow their spare room, move to the end of the row storage and
    // the storage is laid out again (#550). The factors must still solve.
    constexpr Index n = 300;
    std::mt19937 rng(550U);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 4.0 + val_dist(rng)});
        for (int e = 0; e < 12; ++e) {
            const Index r = row_dist(rng);
            if (r != j) {
                trips.push_back({r, j, 0.5 * val_dist(rng)});
            }
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
    // Factorizing again reuses the row storage from the last call.
    lu.factorize(A, basis);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);

    // The transpose: the columns outgrow their segments the same way.
    std::vector<Triplet> trips_t;
    trips_t.reserve(trips.size());
    for (const Triplet& t : trips) {
        trips_t.push_back({t.col, t.row, t.val});
    }
    const SparseMatrix At(n, n, trips_t);
    lu.factorize(At, basis);
    CHECK(lu.identityResidualForTesting(At, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: long columns beside a chain of rows", "[lu]") {
    // Each step of the chain meets the long columns for one or two of their
    // entries, so the kernel keeps links into them instead of passing through
    // all of each (#864). The unit values make entries cancel.
    constexpr Index n = 900;
    std::mt19937 rng(864U);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        if (j >= n - 3) {
            for (Index i = 0; i < n; ++i) {
                if (i == j || (i + j) % 4 != 0) {
                    trips.push_back({i, j, i == j ? 5.0 : 1.0});
                }
            }
            continue;
        }
        trips.push_back({j, j, 1.0});
        trips.push_back({j + 1, j, -1.0});
        const Index r = row_dist(rng);
        if (j % 10 == 0 && r != j && r != j + 1) {
            trips.push_back({r, j, 1.0});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    for (const bool prepass : {false, true}) {
        for (const bool threshold : {false, true}) {
            CAPTURE(prepass, threshold);
            SparseLU lu;
            lu.setSingletonPrepass(prepass);
            lu.setFastSetup(prepass);
            lu.setThresholdPivotSearch(threshold);
            lu.factorize(A, basis);
            CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-7);
        }
    }
}

TEST_CASE("SparseLU: steps take ties at a long column's largest", "[lu]") {
    // The last column is long and linked (#864). Each early step takes out an
    // entry that ties its largest, and with fills makes another one; the
    // threshold search reads the column in between. An assertion in the
    // kernel compares the largest it keeps with a walk of the column.
    const bool fills = GENERATE(false, true);
    CAPTURE(fills);
    constexpr Index K = 300;
    constexpr Index n = 3 * K;
    std::mt19937 rng(864U);
    std::uniform_real_distribution<Real> val(0.5, 2.0);
    std::vector<Triplet> trips;
    for (Index k = 0; k < K; ++k) {
        trips.push_back({k, k, 1.0});
        trips.push_back({k, n - 1, 1.0});
        trips.push_back({K + (2 * k) % (2 * K - 1), k, fills ? 1.0 : 0.5});
        trips.push_back({K + (2 * k + 1) % (2 * K - 1), k, 0.5});
    }
    for (Index i = fills ? 2 * K - 1 : 0; i < 2 * K; ++i) {
        trips.push_back({K + i, n - 1, i == 2 * K - 1 ? 1.0 : 0.25});
    }
    for (Index j = 0; j < 2 * K - 1; ++j) {
        for (Index e = 0; e < 3; ++e) {
            // A large diagonal keeps the factors from growing.
            trips.push_back({K + (j + e) % (2 * K), K + j, val(rng) + (e == 0 ? 8.0 : 0.0)});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    for (const bool prepass : {false, true}) {
        for (const bool threshold : {false, true}) {
            CAPTURE(prepass, threshold);
            SparseLU lu;
            lu.setSingletonPrepass(prepass);
            lu.setFastSetup(prepass);
            lu.setThresholdPivotSearch(threshold);
            lu.factorize(A, basis);
            CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
        }
    }
}

TEST_CASE("SparseLU: row storage layout leaves the pivot sequence unchanged", "[lu]") {
    // The pivot order hashed below was taken from the factorization before
    // rows were packed segments (#550), on the fast large-pivot search (dim
    // >= 500). How rows are stored, moved and compacted must not change it:
    // the order of a row's entries feeds the count buckets and so every
    // later pivot choice (#532). The Schur update rounds without
    // contraction, so the sequence does not depend on the build's ISA, and
    // the matrices are drawn from mt19937's raw output, which the standard
    // fixes, not from a distribution, which it leaves to the library.
    // The hash pins the whole pivot rule (BTF, singletons, Markowitz
    // search), so a deliberate change to it changes the constants: take
    // the new ones from this test's failure message, and say why in the
    // commit.
    auto fingerprint = [](Index n, std::uint32_t seed, int offdiag) {
        std::mt19937 rng(seed);
        // An exact multiple of 2^-23 in [-1, 1).
        auto value = [&rng]() { return static_cast<Real>(rng() >> 8U) * 0x1p-23 - 1.0; };
        std::vector<Triplet> trips;
        std::vector<Index> seen_in_col(static_cast<std::size_t>(n), -1);
        for (Index j = 0; j < n; ++j) {
            trips.push_back({j, j, 2.0 + value()});
            seen_in_col[static_cast<std::size_t>(j)] = j;
            for (int e = 0; e < offdiag; ++e) {
                const auto r = static_cast<Index>(rng() % static_cast<std::uint32_t>(n));
                const Real v = value();
                if (seen_in_col[static_cast<std::size_t>(r)] != j) {  // no duplicates
                    seen_in_col[static_cast<std::size_t>(r)] = j;
                    trips.push_back({r, j, v});
                }
            }
        }
        const SparseMatrix A(n, n, trips);
        std::vector<Index> basis(static_cast<std::size_t>(n));
        std::iota(basis.begin(), basis.end(), 0);
        SparseLU lu;
        lu.factorize(A, basis);
        CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-8);
        std::uint64_t h = 14695981039346656037ULL;  // FNV-1a's constants, a word at a time
        auto mix = [&h](Index v) {
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(v));
            h *= 1099511628211ULL;
        };
        for (Index v : lu.rowPermutation()) {
            mix(v);
        }
        for (Index v : lu.colPermutation()) {
            mix(v);
        }
        return h;
    };
    // Sparse: rows shrink and keep tombstones. Denser: more fill, so rows
    // outgrow their room more often (the heavy fill test above covers the
    // storage being laid out again).
    CHECK(fingerprint(600, 5501U, 3) == 0x32288251b0815dc1ULL);
    CHECK(fingerprint(600, 5502U, 8) == 0xa4a430abea931b39ULL);
    // Below kFastPivotMinDim: the two-pass thresholded Markowitz scan.
    // Taken with packed rows and before packed columns.
    CHECK(fingerprint(300, 5503U, 4) == 0x67aeb87d85dcf883ULL);
    CHECK(fingerprint(300, 5504U, 8) == 0x7d88a7759bc404dfULL);
}

namespace {

// n x (n + extra): a basis (columns 0..n-1) with a dominant diagonal and
// `offdiag` random off-diagonals per column, which fill most of the active
// submatrix, and `extra` sparse entering columns. The draws come from the
// standard library's distributions, which libstdc++ and libc++ implement
// differently, so the pattern differs by platform (#663). `cyclic` adds row
// (j + 1) mod n to each basis column j, a cycle through every row and column
// that makes the basis irreducible whatever was drawn: detectBTF finds a
// single block and no singleton is left for the pre-pass.
SparseMatrix heavyFillBasis(Index n, Index extra, int offdiag, unsigned seed, bool cyclic = false) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n + extra; ++j) {
        const Index diag = j < n ? j : row_dist(rng);
        trips.push_back({diag, j, 4.0 + val_dist(rng)});
        const Index next = (j + 1) % n;
        bool has_next = !cyclic || j >= n || next == diag;
        for (int e = 0; e < (j < n ? offdiag : 3); ++e) {
            const Index r = row_dist(rng);
            if (r != diag) {
                trips.push_back({r, j, 0.5 * val_dist(rng)});
                has_next = has_next || r == next;
            }
        }
        if (!has_next) {
            trips.push_back({next, j, 0.5});
        }
    }
    return SparseMatrix(n, n + extra, trips);
}

}  // namespace

TEST_CASE("SparseLU: dense tail factors solve and take Forrest-Tomlin updates", "[lu]") {
    // Past the switch density the rest of the active submatrix is eliminated
    // as one dense block (#551). Its factors must solve as the sparse
    // steps' do, through updates as well. A tiny density switches at the
    // first step, so the whole basis goes through the dense kernel.
    constexpr Index n = 300;
    constexpr Index extra = 100;
    const Real density = GENERATE(1e-9, 0.3, 0.7);
    const bool ft = GENERATE(false, true);
    CAPTURE(density, ft);
    const SparseMatrix A = heavyFillBasis(n, extra, 12, 551U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.setForrestTomlin(ft);
    lu.setMaxUpdates(1000);
    lu.setDenseSwitchDensity(density);
    lu.factorize(A, basis);
    if (density < 1e-6) {
        CHECK(lu.denseTailStepsForTesting() == n);
    } else {
        CHECK(lu.denseTailStepsForTesting() > 0);
        CHECK(lu.denseTailStepsForTesting() < n);
    }
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
    std::mt19937 rng(5510U);
    checkAgainstFresh(lu, A, basis, rng);

    for (Index u = 0; u < 40; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern;
        for (Index i = 0; i < n; ++i) {
            if (col[static_cast<std::size_t>(i)] != 0.0) {
                pattern.push_back(i);
            }
        }
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index p = largestEntry(col);
        lu.updateFromFtranColumn(p, col, pattern, SparseLU::Spike::Keep);
        basis[static_cast<std::size_t>(p)] = entering;
        if ((u + 1) % 10 == 0) {
            checkAgainstFresh(lu, A, basis, rng);
        }
    }

    // Factorizing again reuses the dense block from the last call.
    lu.factorize(A, basis);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: L^-T by row and the solve drop tolerance solve as the plain kernels",
          "[lu][hypersparse]") {
    // setLTransposeByRow and setSolveDropTolerance (#842) against a fresh
    // plain factorization, through updates, for both update forms, every
    // kernel, and both passes that build the row-wise copy (setFastSetup).
    constexpr Index n = 200;
    constexpr Index extra = 40;
    const auto [by_row, drop] =
        GENERATE(table<bool, Real>({{true, 0.0}, {false, 1e-14}, {true, 1e-14}}));
    const bool ft = GENERATE(false, true);
    const bool fast_setup = GENERATE(false, true);
    const bool heavy = GENERATE(false, true);
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::Auto, SparseLU::SolveKernel::AlwaysHyperSparse,
                 SparseLU::SolveKernel::AlwaysDense);
    CAPTURE(by_row, drop, ft, fast_setup, heavy, static_cast<int>(kernel));

    const SparseMatrix A =
        heavy ? heavyFillBasis(n, extra, 6, 842U) : randomSparseBasis(n, extra, 842U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(ft);
    lu.setMaxUpdates(1000);
    lu.setFastSetup(fast_setup);
    lu.setSolveKernel(kernel);
    lu.setLTransposeByRow(by_row);
    lu.setSolveDropTolerance(drop);
    lu.factorize(A, basis);
    std::mt19937 rng(8420U);
    checkAgainstFresh(lu, A, basis, rng);

    for (Index u = 0; u < extra; ++u) {
        const Index entering = n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern;
        for (Index i = 0; i < n; ++i) {
            if (col[static_cast<std::size_t>(i)] != 0.0) {
                pattern.push_back(i);
            }
        }
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index p = largestEntry(col);
        lu.updateFromFtranColumn(p, col, pattern, SparseLU::Spike::Keep);
        basis[static_cast<std::size_t>(p)] = entering;
        if ((u + 1) % 20 == 0) {
            checkAgainstFresh(lu, A, basis, rng);
        }
    }

    // A setting changed after factorize() waits for the next one: the solves
    // keep the L the factors hold.
    lu.setLTransposeByRow(!by_row);
    checkAgainstFresh(lu, A, basis, rng);
    lu.factorize(A, basis);
    checkAgainstFresh(lu, A, basis, rng);
}

TEST_CASE("SparseLU: L^-T by row skips the zeros the dot products multiply", "[lu]") {
    // Two full diagonal blocks, so L has 45 entries in each. BTRAN of a unit
    // vector in one of them leaves the other zero: the dense kernel's dot
    // products take all 90, the row-wise scatter those of one block.
    constexpr Index n = 20;
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        for (Index j = i / 10 * 10; j < i / 10 * 10 + 10; ++j) {
            trips.push_back({i, j, i == j ? 8.0 : 1.0 / static_cast<Real>(2 + i + 2 * j)});
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    uint64_t l_entries[2] = {0, 0};
    std::vector<Real> result[2];
    for (const bool by_row : {false, true}) {
        SparseLU lu;
        lu.setSolveKernel(SparseLU::SolveKernel::AlwaysDense);
        lu.setLTransposeByRow(by_row);
        lu.factorize(A, basis);
        SparseLU::SolveStats stats;
        lu.setSolveStats(&stats);
        std::vector<Real> y(static_cast<std::size_t>(n), 0.0);
        // The basis position eliminated last, so U^-T leaves one nonzero.
        const Index last = lu.colPermutation()[static_cast<std::size_t>(n - 1)];
        y[static_cast<std::size_t>(last)] = 1.0;
        std::vector<Index> pattern{last};
        lu.btranSparse(y, pattern);
        checkPattern(y, pattern);
        CHECK(stats.stages[1].solves == 1);
        l_entries[by_row ? 1 : 0] = stats.stages[1].entries;
        result[by_row ? 1 : 0] = y;
    }
    CHECK(l_entries[0] == 90);
    CHECK(l_entries[1] == 45);
    checkClose(result[1], result[0]);
}

TEST_CASE("SparseLU: the solve drop tolerance zeroes round-off", "[lu]") {
    // B x = B e_0 up to a perturbation of 1e-15 in one entry: the exact
    // solution carries it into every position, and the tolerance drops it.
    const std::vector<Triplet> trips = {{0, 0, 4.0}, {0, 1, 1.0}, {0, 2, 1.0},
                                        {1, 0, 1.0}, {1, 1, 4.0}, {1, 2, 1.0},
                                        {2, 0, 1.0}, {2, 1, 1.0}, {2, 2, 4.0}};
    const SparseMatrix A(3, 3, trips);
    const std::vector<Index> basis = {0, 1, 2};
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse, SparseLU::SolveKernel::AlwaysDense);
    const bool by_row = GENERATE(false, true);
    const bool ft = GENERATE(false, true);
    const bool transpose = GENERATE(false, true);
    CAPTURE(static_cast<int>(kernel), by_row, ft, transpose);
    const auto nonzeros = [&](Real drop) {
        SparseLU lu;
        lu.setForrestTomlin(ft);
        lu.setSolveKernel(kernel);
        lu.setLTransposeByRow(by_row);
        lu.setSolveDropTolerance(drop);
        lu.factorize(A, basis);
        // A is symmetric, so one right-hand side serves both directions.
        std::vector<Real> x = {4.0, 1.0, 1.0 + 1e-15};
        std::vector<Index> pattern = {0, 1, 2};
        transpose ? lu.btranSparse(x, pattern) : lu.ftranSparse(x, pattern);
        checkPattern(x, pattern);
        CHECK_THAT(x[0], WithinAbs(1.0, 1e-14));
        return std::ranges::count_if(x, [](Real v) { return v != 0.0; });
    };
    CHECK(nonzeros(0.0) > 1);
    CHECK(nonzeros(1e-14) == 1);
}

TEST_CASE("SparseLU: the solve drop tolerance leaves no tiny entry in a result", "[lu]") {
    // B x = B z and B^T y = B^T z for a sparse z: the positions where z is
    // zero come out as round-off, in every kernel's last stage.
    constexpr Index n = 200;
    const SparseMatrix A = heavyFillBasis(n, 0, 6, 8422U, true);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    const auto kernel =
        GENERATE(SparseLU::SolveKernel::AlwaysHyperSparse, SparseLU::SolveKernel::AlwaysDense);
    const bool by_row = GENERATE(false, true);
    const bool ft = GENERATE(false, true);
    const bool transpose = GENERATE(false, true);
    CAPTURE(static_cast<int>(kernel), by_row, ft, transpose);
    std::vector<Real> z(static_cast<std::size_t>(n), 0.0);
    z[3] = 1.0;
    z[90] = -2.0;
    const std::vector<Real> b =
        transpose ? denseMultiplyTranspose(A, basis, z) : denseMultiply(A, basis, z);
    const auto tiny = [&](Real drop) {
        SparseLU lu;
        lu.setForrestTomlin(ft);
        lu.setSolveKernel(kernel);
        lu.setLTransposeByRow(by_row);
        lu.setSolveDropTolerance(drop);
        lu.factorize(A, basis);
        std::vector<Real> x = b;
        transpose ? lu.btran(x) : lu.ftran(x);
        checkClose(x, z);
        // U^-1, the last stage of FTRAN, tests an entry before it divides it
        // by its pivot, so undo the division: the largest pivot depends on
        // the random matrix, which the standard library's distributions make
        // another one per platform (about 360 under libc++, #876). The last
        // stage of BTRAN divides by nothing. The limit is just under the
        // tolerance, for the rounding of the division and its undoing.
        constexpr Real limit = 0.999 * 1e-14;
        Index count = 0;
        for (Index step = 0; step < n; ++step) {
            const auto s = static_cast<std::size_t>(step);
            const Real v = x[static_cast<std::size_t>(transpose ? step : lu.colPermutation()[s])];
            const Real tested = transpose ? v : v * lu.pivotsForTesting()[s];
            count += v != 0.0 && std::abs(tested) <= limit ? 1 : 0;
        }
        return count;
    };
    CHECK(tiny(0.0) > 0);
    CHECK(tiny(1e-14) == 0);
}

TEST_CASE("SparseLU: a stage searches nothing from the steps the last one zeroed", "[lu]") {
    // FTRAN of the basis column pivoted first leaves one nonzero after L^-1,
    // at step 0, and round-off or zero in every other step it reached. Step 0
    // has nothing above it in U, so with the drop tolerance the U stage scans
    // no edge (#852); without it, it starts from all of them. BTRAN of the
    // row pivoted first does the same between U^-T and L^-T.
    constexpr Index n = 200;
    const SparseMatrix A = heavyFillBasis(n, 0, 6, 8422U, true);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    const bool transpose = GENERATE(false, true);
    const bool by_row = GENERATE(false, true);
    CAPTURE(transpose, by_row);
    const auto edges = [&](Real drop) {
        SparseLU lu;
        lu.setForrestTomlin(true);
        lu.setSolveKernel(SparseLU::SolveKernel::AlwaysHyperSparse);
        lu.setLTransposeByRow(by_row);
        lu.setSolveDropTolerance(drop);
        lu.factorize(A, basis);
        std::vector<Real> z(static_cast<std::size_t>(n), 0.0);
        const Index first = transpose ? lu.rowPermutation()[0] : lu.colPermutation()[0];
        z[static_cast<std::size_t>(first)] = 1.0;
        std::vector<Real> x =
            transpose ? denseMultiplyTranspose(A, basis, z) : denseMultiply(A, basis, z);
        std::vector<Index> pattern;
        for (Index i = 0; i < n; ++i) {
            if (x[static_cast<std::size_t>(i)] != 0.0) {
                pattern.push_back(i);
            }
        }
        SparseLU::SolveStats stats;
        lu.setSolveStats(&stats);
        transpose ? lu.btranSparse(x, pattern) : lu.ftranSparse(x, pattern);
        checkPattern(x, pattern);
        checkClose(x, z);
        const SparseLU::SolveStats::Stage& last = stats.stages[transpose ? 1 : 3];
        CHECK(last.hyper == 1);
        return last.reach_edges;
    };
    CHECK(edges(0.0) > 0);
    CHECK(edges(1e-14) == 0);
}

TEST_CASE("SparseLU: a tiny unit right-hand side keeps no row eta under the drop tolerance",
          "[lu][forrest_tomlin]") {
    // BTRAN of 1e-13 e_p drops what U^-T e_p holds below 0.1. The update at p
    // must not take its row eta from it.
    constexpr Index n = 200;
    constexpr Index extra = 10;
    const SparseMatrix A = heavyFillBasis(n, extra, 6, 8423U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.setMaxUpdates(1000);
    lu.setSolveDropTolerance(1e-14);
    lu.factorize(A, basis);
    for (Index entering = n; entering < n + extra; ++entering) {
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern(static_cast<std::size_t>(n));
        std::iota(pattern.begin(), pattern.end(), 0);
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index p = largestEntry(col);
        std::vector<Real> row(static_cast<std::size_t>(n), 0.0);
        row[static_cast<std::size_t>(p)] = 1e-13;
        std::vector<Index> row_pattern{p};
        lu.btranSparse(row, row_pattern);
        lu.updateFromFtranColumn(p, col, pattern, SparseLU::Spike::Keep);
        basis[static_cast<std::size_t>(p)] = entering;
    }
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: factor profiling changes no factor and counts every step", "[lu]") {
    // The bench-only profile (#556) puts each elimination step in one bin and
    // leaves the pivot sequence and the solves as an unprofiled build's.
    constexpr Index n = 300;
    const Real density = GENERATE(0.0, 0.3);
    CAPTURE(density);
    const SparseMatrix A = heavyFillBasis(n, 100, 12, 556U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU plain;
    plain.setDenseSwitchDensity(density);
    plain.factorize(A, basis);
    SparseLU profiled;
    profiled.setDenseSwitchDensity(density);
    profiled.setFactorProfiling(true);
    profiled.factorize(A, basis);
    profiled.factorize(A, basis);

    CHECK(std::ranges::equal(plain.rowPermutation(), profiled.rowPermutation()));
    CHECK(std::ranges::equal(plain.colPermutation(), profiled.colPermutation()));
    std::vector<Real> x(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i)] = 1.0 + 0.01 * static_cast<Real>(i);
    }
    std::vector<Real> y = x;
    plain.ftran(x);
    profiled.ftran(y);
    CHECK(x == y);

    const SparseLU::FactorProfile& p = profiled.factorProfile();
    CHECK(p.factorizations == 2);
    CHECK(p.col_singleton_steps + p.row_singleton_steps + p.kernel_steps + p.dense_tail_steps ==
          2 * n);
    CHECK(p.kernel_steps > 0);
    CHECK((p.dense_tail_steps > 0) == (density > 0.0));
    for (const double s :
         {p.setup_seconds, p.btf_seconds, p.build_seconds, p.col_singleton_seconds,
          p.row_singleton_seconds, p.kernel_seconds, p.dense_tail_seconds, p.finish_u_seconds,
          p.eta_adjacency_seconds, p.supernodal_seconds, p.rest_seconds}) {
        CHECK(s >= 0.0);
    }
    CHECK(p.kernel_seconds > 0.0);

    // An identity basis is all column singletons; turning profiling on
    // again starts the profile from zero. (Without the dense tail, which takes
    // the last few steps of any basis.)
    profiled.setDenseSwitchDensity(0.0);
    profiled.setFactorProfiling(true);
    const SparseMatrix eye = [&] {
        std::vector<Triplet> t;
        for (Index i = 0; i < n; ++i) {
            t.push_back({i, i, 2.0});
        }
        return SparseMatrix(n, n, std::move(t));
    }();
    profiled.factorize(eye, basis);
    CHECK(profiled.factorProfile().factorizations == 1);
    CHECK(profiled.factorProfile().col_singleton_steps == n);
    CHECK(profiled.factorProfile().kernel_steps == 0);

    // Off, factorizations leave it alone.
    profiled.setFactorProfiling(false);
    profiled.factorize(A, basis);
    CHECK(profiled.factorProfile().factorizations == 0);
}

TEST_CASE("SparseLU: a deadline stops the elimination partway and the next factorization solves",
          "[lu][deadline]") {
    // The elimination asks its deadline by work done, not every step (#907):
    // a deadline that passes during it must still stop it partway, and the
    // factors of the next call must solve. Cyclic: no singletons at the start.
    constexpr Index n = 600;
    const SparseMatrix A = heavyFillBasis(n, 0, 12, 907U, true);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.factorize(A, basis);  // builds A's CSC
    using Clock = Deadline::Clock;
    const auto t0 = Clock::now();
    lu.factorize(A, basis);
    const double full = std::chrono::duration<double>(Clock::now() - t0).count();

    // A busy machine may spend one attempt's whole limit before the
    // elimination, or none of it: try several limits, and ask for one stop
    // partway.
    bool partway = false;
    for (int attempt = 0; attempt < 64 && !partway; ++attempt) {
        lu.setFactorProfiling(true);
        const bool done = lu.factorizeUntil(
            A, basis, Deadline::after(full * static_cast<double>(attempt % 8 + 1) / 10.0));
        const SparseLU::FactorProfile& p = lu.factorProfile();
        const Int steps =
            p.col_singleton_steps + p.row_singleton_steps + p.kernel_steps + p.dense_tail_steps;
        partway = !done && steps > 0 && steps < n;
    }
    CHECK(partway);
    lu.setFactorProfiling(false);

    REQUIRE(lu.factorizeUntil(A, basis, {}));
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: singleton steps ask the deadline by work, not per step", "[lu][deadline]") {
    // #907: n column singletons, each pivot row crossing one dense column. The
    // dense column is linked, so a step touches one entry of it: charging its
    // whole length would ask the deadline on every step.
    constexpr Index n = 8192;
    std::vector<Triplet> trips;
    for (Index j = 0; j + 1 < n; ++j) {
        trips.push_back({j, j, 2.0});
        trips.push_back({j, n - 1, 1.0});
    }
    trips.push_back({n - 1, n - 1, 3.0});
    const SparseMatrix A(n, n, std::move(trips));
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);

    SparseLU lu;
    lu.setFactorProfiling(true);
    REQUIRE(lu.factorizeUntil(A, basis, Deadline::after(3600.0)));
    const SparseLU::FactorProfile& p = lu.factorProfile();
    REQUIRE(p.col_singleton_steps + p.row_singleton_steps == n);
    CHECK(p.deadline_asks > 0);
    CHECK(p.deadline_asks < n / 50);
}

TEST_CASE("SparseLU: dense tail is off by default and reports a singular basis", "[lu]") {
    constexpr Index n = 300;
    const SparseMatrix A = heavyFillBasis(n, 1, 12, 5511U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.factorize(A, basis);
    CHECK(lu.denseTailStepsForTesting() == 0);

    // Two copies of one column: singular, in the dense kernel as in the
    // sparse steps.
    basis[1] = 0;
    lu.setDenseSwitchDensity(1e-9);
    CHECK_THROWS_AS(lu.factorize(A, basis), std::runtime_error);
}

namespace {

// n x (2n + extra): columns 0..n-1 are the slacks e_i, column n + i a
// structural with a dominant entry in row i and `offdiag` small ones
// elsewhere, then `extra` sparse entering columns. slackBasis takes the slack
// of about `slack_share` of the rows and row i's structural for the rest:
// nonsingular, with column singletons (the slacks and the structurals whose
// other entries all sit in slack rows), row singletons and a kernel.
SparseMatrix slackHeavyMatrix(Index n, Index extra, int offdiag, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<Index> row_dist(0, n - 1);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index i = 0; i < n; ++i) {
        trips.push_back({i, i, 1.0});
    }
    for (Index j = 0; j < n + extra; ++j) {
        const Index diag = j < n ? j : row_dist(rng);
        trips.push_back({diag, n + j, 4.0 + val_dist(rng)});
        for (int e = 0; e < (j < n ? offdiag : 3); ++e) {
            const Index r = row_dist(rng);
            if (r != diag) {
                trips.push_back({r, n + j, 0.3 * val_dist(rng)});
            }
        }
    }
    return SparseMatrix(n, 2 * n + extra, trips);
}

std::vector<Index> slackBasis(Index n, Real slack_share, unsigned seed) {
    std::mt19937 rng(seed);
    std::bernoulli_distribution slack(slack_share);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) {
        basis[static_cast<std::size_t>(i)] = slack(rng) ? i : n + i;
    }
    return basis;
}

}  // namespace

TEST_CASE("SparseLU: singleton pre-pass factors solve and take updates", "[lu]") {
    // The pre-pass (#556) peels the singletons before the Markowitz
    // structures are built. Singleton steps do no arithmetic, so it peels
    // the same (row, column) pivots the loop's singleton steps take first,
    // in another order, and the factors solve as the loop's do, through
    // Forrest-Tomlin and product-form updates.
    constexpr Index n = 600;
    constexpr Index extra = 100;
    const Real slack_share = GENERATE(0.5, 0.9);
    const bool ft = GENERATE(false, true);
    CAPTURE(slack_share, ft);
    const SparseMatrix A = slackHeavyMatrix(n, extra, 3, 5560U);
    std::vector<Index> basis = slackBasis(n, slack_share, 5561U);

    SparseLU plain;
    plain.setFactorProfiling(true);
    plain.factorize(A, basis);
    CHECK(plain.prepassStepsForTesting() == 0);
    const SparseLU::FactorProfile& pp = plain.factorProfile();
    const Index singletons = pp.col_singleton_steps + pp.row_singleton_steps;

    SparseLU lu;
    lu.setForrestTomlin(ft);
    lu.setMaxUpdates(1000);
    lu.setSingletonPrepass(true);
    lu.setFactorProfiling(true);
    lu.factorize(A, basis);
    const Index peeled = lu.prepassStepsForTesting();
    CHECK(peeled > n / 2);
    CHECK(peeled <= singletons);
    const SparseLU::FactorProfile& p = lu.factorProfile();
    CHECK(p.col_singleton_steps + p.row_singleton_steps + p.kernel_steps == n);
    // At half slacks a kernel is left; at 90% the basis is triangular.
    CHECK((peeled < n) == (slack_share < 0.8));
    CHECK((p.kernel_steps > 0) == (slack_share < 0.8));
    // The peeled pivots are the loop's first `peeled` ones, as a set.
    auto pivots = [](const SparseLU& f, Index steps) {
        std::vector<std::pair<Index, Index>> out;
        for (Index k = 0; k < steps; ++k) {
            out.emplace_back(f.rowPermutation()[static_cast<std::size_t>(k)],
                             f.colPermutation()[static_cast<std::size_t>(k)]);
        }
        std::ranges::sort(out);
        return out;
    };
    CHECK(pivots(lu, peeled) == pivots(plain, peeled));

    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
    std::mt19937 rng(5562U);
    checkAgainstFresh(lu, A, basis, rng);
    for (Index u = 0; u < 60; ++u) {
        const Index entering = 2 * n + u;
        std::vector<Real> col = denseColumn(A, entering);
        std::vector<Index> pattern;
        for (Index i = 0; i < n; ++i) {
            if (col[static_cast<std::size_t>(i)] != 0.0) {
                pattern.push_back(i);
            }
        }
        lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
        const Index q = largestEntry(col);
        lu.updateFromFtranColumn(q, col, pattern, SparseLU::Spike::Keep);
        basis[static_cast<std::size_t>(q)] = entering;
        if ((u + 1) % 20 == 0) {
            checkAgainstFresh(lu, A, basis, rng);
        }
    }
    // Factorizing again reuses the pre-pass's storage from the last call.
    lu.factorize(A, basis);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);

    // With the dense tail on as well, the tail takes what the kernel leaves.
    lu.setDenseSwitchDensity(1e-9);
    lu.factorize(A, basis);
    CHECK(lu.denseTailStepsForTesting() == n - lu.prepassStepsForTesting());
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);

    // Under BTF block-wise elimination over several blocks it stands aside.
    lu.setDenseSwitchDensity(0.0);
    lu.setBtfBlockElimination(true);
    lu.factorize(A, basis);
    REQUIRE(lu.numBtfBlocks() > 1);  // each slack is a block of its own
    CHECK(lu.prepassStepsForTesting() == 0);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-9);
}

TEST_CASE("SparseLU: fast setup factorizes bit for bit as the plain setup", "[lu]") {
    // The fast setup (#576) skips detectBTF past its work cap, reads the CSC
    // directly and fuses U's remap into finishUStorage: same pivots, same
    // factors, so the solves agree to the bit. n = 600 runs detectBTF, which
    // finds several blocks, so U's remap goes through the BTF column order;
    // n = 1500 skips it.
    const Index n = GENERATE(Index{600}, Index{1500});
    const bool prepass = GENERATE(false, true);
    const bool ft = GENERATE(false, true);
    const bool btf_blocks = GENERATE(false, true);
    CAPTURE(n, prepass, ft, btf_blocks);
    const SparseMatrix A = slackHeavyMatrix(n, n / 6, 3, 5764U);
    const std::vector<Index> basis = slackBasis(n, 0.5, 5765U);

    auto setUp = [&](SparseLU& lu, bool fast_setup) {
        lu.setForrestTomlin(ft);
        lu.setSingletonPrepass(prepass);
        lu.setBtfBlockElimination(btf_blocks);
        lu.setFastSetup(fast_setup);
        lu.factorize(A, basis);
    };
    SparseLU plain;
    SparseLU fast;
    setUp(plain, false);
    setUp(fast, true);
    CHECK(fast.fastSetup());
    CHECK(fast.numBtfBlocks() == plain.numBtfBlocks());
    if (btf_blocks && n == 600) {
        REQUIRE(plain.numBtfBlocks() > 1);  // each slack is a block of its own
    }
    CHECK(std::ranges::equal(fast.rowPermutation(), plain.rowPermutation()));
    CHECK(std::ranges::equal(fast.colPermutation(), plain.colPermutation()));
    CHECK(fast.sameFactorsForTesting(plain));
    std::mt19937 rng(5766U);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (int t = 0; t < 4; ++t) {
        std::vector<Real> rhs(static_cast<std::size_t>(n));
        for (Real& v : rhs) {
            v = dist(rng);
        }
        std::vector<Real> a = rhs;
        std::vector<Real> b = rhs;
        plain.ftran(a);
        fast.ftran(b);
        CHECK(a == b);
        a = rhs;
        b = rhs;
        plain.btran(a);
        fast.btran(b);
        CHECK(a == b);
    }
}

TEST_CASE("SparseLU: fast setup's kernel-local kernel gives the same factors", "[lu]") {
    // After the pre-pass, without a BTF permutation, the fast setup builds
    // the Markowitz kernel in an index space of its own (#579). The
    // renumbering keeps every order, so the pivots and the factors are the
    // same, bit for bit: both sides of the fast pivot search's dimension
    // (500; below it, n = 90, under detectBTF's minimum, so no BTF
    // permutation) and of detectBTF's cap, kernels with fill, the dense
    // tail, batched bucket moves, FT updates after it. At n = 300 detectBTF
    // runs on heavy fill, so that one is cyclic and has no BTF permutation on
    // any standard library (#663); it peels nothing. At 700 and 1500
    // detectBTF's cap rules BTF out, and any singleton rows drawn there give
    // a real renumbering.
    const Index n = GENERATE(Index{90}, Index{300}, Index{700}, Index{1500});
    const int kind = GENERATE(0, 1);  // 0: heavy fill, 1: slack-heavy with a kernel
    const Real dense_switch = GENERATE(0.0, 0.3);
    const bool batched = GENERATE(false, true);
    const bool ft = GENERATE(false, true);
    CAPTURE(n, kind, dense_switch, batched, ft);
    const SparseMatrix A = kind == 0 ? heavyFillBasis(n, 0, 6, 5790U, /*cyclic=*/n == 300)
                                     : slackHeavyMatrix(n, n / 6, 4, 5791U);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    if (kind == 0) {
        std::iota(basis.begin(), basis.end(), 0);
    } else {
        basis = slackBasis(n, 0.5, 5792U);
    }
    auto setUp = [&](SparseLU& lu, bool fast_setup) {
        lu.setForrestTomlin(ft);
        lu.setSingletonPrepass(true);
        lu.setDenseSwitchDensity(dense_switch);
        lu.setBatchedBucketMoves(batched);
        lu.setFastSetup(fast_setup);
        lu.factorize(A, basis);
    };
    SparseLU plain;
    SparseLU fast;
    setUp(plain, false);
    setUp(fast, true);
    CAPTURE(fast.prepassStepsForTesting(), fast.kernelDimForTesting(),
            fast.denseTailStepsForTesting());
    CHECK(plain.kernelDimForTesting() == n);
    const bool no_btf_perm = kind == 0 || n == 1500 || n < SparseLU::kBtfMinDim;
    if (no_btf_perm) {
        // No BTF permutation: the kernel is the rows the pre-pass left.
        CHECK(fast.kernelDimForTesting() == n - fast.prepassStepsForTesting());
    }
    if (kind == 1 && no_btf_perm) {
        REQUIRE(fast.prepassStepsForTesting() > 0);  // a real renumbering
    }
    if (dense_switch > 0.0) {
        CHECK(fast.denseTailStepsForTesting() > 0);
    }
    CHECK(fast.prepassStepsForTesting() == plain.prepassStepsForTesting());
    CHECK(fast.denseTailStepsForTesting() == plain.denseTailStepsForTesting());
    CHECK(std::ranges::equal(fast.rowPermutation(), plain.rowPermutation()));
    CHECK(std::ranges::equal(fast.colPermutation(), plain.colPermutation()));
    CHECK(fast.sameFactorsForTesting(plain));
    CHECK(fast.prepassViewsForTesting() == no_btf_perm);
    CHECK_FALSE(plain.prepassViewsForTesting());
    std::mt19937 rng(5793U);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    auto randomVector = [&] {
        std::vector<Real> v(static_cast<std::size_t>(n));
        for (Real& x : v) {
            x = dist(rng);
        }
        return v;
    };
    for (int t = 0; t < 4; ++t) {
        const std::vector<Real> rhs = randomVector();
        std::vector<Real> a = rhs;
        std::vector<Real> b = rhs;
        plain.ftran(a);
        fast.ftran(b);
        CHECK(a == b);
        a = rhs;
        b = rhs;
        plain.btran(a);
        fast.btran(b);
        CHECK(a == b);
        // An update replacing position t by a random column, then solves.
        std::vector<Real> col = randomVector();
        plain.ftran(col);
        plain.updateFromFtranColumn(t, col);
        fast.updateFromFtranColumn(t, col);
        a = rhs;
        b = rhs;
        plain.ftran(a);
        fast.ftran(b);
        CHECK(a == b);
    }
}

TEST_CASE("SparseLU: fast setup's U rows from the pre-pass copy, with and without a kernel",
          "[lu]") {
    // Triangular bases peel as column singletons, so their U rows come from
    // the pre-pass's row-wise copy (#580), with and without spare slots
    // (FT), and the factors are those of the plain setup. Upper triangular:
    // each pivot comes first in its row, and no kernel is left, so the rows
    // end at the end of U. Lower triangular: each pivot comes last, so the
    // copy writes it past its row. With a dense leading block the block is
    // left as the kernel, whose rows sit right after the copy's.
    const Index n = GENERATE(Index{90}, Index{1500});
    const int shape = GENERATE(0, 1, 2);  // 0: upper, 1: lower, 2: lower with a kernel
    const bool ft = GENERATE(false, true);
    CAPTURE(n, shape, ft);
    // Enough kernel U entries (about kKernel^2 / 2) that the copy's first
    // rows land below them, where their spare slots need clearing.
    constexpr Index kKernel = 32;
    std::mt19937 gen(5801U);
    std::uniform_int_distribution<Index> any_row(0, n - 1);
    std::uniform_real_distribution<Real> val(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 3.0 + val(gen)});
        for (int e = 0; e < 4; ++e) {
            if (shape == 0 && j > 0) {
                trips.push_back({any_row(gen) % j, j, val(gen)});
            } else if (shape != 0 && j < n - 1) {
                trips.push_back({j + 1 + any_row(gen) % (n - j - 1), j, val(gen)});
            }
        }
    }
    if (shape == 2) {
        for (Index j = 0; j < kKernel; ++j) {
            for (Index i = 0; i < kKernel; ++i) {
                if (i != j) {
                    trips.push_back({i, j, 0.5 + 0.1 * val(gen)});
                }
            }
        }
    }
    const SparseMatrix A(n, n, trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);
    auto setUp = [&](SparseLU& lu, bool fast_setup) {
        lu.setForrestTomlin(ft);
        lu.setSingletonPrepass(true);
        lu.setFastSetup(fast_setup);
        lu.factorize(A, basis);
    };
    SparseLU plain;
    SparseLU fast;
    setUp(plain, false);
    setUp(fast, true);
    const Index peeled = shape == 2 ? n - kKernel : n;
    REQUIRE(fast.prepassStepsForTesting() == peeled);
    CHECK(plain.prepassStepsForTesting() == peeled);
    CHECK(fast.kernelDimForTesting() == n - peeled);
    CHECK(std::ranges::equal(fast.rowPermutation(), plain.rowPermutation()));
    CHECK(std::ranges::equal(fast.colPermutation(), plain.colPermutation()));
    CHECK(fast.sameFactorsForTesting(plain));
    CHECK(fast.prepassViewsForTesting());
    CHECK(fast.identityResidualForTesting(A, basis, n) < 1e-9);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (int t = 0; t < 4; ++t) {
        std::vector<Real> rhs(static_cast<std::size_t>(n));
        for (Real& x : rhs) {
            x = dist(gen);
        }
        std::vector<Real> a = rhs;
        std::vector<Real> b = rhs;
        plain.ftran(a);
        fast.ftran(b);
        CHECK(a == b);
        a = rhs;
        b = rhs;
        plain.btran(a);
        fast.btran(b);
        CHECK(a == b);
        std::vector<Real> col = rhs;
        plain.ftran(col);
        plain.updateFromFtranColumn(t, col);
        fast.updateFromFtranColumn(t, col);
        a = rhs;
        b = rhs;
        plain.btran(a);
        fast.btran(b);
        CHECK(a == b);
    }
}

TEST_CASE("SparseLU: fast setup's CSC views and empty-eta jumps give the same factors", "[lu]") {
    // A run of slacks, whose steps have empty L etas, ahead of the nested
    // eta basis, whose steps form supernodes: L's adjacency and supernode
    // detection jump the empty runs (#581) and find the same panels (the
    // Markowitz loop's order forms them; the pre-pass's peels the nested
    // block in an order that forms none). The pre-pass reads the basis
    // through views of the CSC unless an entry is filtered out: one below
    // the zero tolerance, or one in a row past the basis's dimension, in the
    // last column, so the views pass has counted the rest before it falls
    // back to the copy. Below kBtfMinDim and past detectBTF's cap, so no BTF
    // permutation.
    const Index slacks = GENERATE(Index{12}, Index{1500});
    const int filtered = GENERATE(0, 1, 2);  // 0: none, 1: a tiny entry, 2: an entry past dim
    const bool prepass = GENERATE(false, true);
    const bool ft = GENERATE(false, true);
    CAPTURE(slacks, filtered, prepass, ft);
    constexpr Index kNested = 80;
    constexpr Index kPanel = 30;
    const Index n = slacks + kNested;
    std::vector<Triplet> trips;
    for (Index i = 0; i < slacks; ++i) {
        trips.push_back({i, i, 1.0});
    }
    for (const Triplet& t : makeNestedEtaBasis(kNested, kPanel)) {
        trips.push_back({t.row + slacks, t.col + slacks, t.val});
    }
    if (filtered == 1) {
        trips.push_back({0, n - 1, 1e-15});
    } else if (filtered == 2) {
        trips.push_back({n, n - 1, 2.0});
    }
    const SparseMatrix A(filtered == 2 ? n + 1 : n, n, trips);
    if (filtered == 1) {
        REQUIRE(A.coeff(0, n - 1) == 1e-15);
    }
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);
    auto setUp = [&](SparseLU& lu, bool fast_setup) {
        lu.setForrestTomlin(ft);
        lu.setSingletonPrepass(prepass);
        lu.setFastSetup(fast_setup);
        lu.factorize(A, basis);
    };
    SparseLU plain;
    SparseLU fast;
    setUp(plain, false);
    setUp(fast, true);
    CAPTURE(plain.numSupernodes(), fast.prepassStepsForTesting());
    if (!prepass) {
        REQUIRE(plain.numSupernodes() >= 1);
        // The comparison sees a difference in the panels alone.
        SparseLU scalar;
        scalar.setSupernodalEnabled(false);
        setUp(scalar, true);
        CHECK_FALSE(scalar.sameFactorsForTesting(plain));
    }
    CHECK(fast.numSupernodes() == plain.numSupernodes());
    CHECK(fast.prepassViewsForTesting() == (prepass && filtered == 0));
    CHECK(fast.sameFactorsForTesting(plain));
    CHECK(fast.identityResidualForTesting(A, basis, n) < 1e-9);
    std::mt19937 rng(5811U);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    for (int t = 0; t < 3; ++t) {
        std::vector<Real> rhs(static_cast<std::size_t>(n));
        for (Real& x : rhs) {
            x = dist(rng);
        }
        std::vector<Real> a = rhs;
        std::vector<Real> b = rhs;
        std::vector<Index> pa;
        std::vector<Index> pb;
        for (Index i = 0; i < n; ++i) {
            pa.push_back(i);
        }
        pb = pa;
        plain.ftranSparse(a, pa);
        fast.ftranSparse(b, pb);
        CHECK(a == b);
        a = rhs;
        b = rhs;
        plain.btran(a);
        fast.btran(b);
        CHECK(a == b);
        std::vector<Real> col = rhs;
        plain.ftran(col);
        plain.updateFromFtranColumn(t, col);
        fast.updateFromFtranColumn(t, col);
        a = rhs;
        b = rhs;
        plain.ftran(a);
        fast.ftran(b);
        CHECK(a == b);
    }
    // Factorizing again reuses the pre-pass's storage.
    plain.factorize(A, basis);
    fast.factorize(A, basis);
    CHECK(fast.sameFactorsForTesting(plain));
}

namespace {

// The unit steps setLogicalFirst should take: the basis columns of one
// stored entry, kept by the build's filter (above kZeroTol, 1e-13, in a row
// of the basis), in basis order, each in a row no earlier one took.
std::vector<Index> expectedUnitColumns(const SparseMatrix& A, std::span<const Index> basis) {
    std::vector<uint8_t> taken(basis.size(), uint8_t{0});
    std::vector<Index> out;
    for (std::size_t p = 0; p < basis.size(); ++p) {
        const SparseVectorView col = A.col(basis[p]);
        if (col.size() != 1) {
            continue;
        }
        const auto r = static_cast<std::size_t>(col.indices[0]);
        if (r < basis.size() && std::abs(col.values[0]) > 1e-13 && taken[r] == 0) {
            taken[r] = uint8_t{1};
            out.push_back(static_cast<Index>(p));
        }
    }
    return out;
}

// Replace basis position q by column `entering`, through `lu`'s update.
void enterColumn(SparseLU& lu, const SparseMatrix& A, std::vector<Index>& basis, Index entering) {
    const auto n = static_cast<Index>(basis.size());
    std::vector<Real> col = denseColumn(A, entering);
    std::vector<Index> pattern;
    for (Index i = 0; i < n; ++i) {
        if (col[static_cast<std::size_t>(i)] != 0.0) {
            pattern.push_back(i);
        }
    }
    lu.ftranSparse(col, pattern, SparseLU::Spike::Keep);
    const Index q = largestEntry(col);
    lu.updateFromFtranColumn(q, col, pattern, SparseLU::Spike::Keep);
    basis[static_cast<std::size_t>(q)] = entering;
}

}  // namespace

TEST_CASE("SparseLU: logical-first pivots the unit columns first and still solves", "[lu]") {
    // setLogicalFirst (#582) pivots the basis's unit columns (the slacks
    // here, and any structural of one entry) first, in basis order, and
    // leaves them out of the pre-pass's copies. The pivots move, so the
    // factors are checked against a fresh plain factorization, before and
    // through updates, and the peeled set, the kernel and the fill against
    // the fast setup without it. n = 90 and 1500 have no BTF permutation; at
    // n = 700 detectBTF finds one and logical-first stands aside.
    const Index n = GENERATE(Index{90}, Index{700}, Index{1500});
    const Real slack_share = GENERATE(0.5, 0.9);
    const bool ft = GENERATE(false, true);
    const Real dense_switch = GENERATE(0.0, 0.3);
    CAPTURE(n, slack_share, ft, dense_switch);
    const SparseMatrix A = slackHeavyMatrix(n, n / 6, 3, 5820U);
    std::vector<Index> basis = slackBasis(n, slack_share, 5821U);
    const bool no_btf_perm = n != 700;

    auto setUp = [&](SparseLU& lu, bool logical_first) {
        lu.setForrestTomlin(ft);
        lu.setMaxUpdates(1000);
        lu.setSingletonPrepass(true);
        lu.setFastSetup(true);
        lu.setDenseSwitchDensity(dense_switch);
        lu.setLogicalFirst(logical_first);
        lu.factorize(A, basis);
    };
    SparseLU off;
    SparseLU on;
    setUp(off, false);
    setUp(on, true);
    CHECK(on.logicalFirst());
    CHECK(off.unitStepsForTesting() == 0);
    const std::vector<Index> units = expectedUnitColumns(A, basis);
    REQUIRE(units.size() > static_cast<std::size_t>(n / 3));
    if (no_btf_perm) {
        REQUIRE(on.unitStepsForTesting() == static_cast<Index>(units.size()));
        for (std::size_t k = 0; k < units.size(); ++k) {
            CHECK(on.colPermutation()[k] == units[k]);
        }
    } else {
        // Standing aside, it factorizes as the fast setup does without it.
        CHECK(on.unitStepsForTesting() == 0);
        CHECK(std::ranges::equal(on.rowPermutation(), off.rowPermutation()));
        CHECK(std::ranges::equal(on.colPermutation(), off.colPermutation()));
    }
    // The same singletons peeled, the same kernel and the same fill.
    CHECK(on.prepassStepsForTesting() == off.prepassStepsForTesting());
    CHECK(on.kernelDimForTesting() == off.kernelDimForTesting());
    CHECK(on.denseTailStepsForTesting() == off.denseTailStepsForTesting());
    CHECK(on.factorNnz() == off.factorNnz());
    auto pivots = [](const SparseLU& f, Index steps) {
        std::vector<std::pair<Index, Index>> out;
        for (Index k = 0; k < steps; ++k) {
            out.emplace_back(f.rowPermutation()[static_cast<std::size_t>(k)],
                             f.colPermutation()[static_cast<std::size_t>(k)]);
        }
        std::ranges::sort(out);
        return out;
    };
    const Index peeled = on.prepassStepsForTesting();
    CHECK(pivots(on, peeled) == pivots(off, peeled));

    CHECK(on.identityResidualForTesting(A, basis, n) < 1e-9);
    std::mt19937 rng(5822U);
    checkAgainstFresh(on, A, basis, rng);
    const Index entering = std::min<Index>(n / 6, 60);  // the extra columns
    for (Index u = 0; u < entering; ++u) {
        enterColumn(on, A, basis, 2 * n + u);
        if ((u + 1) % 20 == 0 || u + 1 == entering) {
            checkAgainstFresh(on, A, basis, rng);
        }
    }
    // Again on the updated basis, reusing the last call's storage.
    on.factorize(A, basis);
    CHECK(on.identityResidualForTesting(A, basis, n) < 1e-9);
    checkAgainstFresh(on, A, basis, rng);
}

TEST_CASE("SparseLU: row singletons first peels the same pivots and puts more in L", "[lu]") {
    // setRowSingletonsFirst (#852) against the default order. A singleton
    // stays one until it is taken, so both orders peel the same pivots and
    // leave the same kernel, and L + U has the same size; a row singleton's
    // step puts its entries in L. n = 700 has a BTF permutation, the others
    // do not, and a tiny stored entry sends the fast setup to its copy.
    const Index n = GENERATE(Index{90}, Index{700}, Index{1500});
    const Real slack_share = GENERATE(0.5, 0.9);
    const bool ft = GENERATE(false, true);
    const auto [fast_setup, logical_first] =
        GENERATE(table<bool, bool>({{false, false}, {true, false}, {true, true}}));
    const bool tiny_entry = GENERATE(false, true);
    CAPTURE(n, slack_share, ft, fast_setup, logical_first, tiny_entry);
    SparseMatrix A = slackHeavyMatrix(n, n / 6, 3, 8520U);
    std::vector<Index> basis = slackBasis(n, slack_share, 8521U);
    if (tiny_entry) {
        std::vector<Triplet> trips;
        for (Index j = 0; j < A.numCols(); ++j) {
            const SparseVectorView col = A.col(j);
            for (Index k = 0; k < col.size(); ++k) {
                trips.push_back({col.indices[k], j, col.values[k]});
            }
        }
        const Index j = basis[0];
        Index r = 0;
        while (A.coeff(r, j) != 0.0) {
            ++r;
        }
        trips.push_back({r, j, 1e-15});
        A = SparseMatrix(n, A.numCols(), trips);
    }

    auto setUp = [&](SparseLU& lu, bool rows_first) {
        lu.setForrestTomlin(ft);
        lu.setMaxUpdates(1000);
        lu.setSingletonPrepass(true);
        lu.setFastSetup(fast_setup);
        lu.setLogicalFirst(logical_first);
        lu.setRowSingletonsFirst(rows_first);
        lu.setFactorProfiling(true);
        lu.factorize(A, basis);
    };
    SparseLU off;
    SparseLU on;
    setUp(off, false);
    setUp(on, true);
    CHECK(on.unitStepsForTesting() == off.unitStepsForTesting());
    const Index peeled = on.prepassStepsForTesting();
    CHECK(peeled == off.prepassStepsForTesting());
    auto pivots = [&](const SparseLU& f) {
        std::vector<std::pair<Index, Index>> out;
        for (Index k = 0; k < peeled; ++k) {
            out.emplace_back(f.rowPermutation()[static_cast<std::size_t>(k)],
                             f.colPermutation()[static_cast<std::size_t>(k)]);
        }
        std::ranges::sort(out);
        return out;
    };
    CHECK(pivots(on) == pivots(off));
    const SparseLU::FactorProfile& p = on.factorProfile();
    CHECK(p.row_singleton_steps > off.factorProfile().row_singleton_steps);
    CHECK(p.col_singleton_steps + p.row_singleton_steps + p.kernel_steps == n);
    CHECK(on.factorNnz() == off.factorNnz());
    CHECK(on.lNnz() > off.lNnz());
    if (fast_setup && !logical_first) {
        // The fast setup finds the row singletons without a row-wise copy of
        // the basis (#847): the factors are the plain setup's, bit for bit.
        SparseLU plain;
        plain.setForrestTomlin(ft);
        plain.setMaxUpdates(1000);
        plain.setSingletonPrepass(true);
        plain.setRowSingletonsFirst(true);
        plain.factorize(A, basis);
        CHECK(on.sameFactorsForTesting(plain));
    }

    CHECK(on.identityResidualForTesting(A, basis, n) < 1e-9);
    std::mt19937 rng(8522U);
    checkAgainstFresh(on, A, basis, rng);
    const Index entering = std::min<Index>(n / 6, 60);  // the extra columns
    for (Index u = 0; u < entering; ++u) {
        enterColumn(on, A, basis, 2 * n + u);
        if ((u + 1) % 20 == 0 || u + 1 == entering) {
            checkAgainstFresh(on, A, basis, rng);
        }
    }
    CHECK((on.rowEtaNnz() > 0) == ft);
    // Again on the updated basis, reusing the last call's storage.
    on.factorize(A, basis);
    CHECK(on.rowEtaNnz() == 0);
    CHECK(on.identityResidualForTesting(A, basis, n) < 1e-9);
    checkAgainstFresh(on, A, basis, rng);
}

TEST_CASE("SparseLU: row singletons first leaves a few columns to the other passes", "[lu]") {
    // Only what the row singletons leave is copied row-wise for the column
    // singletons and the kernel (#847). Here a lower triangle is all row
    // singletons, and they leave three column singletons and a cycle of five
    // columns. The larger basis goes first, so the smaller one finds every
    // buffer and U's spare slots holding the larger one's contents.
    const bool ft = GENERATE(false, true);
    const bool logical_first = GENERATE(false, true);
    CAPTURE(ft, logical_first);
    constexpr Index kCycle = 5;
    constexpr Index kTriangle = kCycle + 3;  // the first column of the triangle
    auto matrix = [](Index n, unsigned seed) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<Real> val(-1.0, 1.0);
        std::vector<Triplet> trips;
        for (Index j = 0; j < kCycle; ++j) {
            trips.push_back({j, j, 3.0 + val(gen)});
            trips.push_back({(j + 1) % kCycle, j, val(gen)});
        }
        // Columns of one entry, in rows that reach into the cycle.
        for (Index j = kCycle; j < kTriangle; ++j) {
            trips.push_back({j, j, 3.0 + val(gen)});
            trips.push_back({j, j - kCycle, val(gen)});
            trips.push_back({j, kCycle - 1, val(gen)});
        }
        std::uniform_int_distribution<Index> any(0, n - 1);
        for (Index j = kTriangle; j < n; ++j) {
            trips.push_back({j, j, 3.0 + val(gen)});
            // Into the rows above the triangle, and down the triangle.
            trips.push_back({any(gen) % kTriangle, j, val(gen)});
            if (j < n - 1) {
                trips.push_back({j + 1 + any(gen) % (n - j - 1), j, val(gen)});
            }
        }
        return SparseMatrix(n, n, trips);
    };
    auto setUp = [&](SparseLU& lu, bool fast_setup) {
        lu.setForrestTomlin(ft);
        lu.setSingletonPrepass(true);
        lu.setFastSetup(fast_setup);
        lu.setLogicalFirst(fast_setup && logical_first);
        lu.setRowSingletonsFirst(true);
    };
    SparseLU reused;
    setUp(reused, true);
    std::mt19937 rng(8472U);
    for (const Index n : {Index{1500}, Index{90}, Index{1200}}) {
        CAPTURE(n);
        const SparseMatrix A = matrix(n, 8470U + static_cast<unsigned>(n));
        std::vector<Index> basis(static_cast<std::size_t>(n));
        std::iota(basis.begin(), basis.end(), 0);
        reused.factorize(A, basis);
        // Logical-first takes the three columns of one entry as unit steps,
        // before the row singletons.
        CHECK(reused.unitStepsForTesting() == (logical_first ? kTriangle - kCycle : 0));
        CHECK(reused.prepassStepsForTesting() == n - kCycle);
        CHECK(reused.kernelDimForTesting() == kCycle);
        CHECK(reused.identityResidualForTesting(A, basis, n) < 1e-9);
        checkAgainstFresh(reused, A, basis, rng);
        if (!logical_first) {
            SparseLU plain;
            setUp(plain, false);
            plain.factorize(A, basis);
            CHECK(reused.sameFactorsForTesting(plain));
        }
    }
}

TEST_CASE("SparseLU: logical-first on triangular, identity and singular bases", "[lu]") {
    // Bases where the unit columns are few, all, or collide. Upper
    // triangular: only column 0 is a unit column, the rest follow as column
    // singletons. Lower triangular: the last column is the unit column, and
    // its row's U row is empty. An identity: every step is a unit step, and
    // U is empty. A filtered entry: a column of one entry below the zero
    // tolerance is no unit column. A taken row: two unit columns in one row
    // leave the second to the kernel, which finds the basis singular.
    const Index n = GENERATE(Index{90}, Index{1500});
    const bool ft = GENERATE(false, true);
    CAPTURE(n, ft);
    auto make = [](bool logical_first, bool ftu) {
        SparseLU lu;
        lu.setForrestTomlin(ftu);
        lu.setSingletonPrepass(true);
        lu.setFastSetup(true);
        lu.setLogicalFirst(logical_first);
        return lu;
    };
    std::mt19937 gen(5830U);
    std::uniform_int_distribution<Index> any_row(0, n - 1);
    std::uniform_real_distribution<Real> val(-1.0, 1.0);
    for (int shape = 0; shape < 2; ++shape) {
        CAPTURE(shape);
        std::vector<Triplet> trips;
        for (Index j = 0; j < n; ++j) {
            trips.push_back({j, j, 3.0 + val(gen)});
            for (int e = 0; e < 4; ++e) {
                if (shape == 0 && j > 0) {
                    trips.push_back({any_row(gen) % j, j, val(gen)});
                } else if (shape == 1 && j < n - 1) {
                    trips.push_back({j + 1 + any_row(gen) % (n - j - 1), j, val(gen)});
                }
            }
        }
        const SparseMatrix A(n, n, trips);
        std::vector<Index> basis(static_cast<std::size_t>(n));
        std::iota(basis.begin(), basis.end(), 0);
        SparseLU on = make(true, ft);
        on.factorize(A, basis);
        CHECK(on.unitStepsForTesting() == 1);
        CHECK(on.prepassStepsForTesting() == n);
        CHECK(on.colPermutation()[0] == (shape == 0 ? 0 : n - 1));
        CHECK(on.identityResidualForTesting(A, basis, n) < 1e-9);
        std::mt19937 rng(5831U);
        checkAgainstFresh(on, A, basis, rng);
    }

    // The identity: all unit steps.
    const SparseMatrix S = slackHeavyMatrix(n, 0, 3, 5832U);
    std::vector<Index> slacks(static_cast<std::size_t>(n));
    std::iota(slacks.begin(), slacks.end(), 0);
    SparseLU id = make(true, ft);
    id.factorize(S, slacks);
    CHECK(id.unitStepsForTesting() == n);
    CHECK(id.factorNnz() == static_cast<std::size_t>(n));
    CHECK(id.identityResidualForTesting(S, slacks, n) < 1e-12);
    // Through updates, too.
    std::vector<Index> basis = slacks;
    std::mt19937 rng(5833U);
    for (Index u = 0; u < 30; ++u) {
        enterColumn(id, S, basis, n + 3 * u);
    }
    checkAgainstFresh(id, S, basis, rng);

    // A slack scaled below the zero tolerance is filtered, not a unit
    // column: its column is empty and the basis singular.
    std::vector<Triplet> tiny;
    for (Index i = 0; i < n; ++i) {
        tiny.push_back({i, i, i == 1 ? 1e-15 : 1.0});
    }
    const SparseMatrix T(n, n, tiny);
    SparseLU t = make(true, ft);
    CHECK_THROWS_AS(t.factorize(T, slacks), std::runtime_error);
    CHECK(t.unitStepsForTesting() == n - 1);

    // A nonsingular basis with one filtered entry, so the pre-pass copies
    // the basis instead of viewing the CSC: the structurals' entries in the
    // unit columns' rows still leave the counts and go to those rows' U.
    // Structural j - n has 3 + v on row j - n and three entries below 1 in
    // any rows: diagonally heavy, though not strictly dominant, so the
    // residual checks below confirm it nonsingular at this seed. The first
    // one also stores a 1e-15 entry.
    {
        const Index k = n / 5;
        std::vector<Triplet> mixed;
        for (Index i = 0; i < n; ++i) {
            mixed.push_back({i, i, 1.0});
        }
        for (Index s = 0; s < k; ++s) {
            std::vector<uint8_t> used(static_cast<std::size_t>(n), uint8_t{0});
            used[static_cast<std::size_t>(s)] = uint8_t{1};
            mixed.push_back({s, n + s, 3.0 + val(gen)});
            for (int e = 0; e < 3; ++e) {
                const Index r = any_row(gen);
                if (used[static_cast<std::size_t>(r)] == 0) {
                    used[static_cast<std::size_t>(r)] = uint8_t{1};
                    mixed.push_back({r, n + s, 0.9 * val(gen)});
                }
            }
            if (s == 0) {
                for (Index r = 0; r < n; ++r) {
                    if (used[static_cast<std::size_t>(r)] == 0) {
                        mixed.push_back({r, n, 1e-15});
                        break;
                    }
                }
            }
        }
        const SparseMatrix M(n, n + k, mixed);
        std::vector<Index> mb(static_cast<std::size_t>(n));
        std::iota(mb.begin(), mb.end(), 0);
        for (Index s = 0; s < k; ++s) {
            mb[static_cast<std::size_t>(s)] = n + s;
        }
        SparseLU off = make(false, ft);
        SparseLU on = make(true, ft);
        off.factorize(M, mb);
        on.factorize(M, mb);
        CHECK_FALSE(on.prepassViewsForTesting());
        CHECK(on.unitStepsForTesting() == static_cast<Index>(expectedUnitColumns(M, mb).size()));
        CHECK(on.unitStepsForTesting() == n - k);
        CHECK(on.factorNnz() == off.factorNnz());
        CHECK(on.kernelDimForTesting() == off.kernelDimForTesting());
        CHECK(on.identityResidualForTesting(M, mb, n) < 1e-9);
        std::mt19937 rng_m(5834U);
        checkAgainstFresh(on, M, mb, rng_m);
        on.factorize(M, mb);  // again, reusing the storage
        CHECK(on.identityResidualForTesting(M, mb, n) < 1e-9);
    }

    // Two copies of one slack: the second finds its row taken.
    slacks[1] = 0;
    SparseLU twice = make(true, ft);
    CHECK_THROWS_AS(twice.factorize(S, slacks), std::runtime_error);
    CHECK(twice.unitStepsForTesting() == n - 1);
}

TEST_CASE("SparseLU: logical-first stands aside without the fast setup or the pre-pass", "[lu]") {
    constexpr Index n = 1500;
    const SparseMatrix A = slackHeavyMatrix(n, 0, 3, 5840U);
    const std::vector<Index> basis = slackBasis(n, 0.5, 5841U);
    for (const bool fast_setup : {false, true}) {
        for (const bool prepass : {false, true}) {
            if (fast_setup && prepass) {
                continue;
            }
            CAPTURE(fast_setup, prepass);
            SparseLU plain;
            SparseLU lf;
            for (SparseLU* lu : {&plain, &lf}) {
                lu->setSingletonPrepass(prepass);
                lu->setFastSetup(fast_setup);
            }
            lf.setLogicalFirst(true);
            plain.factorize(A, basis);
            lf.factorize(A, basis);
            CHECK(lf.unitStepsForTesting() == 0);
            CHECK(std::ranges::equal(lf.rowPermutation(), plain.rowPermutation()));
            CHECK(std::ranges::equal(lf.colPermutation(), plain.colPermutation()));
        }
    }
}

TEST_CASE("SparseLU: singleton pre-pass peels an identity and reports a singular basis", "[lu]") {
    constexpr Index n = 300;
    const SparseMatrix A = slackHeavyMatrix(n, 0, 3, 5563U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);  // all slacks
    SparseLU lu;
    CHECK_FALSE(lu.singletonPrepass());
    lu.setSingletonPrepass(true);
    lu.factorize(A, basis);
    CHECK(lu.prepassStepsForTesting() == n);
    CHECK(lu.identityResidualForTesting(A, basis, n) < 1e-12);

    // Two copies of one slack: the second has no free row left, so it is
    // left to the loop, which finds no pivot for it.
    basis[1] = 0;
    CHECK_THROWS_AS(lu.factorize(A, basis), std::runtime_error);
}

TEST_CASE("SparseLU: batched bucket moves give the same factors", "[lu]") {
    // Moving each touched row and column to its count bucket once per step
    // (#570) leaves the buckets' order, and so every pivot, as the per-entry
    // moves do: the factors are the same, bit for bit. Both sides of the
    // fast pivot search's dimension (500), with fill, singletons, the
    // pre-pass, BTF and the dense tail.
    const Index n = GENERATE(Index{300}, Index{700});
    const int kind = GENERATE(0, 1);  // 0: heavy fill, 1: slack-heavy with a kernel
    const bool prepass = GENERATE(false, true);
    const bool btf = GENERATE(false, true);
    const Real dense_switch = GENERATE(0.0, 0.3);
    CAPTURE(n, kind, prepass, btf, dense_switch);
    const SparseMatrix A =
        kind == 0 ? heavyFillBasis(n, 0, 6, 5700U) : slackHeavyMatrix(n, 0, 4, 5701U);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    if (kind == 0) {
        std::iota(basis.begin(), basis.end(), 0);
    } else {
        basis = slackBasis(n, 0.5, 5702U);
    }

    auto factor = [&](bool batched) {
        auto lu = std::make_unique<SparseLU>();
        lu->setSingletonPrepass(prepass);
        lu->setBtfBlockElimination(btf);
        lu->setDenseSwitchDensity(dense_switch);
        lu->setBatchedBucketMoves(batched);
        lu->setFactorProfiling(true);
        lu->factorize(A, basis);
        return lu;
    };
    const auto plain = factor(false);
    const auto batched = factor(true);
    CHECK(batched->batchedBucketMoves());
    CHECK(plain->factorProfile().kernel_steps > 0);
    CHECK(std::ranges::equal(plain->rowPermutation(), batched->rowPermutation()));
    CHECK(std::ranges::equal(plain->colPermutation(), batched->colPermutation()));
    CHECK(plain->factorNnz() == batched->factorNnz());
    CHECK(plain->denseTailStepsForTesting() == batched->denseTailStepsForTesting());

    std::mt19937 rng(5703U);
    std::uniform_real_distribution<Real> val(-1.0, 1.0);
    std::vector<Real> rhs(static_cast<std::size_t>(n));
    for (Real& v : rhs) {
        v = val(rng);
    }
    std::vector<Real> x_plain = rhs;
    std::vector<Real> x_batched = rhs;
    plain->ftran(x_plain);
    batched->ftran(x_batched);
    CHECK(x_plain == x_batched);
    x_plain = rhs;
    x_batched = rhs;
    plain->btran(x_plain);
    batched->btran(x_batched);
    CHECK(x_plain == x_batched);
}

TEST_CASE("SparseLU: skipping empty count buckets gives the same factors", "[lu]") {
    // The pivot search's jump over empty column count buckets (#578) visits
    // the nonempty ones in the same order with the same break, so the pivots
    // and the factors are the same, bit for bit. Both sides of the fast pivot
    // search's dimension (500) and the low-fill search, with fill,
    // singletons, the pre-pass, the fast setup's kernel-local buckets (#579),
    // BTF, the dense tail and batched moves.
    const Index n = GENERATE(Index{300}, Index{700}, Index{1500});
    const int kind = GENERATE(0, 1);  // 0: heavy fill, 1: slack-heavy with a kernel
    if (n == 1500 && kind == 0) {
        // n = 1500 is for the fast setup's small kernel-local kernel (past
        // detectBTF's cap); heavy fill there only costs time.
        return;
    }
    // 0: no pre-pass, 1: the pre-pass, 2: the pre-pass and the fast setup.
    const int setup = GENERATE(0, 1, 2);
    const bool prepass = setup >= 1;
    const bool fast_setup = setup == 2;
    const bool btf = GENERATE(false, true);
    const Real dense_switch = GENERATE(0.0, 0.3);
    // 0: plain, 1: batched moves, 2: batched moves and the low-fill search
    // (the costly one, so not also without batched moves).
    const int search = GENERATE(0, 1, 2);
    const bool batched = search >= 1;
    const bool low_fill = search == 2;
    CAPTURE(n, kind, prepass, fast_setup, btf, dense_switch, batched, low_fill);
    const SparseMatrix A =
        kind == 0 ? heavyFillBasis(n, 0, 6, 5780U) : slackHeavyMatrix(n, 0, 4, 5781U);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    if (kind == 0) {
        std::iota(basis.begin(), basis.end(), 0);
    } else {
        basis = slackBasis(n, 0.5, 5782U);
    }

    auto factor = [&](bool skip_empty) {
        auto lu = std::make_unique<SparseLU>();
        lu->setSingletonPrepass(prepass);
        lu->setFastSetup(fast_setup);
        lu->setBtfBlockElimination(btf);
        lu->setDenseSwitchDensity(dense_switch);
        lu->setBatchedBucketMoves(batched);
        lu->setLowFillPivotSearch(low_fill);
        lu->setSkipEmptyBuckets(skip_empty);
        lu->setFactorProfiling(true);
        lu->factorize(A, basis);
        return lu;
    };
    const auto plain = factor(false);
    const auto skip = factor(true);
    CHECK_FALSE(plain->skipEmptyBuckets());
    CHECK(skip->skipEmptyBuckets());
    CHECK(plain->kernelDimForTesting() == skip->kernelDimForTesting());
    if (n == 1500 && fast_setup) {
        CHECK(skip->kernelDimForTesting() < n);  // the buckets are kernel-local
    }
    CHECK(plain->factorProfile().kernel_steps > 0);
    CHECK(std::ranges::equal(plain->rowPermutation(), skip->rowPermutation()));
    CHECK(std::ranges::equal(plain->colPermutation(), skip->colPermutation()));
    CHECK(plain->factorNnz() == skip->factorNnz());
    CHECK(plain->lastRefactorWork() == skip->lastRefactorWork());
    CHECK(plain->denseTailStepsForTesting() == skip->denseTailStepsForTesting());

    std::mt19937 rng(5783U);
    std::uniform_real_distribution<Real> val(-1.0, 1.0);
    std::vector<Real> rhs(static_cast<std::size_t>(n));
    for (Real& v : rhs) {
        v = val(rng);
    }
    std::vector<Real> x_plain = rhs;
    std::vector<Real> x_skip = rhs;
    plain->ftran(x_plain);
    skip->ftran(x_skip);
    CHECK(x_plain == x_skip);
    x_plain = rhs;
    x_skip = rhs;
    plain->btran(x_plain);
    skip->btran(x_skip);
    CHECK(x_plain == x_skip);
}

TEST_CASE("SparseLU: threshold pivot search solves accurately", "[lu]") {
    // The threshold search (#577) replaces the fast pivot path on bases of
    // dimension 500 and up, so there its factors differ but must solve B x = b
    // and B^T y = b; below 500, and under the low-fill search, it changes
    // nothing. With fill, singletons, the pre-pass, the fast setup and its
    // kernel-local buckets (#579), BTF, the dense tail, and batched moves with
    // the empty-bucket flag set (which this search does not use).
    const Index n = GENERATE(Index{300}, Index{700}, Index{1500});
    const int kind = GENERATE(0, 1);  // 0: heavy fill, 1: slack-heavy with a kernel
    if (n == 1500 && kind == 0) {
        // n = 1500 is for the fast setup's kernel-local kernel (past
        // detectBTF's cap); heavy fill there only costs time.
        return;
    }
    // 0: no pre-pass, 1: the pre-pass, 2: the pre-pass and the fast setup.
    const int setup = GENERATE(0, 1, 2);
    const bool btf = GENERATE(false, true);
    const Real dense_switch = GENERATE(0.0, 0.3);
    const bool batched = GENERATE(false, true);
    // The costly low-fill search only shows the flag is ignored: one setting.
    const bool low_fill = GENERATE(false, true);
    if (low_fill && (setup != 1 || btf || dense_switch > 0.0 || !batched)) {
        return;
    }
    CAPTURE(n, kind, setup, btf, dense_switch, batched, low_fill);
    const SparseMatrix A =
        kind == 0 ? heavyFillBasis(n, 0, 6, 5790U) : slackHeavyMatrix(n, 0, 4, 5791U);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    if (kind == 0) {
        std::iota(basis.begin(), basis.end(), 0);
    } else {
        basis = slackBasis(n, 0.5, 5792U);
    }

    auto factor = [&](bool threshold) {
        auto lu = std::make_unique<SparseLU>();
        lu->setSingletonPrepass(setup >= 1);
        lu->setFastSetup(setup == 2);
        lu->setBtfBlockElimination(btf);
        lu->setDenseSwitchDensity(dense_switch);
        lu->setBatchedBucketMoves(batched);
        lu->setSkipEmptyBuckets(batched);
        lu->setLowFillPivotSearch(low_fill);
        lu->setThresholdPivotSearch(threshold);
        lu->setFactorProfiling(true);
        lu->factorize(A, basis);
        return lu;
    };
    const auto plain = factor(false);
    const auto threshold = factor(true);
    CHECK_FALSE(plain->thresholdPivotSearch());
    CHECK(threshold->thresholdPivotSearch());
    CHECK(threshold->factorProfile().kernel_steps > 0);
    CHECK(plain->kernelDimForTesting() == threshold->kernelDimForTesting());
    if (n == 1500 && setup == 2) {
        CHECK(threshold->kernelDimForTesting() < n);  // the buckets are kernel-local
    }
    const bool same = std::ranges::equal(plain->rowPermutation(), threshold->rowPermutation()) &&
                      std::ranges::equal(plain->colPermutation(), threshold->colPermutation());
    if (n < 500 || low_fill) {
        CHECK(same);
        CHECK(plain->factorNnz() == threshold->factorNnz());
    } else if (kind == 0) {
        CHECK_FALSE(same);  // the search ran: its pivots are not the fast path's
    }

    std::mt19937 rng(5793U);
    std::uniform_real_distribution<Real> val(-1.0, 1.0);
    std::vector<Real> b(static_cast<std::size_t>(n));
    for (Real& v : b) {
        v = val(rng);
    }
    std::vector<Real> x = b;
    threshold->ftran(x);
    const std::vector<Real> Bx = denseMultiply(A, basis, x);
    std::vector<Real> y = b;
    threshold->btran(y);
    const std::vector<Real> Bty = denseMultiplyTranspose(A, basis, y);
    Real max_residual = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        max_residual = std::max({max_residual, std::abs(Bx[i] - b[i]), std::abs(Bty[i] - b[i])});
    }
    CHECK(max_residual < 1e-9);
}

TEST_CASE("SparseLU: rolling updates back restores the marked solves bit for bit",
          "[lu][rollback]") {
    // Sparse product-form etas, and at n >= kFtDenseMinDim dense-stored ones.
    const bool dense = GENERATE(false, true);
    const Int kept_updates = GENERATE(0, 3);
    CAPTURE(dense, kept_updates);
    const Index n = dense ? 600 : 80;
    constexpr Index kExtra = 12;
    std::mt19937 rng(890U);
    std::uniform_real_distribution<Real> val_dist(-1.0, 1.0);
    std::vector<Triplet> trips;
    for (Index j = 0; j < n; ++j) {
        trips.push_back({j, j, 4.0 + val_dist(rng)});
        if (j + 7 < n) {
            trips.push_back({j + 7, j, 0.5 * val_dist(rng)});
        }
    }
    for (Index j = n; j < n + kExtra; ++j) {
        // Alternate full and sparse columns in the dense case.
        const Index step = dense && j % 2 == 0 ? 1 : 17;
        for (Index i = 0; i < n; i += step) {
            trips.push_back({i, j, (i == j - n ? 8.0 : 0.0) + 0.1 * val_dist(rng)});
        }
    }
    const SparseMatrix A(n, n + kExtra, trips);
    std::vector<Index> basis(static_cast<std::size_t>(n));
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.factorize(A, basis);

    const auto solves = [&] {
        std::vector<std::vector<Real>> out;
        for (const Index k : {Index{0}, Index{5}, n / 2, n - 1}) {
            std::vector<Real> x(static_cast<std::size_t>(n), 0.0);
            x[static_cast<std::size_t>(k)] = 1.0;
            auto y = x;
            std::vector<Index> pattern = {k};
            lu.ftranSparse(x, pattern);
            pattern = {k};
            lu.btranSparse(y, pattern);
            out.push_back(std::move(x));
            out.push_back(std::move(y));
        }
        for (const bool transpose : {false, true}) {
            auto x = makeRhs(n, 1.5);
            transpose ? lu.btran(x) : lu.ftran(x);
            out.push_back(std::move(x));
        }
        return out;
    };

    Index entering = n;
    for (Int u = 0; u < kept_updates; ++u) {
        enterColumn(lu, A, basis, entering++);
    }
    const auto mark = lu.markUpdates();
    const auto marked_basis = basis;
    const auto want = solves();

    // Twice: the updates made after a rollback go as well.
    for (Int round = 0; round < 2; ++round) {
        for (Index j = entering + round; j < n + kExtra; ++j) {
            enterColumn(lu, A, basis, j);
        }
        REQUIRE(lu.numUpdates() > kept_updates);
        CHECK(solves() != want);
        REQUIRE(lu.rollBackUpdates(mark));
        basis = marked_basis;
        CHECK(lu.numUpdates() == kept_updates);
        CHECK(solves() == want);
    }

    // An update after the rollback solves with the basis it makes.
    enterColumn(lu, A, basis, entering);
    auto x = makeRhs(n, 2.5);
    const auto b = x;
    lu.ftran(x);
    checkClose(denseMultiply(A, basis, x), b);

    lu.factorize(A, marked_basis);
    CHECK_FALSE(lu.rollBackUpdates(mark));
}

TEST_CASE("SparseLU: Forrest-Tomlin updates do not roll back", "[lu][rollback][forrest_tomlin]") {
    constexpr Index n = 60;
    const SparseMatrix A = randomSparseBasis(n, 2, 890U);
    std::vector<Index> basis(n);
    std::iota(basis.begin(), basis.end(), 0);
    SparseLU lu;
    lu.setForrestTomlin(true);
    lu.factorize(A, basis);
    const auto mark = lu.markUpdates();
    CHECK(lu.rollBackUpdates(mark));
    enterColumn(lu, A, basis, n);
    CHECK_FALSE(lu.rollBackUpdates(mark));
    auto x = makeRhs(n, 2.5);
    const auto b = x;
    lu.ftran(x);
    checkClose(denseMultiply(A, basis, x), b);
}
