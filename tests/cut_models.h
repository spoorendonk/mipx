#pragma once

// Small random mixed-integer models, and the check of a cut against every
// feasible point of one, for the separators that aggregate rows.

#include "mipx/cut_pool.h"
#include "mipx/dual_simplex.h"
#include "mipx/lp_problem.h"
#include "mipx/variable_bounds.h"
#include "portable_random.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace mipx::cut_models {

/// A model built row by row, with the variable bounds its setup rows give.
struct Model {
    LpProblem problem;
    std::vector<Triplet> entries;
    std::vector<std::pair<Index, Index>> setups;  // (column, binary)
    VariableBoundStore bounds;

    Index addColumn(Real obj, Real lower, Real upper, VarType type) {
        problem.obj.push_back(obj);
        problem.col_lower.push_back(lower);
        problem.col_upper.push_back(upper);
        problem.col_type.push_back(type);
        problem.col_names.push_back("x" + std::to_string(problem.num_cols));
        return problem.num_cols++;
    }
    void addRow(const std::vector<std::pair<Index, Real>>& terms, Real lower, Real upper) {
        for (const auto& [j, v] : terms) {
            entries.push_back({problem.num_rows, j, v});
        }
        problem.row_lower.push_back(lower);
        problem.row_upper.push_back(upper);
        problem.row_names.push_back("r" + std::to_string(problem.num_rows++));
    }
    /// x <= capacity * y.
    void addSetup(Index x, Index y, Real capacity) {
        addRow({{x, 1.0}, {y, -capacity}}, -kInf, 0.0);
        if (problem.col_type[y] == VarType::Binary) {
            setups.emplace_back(x, y);
        }
    }
    void finish() {
        problem.name = "cut_model";
        problem.sense = Sense::Minimize;
        problem.matrix = SparseMatrix(problem.num_rows, problem.num_cols, entries);
        bounds.init(problem.num_cols);
        for (const auto& [x, y] : setups) {
            bounds.addVUB(x, y, problem.col_upper[x], 0.0);
        }
    }
};

struct Draw {
    std::mt19937& rng;
    Real operator()(int lo, int hi) { return static_cast<Real>(test::drawInt(rng, lo, hi)); }
};

/// Production x_t with a setup or batches y_t, stock s_t, backlog at a cost in
/// some models, and demand in every period.
inline Model lotSizing(std::mt19937& rng) {
    Draw draw{rng};
    Model m;
    const int periods = static_cast<int>(draw(3, 4));
    const bool equations = draw(0, 2) != 0.0;
    const bool backlog = draw(0, 3) == 0.0;
    Index stock = -1;
    Index back = -1;
    for (int t = 0; t < periods; ++t) {
        const bool batches = draw(0, 3) == 0.0;
        const Real capacity = batches ? draw(3, 6) : draw(8, 16);
        const Real most = batches ? 2.0 : 1.0;
        const Index x = m.addColumn(draw(0, 3), 0.0, capacity * most, VarType::Continuous);
        const Index y =
            m.addColumn(draw(5, 30), 0.0, most, batches ? VarType::Integer : VarType::Binary);
        const Real holding = draw(0, 2);
        const Real most_stock = draw(0, 1) == 0.0 ? 12.0 : kInf;
        const Index next = m.addColumn(holding, 0.0, most_stock, VarType::Continuous);
        std::vector<std::pair<Index, Real>> row = {{x, 1.0}, {next, -1.0}};
        if (stock >= 0) {
            row.emplace_back(stock, 1.0);
        }
        if (backlog) {
            if (back >= 0) {
                row.emplace_back(back, -1.0);
            }
            back = m.addColumn(draw(2, 5), 0.0, t + 1 == periods ? 0.0 : 9.0, VarType::Continuous);
            row.emplace_back(back, 1.0);
        }
        const Real demand = draw(1, 7);
        m.addRow(row, demand, equations ? demand : kInf);
        m.addSetup(x, y, capacity);
        stock = next;
    }
    m.finish();
    return m;
}

/// Flow on a random digraph of four nodes from node 0, each arc opened by a
/// binary or by modules of capacity.
inline Model fixedChargeFlow(std::mt19937& rng) {
    Draw draw{rng};
    Model m;
    constexpr int kNodes = 4;
    std::vector<std::vector<std::pair<Index, Real>>> balance(kNodes);
    std::vector<std::pair<Index, Index>> flows;
    std::vector<Real> capacities;
    auto addArc = [&](int from, int to) {
        const bool modules = draw(0, 3) == 0.0;
        const Real capacity = modules ? draw(2, 5) : draw(4, 11);
        const Real most = modules ? 2.0 : 1.0;
        const Index x = m.addColumn(draw(0, 2), 0.0, capacity * most, VarType::Continuous);
        const Index y =
            m.addColumn(draw(4, 20), 0.0, most, modules ? VarType::Integer : VarType::Binary);
        balance[from].emplace_back(x, -1.0);
        balance[to].emplace_back(x, 1.0);
        flows.emplace_back(x, y);
        capacities.push_back(capacity);
    };
    // A path to every node, and three more arcs.
    for (int v = 1; v < kNodes; ++v) {
        addArc(static_cast<int>(draw(0, v - 1)), v);
    }
    for (int k = 0; k < 3; ++k) {
        const int from = static_cast<int>(draw(0, kNodes - 1));
        const int to = static_cast<int>(draw(1, kNodes - 1));
        if (from != to) {
            addArc(from, to);
        }
    }
    const bool equations = draw(0, 2) != 0.0;
    for (int v = 1; v < kNodes; ++v) {
        const Real demand = draw(0, 4);
        m.addRow(balance[v], demand, equations ? demand : kInf);
    }
    for (std::size_t a = 0; a < flows.size(); ++a) {
        m.addSetup(flows[a].first, flows[a].second, capacities[a]);
    }
    m.finish();
    return m;
}

/// The largest activity of a cut over the feasible points: an LP over the
/// continuous columns for every assignment of the integer ones.
class FeasibleSet {
public:
    explicit FeasibleSet(const LpProblem& problem) {
        LpProblem fixed = problem;
        std::ranges::fill(fixed.obj, 0.0);
        std::vector<Index> ints;
        for (Index j = 0; j < problem.num_cols; ++j) {
            if (problem.col_type[j] != VarType::Continuous) {
                ints.push_back(j);
                fixed.col_upper[j] = fixed.col_lower[j];
            }
        }
        while (true) {
            DualSimplexSolver lp;
            lp.setVerbose(false);
            lp.load(fixed);
            if (lp.solve().status == Status::Optimal) {
                assignments_.push_back(fixed);
            }
            std::size_t k = 0;
            for (; k < ints.size(); ++k) {
                const Index j = ints[k];
                if (fixed.col_lower[j] < problem.col_upper[j]) {
                    fixed.col_lower[j] = ++fixed.col_upper[j];
                    break;
                }
                fixed.col_lower[j] = problem.col_lower[j];
                fixed.col_upper[j] = problem.col_lower[j];
            }
            if (k == ints.size()) {
                return;
            }
        }
    }

    [[nodiscard]] bool empty() const { return assignments_.empty(); }

    /// kInf when the activity is unbounded or an LP fails.
    Real maxActivity(const std::vector<Index>& inds, const std::vector<Real>& vals) {
        Real best = -kInf;
        for (LpProblem& fixed : assignments_) {
            for (std::size_t p = 0; p < inds.size(); ++p) {
                fixed.obj[inds[p]] = -vals[p];
            }
            DualSimplexSolver lp;
            lp.setVerbose(false);
            lp.load(fixed);
            const LpResult result = lp.solve();
            best = std::max(best, result.status == Status::Optimal ? -result.objective : kInf);
            for (Index j : inds) {
                fixed.obj[j] = 0.0;
            }
        }
        return best;
    }

private:
    std::vector<LpProblem> assignments_;
};

inline Real activityAt(const std::vector<Index>& inds, const std::vector<Real>& vals,
                       const std::vector<Real>& x) {
    Real sum = 0.0;
    for (std::size_t p = 0; p < inds.size(); ++p) {
        sum += vals[p] * x[inds[p]];
    }
    return sum;
}

inline void addCuts(DualSimplexSolver& lp, const CutPool& pool) {
    std::vector<Index> starts;
    std::vector<Index> indices;
    std::vector<Real> values;
    std::vector<Real> lower;
    std::vector<Real> upper;
    for (Index c = 0; c < pool.size(); ++c) {
        const Cut& cut = pool[c];
        starts.push_back(static_cast<Index>(indices.size()));
        indices.insert(indices.end(), cut.indices.begin(), cut.indices.end());
        values.insert(values.end(), cut.values.begin(), cut.values.end());
        lower.push_back(cut.lower);
        upper.push_back(cut.upper);
    }
    lp.addRows(starts, indices, values, lower, upper);
}

}  // namespace mipx::cut_models
