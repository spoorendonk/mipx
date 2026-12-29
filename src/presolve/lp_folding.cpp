#include "mipx/lp_folding.h"

#include "../lp/lp_crossover.h"
#include "mipx/deadline.h"
#include "mipx/dual_simplex.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace mipx {

namespace {

/// Exact sums of doubles: every coefficient is an integer multiple of 2^unit.
__extension__ typedef __int128 Exact;

/// Bits of a sum that must fit, sign excluded.
constexpr int kExactBits = 126;
/// A nonzero folded coefficient below this share of its terms is cancellation.
constexpr Real kCancellation = 1e-9;

/// @p v as mantissa * 2^exponent with an odd mantissa; v finite and nonzero.
std::pair<std::int64_t, int> decompose(Real v) {
    int exponent = 0;
    const Real fraction = std::frexp(v, &exponent);
    auto mantissa = static_cast<std::int64_t>(std::ldexp(fraction, 53));
    exponent -= 53;
    const int zeros = std::countr_zero(static_cast<std::uint64_t>(std::abs(mantissa)));
    return {mantissa / (std::int64_t{1} << zeros), exponent + zeros};
}

/// The coefficients as exact integers, or false when a sum could overflow.
bool toExact(const SparseMatrix& matrix, std::size_t max_degree, std::vector<Exact>& out,
             int& unit) {
    const auto values = matrix.csr_values();
    int low = 0;
    int high = 0;
    bool any = false;
    for (const Real v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
        if (v == 0.0) {
            continue;
        }
        const auto [mantissa, exponent] = decompose(v);
        const int top =
            exponent +
            static_cast<int>(std::bit_width(static_cast<std::uint64_t>(std::abs(mantissa))));
        low = any ? std::min(low, exponent) : exponent;
        high = any ? std::max(high, top) : top;
        any = true;
    }
    if (high - low + static_cast<int>(std::bit_width(max_degree)) > kExactBits) {
        return false;
    }
    unit = low;
    out.resize(values.size());
    for (std::size_t k = 0; k < values.size(); ++k) {
        if (values[k] == 0.0) {
            out[k] = 0;
            continue;
        }
        const auto [mantissa, exponent] = decompose(values[k]);
        out[k] = static_cast<Exact>(mantissa) * (static_cast<Exact>(1) << (exponent - unit));
    }
    return true;
}

/// The bipartite graph of the matrix: vertex j < n is a column, n + i a row.
struct Graph {
    Index num_cols = 0;
    Index num_vertices = 0;
    std::vector<std::size_t> start;
    std::vector<Index> neighbour;
    std::vector<Exact> weight;
};

Graph buildGraph(const LpProblem& lp, std::span<const Exact> values) {
    const auto cols = lp.matrix.csr_col_indices();
    const auto row_starts = lp.matrix.csr_row_starts();
    Graph g;
    g.num_cols = lp.num_cols;
    g.num_vertices = lp.num_cols + lp.num_rows;
    g.start.assign(static_cast<std::size_t>(g.num_vertices) + 1, 0);
    for (const Index j : cols) {
        ++g.start[static_cast<std::size_t>(j) + 1];
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        g.start[static_cast<std::size_t>(lp.num_cols + i) + 1] =
            static_cast<std::size_t>(row_starts[i + 1] - row_starts[i]);
    }
    for (std::size_t v = 1; v < g.start.size(); ++v) {
        g.start[v] += g.start[v - 1];
    }
    g.neighbour.resize(2 * cols.size());
    g.weight.resize(2 * cols.size());
    std::vector<std::size_t> fill(g.start.begin(), g.start.end() - 1);
    for (Index i = 0; i < lp.num_rows; ++i) {
        const Index row = lp.num_cols + i;
        for (Index k = row_starts[i]; k < row_starts[i + 1]; ++k) {
            const Index j = cols[k];
            g.neighbour[fill[j]] = row;
            g.weight[fill[j]++] = values[k];
            g.neighbour[fill[row]] = j;
            g.weight[fill[row]++] = values[k];
        }
    }
    return g;
}

/// Colour refinement to the coarsest equitable partition that refines the
/// initial classes. A processed splitter's parts go back on the queue but for
/// the largest, whose sums follow from the others' (Hopcroft).
class Refinement {
public:
    Refinement(const LpProblem& lp, const Graph& graph) : g_(graph) {
        const auto n = static_cast<std::size_t>(g_.num_vertices);
        element_.resize(n);
        position_.resize(n);
        class_.resize(n);
        sum_.assign(n, 0);
        touched_flag_.assign(n, 0);
        seed(lp);
    }

    void run() {
        while (!queue_.empty()) {
            const Index splitter = queue_.back();
            queue_.pop_back();
            queued_[splitter] = 0;
            collectSums(splitter);
            for (std::size_t a = 0; a < touched_.size();) {
                std::size_t b = a;
                while (b < touched_.size() && class_[touched_[b]] == class_[touched_[a]]) {
                    ++b;
                }
                split(a, b);
                a = b;
            }
            for (const Index v : touched_) {
                sum_[v] = 0;
                touched_flag_[v] = 0;
            }
        }
    }

    [[nodiscard]] Index classOf(Index v) const { return class_[v]; }
    [[nodiscard]] std::size_t numClasses() const { return start_.size(); }

private:
    void seed(const LpProblem& lp) {
        std::vector<std::array<Real, 3>> key(element_.size());
        for (Index j = 0; j < lp.num_cols; ++j) {
            key[j] = {lp.obj[j], lp.col_lower[j], lp.col_upper[j]};
        }
        for (Index i = 0; i < lp.num_rows; ++i) {
            key[lp.num_cols + i] = {lp.row_lower[i], lp.row_upper[i], 0.0};
        }
        const auto isRow = [&](Index v) { return v >= lp.num_cols; };
        for (Index v = 0; v < g_.num_vertices; ++v) {
            element_[v] = v;
        }
        std::ranges::sort(element_, [&](Index a, Index b) {
            if (isRow(a) != isRow(b)) {
                return isRow(b);
            }
            if (key[a] != key[b]) {
                return key[a] < key[b];
            }
            return a < b;
        });
        for (Index p = 0; p < g_.num_vertices; ++p) {
            const Index v = element_[p];
            if (p == 0 || isRow(v) != isRow(element_[p - 1]) || key[v] != key[element_[p - 1]]) {
                newClass(p, 0);
                queue_.push_back(static_cast<Index>(start_.size()) - 1);
                queued_.back() = 1;
            }
            ++size_.back();
            class_[v] = static_cast<Index>(start_.size()) - 1;
            position_[v] = p;
        }
    }

    Index newClass(Index start, Index size) {
        start_.push_back(start);
        size_.push_back(size);
        queued_.push_back(0);
        return static_cast<Index>(start_.size()) - 1;
    }

    /// Sum of each vertex's coefficients over the splitter; touched_ ends as
    /// the vertices with a nonzero sum, sorted by class and sum.
    void collectSums(Index splitter) {
        touched_.clear();
        // The splitter's own class cannot change here: its neighbours are on
        // the other side of the graph.
        for (Index p = start_[splitter]; p < start_[splitter] + size_[splitter]; ++p) {
            const Index v = element_[p];
            for (std::size_t k = g_.start[v]; k < g_.start[v + 1]; ++k) {
                const Index u = g_.neighbour[k];
                if (touched_flag_[u] == 0) {
                    touched_flag_[u] = 1;
                    touched_.push_back(u);
                }
                sum_[u] += g_.weight[k];
            }
        }
        std::erase_if(touched_, [&](Index u) {
            if (sum_[u] == 0) {
                touched_flag_[u] = 0;
                return true;
            }
            return false;
        });
        std::ranges::sort(touched_, [&](Index a, Index b) {
            if (class_[a] != class_[b]) {
                return class_[a] < class_[b];
            }
            if (sum_[a] != sum_[b]) {
                return sum_[a] < sum_[b];
            }
            return a < b;
        });
    }

    /// Split one class by the sums of its touched vertices [a, b); the rest of
    /// the class has sum zero.
    void split(std::size_t a, std::size_t b) {
        const Index c = class_[touched_[a]];
        const bool rest = static_cast<std::size_t>(size_[c]) > b - a;
        groups_.clear();
        for (std::size_t g = a; g < b;) {
            std::size_t h = g;
            while (h < b && sum_[touched_[h]] == sum_[touched_[g]]) {
                ++h;
            }
            groups_.push_back({g, h});
            g = h;
        }
        if (!rest && groups_.size() == 1) {
            return;
        }
        // The old id keeps the untouched part, or the first group.
        parts_.clear();
        Index end = start_[c] + size_[c];
        for (std::size_t g = groups_.size(); g-- > (rest ? 0U : 1U);) {
            for (std::size_t t = groups_[g].first; t < groups_[g].second; ++t) {
                const Index v = touched_[t];
                --end;
                const Index other = element_[end];
                const Index hole = position_[v];
                element_[end] = v;
                position_[v] = end;
                element_[hole] = other;
                position_[other] = hole;
            }
            parts_.push_back(
                newClass(end, static_cast<Index>(groups_[g].second - groups_[g].first)));
        }
        size_[c] = end - start_[c];
        for (const Index id : parts_) {
            for (Index p = start_[id]; p < start_[id] + size_[id]; ++p) {
                class_[element_[p]] = id;
            }
        }
        Index skip = -1;
        if (queued_[c] == 0) {
            parts_.push_back(c);
            skip = *std::ranges::max_element(parts_, {}, [&](Index id) { return size_[id]; });
        }
        for (const Index id : parts_) {
            if (id != skip) {
                queued_[id] = 1;
                queue_.push_back(id);
            }
        }
    }

    const Graph& g_;
    // Vertices grouped by class: class c holds element_[start_[c], +size_[c]).
    std::vector<Index> element_;
    std::vector<Index> position_;
    std::vector<Index> class_;
    std::vector<Index> start_;
    std::vector<Index> size_;
    std::vector<Index> queue_;
    std::vector<char> queued_;
    std::vector<Exact> sum_;
    std::vector<char> touched_flag_;
    std::vector<Index> touched_;
    std::vector<std::pair<std::size_t, std::size_t>> groups_;
    std::vector<Index> parts_;
};

/// Classes of vertices [first, first + count) renumbered by first member.
std::vector<Index> renumber(const Refinement& refinement, Index first, Index count,
                            std::vector<Index>& representative) {
    std::vector<Index> id(refinement.numClasses(), -1);
    std::vector<Index> out(static_cast<std::size_t>(count));
    for (Index v = 0; v < count; ++v) {
        Index& c = id[refinement.classOf(first + v)];
        if (c < 0) {
            c = static_cast<Index>(representative.size());
            representative.push_back(v);
        }
        out[v] = c;
    }
    return out;
}

/// NaN would leave the seed sort without an order.
bool hasNan(const LpProblem& lp) {
    const auto nan = [](const std::vector<Real>& v) {
        return std::ranges::any_of(v, [](Real x) { return std::isnan(x); });
    };
    return nan(lp.obj) || nan(lp.col_lower) || nan(lp.col_upper) || nan(lp.row_lower) ||
           nan(lp.row_upper);
}

/// Name @p k, or none past the end: the vector may be shorter than the model.
std::string nameAt(const std::vector<std::string>& names, Index k) {
    return static_cast<std::size_t>(k) < names.size() ? names[k] : std::string{};
}

/// Each member of a class takes its class's value over the class size.
std::vector<Real> shareByClass(std::span<const Index> classes, Index num_classes,
                               std::span<const Real> folded, const char* size_error) {
    if (folded.size() != static_cast<std::size_t>(num_classes)) {
        throw std::invalid_argument(size_error);
    }
    std::vector<Index> members(folded.size(), 0);
    for (const Index c : classes) {
        ++members[c];
    }
    std::vector<Real> out(classes.size());
    for (std::size_t k = 0; k < out.size(); ++k) {
        out[k] = folded[classes[k]] / static_cast<Real>(members[classes[k]]);
    }
    return out;
}

}  // namespace

std::vector<Real> LpFold::lift(std::span<const Real> folded) const {
    std::vector<Real> x(col_class.size());
    for (std::size_t j = 0; j < x.size(); ++j) {
        x[j] = folded[col_class[j]];
    }
    return x;
}

std::vector<Real> LpFold::liftDuals(std::span<const Real> folded) const {
    return shareByClass(row_class, problem.num_rows, folded, "liftDuals: one value per folded row");
}

std::vector<Real> LpFold::liftReducedCosts(std::span<const Real> folded) const {
    return shareByClass(col_class, problem.num_cols, folded,
                        "liftReducedCosts: one value per folded column");
}

std::optional<std::vector<BasisStatus>> liftedBasis(const LpProblem& lp,
                                                    std::span<const Real> primal,
                                                    std::span<const Real> reduced_costs,
                                                    std::span<const Real> duals,
                                                    const Deadline& deadline) {
    const auto n = static_cast<std::size_t>(lp.num_cols);
    const auto m = static_cast<std::size_t>(lp.num_rows);
    if (primal.size() != n || reduced_costs.size() != n || duals.size() != m) {
        throw std::invalid_argument("liftedBasis: one value per column, one dual per row");
    }
    auto basis = crossoverBasis(lp, primal, reduced_costs, deadline);
    if (!basis || lp.num_rows == 0) {
        return basis;
    }
    const auto matrix = DualSimplexSolver::makeBasisMatrix(lp.matrix, deadline);
    if (!matrix) {
        return std::nullopt;
    }
    CrossoverPushStats stats;
    return pushCrossoverBasis(lp, *matrix, primal, duals, std::move(*basis), deadline, stats);
}

LpResult crossoverLifted(const LpProblem& lp, std::span<const Real> primal,
                         std::span<const Real> reduced_costs, std::span<const Real> duals,
                         DualSimplexSolver& simplex, const Deadline& deadline) {
    const auto n = static_cast<std::size_t>(lp.num_cols);
    if (primal.size() != n || reduced_costs.size() != n) {
        throw std::invalid_argument("crossoverLifted: one value per column");
    }
    std::optional<std::vector<BasisStatus>> basis;
    if (!duals.empty()) {
        basis = liftedBasis(lp, primal, reduced_costs, duals, deadline);
    }
    if (!basis) {
        basis = crossoverBasis(lp, primal, reduced_costs, deadline);
    }
    if (!basis) {
        return {Status::TimeLimit, 0.0, 0, 0.0};
    }
    auto options = simplex.getOptions();
    options.deadline = options.deadline.limitBy(deadline);
    simplex.setOptions(options);
    if (!simplex.loadUntil(lp, deadline)) {
        return {Status::TimeLimit, 0.0, 0, 0.0};
    }
    return solveCrossoverBasis(simplex, *basis);
}

std::optional<LpFold> foldLp(const LpProblem& lp) {
    if (lp.num_cols == 0 || lp.hasIntegers() || lp.hasNativeSos() || hasAdvancedModelFeatures(lp) ||
        hasNan(lp)) {
        return std::nullopt;
    }
    const auto cols = lp.matrix.csr_col_indices();
    const auto row_starts = lp.matrix.csr_row_starts();
    std::vector<std::size_t> degree(static_cast<std::size_t>(lp.num_cols), 0);
    std::size_t max_degree = 0;
    for (const Index j : cols) {
        max_degree = std::max(max_degree, ++degree[j]);
    }
    for (Index i = 0; i < lp.num_rows; ++i) {
        max_degree =
            std::max(max_degree, static_cast<std::size_t>(row_starts[i + 1] - row_starts[i]));
    }
    std::vector<Exact> exact;
    int unit = 0;
    if (!toExact(lp.matrix, max_degree, exact, unit)) {
        return std::nullopt;
    }

    const Graph graph = buildGraph(lp, exact);
    Refinement refinement(lp, graph);
    refinement.run();

    LpFold fold;
    std::vector<Index> col_rep;
    std::vector<Index> row_rep;
    fold.col_class = renumber(refinement, 0, lp.num_cols, col_rep);
    fold.row_class = renumber(refinement, lp.num_cols, lp.num_rows, row_rep);
    LpProblem& out = fold.problem;
    out.num_cols = static_cast<Index>(col_rep.size());
    out.num_rows = static_cast<Index>(row_rep.size());
    if (out.num_cols == lp.num_cols && out.num_rows == lp.num_rows) {
        return std::nullopt;
    }

    out.name = lp.name;
    out.sense = lp.sense;
    out.obj_offset = lp.obj_offset;
    std::vector<Index> members(col_rep.size(), 0);
    for (const Index c : fold.col_class) {
        ++members[c];
    }
    for (std::size_t c = 0; c < col_rep.size(); ++c) {
        const Index j = col_rep[c];
        out.obj.push_back(lp.obj[j] * static_cast<Real>(members[c]));
        if (!std::isfinite(out.obj.back())) {
            return std::nullopt;
        }
        out.col_lower.push_back(lp.col_lower[j]);
        out.col_upper.push_back(lp.col_upper[j]);
        out.col_type.push_back(VarType::Continuous);
        out.col_names.push_back(nameAt(lp.col_names, j));
    }

    // One representative row per class, its coefficients summed per column class.
    std::vector<Real> values;
    std::vector<Index> indices;
    std::vector<Index> starts = {0};
    std::vector<Exact> sum(col_rep.size(), 0);
    std::vector<Exact> size(col_rep.size(), 0);
    std::vector<Index> touched;
    for (const Index i : row_rep) {
        touched.clear();
        for (Index k = row_starts[i]; k < row_starts[i + 1]; ++k) {
            const Index c = fold.col_class[cols[k]];
            if (size[c] == 0) {
                touched.push_back(c);
            }
            sum[c] += exact[k];
            // Plus one, so that a stored zero still marks its class.
            size[c] += (exact[k] < 0 ? -exact[k] : exact[k]) + (exact[k] == 0 ? 1 : 0);
        }
        std::ranges::sort(touched);
        for (const Index c : touched) {
            if (sum[c] != 0) {
                const Exact magnitude = sum[c] < 0 ? -sum[c] : sum[c];
                if (static_cast<Real>(magnitude) < kCancellation * static_cast<Real>(size[c])) {
                    return std::nullopt;
                }
                values.push_back(std::ldexp(static_cast<Real>(sum[c]), unit));
                if (!std::isfinite(values.back())) {
                    return std::nullopt;
                }
                indices.push_back(c);
            }
            sum[c] = 0;
            size[c] = 0;
        }
        starts.push_back(static_cast<Index>(values.size()));
        out.row_lower.push_back(lp.row_lower[i]);
        out.row_upper.push_back(lp.row_upper[i]);
        out.row_names.push_back(nameAt(lp.row_names, i));
    }
    out.matrix = SparseMatrix(out.num_rows, out.num_cols, std::move(values), std::move(indices),
                              std::move(starts));
    return fold;
}

}  // namespace mipx
