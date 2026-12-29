#include "mipx/conflict_graph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace mipx {

namespace {

/// Row entries countEdges may read to find the edges that several rows hold.
constexpr std::int64_t kMaxEdgeReads = 100'000'000;

}  // namespace

bool ConflictGraph::exceeds(Real a, Real b, Real rhs) {
    return std::nextafter(a + b, -kInf) > rhs + 1e-9;
}

void ConflictGraph::build(const LpProblem& problem) {
    // Identify binary variables and build the mapping.
    col_to_bin_.assign(problem.num_cols, -1);
    bin_to_col_.clear();
    bin_to_col_.reserve(problem.num_cols);

    for (Index j = 0; j < problem.num_cols; ++j) {
        if (isBinaryColumn(problem, j)) {
            col_to_bin_[j] = static_cast<Index>(bin_to_col_.size());
            bin_to_col_.push_back(j);
        }
    }
    num_binaries_ = static_cast<Index>(bin_to_col_.size());
    num_cols_ = problem.num_cols;
    rows_.clear();
    entries_.clear();
    literal_rows_.assign(static_cast<std::size_t>(numLiterals()), {});
    fixed_.assign(num_binaries_, false);
    fixed_value_.assign(num_binaries_, 0.0);
    num_edges_ = 0;
    reads_ = 0;

    if (num_binaries_ < 2)
        return;

    std::vector<Entry> binaries;
    for (Index i = 0; i < problem.num_rows; ++i) {
        // Only look at rows with finite upper bound (<= constraints).
        const Real rhs = problem.row_upper[i];
        if (!std::isfinite(rhs))
            continue;

        // Collect binary variables with positive coefficients in this row.
        // Also check that the row is "valid" for conflict detection:
        // all coefficients non-negative, all variable lower bounds non-negative.
        auto row = problem.matrix.row(i);
        binaries.clear();
        bool valid = true;
        for (Index k = 0; k < row.size(); ++k) {
            Index j = row.indices[k];
            Real a = row.values[k];
            if (!std::isfinite(a) || a < 0.0 || !(problem.col_lower[j] >= 0.0)) {
                valid = false;
                break;
            }
            if (col_to_bin_[j] >= 0 && a > 1e-9) {
                const Index id = Literal{j, false}.id();
                if (!binaries.empty() && binaries.back().id == id) {
                    binaries.back().coeff += a;  // An entry stored twice.
                } else {
                    binaries.push_back({id, a});
                }
            }
        }
        if (valid) {
            addRow(binaries, rhs);
        }
    }
    countEdges(num_binaries_ > kUnlimitedBinaries);
}

void ConflictGraph::addRow(std::vector<Entry>& entries, Real rhs) {
    if (entries.size() < 2)
        return;
    // The two largest coefficients: an entry that does not conflict with the
    // largest other one conflicts with none.
    std::size_t largest = 0;
    Real second = -kInf;
    for (std::size_t p = 1; p < entries.size(); ++p) {
        if (entries[p].coeff > entries[largest].coeff) {
            second = entries[largest].coeff;
            largest = p;
        } else {
            second = std::max(second, entries[p].coeff);
        }
    }
    const Real first = entries[largest].coeff;
    if (!exceeds(first, second, rhs))
        return;

    Row row{.start = entries_.size(), .rhs = rhs};
    const auto index = static_cast<Index>(rows_.size());
    Real smallest = kInf;
    Real next_smallest = kInf;
    for (std::size_t p = 0; p < entries.size(); ++p) {
        const Entry& entry = entries[p];
        if (!exceeds(entry.coeff, p == largest ? second : first, rhs))
            continue;
        entries_.push_back(entry);
        literal_rows_[static_cast<std::size_t>(entry.id)].push_back({index, entry.coeff});
        next_smallest = std::min(next_smallest, std::max(smallest, entry.coeff));
        smallest = std::min(smallest, entry.coeff);
    }
    row.end = entries_.size();
    row.clique = exceeds(smallest, next_smallest, rhs);
    rows_.push_back(row);
}

void ConflictGraph::countEdges(bool limited) {
    reads_ += static_cast<std::int64_t>(entries_.size());
    std::int64_t reads = 0;
    for (const Row& row : rows_) {
        const auto size = static_cast<std::int64_t>(row.end - row.start);
        reads += size * size;
        if (reads > kMaxEdgeReads)
            break;
    }
    std::int64_t twice = 0;  // Each edge is seen from both of its ends.
    if (!limited || reads <= kMaxEdgeReads) {
        std::vector<std::uint32_t> mark(literal_rows_.size(), 0);
        std::vector<Index> found;
        for (std::size_t id = 0; id < literal_rows_.size(); ++id) {
            found.clear();
            reads_ += collectNeighbors(Literal::fromId(static_cast<Index>(id)), mark,
                                       static_cast<std::uint32_t>(id) + 1, found);
            twice += static_cast<std::int64_t>(found.size());
        }
    } else {
        // Too many pairs to look for repeated ones: count each row's own.
        std::vector<Real> coeffs;
        for (const Row& row : rows_) {
            const auto size = static_cast<std::int64_t>(row.end - row.start);
            if (row.clique) {
                twice += size * (size - 1);
                continue;
            }
            coeffs.clear();
            for (std::size_t k = row.start; k < row.end; ++k) {
                coeffs.push_back(entries_[k].coeff);
            }
            std::ranges::sort(coeffs);
            // As the smaller end of a pair grows, its partners start earlier.
            std::size_t low = 0;
            std::size_t high = coeffs.size() - 1;
            while (low < high) {
                if (exceeds(coeffs[low], coeffs[high], row.rhs)) {
                    twice += 2 * static_cast<std::int64_t>(high - low);
                    --high;
                } else {
                    ++low;
                }
            }
        }
    }
    num_edges_ =
        static_cast<Index>(std::min<std::int64_t>(twice / 2, std::numeric_limits<Index>::max()));
}

void ConflictGraph::addConflict(Literal a, Literal b) {
    if (!isBinary(a.var) || !isBinary(b.var) || a == b || conflicts(a, b))
        return;
    std::vector<Entry> pair{{a.id(), 1.0}, {b.id(), 1.0}};
    addRow(pair, 1.0);
    if (num_edges_ < std::numeric_limits<Index>::max()) {
        ++num_edges_;
    }
}

void ConflictGraph::addCliques(std::span<const Clique> cliques) {
    std::vector<Entry> entries;
    for (const auto& clique : cliques) {
        if (!std::ranges::all_of(clique.literals,
                                 [&](const Literal& lit) { return isBinary(lit.var); })) {
            continue;
        }
        entries.clear();
        for (const auto& lit : clique.literals) {
            entries.push_back({lit.id(), 1.0});
        }
        addRow(entries, 1.0);
    }
    countEdges(true);
}

std::span<const ConflictGraph::Incidence> ConflictGraph::rowsOf(Literal lit) const {
    if (!isBinary(lit.var))
        return {};
    return literal_rows_[static_cast<std::size_t>(lit.id())];
}

std::int64_t ConflictGraph::collectNeighbors(Literal lit, std::vector<std::uint32_t>& mark,
                                             std::uint32_t stamp, std::vector<Index>& out) const {
    std::int64_t reads = 0;
    const Index self = lit.id();
    for (const auto& [r, coeff] : rowsOf(lit)) {
        const Row& row = rows_[static_cast<std::size_t>(r)];
        reads += static_cast<std::int64_t>(row.end - row.start);
        for (std::size_t k = row.start; k < row.end; ++k) {
            const Entry& entry = entries_[k];
            auto& seen = mark[static_cast<std::size_t>(entry.id)];
            if (entry.id == self || seen == stamp ||
                !(row.clique || exceeds(coeff, entry.coeff, row.rhs))) {
                continue;
            }
            seen = stamp;
            out.push_back(entry.id);
        }
    }
    return reads;
}

std::vector<Literal> ConflictGraph::neighbors(Literal lit) const {
    std::vector<std::uint32_t> mark(literal_rows_.size(), 0);
    std::vector<Index> ids;
    collectNeighbors(lit, mark, 1, ids);
    std::vector<Literal> result;
    result.reserve(ids.size());
    for (const Index id : ids) {
        result.push_back(Literal::fromId(id));
    }
    return result;
}

bool ConflictGraph::conflicts(Literal a, Literal b) const {
    if (a == b)
        return false;
    const auto rows_a = rowsOf(a);
    const auto rows_b = rowsOf(b);
    auto ia = rows_a.begin();
    auto ib = rows_b.begin();
    while (ia != rows_a.end() && ib != rows_b.end()) {
        if (ia->row < ib->row) {
            ++ia;
        } else if (ib->row < ia->row) {
            ++ib;
        } else if (conflictInRow(ia->row, ia->coeff, ib->coeff)) {
            return true;
        } else {
            ++ia;
            ++ib;
        }
    }
    return false;
}

Index ConflictGraph::toBinaryIndex(Index col) const {
    if (col < 0 || col >= static_cast<Index>(col_to_bin_.size()))
        return -1;
    return col_to_bin_[col];
}

Index ConflictGraph::toOriginalIndex(Index bin_idx) const {
    if (bin_idx < 0 || bin_idx >= num_binaries_)
        return -1;
    return bin_to_col_[bin_idx];
}

std::vector<Index> ConflictGraph::connectedComponents(Index& num_components) const {
    std::vector<Index> comp(num_binaries_, -1);
    num_components = 0;

    // One stamp for the whole search: a literal found once needs no second
    // visit.
    std::vector<std::uint32_t> mark(literal_rows_.size(), 0);
    std::vector<Index> found;
    for (Index b = 0; b < num_binaries_; ++b) {
        if (comp[b] >= 0)
            continue;

        // BFS from binary variable b.
        Index comp_id = num_components++;
        std::queue<Index> bfs;
        bfs.push(b);
        comp[b] = comp_id;

        while (!bfs.empty()) {
            Index col = bin_to_col_[bfs.front()];
            bfs.pop();

            // Check both literal polarities for neighbors.
            for (const bool complemented : {false, true}) {
                found.clear();
                collectNeighbors({col, complemented}, mark, 1, found);
                for (const Index id : found) {
                    Index nb = toBinaryIndex(Literal::fromId(id).var);
                    if (comp[nb] < 0) {
                        comp[nb] = comp_id;
                        bfs.push(nb);
                    }
                }
            }
        }
    }

    return comp;
}

void ConflictGraph::fixVariable(Index col, Real value) {
    Index bin = toBinaryIndex(col);
    if (bin < 0)
        return;
    fixed_[bin] = true;
    fixed_value_[bin] = value;
}

void ConflictGraph::unfixVariable(Index col) {
    Index bin = toBinaryIndex(col);
    if (bin < 0)
        return;
    fixed_[bin] = false;
}

bool ConflictGraph::isFixed(Index col) const {
    Index bin = toBinaryIndex(col);
    if (bin < 0)
        return false;
    return fixed_[bin];
}

Real ConflictGraph::fixedValue(Index col) const {
    Index bin = toBinaryIndex(col);
    if (bin < 0)
        return 0.0;
    return fixed_value_[bin];
}

}  // namespace mipx
