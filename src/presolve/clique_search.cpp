// Translated from HiGHS 1.16.1: highs/mip/HighsCliqueTable.cpp, the clique
// separation (separateCliques up to its cuts, bronKerboschRecurse and
// partitionNeighbourhood; #903). HiGHS's licence is in
// presolve_clique_table.h.

#include "presolve_clique_table.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace mipx {

namespace {

std::size_t at(Index i) {
    return static_cast<std::size_t>(i);
}

}  // namespace

struct PresolveCliqueTable::BronKerboschData {
    std::span<const Real> sol;
    std::vector<CliqueVar> p;
    std::vector<CliqueVar> r;
    std::vector<CliqueVar> z;
    std::vector<std::vector<CliqueVar>> cliques;
    std::vector<Index> neighbourhood_inds;

    Real w_r = 0.0;
    Real min_w = 1.05;
    Real feastol = 1e-6;
    Index ncalls = 0;
    Index maxcalls = 10000;
    Index maxcliques = 100;
    std::int64_t last_query = 0;  // numNeighbourhoodQueries() to stop after
    const std::function<bool()>* past_deadline = nullptr;

    [[nodiscard]] Real weight(CliqueVar v) const {
        return v.val != 0 ? sol[at(v.col)] : 1.0 - sol[at(v.col)];
    }
    [[nodiscard]] bool pastDeadline() const {
        return past_deadline != nullptr && *past_deadline && (*past_deadline)();
    }
    [[nodiscard]] bool stop(std::int64_t queries) const {
        return maxcalls == ncalls || static_cast<Index>(cliques.size()) == maxcliques ||
               queries > last_query || pastDeadline();
    }
};

Index PresolveCliqueTable::partitionNeighbourhood(std::vector<Index>& neighbourhood_inds,
                                                  CliqueVar v, CliqueVar* q, Index n) const {
    queryNeighbourhood(neighbourhood_inds, v, q, n);
    for (std::size_t i = 0; i < neighbourhood_inds.size(); ++i) {
        std::swap(q[i], q[neighbourhood_inds[i]]);
    }
    return static_cast<Index>(neighbourhood_inds.size());
}

void PresolveCliqueTable::bronKerboschRecurse(BronKerboschData& data, Index p_len,
                                              const CliqueVar* x, Index x_len) const {
    Real w = data.w_r;
    for (Index i = 0; i != p_len; ++i) {
        w += data.weight(data.p[at(i)]);
    }
    if (w < data.min_w - data.feastol) {
        return;
    }

    if (p_len == 0 && x_len == 0) {
        if (data.min_w < w - data.feastol) {
            data.maxcliques -= static_cast<Index>(data.cliques.size());
            data.cliques.clear();
            data.min_w = w;
        }
        data.cliques.push_back(data.r);
        return;
    }

    ++data.ncalls;
    if (data.stop(num_neighbourhood_queries_)) {
        return;
    }

    // The pivot: the heaviest literal, one of x if that has value one.
    Real pivot_weight = -1.0;
    CliqueVar pivot;
    const auto pick = [&](CliqueVar v) {
        if (data.weight(v) > pivot_weight) {
            pivot_weight = data.weight(v);
            pivot = v;
        }
        return pivot_weight >= 1.0 - data.feastol;
    };
    for (Index i = 0; i != x_len && !pick(x[i]); ++i) {
    }
    if (pivot_weight < 1.0 - data.feastol) {
        for (Index i = 0; i != p_len && !pick(data.p[at(i)]); ++i) {
        }
    }

    // Branch on the literals of p outside the pivot's neighbourhood.
    std::vector<CliqueVar> p_minus_nu;
    p_minus_nu.reserve(at(p_len));
    queryNeighbourhood(data.neighbourhood_inds, pivot, data.p.data(), p_len);
    data.neighbourhood_inds.push_back(p_len);
    Index k = 0;
    for (const Index i : data.neighbourhood_inds) {
        while (k < i) {
            p_minus_nu.push_back(data.p[at(k++)]);
        }
        ++k;
    }
    std::sort(p_minus_nu.begin(), p_minus_nu.end(), [&](CliqueVar a, CliqueVar b) {
        return std::make_pair(data.weight(a), a.index()) >
               std::make_pair(data.weight(b), b.index());
    });

    std::vector<CliqueVar> local_x(x, x + x_len);
    for (const CliqueVar v : p_minus_nu) {
        const Index new_p_len =
            partitionNeighbourhood(data.neighbourhood_inds, v, data.p.data(), p_len);
        const Index new_x_len = partitionNeighbourhood(data.neighbourhood_inds, v, local_x.data(),
                                                       static_cast<Index>(local_x.size()));

        data.r.push_back(v);
        const Real wv = data.weight(v);
        data.w_r += wv;
        bronKerboschRecurse(data, new_p_len, local_x.data(), new_x_len);
        if (data.stop(num_neighbourhood_queries_)) {
            return;
        }
        data.r.pop_back();
        data.w_r -= wv;

        w -= wv;
        if (w < data.min_w) {
            return;
        }

        // Move v from p to x.
        const auto removed = std::find(data.p.begin() + new_p_len, data.p.begin() + p_len, v);
        assert(removed != data.p.begin() + p_len);
        --p_len;
        std::swap(*removed, data.p[at(p_len)]);
        local_x.push_back(v);
    }
}

std::vector<std::vector<PresolveCliqueTable::CliqueVar>> PresolveCliqueTable::separateCliques(
    const CliqueDomain& globaldom, std::span<const Real> sol, const std::vector<Index>& cols,
    Real feastol, std::int64_t max_queries, std::int64_t& queries,
    const std::function<bool()>& past_deadline) {
    const std::int64_t first_query = num_neighbourhood_queries_;
    BronKerboschData data;
    data.sol = sol;
    data.feastol = feastol;
    data.last_query = first_query + max_queries;
    data.past_deadline = &past_deadline;

    for (const Index col : cols) {
        if (colsubstituted_[at(col)] != 0 || col_deleted_[at(col)] != 0) {
            continue;
        }
        for (const Index val : {0, 1}) {
            const CliqueVar v{col, val};
            if (numCliques(v) != 0) {
                (data.weight(v) > feastol ? data.p : data.z).push_back(v);
            }
        }
    }
    bronKerboschRecurse(data, static_cast<Index>(data.p.size()), nullptr, 0);

    for (std::vector<CliqueVar>& clique : data.cliques) {
        if (data.pastDeadline()) {
            break;  // an unextended clique is as valid
        }
        auto extension_end = static_cast<Index>(data.z.size());
        for (const CliqueVar v : clique) {
            extension_end =
                partitionNeighbourhood(data.neighbourhood_inds, v, data.z.data(), extension_end);
            if (extension_end == 0) {
                break;
            }
        }
        if (extension_end != 0) {
            shuffle(data.z.data(), extension_end);
            for (Index i = 0; i < extension_end; ++i) {
                const Index k = i + 1;
                extension_end = k + partitionNeighbourhood(data.neighbourhood_inds, data.z[at(i)],
                                                           data.z.data() + k, extension_end - k);
            }
            clique.insert(clique.end(), data.z.begin(), data.z.begin() + extension_end);
        }
    }
    queries = num_neighbourhood_queries_ - first_query;

    // HiGHS subsumes when the table has more than two cliques.
    if (cliques_.size() > 2 && !data.pastDeadline()) {
        for (std::vector<CliqueVar> clique : data.cliques) {
            const Index nremoved = runCliqueSubsumption(globaldom, clique);
            if (!clique.empty() && nremoved != 0) {
                doAddClique(clique.data(), static_cast<Index>(clique.size()), false, -1);
            }
        }
    }
    return std::move(data.cliques);
}

}  // namespace mipx
