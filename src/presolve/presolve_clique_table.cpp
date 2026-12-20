// Translated from HiGHS 1.16.1: highs/mip/HighsCliqueTable.cpp. HiGHS's
// licence is in presolve_clique_table.h.

#include "presolve_clique_table.h"

#include "mipx/lp_problem.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <unordered_map>
#include <utility>

namespace mipx {

namespace {

std::size_t at(Index i) {
    return static_cast<std::size_t>(i);
}

}  // namespace

bool PresolveCliqueTable::LiteralCliques::insert(Index clique, Index pos) {
    if (entries_.empty() || entries_.back().clique < clique) {
        entries_.push_back({clique, pos});
        return true;
    }
    const auto it = std::ranges::lower_bound(entries_, clique, {}, &Entry::clique);
    if (it->clique == clique) {
        return false;
    }
    entries_.insert(it, {clique, pos});
    return true;
}

void PresolveCliqueTable::LiteralCliques::erase(Index clique) {
    const auto it = std::ranges::lower_bound(entries_, clique, {}, &Entry::clique);
    if (it != entries_.end() && it->clique == clique) {
        entries_.erase(it);
    }
}

void PresolveCliqueTable::LiteralCliques::merge(const LiteralCliques& other) {
    std::vector<Entry> merged;
    merged.reserve(entries_.size() + other.entries_.size());
    std::ranges::set_union(entries_, other.entries_, std::back_inserter(merged), {}, &Entry::clique,
                           &Entry::clique);
    entries_ = std::move(merged);
}

bool PresolveCliqueTable::LiteralCliques::contains(Index clique) const {
    const auto it = std::ranges::lower_bound(entries_, clique, {}, &Entry::clique);
    return it != entries_.end() && it->clique == clique;
}

std::vector<std::pair<Index, Index>> PresolveCliqueTable::literalCliques(CliqueVar v) const {
    std::vector<std::pair<Index, Index>> cliques;
    for (const auto* list : {&inverted_[at(v.index())], &inverted_two_[at(v.index())]}) {
        for (const auto& [cliqueid, pos] : *list) {
            cliques.emplace_back(cliqueid, pos);
        }
    }
    return cliques;
}

void PresolveCliqueTable::resize(Index ncols) {
    const auto n = at(ncols);
    inverted_.resize(2 * n);
    inverted_two_.resize(2 * n);
    numcliquesvar_.resize(2 * n, 0);
    colsubstituted_.resize(n, 0);
    col_deleted_.resize(n, 0);
}

// HiGHS's rebuild, without its column renumbering: mipx's presolve keeps
// column indices, so `keep` names the columns that stay (HiGHS's
// orig2reducedcol != -1, isBinary and isColLinearlyTransformable).
void PresolveCliqueTable::rebuild(const std::vector<std::uint8_t>& keep) {
    PresolveCliqueTable fresh(static_cast<Index>(col_deleted_.size()));
    fresh.setinPresolveProbingFlag(in_presolve_probing_);
    for (Clique& c : cliques_) {
        if (c.start == -1) {
            continue;
        }
        const Index num_active = c.numActive();
        const auto first = cliqueentries_.begin() + c.start;
        const auto newend = std::remove_if(first, cliqueentries_.begin() + c.end, [&](CliqueVar v) {
            return col_deleted_[at(v.col)] != 0 || keep[at(v.col)] == 0;
        });
        const auto numvars = static_cast<Index>(newend - first);
        // Preserve equality if all active entries survive, else relax to <=.
        if (numvars <= 1) {
            continue;
        }
        const Index origin = c.origin != kNoOrigin ? -1 : kNoOrigin;
        fresh.doAddClique(&*first, numvars, numvars == num_active && c.equality, origin);
    }
    *this = std::move(fresh);
}

std::uint64_t PresolveCliqueTable::edgeKey(CliqueVar v1, CliqueVar v2) {
    // HiGHS's sortedEdge: the literal of the lower column first.
    if (v1.col > v2.col) {
        std::swap(v1, v2);
    }
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(v1.index())) << 32) |
           static_cast<std::uint32_t>(v2.index());
}

void PresolveCliqueTable::addSizeTwoClique(Index cliqueid) {
    const Index start = cliques_[at(cliqueid)].start;
    if (cliques_[at(cliqueid)].end - start != 2) {
        return;
    }
    const std::uint64_t edge = edgeKey(cliqueentries_[at(start)], cliqueentries_[at(start + 1)]);
    const auto it = size_two_cliques_.find(edge);
    if (it == size_two_cliques_.end()) {
        // The first clique on this edge.
        size_two_cliques_.emplace(edge, cliqueid);
        size_two_links_[at(cliqueid)] = SizeTwoLinks{-1, -1};
        return;
    }
    // Insert the clique after the stored one.
    const Index prev = it->second;
    const Index next = size_two_links_[at(prev)].next;
    size_two_links_[at(cliqueid)] = SizeTwoLinks{prev, next};
    size_two_links_[at(prev)].next = cliqueid;
    if (next != -1) {
        size_two_links_[at(next)].prev = cliqueid;
    }
}

void PresolveCliqueTable::removeSizeTwoClique(Index cliqueid) {
    const Index start = cliques_[at(cliqueid)].start;
    if (cliques_[at(cliqueid)].end - start != 2) {
        return;
    }
    const Index prev = size_two_links_[at(cliqueid)].prev;
    const Index next = size_two_links_[at(cliqueid)].next;
    if (prev != -1) {
        size_two_links_[at(prev)].next = next;
    } else {
        // The clique is the stored one, so store the next one if there is one.
        const std::uint64_t edge =
            edgeKey(cliqueentries_[at(start)], cliqueentries_[at(start + 1)]);
        const auto it = size_two_cliques_.find(edge);
        assert(it != size_two_cliques_.end() && it->second == cliqueid);
        if (next != -1) {
            it->second = next;
        } else {
            size_two_cliques_.erase(it);
        }
    }
    if (next != -1) {
        size_two_links_[at(next)].prev = prev;
    }
    size_two_links_[at(cliqueid)] = SizeTwoLinks{-1, -1};
}

void PresolveCliqueTable::unlink(Index pos, Index cliqueid) {
    assert(pos >= 0);
    const Index idx = cliqueentries_[at(pos)].index();
    --numcliquesvar_[at(idx)];
    const Index cliquelen = cliques_[at(cliqueid)].end - cliques_[at(cliqueid)].start;
    if (cliquelen == 2) {
        inverted_two_[at(idx)].erase(cliqueid);
    } else {
        inverted_[at(idx)].erase(cliqueid);
    }
}

void PresolveCliqueTable::link(Index pos, Index cliqueid) {
    assert(pos >= 0);
    assert(col_deleted_[at(cliqueentries_[at(pos)].col)] == 0);
    const Index idx = cliqueentries_[at(pos)].index();
    ++numcliquesvar_[at(idx)];
    const Index cliquelen = cliques_[at(cliqueid)].end - cliques_[at(cliqueid)].start;
    if (cliquelen == 2) {
        inverted_two_[at(idx)].insert(cliqueid, pos);
    } else {
        inverted_[at(idx)].insert(cliqueid, pos);
    }
}

Index PresolveCliqueTable::findCommonCliqueId(CliqueVar v1, CliqueVar v2) const {
    ++num_neighbourhood_queries_;
    if (!inverted_two_[at(v1.index())].empty() && !inverted_two_[at(v2.index())].empty()) {
        const auto it = size_two_cliques_.find(edgeKey(v1, v2));
        if (it != size_two_cliques_.end()) {
            return it->second;
        }
    }
    const auto& h1 = inverted_[at(v1.index())];
    const auto& h2 = inverted_[at(v2.index())];
    const auto& small = h1.size() <= h2.size() ? h1 : h2;
    const auto& large = h1.size() <= h2.size() ? h2 : h1;
    for (const auto& [cliqueid, pos] : small) {
        if (large.contains(cliqueid)) {
            return cliqueid;
        }
    }
    return -1;
}

void PresolveCliqueTable::resolveSubstitution(CliqueVar& v) const {
    while (colsubstituted_[at(v.col)] != 0) {
        const Substitution subst = substitutions_[at(colsubstituted_[at(v.col)] - 1)];
        v = v.val == 1 ? subst.replace : subst.replace.complement();
    }
}

void PresolveCliqueTable::resolveSubstitution(Index& col, Real& val, Real& offset) const {
    while (colsubstituted_[at(col)] != 0) {
        const Substitution subst = substitutions_[at(colsubstituted_[at(col)] - 1)];
        if (subst.replace.val == 0) {
            offset += val;
            val = -val;
        }
        col = subst.replace.col;
    }
}

void PresolveCliqueTable::doAddClique(const CliqueVar* cliquevars, Index numcliquevars,
                                      bool equality, Index origin) {
    Index cliqueid = 0;
    if (freeslots_.empty()) {
        cliqueid = static_cast<Index>(cliques_.size());
        cliques_.emplace_back();
        size_two_links_.push_back(SizeTwoLinks{-1, -1});
    } else {
        cliqueid = freeslots_.back();
        freeslots_.pop_back();
    }

    Clique& c = cliques_[at(cliqueid)];
    c.equality = equality;
    c.origin = origin;

    Index max_end = 0;
    const auto it = freespaces_.empty()
                        ? freespaces_.end()
                        : freespaces_.lower_bound(std::make_pair(numcliquevars, Index{-1}));
    if (it == freespaces_.end()) {
        c.start = static_cast<Index>(cliqueentries_.size());
        c.end = c.start + numcliquevars;
        max_end = c.end;
        cliqueentries_.resize(at(c.end));
    } else {
        const auto freespace = *it;
        freespaces_.erase(it);
        c.start = freespace.second;
        c.end = c.start + numcliquevars;
        max_end = c.start + freespace.first;
    }

    c.num_zero_fixed = 0;

    bool fixtozero = false;
    Index k = c.start;
    for (Index i = 0; i != numcliquevars; ++i) {
        CliqueVar v = cliquevars[i];
        resolveSubstitution(v);

        if (fixtozero) {
            infeasvertexstack_.push_back(v);
            continue;
        }

        // Due to substitutions the variable may occur together with its
        // complement in this clique, and then all other variables of the
        // clique are 0: x + ~x + ... <= 1 <=> ... <= 0.
        const bool clq_has_v_compl =
            numcliquevars == 2 ? inverted_two_[at(v.complement().index())].contains(cliqueid)
                               : inverted_[at(v.complement().index())].contains(cliqueid);
        if (clq_has_v_compl) {
            fixtozero = true;
            for (Index j = c.start; j != k; ++j) {
                if (cliqueentries_[at(j)].col != v.col) {
                    infeasvertexstack_.push_back(cliqueentries_[at(j)]);
                }
                unlink(j, cliqueid);
            }
            k = c.start;
            continue;
        }

        // Due to substitutions the variable may occur twice in this clique,
        // and then it is 0: x + x + ... <= 1 <=> x = 0.
        const bool inserted = numcliquevars == 2 ? inverted_two_[at(v.index())].insert(cliqueid, k)
                                                 : inverted_[at(v.index())].insert(cliqueid, k);
        if (!inserted) {
            infeasvertexstack_.push_back(v);
            continue;
        }

        cliqueentries_[at(k)] = v;
        ++numcliquesvar_[at(v.index())];
        ++k;
    }

    if (max_end > k) {
        if (static_cast<Index>(cliqueentries_.size()) == max_end) {
            cliqueentries_.resize(at(k));
        } else {
            freespaces_.emplace(max_end - k, k);
        }

        if (c.end > k) {
            switch (k - c.start) {
                case 0:
                    // The clique is empty: mark it deleted.
                    c.start = -1;
                    c.end = -1;
                    freeslots_.push_back(cliqueid);
                    return;
                case 1:
                    // A clique of one is redundant: unlink its entry and mark
                    // it deleted.
                    unlink(c.start, cliqueid);
                    c.start = -1;
                    c.end = -1;
                    freeslots_.push_back(cliqueid);
                    return;
                case 2:
                    // Substitutions shrank the clique to two literals, so it
                    // moves to the size-two lists.
                    unlink(c.start, cliqueid);
                    unlink(c.start + 1, cliqueid);
                    c.end = k;
                    link(c.start, cliqueid);
                    link(c.start + 1, cliqueid);
                    break;
                default:
                    c.end = k;
            }
        }
    }

    num_entries_ += c.end - c.start;
    addSizeTwoClique(cliqueid);
}

bool PresolveCliqueTable::fixCol(CliqueDomain& globaldom, CliqueVar v,
                                 bool do_process_infeasible_vertices) {
    const bool wasfixed = globaldom.isFixed(v.col);
    globaldom.fixCol(v.col, static_cast<Real>(1 - v.val));
    if (globaldom.infeasible()) {
        return false;
    }
    if (!wasfixed) {
        ++nfixings_;
        infeasvertexstack_.push_back(v);
        if (do_process_infeasible_vertices) {
            processInfeasibleVertices(globaldom);
        }
    }
    return true;
}

bool PresolveCliqueTable::processNewEdge(CliqueDomain& globaldom, CliqueVar v1, CliqueVar v2) {
    if (v1.col == v2.col) {
        if (v1.val == v2.val) {
            fixCol(globaldom, v1, true);
            return false;
        }
        return true;
    }

    if (haveCommonClique(v1.complement(), v2)) {
        fixCol(globaldom, v2, true);
        return false;
    }
    if (haveCommonClique(v2.complement(), v1)) {
        fixCol(globaldom, v1, true);
        return false;
    }
    // Return if the complements are not in a clique.
    std::vector<Index> cover_rows;
    if (!foundCover(globaldom, v1.complement(), v2.complement(), cover_rows)) {
        return false;
    }
    if (globaldom.infeasible()) {
        return true;
    }

    foundCover(globaldom, v1, v2, cover_rows);
    if (globaldom.isFixed(v1.col) || globaldom.isFixed(v2.col) || globaldom.infeasible()) {
        // No substitution: the covers' rows stay (HiGHS deletes them; the
        // equation they imply may fix the other column, which the table,
        // without them, does not).
        return true;
    }

    Substitution substitution;
    if (v2.col < v1.col) {
        if (v1.val == 1) {
            v2 = v2.complement();
        }
        substitution.substcol = v1.col;
        substitution.replace = v2;
    } else {
        if (v2.val == 1) {
            v1 = v1.complement();
        }
        substitution.substcol = v2.col;
        substitution.replace = v1;
    }
    recordSubstitution(substitution);
    // The covers' rows are implied once the substitution is applied, which
    // the caller does before it deletes a row (#741).
    deletedrows_.insert(deletedrows_.end(), cover_rows.begin(), cover_rows.end());
    return true;
}

void PresolveCliqueTable::replaceLiteral(CliqueVar substituted_var, CliqueVar replacement_var) {
    auto& subst_list = inverted_[at(substituted_var.index())];
    auto& replace_list = inverted_[at(replacement_var.index())];
    numcliquesvar_[at(replacement_var.index())] += numcliquesvar_[at(substituted_var.index())];
    numcliquesvar_[at(substituted_var.index())] = 0;

    for (const auto& [cliqueid, location] : subst_list) {
        cliqueentries_[at(location)] = replacement_var;
    }
    replace_list.merge(subst_list);
    subst_list.clear();

    auto& subst_list_two = inverted_two_[at(substituted_var.index())];
    auto& replace_list_two = inverted_two_[at(replacement_var.index())];
    for (const auto& [cliqueid, location] : subst_list_two) {
        removeSizeTwoClique(cliqueid);
        cliqueentries_[at(location)] = replacement_var;
        addSizeTwoClique(cliqueid);
    }
    replace_list_two.merge(subst_list_two);
    subst_list_two.clear();
}

void PresolveCliqueTable::recordSubstitution(Substitution substitution) {
    substitutions_.push_back(substitution);
    colsubstituted_[at(substitution.substcol)] = static_cast<Index>(substitutions_.size());
    replaceLiteral(CliqueVar{substitution.substcol, 1}, substitution.replace);
    replaceLiteral(CliqueVar{substitution.substcol, 0}, substitution.replace.complement());
}

void PresolveCliqueTable::clearSubstitutions() {
    for (const Substitution& subst : substitutions_) {
        colsubstituted_[at(subst.substcol)] = 0;
    }
    substitutions_.clear();
}

void PresolveCliqueTable::addClique(CliqueDomain& globaldom, std::vector<CliqueVar> cliquevars,
                                    bool equality, Index origin) {
    constexpr Index kMaxNumCliqueVars = 100;
    auto numcliquevars = static_cast<Index>(cliquevars.size());

    const auto complement_clique = [&] {
        for (CliqueVar& v : cliquevars) {
            v = v.complement();
        }
    };

    // Whether the clique's other literals can all be fixed to 0, or the
    // clique is infeasible.
    const auto fix_all_vars_in_clique = [&](bool& has_new_edge) {
        for (Index i = 0; i != numcliquevars; ++i) {
            if (!globaldom.isFixedToVal(cliquevars[at(i)].col, cliquevars[at(i)].val)) {
                continue;
            }
            // The literal is 1, so every other one is 0.
            for (Index k = 0; k != numcliquevars; ++k) {
                if (k == i) {
                    continue;
                }
                if (!fixCol(globaldom, cliquevars[at(k)])) {
                    return false;
                }
            }
            processInfeasibleVertices(globaldom);
            return true;
        }

        if (numcliquevars > kMaxNumCliqueVars) {
            return false;
        }

        for (Index i = 0; i < numcliquevars - 1; ++i) {
            if (globaldom.isFixed(cliquevars[at(i)].col)) {
                continue;
            }
            if (numCliques(cliquevars[at(i)]) == 0 &&
                numCliques(cliquevars[at(i)].complement()) == 0) {
                has_new_edge = true;
                continue;
            }

            for (Index j = i + 1; j < numcliquevars; ++j) {
                if (globaldom.isFixed(cliquevars[at(j)].col)) {
                    continue;
                }
                if (haveCommonClique(cliquevars[at(i)], cliquevars[at(j)])) {
                    continue;
                }

                has_new_edge = true;

                const bool iscover =
                    processNewEdge(globaldom, cliquevars[at(i)], cliquevars[at(j)]);
                if (globaldom.infeasible()) {
                    return false;
                }

                if (iscover) {
                    for (Index k = 0; k != numcliquevars; ++k) {
                        if (k == i || k == j) {
                            continue;
                        }
                        if (!fixCol(globaldom, cliquevars[at(k)])) {
                            return false;
                        }
                    }
                    processInfeasibleVertices(globaldom);
                    return true;
                }
            }
        }
        return false;
    };

    const auto check_clique = [&](bool& has_new_edge, bool complement) {
        if (complement) {
            complement_clique();
        }
        const bool done = fix_all_vars_in_clique(has_new_edge);
        if (complement) {
            complement_clique();
        }
        return done;
    };

    for (CliqueVar& v : cliquevars) {
        resolveSubstitution(v);
    }

    bool has_new_edge = false;

    // Whether all variables can be fixed or the clique is infeasible.
    if (check_clique(has_new_edge, false)) {
        return;
    }
    if (globaldom.infeasible()) {
        return;
    }

    if (numcliquevars == 2 && equality) {
        // The complemented clique.
        if (check_clique(has_new_edge, true)) {
            return;
        }
        if (globaldom.infeasible()) {
            return;
        }
    }

    // An edge above may have fixed one of the literals to 1, and then the
    // others are 0. HiGHS drops the fixed literal and keeps the rest as the
    // clique: too weak, and wrong for an equation, whose one literal at 1 is
    // gone (#995).
    const auto at_one = std::ranges::find_if(
        cliquevars, [&](CliqueVar v) { return globaldom.isFixedToVal(v.col, v.val); });
    if (at_one != cliquevars.end()) {
        for (auto it = cliquevars.begin(); it != cliquevars.end(); ++it) {
            if (it != at_one && !fixCol(globaldom, *it)) {
                return;
            }
        }
        processInfeasibleVertices(globaldom);
        return;
    }

    if (!has_new_edge && origin == kNoOrigin) {
        return;
    }

    std::erase_if(cliquevars, [&](CliqueVar v) { return globaldom.isFixed(v.col); });
    numcliquevars = static_cast<Index>(cliquevars.size());
    if (numcliquevars < 2) {
        return;
    }

    doAddClique(cliquevars.data(), numcliquevars, equality, origin);
    processInfeasibleVertices(globaldom);
}

void PresolveCliqueTable::removeClique(Index cliqueid, bool record_deleted_row) {
    Clique& c = cliques_[at(cliqueid)];
    if (record_deleted_row && c.origin != kNoOrigin && c.origin != -1) {
        deletedrows_.push_back(c.origin);
    }

    const Index start = c.start;
    assert(start != -1);
    const Index end = c.end;
    const Index len = end - start;
    removeSizeTwoClique(cliqueid);

    for (Index i = start; i != end; ++i) {
        unlink(i, cliqueid);
    }

    freeslots_.push_back(cliqueid);
    freespaces_.emplace(len, start);

    c.start = -1;
    c.end = -1;
    num_entries_ -= len;
}

void PresolveCliqueTable::fixLastActiveAndRemove(CliqueDomain& globaldom, Index cliqueid) {
    const Clique& c = cliques_[at(cliqueid)];
    if (c.equality && c.numActive() == 1) {
        for (Index i = c.start; i != c.end; ++i) {
            const CliqueVar v = cliqueentries_[at(i)];
            if (col_deleted_[at(v.col)] != 0) {
                continue;
            }
            if (!globaldom.isFixed(v.col)) {
                fixCol(globaldom, v.complement(), false);
            } else if (globaldom.lower(v.col) != static_cast<Real>(v.val)) {
                globaldom.markInfeasible();
            }
            break;
        }
    }
    removeClique(cliqueid);
}

bool PresolveCliqueTable::foundCover(CliqueDomain& globaldom, CliqueVar v1, CliqueVar v2,
                                     std::vector<Index>& cover_rows) {
    Index commonclique = findCommonCliqueId(v1, v2);
    if (commonclique == -1) {
        return false;
    }

    while (commonclique != -1) {
        const Index start = cliques_[at(commonclique)].start;
        const Index end = cliques_[at(commonclique)].end;
        for (Index i = start; i != end; ++i) {
            const CliqueVar v = cliqueentries_[at(i)];
            if (v == v1 || v == v2 || col_deleted_[at(v.col)] != 0) {
                continue;
            }
            if (!fixCol(globaldom, v)) {
                return true;
            }
        }
        const Index origin = cliques_[at(commonclique)].origin;
        if (origin != kNoOrigin && origin != -1) {
            cover_rows.push_back(origin);
        }
        removeClique(commonclique, false);
        commonclique = findCommonCliqueId(v1, v2);
    }

    processInfeasibleVertices(globaldom);
    return true;
}

void PresolveCliqueTable::processInfeasibleVertices(CliqueDomain& globaldom) {
    while (!infeasvertexstack_.empty() && !globaldom.infeasible()) {
        CliqueVar v = infeasvertexstack_.back().complement();
        infeasvertexstack_.pop_back();

        resolveSubstitution(v);
        const bool wasfixed = globaldom.isFixed(v.col);
        globaldom.fixCol(v.col, static_cast<Real>(v.val));
        if (globaldom.infeasible()) {
            return;
        }
        if (!wasfixed) {
            ++nfixings_;
        }
        if (col_deleted_[at(v.col)] != 0) {
            continue;
        }
        col_deleted_[at(v.col)] = 1;

        // v is 1: every other literal of its cliques is 0, and the cliques
        // go. The lists are taken out first, as HiGHS moves them.
        const auto v_lists = std::exchange(inverted_[at(v.index())], {});
        const auto v_lists_two = std::exchange(inverted_two_[at(v.index())], {});

        const auto fix_others_and_remove = [&](Index cliqueid) {
            const Index start = cliques_[at(cliqueid)].start;
            const Index end = cliques_[at(cliqueid)].end;
            for (Index i = start; i != end; ++i) {
                const CliqueVar w = cliqueentries_[at(i)];
                if (w.col == v.col || col_deleted_[at(w.col)] != 0) {
                    continue;
                }
                if (!fixCol(globaldom, w)) {
                    return true;
                }
            }
            removeClique(cliqueid);
            return false;
        };

        bool infeas = false;
        for (const auto& [cliqueid, pos] : v_lists) {
            if (fix_others_and_remove(cliqueid)) {
                infeas = true;
                break;
            }
        }
        if (infeas) {
            return;
        }
        for (const auto& [cliqueid, pos] : v_lists_two) {
            if (fix_others_and_remove(cliqueid)) {
                infeas = true;
                break;
            }
        }
        if (infeas) {
            return;
        }

        // The complement of v is 0 in its cliques.
        const auto c_lists = std::exchange(inverted_[at(v.complement().index())], {});
        const auto c_lists_two = std::exchange(inverted_two_[at(v.complement().index())], {});

        for (const auto& [cliqueid, pos] : c_lists_two) {
            ++cliques_[at(cliqueid)].num_zero_fixed;
            fixLastActiveAndRemove(globaldom, cliqueid);
        }

        std::vector<CliqueVar> clq;
        for (const auto& [cliqueid, pos] : c_lists) {
            Clique& c = cliques_[at(cliqueid)];
            c.num_zero_fixed += 1;
            if (c.numActive() <= 1) {
                fixLastActiveAndRemove(globaldom, cliqueid);
            } else if (!in_presolve_probing_ &&
                       c.num_zero_fixed >= std::max(Index{10}, (c.end - c.start) >> 1)) {
                const bool equality = c.equality;
                const Index origin = c.origin;
                clq.assign(cliqueentries_.begin() + c.start, cliqueentries_.begin() + c.end);
                removeClique(cliqueid, false);
                std::erase_if(clq, [&](CliqueVar x) {
                    return globaldom.isFixedToVal(x.col, 1 - x.val) || col_deleted_[at(x.col)] != 0;
                });
                if (clq.size() > 1) {
                    doAddClique(clq.data(), static_cast<Index>(clq.size()), equality, origin);
                } else if (equality) {
                    if (clq.empty() || globaldom.isFixedToVal(clq[0].col, 1 - clq[0].val)) {
                        globaldom.markInfeasible();
                    } else if (!globaldom.isFixed(clq[0].col)) {
                        fixCol(globaldom, clq[0].complement(), false);
                    }
                }
            }
        }
    }

    propagateAndCleanup(globaldom);
}

void PresolveCliqueTable::propagateAndCleanup(CliqueDomain& globaldom) {
    std::vector<Index> changed;
    globaldom.propagate(changed);

    while (!globaldom.infeasible() && !changed.empty()) {
        const std::vector<Index> batch = std::exchange(changed, {});
        bool cleaned = false;
        for (const Index col : batch) {
            if (!globaldom.isFixed(col)) {
                continue;
            }
            const Real lb = globaldom.lower(col);
            if (lb != 1.0 && lb != 0.0) {
                continue;
            }
            const auto fixval = static_cast<Index>(lb);
            if (numCliques(CliqueVar{col, 1 - fixval}) != 0) {
                cleaned = true;
                vertexInfeasible(globaldom, col, 1 - fixval);
                if (globaldom.infeasible()) {
                    return;
                }
            }
        }
        // With no clique touched the domain is where propagate() left it, so
        // another call finds nothing, unless the last one ran out of budget.
        // Going on then is not bounded: two unbounded integer columns can
        // push each other a unit at a time for ever (#818).
        if (!cleaned) {
            return;
        }
        globaldom.propagate(changed);
    }
}

void PresolveCliqueTable::vertexInfeasible(CliqueDomain& globaldom, Index col, Index val) {
    const bool wasfixed = globaldom.isFixed(col);
    globaldom.fixCol(col, static_cast<Real>(1 - val));
    if (globaldom.infeasible()) {
        return;
    }
    if (!wasfixed) {
        ++nfixings_;
    }
    infeasvertexstack_.push_back(CliqueVar{col, val});
    processInfeasibleVertices(globaldom);
}

void PresolveCliqueTable::addImplications(CliqueDomain& domain, Index col, Index val) const {
    CliqueVar v{col, val};

    while (colsubstituted_[at(v.col)] != 0) {
        const Substitution subst = substitutions_[at(colsubstituted_[at(v.col)] - 1)];
        v = v.val == 1 ? subst.replace : subst.replace.complement();
        if (v.val == 1) {
            if (domain.lower(v.col) == 1.0) {
                continue;
            }
            domain.changeLower(v.col, 1.0);
            if (domain.infeasible()) {
                return;
            }
        } else {
            if (domain.upper(v.col) == 0.0) {
                continue;
            }
            domain.changeUpper(v.col, 0.0);
            if (domain.infeasible()) {
                return;
            }
        }
    }

    const auto do_fixings = [&](Index cliqueid) {
        const Index start = cliques_[at(cliqueid)].start;
        const Index end = cliques_[at(cliqueid)].end;
        num_implication_entries_ += end - start;
        for (Index i = start; i != end; ++i) {
            const CliqueVar w = cliqueentries_[at(i)];
            if (w.col == v.col || col_deleted_[at(w.col)] != 0) {
                continue;
            }
            if (w.val == 1) {
                if (domain.upper(w.col) == 0.0) {
                    continue;
                }
                domain.changeUpper(w.col, 0.0);
                if (domain.infeasible()) {
                    return true;
                }
            } else {
                if (domain.lower(w.col) == 1.0) {
                    continue;
                }
                domain.changeLower(w.col, 1.0);
                if (domain.infeasible()) {
                    return true;
                }
            }
        }
        return false;
    };

    for (const auto& [cliqueid, pos] : inverted_[at(v.index())]) {
        if (do_fixings(cliqueid)) {
            return;
        }
    }
    for (const auto& [cliqueid, pos] : inverted_two_[at(v.index())]) {
        if (do_fixings(cliqueid)) {
            return;
        }
    }
}

void PresolveCliqueTable::cleanupFixed(CliqueDomain& globaldom) {
    const auto numcol = static_cast<Index>(col_deleted_.size());
    const Index oldnfixings = nfixings_;
    for (Index i = 0; i != numcol; ++i) {
        if (col_deleted_[at(i)] != 0 || !globaldom.isFixed(i)) {
            continue;
        }
        const Real lb = globaldom.lower(i);
        if (lb != 1.0 && lb != 0.0) {
            continue;
        }
        const auto fixval = static_cast<Index>(lb);
        vertexInfeasible(globaldom, i, 1 - fixval);
        if (globaldom.infeasible()) {
            return;
        }
    }
    if (nfixings_ != oldnfixings) {
        propagateAndCleanup(globaldom);
    }
}

void PresolveCliqueTable::fixSubstitutedCols(CliqueDomain& globaldom) {
    // A substituted column is in no clique (see recordSubstitution), so the
    // cliques do not carry a fixing of one column of a substitution to the
    // other. Fix the other column of each substitution with one fixed
    // column, and repeat for chains of substitutions.
    bool new_fixing = true;
    while (new_fixing) {
        new_fixing = false;
        for (const Substitution& subst : substitutions_) {
            const bool subst_fixed = globaldom.isFixed(subst.substcol);
            if (!subst_fixed && !globaldom.isFixed(subst.replace.col)) {
                continue;
            }
            const Index fixed_col = subst_fixed ? subst.substcol : subst.replace.col;
            const Index other_col = subst_fixed ? subst.replace.col : subst.substcol;
            // The columns take the same value if the replacement literal is
            // uncomplemented, and complementary values otherwise.
            const Index fixed_val = globaldom.isFixedToVal(fixed_col, 1) ? 1 : 0;
            const Index other_val = subst.replace.val == 1 ? fixed_val : 1 - fixed_val;
            if (globaldom.isFixedToVal(other_col, other_val)) {
                continue;
            }
            // Fixes the other column, or finds the infeasibility if it is
            // fixed to the other value.
            globaldom.fixCol(other_col, static_cast<Real>(other_val));
            if (globaldom.infeasible()) {
                return;
            }
            new_fixing = true;
        }
    }
}

Index PresolveCliqueTable::getNumImplications(Index col) const {
    // First count every clique as one implication, so that the cliques of
    // two are accounted for already.
    const Index i0 = CliqueVar{col, 0}.index();
    const Index i1 = CliqueVar{col, 1}.index();
    Index numimplics = numcliquesvar_[at(i0)] + numcliquesvar_[at(i1)];

    // Then add the clique's length less one for each larger clique.
    const auto count_implics = [&](Index cliqueid) {
        const Clique& c = cliques_[at(cliqueid)];
        Index nimplics = c.numActive() - 1;
        nimplics *= (1 + (c.equality ? 1 : 0));
        numimplics += nimplics - 1;
    };
    for (const auto& [cliqueid, pos] : inverted_[at(i0)]) {
        count_implics(cliqueid);
    }
    for (const auto& [cliqueid, pos] : inverted_[at(i1)]) {
        count_implics(cliqueid);
    }
    return numimplics;
}

Index PresolveCliqueTable::getNumImplications(Index col, bool val) const {
    const Index i_val = CliqueVar{col, val ? 1 : 0}.index();

    // Each clique of two is one implication.
    Index numimplics = numcliquesvar_[at(i_val)];

    // Then add the clique's length less one for each larger clique.
    for (const auto& [cliqueid, pos] : inverted_[at(i_val)]) {
        const Clique& c = cliques_[at(cliqueid)];
        Index nimplics = c.numActive() - 1;
        nimplics *= (1 + (c.equality ? 1 : 0));
        numimplics += nimplics - 1;
    }
    return numimplics;
}

namespace {

// HiGHS's mipdata feastol (the MIP feasibility tolerance) and epsilon, as
// extractCliques reads them.
constexpr Real kExtractFeasTol = 1e-6;
constexpr Real kExtractEpsilon = 1e-9;

// HighsDomain::isBinary: an integer column at [0, 1] in the domain.
bool domainBinary(const LpProblem& problem, const CliqueDomain& dom, Index col) {
    return problem.col_type[static_cast<std::size_t>(col)] != VarType::Continuous &&
           dom.lower(col) == 0.0 && dom.upper(col) == 1.0;
}

}  // namespace

void PresolveCliqueTable::extractRowCliques(CliqueDomain& globaldom, const LpProblem& problem,
                                            const std::vector<Index>& inds,
                                            const std::vector<Real>& vals,
                                            const std::vector<std::int8_t>& complementation,
                                            Real rhs, std::vector<Index>& perm,
                                            std::vector<CliqueVar>& clique) {
    perm.resize(inds.size());
    std::iota(perm.begin(), perm.end(), 0);

    const auto binaryend = std::partition(perm.begin(), perm.end(), [&](Index pos) {
        return domainBinary(problem, globaldom, inds[at(pos)]);
    });
    const auto nbin = static_cast<Index>(binaryend - perm.begin());

    // HiGHS derives variable bounds of the non-binary columns here
    // (HighsImplications::addVLB/addVUB); mipx's presolve has no store for
    // them, so they are left out.

    // only one binary means we do have no cliques
    if (nbin <= 1) {
        return;
    }

    std::sort(perm.begin(), binaryend, [&](Index p1, Index p2) {
        return std::make_pair(vals[at(p1)], p1) > std::make_pair(vals[at(p2)], p2);
    });
    const auto val_at = [&](Index k) { return vals[at(perm[at(k)])]; };
    const auto literal = [&](Index pos) {
        return CliqueVar{inds[at(pos)], complementation[at(pos)] == -1 ? 0 : 1};
    };
    // check if any cliques exists
    if (val_at(0) + val_at(1) <= rhs + kExtractFeasTol) {
        return;
    }

    // check if this is a set packing constraint (or easily transformable
    // into one): the coefficients on the binary variables are all equal and
    // the right hand side is strictly below two times their value, so
    // relaxing out the non-binary variables, dividing by the value and
    // rounding down the right hand side gives a set packing row
    if (std::abs(val_at(0) - val_at(nbin - 1)) <= kExtractFeasTol &&
        rhs < 2 * val_at(nbin - 1) - kExtractFeasTol) {
        clique.clear();
        for (Index j = 0; j != nbin; ++j) {
            clique.push_back(literal(perm[at(j)]));
        }
        addClique(globaldom, clique);
        return;
    }

    for (Index k = nbin - 1; k != 0; --k) {
        const Real mincliqueval = rhs - val_at(k) + kExtractFeasTol;
        const auto cliqueend = std::partition_point(
            perm.begin(), perm.begin() + k, [&](Index p) { return vals[at(p)] > mincliqueval; });

        // no clique for this variable
        if (cliqueend == perm.begin()) {
            continue;
        }

        clique.clear();
        for (auto j = perm.begin(); j != cliqueend; ++j) {
            clique.push_back(literal(*j));
        }
        clique.push_back(literal(perm[at(k)]));

        if (clique.size() >= 2) {
            addClique(globaldom, clique);
            if (globaldom.infeasible()) {
                return;
            }
        }

        // further cliques are just subsets of this clique
        if (cliqueend == perm.begin() + k) {
            return;
        }
    }
}

void PresolveCliqueTable::extractCliques(CliqueDomain& globaldom, const LpProblem& problem,
                                         bool transform_rows) {
    std::vector<Index> inds;
    std::vector<Real> vals;
    std::vector<Index> perm;
    std::vector<std::int8_t> complementation;
    std::vector<CliqueVar> clique;
    // HiGHS's entries hash table: the row's columns after substitution, each
    // with its summed value, here in the order of first appearance.
    std::vector<Index> entry_cols;
    std::vector<Real> entry_vals;
    std::unordered_map<Index, std::size_t> entry_pos;

    for (Index i = 0; i < problem.num_rows; ++i) {
        const auto row = problem.matrix.row(i);
        const Real row_upper = problem.row_upper[at(i)];
        const Real row_lower = problem.row_lower[at(i)];

        // catch set packing and partitioning constraints that already have
        // the form of a clique without transformations and add those cliques
        // with the rows being recorded. only <= and = rows are checked because
        // normaliseCliqueRows has already flipped >= rows to <= form.
        if (row_upper < kInf) {
            bool issetppc = true;
            Real fixed_term = 0.0;
            Index num_comp = 0;
            for (Index k = 0; k < row.size(); ++k) {
                const Index col = row.indices[k];
                const Real val = row.values[k];

                // handle fixed non-binary variables
                if (!domainBinary(problem, globaldom, col) && globaldom.isFixed(col)) {
                    fixed_term += val * globaldom.upper(col);
                    continue;
                }

                // check if we have a set partitioning / packing row
                issetppc = domainBinary(problem, globaldom, col) && std::abs(val) == 1.0;
                if (!issetppc) {
                    break;
                }

                // count number of complemented binaries (with coefficient -1)
                if (val < 0) {
                    ++num_comp;
                }
            }

            if (issetppc) {
                // subtract fixed term and round right-hand side
                const Real rhs = std::floor(row_upper - fixed_term + kExtractFeasTol);

                if (rhs == 1.0 - num_comp) {
                    // subtract fixed term and round left-hand side if finite
                    Real lhs = row_lower;
                    if (lhs > -kInf) {
                        lhs = std::ceil(lhs - fixed_term - kExtractFeasTol);
                    }

                    clique.clear();
                    for (Index k = 0; k < row.size(); ++k) {
                        const Index col = row.indices[k];
                        const Index dir = row.values[k] > 0 ? 1 : 0;
                        // skip non-binary variables (fixed, see previous
                        // loop) and binaries that are fixed to "inactive"
                        // values
                        if (!domainBinary(problem, globaldom, col) ||
                            globaldom.isFixedToVal(col, 1 - dir)) {
                            continue;
                        }
                        clique.push_back({col, dir});
                    }

                    if (clique.size() >= 2) {
                        addClique(globaldom, clique, rhs == lhs, i);
                        if (globaldom.infeasible()) {
                            return;
                        }
                    }
                    continue;
                }
            }
        }

        if (!transform_rows || isFull()) {
            continue;
        }

        Real offset = 0.0;
        entry_cols.clear();
        entry_vals.clear();
        entry_pos.clear();
        for (Index k = 0; k < row.size(); ++k) {
            Index col = row.indices[k];
            Real val = row.values[k];
            resolveSubstitution(col, val, offset);
            const auto [it, inserted] = entry_pos.try_emplace(col, entry_cols.size());
            if (inserted) {
                entry_cols.push_back(col);
                entry_vals.push_back(val);
            } else {
                entry_vals[it->second] += val;
            }
        }

        const auto check_row = [&](Real side, Real direction) {
            if (direction * side == kInf) {
                return;
            }
            Real rhs = direction * (side - offset);
            inds.clear();
            vals.clear();
            complementation.clear();
            bool freevar = false;
            Index nbin = 0;

            for (std::size_t e = 0; e < entry_cols.size(); ++e) {
                const Index col = entry_cols[e];
                const Real val = direction * entry_vals[e];

                if (std::abs(val) < kExtractEpsilon) {
                    continue;
                }

                if (domainBinary(problem, globaldom, col)) {
                    ++nbin;
                }

                if (val < 0) {
                    freevar = globaldom.upper(col) == kInf;
                    if (freevar) {
                        break;
                    }
                    vals.push_back(-val);
                    inds.push_back(col);
                    complementation.push_back(-1);
                    rhs -= val * globaldom.upper(col);
                } else {
                    freevar = globaldom.lower(col) == -kInf;
                    if (freevar) {
                        break;
                    }
                    vals.push_back(val);
                    inds.push_back(col);
                    complementation.push_back(1);
                    rhs -= val * globaldom.lower(col);
                }
            }

            if (!freevar && nbin != 0) {
                extractRowCliques(globaldom, problem, inds, vals, complementation, rhs, perm,
                                  clique);
            }
        };

        // HiGHS goes on with the other side and the other rows after an
        // infeasible domain; stopping there changes nothing the caller uses.
        check_row(row_upper, 1.0);
        if (globaldom.infeasible()) {
            return;
        }
        check_row(row_lower, -1.0);
        if (globaldom.infeasible()) {
            return;
        }
    }
}

namespace {

Index sizeOf(const std::vector<PresolveCliqueTable::CliqueVar>& vars) {
    return static_cast<Index>(vars.size());
}

}  // namespace

void PresolveCliqueTable::queryNeighbourhood(std::vector<Index>& neighbourhood_inds, CliqueVar v,
                                             const CliqueVar* q, Index n) const {
    neighbourhood_inds.clear();
    if (numCliques(v) == 0) {
        return;
    }
    if (!markNeighbours(v, kMarksPerLookup * n)) {
        const bool marked = markCliques(v, kMarksPerLookup * n);
        for (Index i = 0; i < n; ++i) {
            if (marked ? inMarkedClique(v, q[i]) : haveCommonClique(v, q[i])) {
                neighbourhood_inds.push_back(i);
            }
        }
        return;
    }
    for (Index i = 0; i < n; ++i) {
        if (q[i].col == v.col) {
            continue;
        }
        ++num_neighbourhood_queries_;  // As findCommonCliqueId would.
        if (neighbour_mark_[at(q[i].index())] == neighbour_stamp_) {
            neighbourhood_inds.push_back(i);
        }
    }
}

bool PresolveCliqueTable::markNeighbours(CliqueVar v, Index max_marks) const {
    const auto& large = inverted_[at(v.index())];
    const auto& two = inverted_two_[at(v.index())];
    const auto length = [&](Index cliqueid) {
        return cliques_[at(cliqueid)].end - cliques_[at(cliqueid)].start;
    };
    if (numCliques(v) > max_marks) {
        return false;
    }
    Index marks = 2 * static_cast<Index>(two.size());
    for (const auto& entry : large) {
        marks += length(entry.clique);
        if (marks > max_marks) {
            return false;
        }
    }
    if (marks > max_marks) {
        return false;
    }
    if (++neighbour_stamp_ == 0) {
        neighbour_mark_.clear();  // The stamps have wrapped round.
        neighbour_stamp_ = 1;
    }
    neighbour_mark_.resize(inverted_.size(), 0);
    const auto mark = [&](Index cliqueid) {
        for (Index i = cliques_[at(cliqueid)].start; i != cliques_[at(cliqueid)].end; ++i) {
            neighbour_mark_[at(cliqueentries_[at(i)].index())] = neighbour_stamp_;
        }
    };
    for (const auto& entry : large) {
        mark(entry.clique);
    }
    for (const auto& [cliqueid, pos] : two) {
        mark(cliqueid);
    }
    return true;
}

bool PresolveCliqueTable::markCliques(CliqueVar v, Index max_marks) const {
    const auto& large = inverted_[at(v.index())];
    if (std::ssize(large) > max_marks) {
        return false;
    }
    if (++clique_stamp_ == 0) {
        clique_mark_.clear();  // The stamps have wrapped round.
        clique_stamp_ = 1;
    }
    clique_mark_.resize(cliques_.size(), 0);
    for (const auto& entry : large) {
        clique_mark_[at(entry.clique)] = clique_stamp_;
    }
    return true;
}

bool PresolveCliqueTable::inMarkedClique(CliqueVar v, CliqueVar u) const {
    const auto& large = inverted_[at(u.index())];
    if (v.col == u.col || large.size() > kReadsPerSearch * inverted_[at(v.index())].size()) {
        return haveCommonClique(v, u);
    }
    ++num_neighbourhood_queries_;  // As findCommonCliqueId would.
    if (!inverted_two_[at(v.index())].empty() && !inverted_two_[at(u.index())].empty() &&
        size_two_cliques_.contains(edgeKey(v, u))) {
        return true;
    }
    return std::ranges::any_of(
        large, [&](const auto& entry) { return clique_mark_[at(entry.clique)] == clique_stamp_; });
}

Index PresolveCliqueTable::shrinkToNeighbourhood(std::vector<Index>& neighbourhood_inds,
                                                 CliqueVar v, CliqueVar* q, Index n) const {
    queryNeighbourhood(neighbourhood_inds, v, q, n);
    for (std::size_t i = 0; i < neighbourhood_inds.size(); ++i) {
        q[i] = q[neighbourhood_inds[i]];
    }
    return static_cast<Index>(neighbourhood_inds.size());
}

void PresolveCliqueTable::collectCliques(const std::vector<CliqueVar>& clique) {
    if (cliquehits_.size() < cliques_.size()) {
        cliquehits_.resize(cliques_.size(), 0);
    }
    const auto hit = [&](Index cliqueid) {
        if (cliquehits_[at(cliqueid)] == 0) {
            cliquehitinds_.push_back(cliqueid);
        }
        ++cliquehits_[at(cliqueid)];
        ++num_subsumption_hits_;
    };
    for (const CliqueVar v : clique) {
        for (const auto& entry : inverted_[at(v.index())]) {
            hit(entry.clique);
        }
        for (const auto& [cliqueid, pos] : inverted_two_[at(v.index())]) {
            hit(cliqueid);
        }
    }
}

void PresolveCliqueTable::cliqueSubsumption(const std::vector<CliqueVar>& clique, bool& redundant,
                                            Index& dominating_origin,
                                            const std::function<void(Index)>& remove_clique) {
    collectCliques(clique);
    redundant = false;
    dominating_origin = kNoOrigin;

    for (const Index cliqueid : cliquehitinds_) {
        const Index hits = cliquehits_[at(cliqueid)];
        cliquehits_[at(cliqueid)] = 0;
        const Clique& c = cliques_[at(cliqueid)];

        if (hits == sizeOf(clique)) {
            // The table's clique holds all of `clique`.
            redundant = true;
            if (c.origin != kNoOrigin && c.origin != -1) {
                dominating_origin = c.origin;
            }
        } else if (c.numActive() == hits) {
            if (c.equality) {
                // `clique` holds all of an equation's active literals, one of
                // which is 1, so its other literals are 0.
                const bool size_two = c.end - c.start == 2;
                for (const CliqueVar v : clique) {
                    const bool v_has_clique = size_two
                                                  ? inverted_two_[at(v.index())].contains(cliqueid)
                                                  : inverted_[at(v.index())].contains(cliqueid);
                    if (!v_has_clique) {
                        infeasvertexstack_.push_back(v);
                    }
                }
            } else {
                // `clique` holds all of the table's clique: it can go.
                remove_clique(cliqueid);
            }
        }
    }
    cliquehitinds_.clear();
}

Index PresolveCliqueTable::runCliqueSubsumption(const CliqueDomain& globaldom,
                                                std::vector<CliqueVar>& clique) {
    std::erase_if(clique, [&](CliqueVar v) { return col_deleted_[at(v.col)] != 0; });
    if (clique.size() <= 2) {
        return 0;
    }

    Index nremoved = 0;
    const auto remove_clique = [&](Index cliqueid) {
        ++nremoved;
        cliques_[at(cliqueid)].origin = kNoOrigin;
        removeClique(cliqueid);
    };
    bool redundant = false;
    Index dominating_origin = kNoOrigin;
    cliqueSubsumption(clique, redundant, dominating_origin, remove_clique);
    if (redundant) {
        clique.clear();
    }
    if (!infeasvertexstack_.empty()) {
        std::erase_if(clique, [&](CliqueVar v) { return globaldom.isFixed(v.col); });
    }
    return nremoved;
}

Index PresolveCliqueTable::randomInteger(Index sup) {
    // splitmix64, then the high 32 bits scaled to [0, sup).
    randstate_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = randstate_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<Index>(((z >> 32) * static_cast<std::uint64_t>(sup)) >> 32);
}

void PresolveCliqueTable::shuffle(CliqueVar* data, Index n) {
    for (Index i = n; i > 1; --i) {
        const Index pos = randomInteger(i);
        std::swap(data[pos], data[i - 1]);
    }
}

void PresolveCliqueTable::runCliqueMerging(CliqueDomain& globaldomain,
                                           std::vector<CliqueVar>& clique, bool equation) {
    constexpr Index kNone = std::numeric_limits<Index>::max();
    CliqueVar extensionstart;
    Index numcliques = kNone;
    iscandidate_.resize(inverted_.size(), 0);
    std::vector<Index> neighbourhood_inds;
    neighbourhood_inds.reserve(inverted_.size());

    // Start from the unfixed literal with the fewest cliques.
    const Index initial_size = sizeOf(clique);
    for (Index i = 0; i != initial_size; ++i) {
        if (globaldomain.isFixed(clique[at(i)].col)) {
            continue;
        }
        const Index this_num_cliques = numCliques(clique[at(i)]);
        if (this_num_cliques < numcliques) {
            numcliques = this_num_cliques;
            extensionstart = clique[at(i)];
        }
    }
    if (numcliques == kNone) {
        clique.clear();
        return;
    }

    for (Index i = 0; i != initial_size; ++i) {
        iscandidate_[at(clique[at(i)].index())] = 1;
    }
    const auto add_cands = [&](Index cliqueid) {
        const Index start = cliques_[at(cliqueid)].start;
        const Index end = cliques_[at(cliqueid)].end;
        for (Index i = start; i != end; ++i) {
            const CliqueVar u = cliqueentries_[at(i)];
            if (iscandidate_[at(u.index())] != 0 || globaldomain.isFixed(u.col)) {
                continue;
            }
            iscandidate_[at(u.index())] = 1;
            clique.push_back(u);
        }
    };
    for (const auto& entry : inverted_[at(extensionstart.index())]) {
        add_cands(entry.clique);
    }
    for (const auto& [cliqueid, pos] : inverted_two_[at(extensionstart.index())]) {
        add_cands(cliqueid);
    }
    for (const CliqueVar v : clique) {
        iscandidate_[at(v.index())] = 0;
    }

    // Keep the candidates in a common clique with each of the clique's
    // other literals.
    for (Index i = 0; i != initial_size && initial_size < sizeOf(clique); ++i) {
        if (clique[at(i)] == extensionstart) {
            continue;
        }
        const Index new_size =
            initial_size + shrinkToNeighbourhood(neighbourhood_inds, clique[at(i)],
                                                 clique.data() + initial_size,
                                                 sizeOf(clique) - initial_size);
        clique.resize(at(new_size));
    }

    // Then, in a shuffled order, each kept candidate keeps only the later
    // ones it shares a clique with.
    if (initial_size < sizeOf(clique)) {
        shuffle(clique.data() + initial_size, sizeOf(clique) - initial_size);
        Index i = initial_size;
        while (i < sizeOf(clique)) {
            const CliqueVar extvar = clique[at(i)];
            i += 1;
            const Index new_size = i + shrinkToNeighbourhood(neighbourhood_inds, extvar,
                                                             clique.data() + i, sizeOf(clique) - i);
            clique.resize(at(new_size));
        }
    }

    if (equation) {
        for (Index i = initial_size; i < sizeOf(clique); ++i) {
            vertexInfeasible(globaldomain, clique[at(i)].col, clique[at(i)].val);
        }
    } else {
        runCliqueSubsumption(globaldomain, clique);
        if (!clique.empty()) {
            std::erase_if(clique,
                          [&](CliqueVar v) { return globaldomain.isFixedToVal(v.col, 1 - v.val); });
        }
    }

    processInfeasibleVertices(globaldomain);
}

void PresolveCliqueTable::runCliqueMerging(CliqueDomain& globaldomain, Index num_model_nonzeros,
                                           const std::function<bool()>& past_deadline,
                                           std::int64_t max_extensions) {
    const auto stop = [&] {
        return std::ssize(cliqueextensions_) >= max_extensions ||
               (past_deadline && past_deadline());
    };
    std::vector<CliqueVar> extensionvars;
    iscandidate_.resize(inverted_.size(), 0);
    std::vector<Index> neighbourhood_inds;
    neighbourhood_inds.reserve(inverted_.size());

    const auto numcliqueslots = static_cast<Index>(cliques_.size());
    const Index max_new_entries = num_entries_ + num_model_nonzeros;
    bool have_non_model_cliques_to_merge = false;
    for (Index k = 0; k != numcliqueslots; ++k) {
        if (cliques_[at(k)].start == -1) {
            continue;
        }
        if (!cliques_[at(k)].equality && cliques_[at(k)].origin == kNoOrigin) {
            continue;
        }
        if (cliques_[at(k)].origin == -1) {
            have_non_model_cliques_to_merge = true;
            continue;
        }
        if (stop()) {
            return;
        }
        const Index start = cliques_[at(k)].start;
        const Index numclqvars = cliques_[at(k)].end - start;
        assert(numclqvars != 0);
        if (numclqvars == 0) {
            continue;
        }
        // cliqueentries_ is not changed until the clique is removed below.
        const CliqueVar* clqvars = &cliqueentries_[at(start)];

        // Start from the literal with the fewest cliques.
        CliqueVar extensionstart = clqvars[0];
        Index numcliques = numCliques(clqvars[0]);
        for (Index i = 1; i != numclqvars; ++i) {
            const Index this_num_cliques = numCliques(clqvars[i]);
            if (this_num_cliques < numcliques) {
                numcliques = this_num_cliques;
                extensionstart = clqvars[i];
            }
        }

        for (Index i = 0; i != numclqvars; ++i) {
            iscandidate_[at(clqvars[i].index())] = 1;
        }
        const auto add_cands = [&](Index cliqueid) {
            const Index cstart = cliques_[at(cliqueid)].start;
            const Index cend = cliques_[at(cliqueid)].end;
            for (Index i = cstart; i != cend; ++i) {
                const CliqueVar u = cliqueentries_[at(i)];
                if (iscandidate_[at(u.index())] != 0 || globaldomain.isFixed(u.col)) {
                    continue;
                }
                iscandidate_[at(u.index())] = 1;
                extensionvars.push_back(u);
            }
        };
        for (const auto& entry : inverted_[at(extensionstart.index())]) {
            add_cands(entry.clique);
        }
        for (const auto& [cliqueid, pos] : inverted_two_[at(extensionstart.index())]) {
            add_cands(cliqueid);
        }
        for (Index i = 0; i != numclqvars; ++i) {
            iscandidate_[at(clqvars[i].index())] = 0;
        }
        for (const CliqueVar v : extensionvars) {
            iscandidate_[at(v.index())] = 0;
        }

        // Keep the candidates in a common clique with each of the clique's
        // other literals.
        for (Index i = 0; i != numclqvars && !extensionvars.empty(); ++i) {
            if (clqvars[i] == extensionstart) {
                continue;
            }
            const Index new_size = shrinkToNeighbourhood(
                neighbourhood_inds, clqvars[i], extensionvars.data(), sizeOf(extensionvars));
            extensionvars.resize(at(new_size));
        }

        // Then, in a shuffled order, each kept candidate keeps only the later
        // ones it shares a clique with.
        if (!extensionvars.empty()) {
            shuffle(extensionvars.data(), sizeOf(extensionvars));
            Index i = 0;
            while (i < sizeOf(extensionvars)) {
                const CliqueVar extvar = extensionvars[at(i)];
                i += 1;
                const Index new_size =
                    i + shrinkToNeighbourhood(neighbourhood_inds, extvar, extensionvars.data() + i,
                                              sizeOf(extensionvars) - i);
                extensionvars.resize(at(new_size));
            }
        }

        if (cliques_[at(k)].equality) {
            // One of the equation's literals is 1, so each extension literal
            // is 0.
            for (const CliqueVar v : extensionvars) {
                vertexInfeasible(globaldomain, v.col, v.val);
            }
        } else {
            // The clique's own row is not recorded as deleted on removal.
            const Index originrow = cliques_[at(k)].origin;
            cliques_[at(k)].origin = kNoOrigin;

            const std::size_t num_extensions = extensionvars.size();
            extensionvars.insert(extensionvars.end(), cliqueentries_.begin() + start,
                                 cliqueentries_.begin() + cliques_[at(k)].end);
            extensionvars.erase(
                std::remove_if(extensionvars.begin() + static_cast<std::ptrdiff_t>(num_extensions),
                               extensionvars.end(),
                               [&](CliqueVar v) { return col_deleted_[at(v.col)] != 0; }),
                extensionvars.end());
            removeClique(k);

            // The cliques the extension contains go, with their rows.
            bool redundant = false;
            Index dominating_origin = kNoOrigin;
            cliqueSubsumption(extensionvars, redundant, dominating_origin,
                              [this](Index cliqueid) { removeClique(cliqueid); });

            if (!redundant) {
                for (std::size_t i = 0; i < num_extensions; ++i) {
                    cliqueextensions_.emplace_back(originrow, extensionvars[i]);
                }
                std::erase_if(extensionvars, [&](CliqueVar v) {
                    return globaldomain.isFixedToVal(v.col, 1 - v.val);
                });
                if (extensionvars.size() > 1) {
                    doAddClique(extensionvars.data(), sizeOf(extensionvars), false, originrow);
                }
            } else if (dominating_origin != kNoOrigin) {
                // The extended clique is redundant: another row's clique
                // holds it, so the row can go.
                deletedrows_.push_back(originrow);
            } else {
                // The extended clique is redundant in the table, but its row
                // is not necessarily, and rows this one dominates once
                // lifted may have been deleted, so the lifted entries are
                // recorded.
                for (std::size_t i = 0; i < num_extensions; ++i) {
                    cliqueextensions_.emplace_back(originrow, extensionvars[i]);
                }
            }
        }

        extensionvars.clear();
        processInfeasibleVertices(globaldomain);

        if (num_entries_ >= max_new_entries) {
            break;
        }
    }

    if (have_non_model_cliques_to_merge) {
        for (Index k = 0; k != numcliqueslots; ++k) {
            if (cliques_[at(k)].start == -1 || cliques_[at(k)].origin != -1) {
                continue;
            }
            if (stop()) {
                return;
            }
            extensionvars.assign(cliqueentries_.begin() + cliques_[at(k)].start,
                                 cliqueentries_.begin() + cliques_[at(k)].end);
            removeClique(k);
            runCliqueMerging(globaldomain, extensionvars);
            if (extensionvars.size() > 1) {
                doAddClique(extensionvars.data(), sizeOf(extensionvars));
            }
        }
    }
}

}  // namespace mipx
