// Translated from HiGHS 1.16.1: highs/mip/HighsCliqueTable.h and
// highs/mip/HighsCliqueTable.cpp, the part that presolve probing and the
// enumeration presolve use (#732, part 1 of #723). HiGHS's licence:
//
// MIT License
//
// Copyright (c) 2026 HiGHS
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "mipx/core.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <set>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mipx {

struct LpProblem;

/// The domain a PresolveCliqueTable fixes columns in: HiGHS's global
/// HighsDomain, as far as the clique table uses it.
///
/// HiGHS's HighsDomain::changeBound adds the clique table's implications
/// (HighsCliqueTable::addImplications) whenever a binary column becomes
/// fixed, from inside the bound change. Here the domain owns that: an
/// implementation applies the table's implications for the binaries it
/// fixes no later than in its next propagate(), so that propagate() reaches
/// the same fixpoint of the rows and the cliques. HighsDomain::fixCol also
/// propagates after raising a lower bound; an implementation may do so too,
/// as it only moves deductions earlier.
class CliqueDomain {
public:
    CliqueDomain() = default;
    CliqueDomain(const CliqueDomain&) = delete;
    CliqueDomain& operator=(const CliqueDomain&) = delete;
    CliqueDomain(CliqueDomain&&) = delete;
    CliqueDomain& operator=(CliqueDomain&&) = delete;
    virtual ~CliqueDomain() = default;

    [[nodiscard]] virtual Real lower(Index col) const = 0;
    [[nodiscard]] virtual Real upper(Index col) const = 0;
    /// Raise the lower bound to `value`, which is above it; a crossing marks
    /// the domain infeasible.
    virtual void changeLower(Index col, Real value) = 0;
    /// Lower the upper bound to `value`, which is below it; a crossing marks
    /// the domain infeasible.
    virtual void changeUpper(Index col, Real value) = 0;
    /// HighsDomain::fixCol: raise the lower bound to `value` if below it,
    /// then lower the upper bound to it if above it and still feasible.
    virtual void fixCol(Index col, Real value) = 0;
    [[nodiscard]] virtual bool infeasible() const = 0;
    virtual void markInfeasible() = 0;
    /// Propagate to a fixpoint and append each column whose bounds that
    /// changed (HiGHS reads them off its domain change stack).
    virtual void propagate(std::vector<Index>& changed) = 0;

    [[nodiscard]] bool isFixed(Index col) const { return lower(col) == upper(col); }
    [[nodiscard]] bool isFixedToVal(Index col, Index val) const {
        const auto v = static_cast<Real>(val);
        return lower(col) == v && upper(col) == v;
    }
};

/// HiGHS's clique table (HighsCliqueTable), presolve side: a set of cliques
/// of literals, at most one of which is 1 (exactly one in an equation),
/// with the fixings and the substitutions that adding them implies. It is
/// local to presolve; the B&B keeps its own CliqueTable.
///
/// Translated: addClique (with fixAllVarsInClique and processNewEdge, which
/// records a substitution when an edge and its complemented edge are both
/// cliques), doAddClique, removeClique, fixCol, foundCover,
/// processInfeasibleVertices, propagateAndCleanup, vertexInfeasible,
/// fixLastActiveAndRemove, recordSubstitution, replaceLiteral,
/// resolveSubstitution, fixSubstitutedCols, addImplications, cleanupFixed,
/// getNumImplications, the row extraction (extractCliques, #734) and clique
/// merging (runCliqueMerging, both overloads, with runCliqueSubsumption,
/// cliqueSubsumption, collectCliques, queryNeighbourhood and
/// shrinkToNeighbourhood, #735), and the clique separation of the root's cut
/// loop (separateCliques, with bronKerboschRecurse and
/// partitionNeighbourhood, #903). Not translated here: extractObjCliques
/// (mipx's presolve knows no objective limit), clique partitioning and the
/// rest of the B&B's use of the table.
///
/// Deviations from HiGHS, none of these a correctness matter:
/// - HiGHS keeps a literal's cliques in hash trees; here they are hash maps
///   (clique id to position) and hash sets for the size-two cliques, so the
///   order in which a literal's cliques are visited, and which of two
///   common cliques findCommonCliqueId returns, can differ; in merging this
///   also changes the order of the extension candidates and of the cliques
///   that subsumption finds;
/// - merging shuffles its candidates as HiGHS's HighsRandom::shuffle does
///   (Fisher-Yates from the back), but from a splitmix64 stream of its own,
///   so the shuffled order differs;
/// - queryNeighbourhood is HiGHS's serial branch (the parallel one gives the
///   same indices);
/// - addClique leaves out the pruning of the B&B's open nodes (presolve has
///   none) and the debug-solution check;
/// - the domain is behind CliqueDomain, which applies the table's
///   implications at its next propagate() rather than inside each bound
///   change (see CliqueDomain);
/// - propagateAndCleanup ends once the changed columns touch no clique, where
///   HiGHS propagates until nothing changes: mipx's propagation has a row
///   budget, so on a domain that tightens for ever that end never comes
///   (#818). The two agree at a fixpoint.
///
/// One deviation is a correctness matter: when an edge of the clique being
/// added fixes one of its literals to 1, addClique fixes the others to 0,
/// where HiGHS keeps them as a clique of their own, an equation still if it
/// was one (#995).
class PresolveCliqueTable {
public:
    /// HiGHS's CliqueVar: column `col` at value `val` (0 or 1).
    struct CliqueVar {
        Index col = 0;
        Index val = 0;

        [[nodiscard]] Index index() const { return 2 * col + val; }
        [[nodiscard]] CliqueVar complement() const { return {col, 1 - val}; }
        bool operator==(const CliqueVar& other) const { return index() == other.index(); }
    };

    struct Clique {
        Index start = -1;
        Index end = -1;
        Index origin = kNoOrigin;
        Index num_zero_fixed = 0;
        bool equality = false;
        [[nodiscard]] Index numActive() const { return end - start - num_zero_fixed; }
    };

    /// substcol = replace, read as a literal: replace.col, or 1 - replace.col
    /// when replace.val is 0.
    struct Substitution {
        Index substcol = -1;
        CliqueVar replace;
    };

    /// HiGHS's kHighsIInf origin: the clique comes from no row.
    static constexpr Index kNoOrigin = std::numeric_limits<Index>::max();

    explicit PresolveCliqueTable(Index ncols) { resize(ncols); }

    void resize(Index ncols);

    /// HiGHS's rebuild: a fresh table holding each clique's literals whose
    /// column is kept (keep[col] != 0, one entry per column) and not deleted;
    /// cliques left with fewer than two are dropped, an equation that lost an
    /// active literal becomes an inequality, and a row origin becomes -1
    /// (HiGHS's: from a row, which is no longer tracked). Substitutions are
    /// not carried over.
    void rebuild(const std::vector<std::uint8_t>& keep);

    void setinPresolveProbingFlag(bool in_presolve_probing) {
        in_presolve_probing_ = in_presolve_probing;
    }

    [[nodiscard]] Index getNumEntries() const { return num_entries_; }
    /// HiGHS's numNeighbourhoodQueries: the common-clique lookups so far
    /// (each findCommonCliqueId), which probing's work limit reads. A
    /// rebuild starts it again at 0, as HiGHS's.
    [[nodiscard]] std::int64_t numNeighbourhoodQueries() const {
        return num_neighbourhood_queries_;
    }
    /// The clique entries addImplications has walked so far, likewise.
    [[nodiscard]] std::int64_t numImplicationEntries() const { return num_implication_entries_; }
    /// The (literal, clique) pairs subsumption has counted so far, which the
    /// lookups above leave out.
    [[nodiscard]] std::int64_t numSubsumptionHits() const { return num_subsumption_hits_; }
    [[nodiscard]] Index getNumFixings() const { return nfixings_; }

    void setMaxEntries(Index num_nz) { max_entries_ = 2000000 + 10 * num_nz; }
    [[nodiscard]] bool isFull() const { return num_entries_ >= max_entries_; }

    /// Fix the literal v to 0 (its column to 1 - v.val).
    bool fixCol(CliqueDomain& globaldom, CliqueVar v, bool do_process_infeasible_vertices = false);

    /// The new edge v1-v2 of a clique being added: fix a column if an
    /// endpoint's complement already conflicts with the other endpoint, and
    /// record a substitution if the complemented edge is a clique too.
    /// Returns true when the complements cover each other (the edge plus
    /// its complement is a cover), so the clique's other literals are 0.
    bool processNewEdge(CliqueDomain& globaldom, CliqueVar v1, CliqueVar v2);

    void doAddClique(const CliqueVar* cliquevars, Index numcliquevars, bool equality = false,
                     Index origin = kNoOrigin);

    void addClique(CliqueDomain& globaldom, std::vector<CliqueVar> cliquevars,
                   bool equality = false, Index origin = kNoOrigin);

    void removeClique(Index cliqueid, bool record_deleted_row = true);

    void fixLastActiveAndRemove(CliqueDomain& globaldom, Index cliqueid);

    void resolveSubstitution(CliqueVar& v) const;
    void resolveSubstitution(Index& col, Real& val, Real& offset) const;

    [[nodiscard]] std::vector<Index>& getDeletedRows() { return deletedrows_; }

    [[nodiscard]] const std::vector<Substitution>& getSubstitutions() const {
        return substitutions_;
    }

    /// Remove the substitutions (e.g. after they have been applied to the
    /// model) together with the columns' references to them.
    void clearSubstitutions();

    [[nodiscard]] const Substitution* getSubstitution(Index col) const {
        const Index s = colsubstituted_[static_cast<std::size_t>(col)];
        return s != 0 ? &substitutions_[static_cast<std::size_t>(s - 1)] : nullptr;
    }

    /// Removes the cliques holding both v1 and v2, fixing their other
    /// literals to 0, and adds the removed cliques' rows to `cover_rows`
    /// instead of recording them as deleted: such a row reduces to
    /// v1 + v2 <= 1, which is redundant only once the substitution
    /// processNewEdge derives from it is recorded (#741).
    bool foundCover(CliqueDomain& globaldom, CliqueVar v1, CliqueVar v2,
                    std::vector<Index>& cover_rows);

    void vertexInfeasible(CliqueDomain& globaldom, Index col, Index val);

    [[nodiscard]] bool haveCommonClique(CliqueVar v1, CliqueVar v2) const {
        if (v1.col == v2.col) {
            return false;
        }
        return findCommonCliqueId(v1, v2) != -1;
    }

    void cleanupFixed(CliqueDomain& globaldom);

    /// HiGHS's extractCliques(mipsolver, transformRows): every row of
    /// `problem` that is a set packing or partitioning row over the domain's
    /// binaries (an integer column at [0, 1]; a fixed non-binary moves to the
    /// side) adds its clique with the row as origin, an equation's as an
    /// equation. With `transform_rows`, and while the table is not full, each
    /// other row's finite sides, as sum(a_j x_j) <= rhs over the columns'
    /// bounds with negative terms complemented, add the cliques of its
    /// binaries whose coefficients pairwise exceed the side. The variable
    /// bounds HiGHS derives there for the non-binary columns are left out.
    /// The rows' columns must be the table's.
    void extractCliques(CliqueDomain& globaldom, const LpProblem& problem,
                        bool transform_rows = true);

    /// Fix the other column of each substitution with one fixed column. The
    /// domain must be feasible.
    void fixSubstitutedCols(CliqueDomain& globaldom);

    /// The domain changes that fixing `col` to `val` implies.
    void addImplications(CliqueDomain& domain, Index col, Index val) const;

    [[nodiscard]] Index getNumImplications(Index col) const;
    [[nodiscard]] Index getNumImplications(Index col, bool val) const;

    /// HiGHS's runCliqueMerging(globaldomain): extend each clique from a
    /// row, or an equation, by the literals in a common clique with all of
    /// its literals, greedily in a shuffled order. An equation's extension
    /// literals are 0 (vertexInfeasible). A set packing clique is replaced
    /// by its extension: the extension's literals are recorded with the
    /// clique's origin row (getCliqueExtensions), the cliques it contains
    /// are removed with their rows recorded as deleted (getDeletedRows), and
    /// if a clique from another row already contains the extension, the
    /// clique's own row is recorded as deleted instead. Then each clique of
    /// origin -1 (from a row no longer tracked, see rebuild) is extended by
    /// the per-clique overload and added back with no origin. Stops once the
    /// table has grown by `num_model_nonzeros` entries (HiGHS's
    /// numModelNonzeros of the global domain), or before the next clique once
    /// `past_deadline` holds or, not in HiGHS, `max_extensions` literals are
    /// recorded (#985), which leaves the rest as they were.
    void runCliqueMerging(CliqueDomain& globaldomain, Index num_model_nonzeros,
                          const std::function<bool()>& past_deadline = {},
                          std::int64_t max_extensions = std::numeric_limits<std::int64_t>::max());

    /// HiGHS's runCliqueMerging(globaldomain, clique, equation): append to
    /// `clique` a greedy, shuffled set of the unfixed literals in a common
    /// clique with all of its literals. For an equation they are 0
    /// (vertexInfeasible); otherwise runCliqueSubsumption removes the
    /// table's cliques the result contains (empty if the table already has
    /// it) and the literals fixed to 0 leave it.
    void runCliqueMerging(CliqueDomain& globaldomain, std::vector<CliqueVar>& clique,
                          bool equation = false);

    /// HiGHS's separateCliques, up to its cuts (#903): cliques of the graph
    /// of common cliques whose literals' values in `sol` sum to more than
    /// 1.05, found by a Bron-Kerbosch search over the literals of `cols` (the
    /// integer columns) with a positive value, the heaviest first. Once one is
    /// found only cliques at least as heavy count, so the result holds the
    /// heaviest ones found, at most 100. Each is then extended by literals of
    /// value zero, greedily in a shuffled order. The search stops after 10000
    /// calls or `max_queries` common-clique lookups, or once `past_deadline`
    /// holds; `queries` takes the lookups it made. The table then drops the cliques the result
    /// contains and keeps the larger one instead.
    std::vector<std::vector<CliqueVar>> separateCliques(
        const CliqueDomain& globaldom, std::span<const Real> sol, const std::vector<Index>& cols,
        Real feastol, std::int64_t max_queries, std::int64_t& queries,
        const std::function<bool()>& past_deadline = {});

    /// The literals merging lifted into a row: (origin row, literal).
    [[nodiscard]] std::vector<std::pair<Index, CliqueVar>>& getCliqueExtensions() {
        return cliqueextensions_;
    }

    [[nodiscard]] Index numCliques() const {
        return static_cast<Index>(cliques_.size() - freeslots_.size());
    }
    [[nodiscard]] Index numCliques(CliqueVar v) const {
        return numcliquesvar_[static_cast<std::size_t>(v.index())];
    }
    [[nodiscard]] Index numCliques(Index col, bool val) const {
        return numCliques(CliqueVar{col, val ? 1 : 0});
    }

    /// The literal's lists as stored, its cliques of two last, each clique
    /// with the literal's position (see entry()), for tests.
    [[nodiscard]] std::vector<std::pair<Index, Index>> literalCliques(CliqueVar v) const;

    /// The clique slots, removed ones (start == -1) included, for tests.
    [[nodiscard]] Index numCliqueSlots() const { return static_cast<Index>(cliques_.size()); }
    /// The clique's literals, for tests and later parts.
    [[nodiscard]] const Clique& clique(Index cliqueid) const {
        return cliques_[static_cast<std::size_t>(cliqueid)];
    }
    [[nodiscard]] const CliqueVar& entry(Index pos) const {
        return cliqueentries_[static_cast<std::size_t>(pos)];
    }
    [[nodiscard]] bool colDeleted(Index col) const {
        return col_deleted_[static_cast<std::size_t>(col)] != 0;
    }

private:
    struct SizeTwoLinks {
        Index prev = -1;
        Index next = -1;
    };

    static std::uint64_t edgeKey(CliqueVar v1, CliqueVar v2);

    void addSizeTwoClique(Index cliqueid);
    void removeSizeTwoClique(Index cliqueid);
    void unlink(Index pos, Index cliqueid);
    void link(Index pos, Index cliqueid);
    [[nodiscard]] Index findCommonCliqueId(CliqueVar v1, CliqueVar v2) const;
    /// HiGHS's extractCliques overload for one side of one row, read as
    /// sum(vals[p] y_p) <= rhs with each y_p the literal (inds[p],
    /// complementation[p] == -1 ? 0 : 1) and every vals[p] positive.
    void extractRowCliques(CliqueDomain& globaldom, const LpProblem& problem,
                           const std::vector<Index>& inds, const std::vector<Real>& vals,
                           const std::vector<std::int8_t>& complementation, Real rhs,
                           std::vector<Index>& perm, std::vector<CliqueVar>& clique);
    void processInfeasibleVertices(CliqueDomain& globaldom);
    void propagateAndCleanup(CliqueDomain& globaldom);
    void recordSubstitution(Substitution substitution);
    void replaceLiteral(CliqueVar substituted_var, CliqueVar replacement_var);

    /// The positions i in q[0, n) of the literals in a common clique with v,
    /// ascending.
    void queryNeighbourhood(std::vector<Index>& neighbourhood_inds, CliqueVar v, const CliqueVar* q,
                            Index n) const;
    /// Stamp the literals in a common clique with v, and v itself, in
    /// neighbour_mark_. False, with none stamped, when v's cliques hold more
    /// than `max_marks` literals.
    bool markNeighbours(CliqueVar v, Index max_marks) const;
    /// Stamp v's cliques of three or more in clique_mark_. False, with none
    /// stamped, when there are more than `max_marks`.
    bool markCliques(CliqueVar v, Index max_marks) const;
    /// haveCommonClique(v, u), for a v whose cliques markCliques stamped last.
    [[nodiscard]] bool inMarkedClique(CliqueVar v, CliqueVar u) const;
    /// Keep in q[0, n) only the literals in a common clique with v, in
    /// order; returns how many.
    Index shrinkToNeighbourhood(std::vector<Index>& neighbourhood_inds, CliqueVar v, CliqueVar* q,
                                Index n) const;
    /// HiGHS's partitionNeighbourhood: move the literals of q[0, n) in a
    /// common clique with v to the front, in order; returns how many.
    Index partitionNeighbourhood(std::vector<Index>& neighbourhood_inds, CliqueVar v, CliqueVar* q,
                                 Index n) const;
    /// A literal's cliques, each with the literal's position in
    /// cliqueentries_, by ascending clique id in one array: probing and
    /// subsumption walk these lists far more often than they change (#901).
    class LiteralCliques {
    public:
        struct Entry {
            Index clique;
            Index pos;
        };

        /// False, changing nothing, if the clique is there already.
        bool insert(Index clique, Index pos);
        void erase(Index clique);
        /// Add `other`'s cliques; one that both hold keeps its position here.
        void merge(const LiteralCliques& other);
        [[nodiscard]] bool contains(Index clique) const;
        void clear() { entries_.clear(); }
        [[nodiscard]] bool empty() const { return entries_.empty(); }
        [[nodiscard]] std::size_t size() const { return entries_.size(); }
        [[nodiscard]] auto begin() const { return entries_.begin(); }
        [[nodiscard]] auto end() const { return entries_.end(); }

    private:
        std::vector<Entry> entries_;
    };

    struct BronKerboschData;
    /// HiGHS's bronKerboschRecurse: the literals data.p[0, p_len) extend the
    /// clique data.r, and so do x[0, x_len), whose cliques were tried before.
    void bronKerboschRecurse(BronKerboschData& data, Index p_len, const CliqueVar* x,
                             Index x_len) const;
    /// Count, per clique, the literals of `clique` it holds, into
    /// cliquehits_ and cliquehitinds_.
    void collectCliques(const std::vector<CliqueVar>& clique);
    /// HiGHS's cliqueSubsumption: `redundant` when a clique of the table
    /// holds all of `clique` (`dominating_origin` its row, if it has one);
    /// a clique all of whose active literals `clique` holds goes to
    /// `remove_clique`, unless it is an equation, whose other literals of
    /// `clique` are then infeasible.
    void cliqueSubsumption(const std::vector<CliqueVar>& clique, bool& redundant,
                           Index& dominating_origin,
                           const std::function<void(Index)>& remove_clique);
    /// HiGHS's runCliqueSubsumption: cliqueSubsumption of `clique`, without
    /// its deleted columns, removing the cliques it contains without
    /// recording their rows; returns how many it removed.
    Index runCliqueSubsumption(const CliqueDomain& globaldom, std::vector<CliqueVar>& clique);
    /// HiGHS's HighsRandom::integer: uniform in [0, sup).
    Index randomInteger(Index sup);
    /// HiGHS's HighsRandom::shuffle.
    void shuffle(CliqueVar* data, Index n);

    std::vector<CliqueVar> cliqueentries_;
    // Per literal (CliqueVar::index()): its cliques of more than two
    // literals, and its cliques of two.
    std::vector<LiteralCliques> inverted_;
    std::vector<LiteralCliques> inverted_two_;
    // One size-two clique per edge; all of them on the edge in a doubly
    // linked list by clique id (-1 ends it).
    std::unordered_map<std::uint64_t, Index> size_two_cliques_;
    std::vector<SizeTwoLinks> size_two_links_;

    std::set<std::pair<Index, Index>> freespaces_;
    std::vector<Index> freeslots_;
    std::vector<Clique> cliques_;
    std::vector<Index> numcliquesvar_;
    std::vector<CliqueVar> infeasvertexstack_;

    std::vector<Index> colsubstituted_;
    std::vector<Substitution> substitutions_;
    std::vector<Index> deletedrows_;
    std::vector<std::uint8_t> col_deleted_;

    // Clique entries, or else cliques, queryNeighbourhood marks rather than
    // look one literal up: a lookup is a few searches, a mark one write (#917).
    static constexpr Index kMarksPerLookup = 16;
    // Cliques of a literal inMarkedClique reads the marks of rather than
    // search them for one of the marked cliques.
    static constexpr std::size_t kReadsPerSearch = 16;
    // Per literal, the last markNeighbours call that stamped it.
    mutable std::vector<std::uint32_t> neighbour_mark_;
    mutable std::uint32_t neighbour_stamp_ = 0;
    // Per clique, the last markCliques call that stamped it: on ns1760995 a
    // literal's cliques hold too many literals to mark, and searching one
    // literal's cliques for another's took half of presolve (#878).
    mutable std::vector<std::uint32_t> clique_mark_;
    mutable std::uint32_t clique_stamp_ = 0;

    // Merging's scratch and its record of lifted entries.
    std::vector<std::uint8_t> iscandidate_;
    std::vector<Index> cliquehits_;
    std::vector<Index> cliquehitinds_;
    std::vector<std::pair<Index, CliqueVar>> cliqueextensions_;
    std::uint64_t randstate_ = 0;

    Index nfixings_ = 0;
    Index num_entries_ = 0;
    mutable std::int64_t num_neighbourhood_queries_ = 0;
    mutable std::int64_t num_implication_entries_ = 0;
    std::int64_t num_subsumption_hits_ = 0;
    Index max_entries_ = std::numeric_limits<Index>::max();
    bool in_presolve_probing_ = false;
};

}  // namespace mipx
