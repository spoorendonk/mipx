#pragma once

#include "mipx/core.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace mipx {

inline constexpr Real kDefaultCutMinViolation = 1e-5;

enum class CutFamily : Int {
    Unknown = 0,
    Gomory,
    Mir,
    Cover,
    ImpliedBound,
    Clique,
    ZeroHalf,
    Mixing,
    Cmir,
    StrongCg,
    LiftedCover,
    ModK,
    IntersectionCut,
    MultiRow,
    FlowCover,
    Aggregate,
    Path,
    Tableau,
    Count,
};

[[nodiscard]] const char* cutFamilyName(CutFamily family);

/// A single cut: sparse row with bounds (row_lower <= a^T x <= row_upper).
struct Cut {
    std::vector<Index> indices;
    std::vector<Real> values;
    Real lower = -std::numeric_limits<Real>::infinity();
    Real upper = std::numeric_limits<Real>::infinity();
    CutFamily family = CutFamily::Unknown;
    bool local = false;
    Real efficacy = 0.0;  // violation / ||a||
    Int age = 0;          // rounds since last active (binding)
    Int activity = 0;     // number of rounds where cut was active
    /// Finite when validity requires an incumbent cutoff at least this strong.
    /// Root cutoff feedback currently guides only unconditional separation.
    Real valid_cutoff = std::numeric_limits<Real>::infinity();

    [[nodiscard]] bool requiresCutoff() const {
        return valid_cutoff != std::numeric_limits<Real>::infinity();
    }
    [[nodiscard]] bool isUnconditionalGlobal() const { return !local && !requiresCutoff(); }
};

/// Unscaled violation of either bound at the given LP point.
[[nodiscard]] Real cutViolation(const Cut& cut, std::span<const Real> primals);

/// Screen a cut for numerical safety.
///
/// CutPool::addCut applies it to every cut it is offered, so no cut that fails
/// it can enter a pool, whichever separator built it. Callers may screen
/// earlier as well, to skip work on a doomed cut or to count rejections, but
/// the guarantee does not rest on them. A cut is rejected when it is empty, its index and
/// value arrays disagree in length, a bound is infinite in the direction that
/// bounds it (a lower of +inf or an upper of -inf), its indices are negative
/// or not strictly increasing, any coefficient is non-finite or no larger
/// than 1e-12 in magnitude, its squared norm falls outside [1e-12, 1e16], the
/// largest coefficient magnitude exceeds 1e6, or the largest/smallest
/// coefficient ratio exceeds 1e8.
///
/// Note the bound test does not reject a NaN bound: a one-sided cut carries
/// +/-kInf on its open side, and the predicate distinguishes those from a
/// bound infinite the wrong way by comparing against kInf, which NaN fails on
/// both sides. No current separator can produce one -- Gomory rejects a
/// non-finite rhs before the screen, and the manager families build bounds by
/// flooring finite values -- so this is a gap in the screen, not a live hole.
[[nodiscard]] bool isNumericallySafeCut(const Cut& cut);

/// Pool of cutting planes with efficacy ranking and parallelism filtering.
class CutPool {
public:
    CutPool() = default;

    /// Add a cut to the pool. Returns true if accepted: the cut passes
    /// isNumericallySafeCut, meets the minimum efficacy, and is not too
    /// parallel to a pooled cut of at least its efficacy.
    bool addCut(Cut cut);

    /// Age all cuts by one round. A cut near binding at either point stays active.
    void ageAll(std::span<const Real> primals, Real active_tol = 1e-4,
                std::span<const Real> guide = {});

    /// Remove cuts older than the given threshold.
    void purge(Int age_threshold = 10);
    /// Also preserve the next position in an inactive-cut scan.
    void purge(Int age_threshold, Index* next);

    /// Return indices of the top-k cuts by efficacy.
    /// An installed cut of the specified family does not take a candidate slot.
    [[nodiscard]] std::vector<Index> topByEfficacy(
        Index k, CutFamily skip_installed_family = CutFamily::Unknown) const;

    /// Rank uninstalled cuts by insertion efficacy, breaking ties by index.
    [[nodiscard]] std::vector<Index> uninstalledByEfficacy() const;

    /// Rank uninstalled cuts by their best efficacy across the given points.
    [[nodiscard]] std::vector<Index> violatedByEfficacy(std::span<const Real> primals,
                                                        Real min_violation,
                                                        std::span<const Real> guide = {}) const;

    /// Select cuts for the LP as HiGHS 1.16.1 does (HighsCutPool::separate):
    /// rank the violated uninstalled global cuts by violation over the norm and
    /// number of the coefficients off their least activity, keep those near the
    /// best score seen so far, and take greedily the ones nearly orthogonal to
    /// every cut taken. A violated cut's age is set to zero.
    [[nodiscard]] std::vector<Index> selectNearOrthogonal(std::span<const Real> primals,
                                                          std::span<const Real> col_lower,
                                                          std::span<const Real> col_upper);

    /// Record that these cuts are now rows of the LP.
    void markInstalled(std::span<const Index> indices);

    /// A cut's lasting name: purge() shifts indices, but not this.
    [[nodiscard]] std::uint64_t id(Index i) const { return cuts_[i].id; }

    /// This cut is no longer a row of the LP: it can be selected again, at age
    /// one. It returns to the pool if it has been purged since, so do not give
    /// back a cut that was invalidated.
    void takeBack(std::uint64_t id, const Cut& cut);

    /// Invalidate entries without shifting indices. purge() removes them.
    void invalidate(std::span<const Index> indices);

    /// Cycle through insertion order for propagation, excluding rows selected
    /// for this batch. next, if supplied, resumes the scan on the next call.
    /// The returned pointers remain valid until the pool is mutated.
    [[nodiscard]] std::vector<const Cut*> inactiveGlobalCuts(Int limit,
                                                             std::span<const Index> selected = {},
                                                             Index* next = nullptr) const;

    /// Whether a pooled cut has the columns of `cut`, a'x <= b with Euclidean
    /// norm `norm`, and bounds a side whose <= form is parallel to it
    /// (HighsCutPool::isDuplicate). The efficacies don't matter, unlike in
    /// addCut. Adds the ticks spent to `work`.
    [[nodiscard]] bool hasParallelSide(const Cut& cut, Real norm, std::uint64_t& work) const;

    /// Ticks (work_units.h) addCut has spent comparing cuts with the pooled
    /// ones. A long cut against a full pool is most of a separator's time.
    [[nodiscard]] std::uint64_t scanWork() const { return scan_work_; }

    /// Number of cuts in the pool.
    [[nodiscard]] Index size() const { return static_cast<Index>(cuts_.size()); }

    /// Access a cut by index.
    [[nodiscard]] const Cut& operator[](Index i) const { return cuts_[i].cut; }

    /// Clear all cuts.
    void clear() {
        cuts_.clear();
        rebuildIndex();
    }

    /// Set the parallelism threshold (cosine similarity). Default 0.9.
    void setParallelismThreshold(Real t) { parallelism_threshold_ = t; }

    /// Reject only duplicates, in place of the parallelism threshold: a cut
    /// whose columns are exactly a pooled cut's, whose cosine similarity to it
    /// is at least 1 - 1e-6 and which bounds no side that one leaves free, with
    /// no better efficacy. They are found by a hash of the columns, so the pool
    /// can grow large (#884).
    void rejectDuplicatesOnly() {
        duplicates_only_ = true;
        rebuildIndex();
    }

    /// Set the minimum efficacy for a cut to be accepted.
    void setMinEfficacy(Real e) { min_efficacy_ = e; }

    /// Compute the cosine similarity between two sparse vectors with sorted
    /// indices, by a merge. addCut compares one cut with many, so it scans
    /// them against a dense copy of the cut instead (#854).
    [[nodiscard]] static Real cosineSimilarity(std::span<const Index> ind_a,
                                               std::span<const Real> val_a,
                                               std::span<const Index> ind_b,
                                               std::span<const Real> val_b);

private:
    struct Entry {
        Cut cut;
        bool installed = false;
        bool invalidated = false;
        std::uint64_t id = 0;
        Real norm = 0.0;  // of cut.values, which never change in the pool
    };

    /// Add cuts_[entry] to by_support_, when that is in use.
    void indexEntry(Index entry);
    /// Build by_support_ again, as cuts_' positions have changed.
    void rebuildIndex();

    /// Whether a pooled cut of at least this cut's efficacy is too parallel to
    /// it. The cut must be numerically safe; norm is its Euclidean norm.
    [[nodiscard]] bool tooParallel(const Cut& cut, Real norm);
    /// The same for rejectDuplicatesOnly().
    [[nodiscard]] bool isDuplicate(const Cut& cut, Real norm);

    std::vector<Entry> cuts_;
    // cuts_ by a hash of their columns, filled only for rejectDuplicatesOnly().
    std::unordered_multimap<std::uint64_t, Index> by_support_;
    bool duplicates_only_ = false;
    std::uint64_t next_id_ = 0;
    std::uint64_t scan_work_ = 0;
    // selectNearOrthogonal's score limit, adapted at each call.
    Real best_score_ = 0.0;
    Real min_score_factor_ = 0.9;
    Real parallelism_threshold_ = 0.9;
    Real min_efficacy_ = 1e-5;
};

}  // namespace mipx
