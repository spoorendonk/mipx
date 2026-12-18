#include "mipx/cut_pool.h"

#include "cut_candidates.h"
#include "mipx/lp_problem.h"  // kInf

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace mipx {

const char* cutFamilyName(CutFamily family) {
    switch (family) {
        case CutFamily::Gomory:
            return "gomory";
        case CutFamily::Mir:
            return "mir";
        case CutFamily::Cover:
            return "cover";
        case CutFamily::ImpliedBound:
            return "implbd";
        case CutFamily::Clique:
            return "clique";
        case CutFamily::ZeroHalf:
            return "zerohalf";
        case CutFamily::Mixing:
            return "mixing";
        case CutFamily::Cmir:
            return "cmir";
        case CutFamily::StrongCg:
            return "strongcg";
        case CutFamily::LiftedCover:
            return "liftcov";
        case CutFamily::ModK:
            return "modk";
        case CutFamily::IntersectionCut:
            return "intersect";
        case CutFamily::MultiRow:
            return "multirow";
        case CutFamily::FlowCover:
            return "flowcover";
        case CutFamily::Aggregate:
            return "aggregate";
        case CutFamily::Path:
            return "path";
        case CutFamily::Tableau:
            return "tableau";
        case CutFamily::Unknown:
        case CutFamily::Count:
        default:
            return "unknown";
    }
}

namespace {

bool hasFiniteBounds(const Cut& cut) {
    if (!std::isfinite(cut.lower) && cut.lower > -kInf) {
        return false;
    }
    if (!std::isfinite(cut.upper) && cut.upper < kInf) {
        return false;
    }
    return true;
}

Real cutLhs(const Cut& cut, std::span<const Real> primals) {
    Real lhs = 0.0;
    for (std::size_t k = 0; k < cut.indices.size(); ++k) {
        const Index j = cut.indices[k];
        if (j >= 0 && j < static_cast<Index>(primals.size())) {
            lhs += cut.values[k] * primals[j];
        }
    }
    return lhs;
}

Real euclideanNorm(std::span<const Real> values) {
    Real norm_sq = 0.0;
    for (const Real v : values) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

}  // namespace

Real cutViolation(const Cut& cut, std::span<const Real> primals) {
    const Real lhs = cutLhs(cut, primals);
    Real violation = 0.0;
    if (cut.lower > -kInf) {
        violation = std::max(violation, cut.lower - lhs);
    }
    if (cut.upper < kInf) {
        violation = std::max(violation, lhs - cut.upper);
    }
    return violation;
}

bool isNumericallySafeCut(const Cut& cut) {
    if (cut.indices.empty()) {
        return false;
    }
    if (cut.indices.size() != cut.values.size()) {
        return false;
    }
    if (!hasFiniteBounds(cut)) {
        return false;
    }

    Real norm_sq = 0.0;
    Real max_abs = 0.0;
    Real min_abs = std::numeric_limits<Real>::infinity();
    Index prev = -1;

    for (Index k = 0; k < static_cast<Index>(cut.indices.size()); ++k) {
        const Index idx = cut.indices[k];
        const Real val = cut.values[k];
        if (idx < 0 || idx <= prev) {
            return false;
        }
        if (!std::isfinite(val)) {
            return false;
        }
        const Real abs_v = std::abs(val);
        if (abs_v <= 1e-12) {
            return false;
        }
        norm_sq += val * val;
        max_abs = std::max(max_abs, abs_v);
        min_abs = std::min(min_abs, abs_v);
        prev = idx;
    }

    if (norm_sq < 1e-12 || norm_sq > 1e16) {
        return false;
    }
    if (max_abs > 1e6) {
        return false;
    }
    if (min_abs < std::numeric_limits<Real>::infinity() && max_abs / min_abs > 1e8) {
        return false;
    }
    return true;
}

Real CutPool::cosineSimilarity(std::span<const Index> ind_a, std::span<const Real> val_a,
                               std::span<const Index> ind_b, std::span<const Real> val_b) {
    // Compute dot product and norms using merge of two sorted sparse vectors.
    Real dot = 0.0;
    Real norm_a = 0.0;
    Real norm_b = 0.0;

    for (auto v : val_a) {
        norm_a += v * v;
    }
    for (auto v : val_b) {
        norm_b += v * v;
    }

    if (norm_a < 1e-30 || norm_b < 1e-30) {
        return 0.0;
    }

    Index ia = 0, ib = 0;
    Index na = static_cast<Index>(ind_a.size());
    Index nb = static_cast<Index>(ind_b.size());

    while (ia < na && ib < nb) {
        if (ind_a[ia] == ind_b[ib]) {
            dot += val_a[ia] * val_b[ib];
            ++ia;
            ++ib;
        } else if (ind_a[ia] < ind_b[ib]) {
            ++ia;
        } else {
            ++ib;
        }
    }

    return std::abs(dot) / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

// Ticks per entry of the two cuts compared. Calibrated on cosineSimilarity's
// merge and kept for the cheaper dense scan (#854): work units drive other
// decisions, so a new charge would change the search.
static constexpr std::uint64_t kScanTicks = 3;

// HighsCutPool::isDuplicate's: cuts on the same columns are parallel from here.
static constexpr Real kMinCosine = 1.0 - 1e-6;

static std::uint64_t supportHash(std::span<const Index> indices) {
    std::uint64_t hash = indices.size();
    for (const Index j : indices) {
        hash = splitMixHash(hash ^ static_cast<std::uint64_t>(j));
    }
    return hash;
}

void CutPool::indexEntry(Index entry) {
    if (duplicates_only_) {
        by_support_.emplace(supportHash(cuts_[entry].cut.indices), entry);
    }
}

void CutPool::rebuildIndex() {
    by_support_.clear();
    for (Index i = 0; i < size(); ++i) {
        indexEntry(i);
    }
}

bool CutPool::tooParallel(const Cut& cut, Real norm) {
    // The cut as a dense vector, all zero between calls. Per thread, not per
    // pool: separators build short-lived pools.
    static thread_local std::vector<Real> dense;
    const auto cover = [](const Cut& c) {
        const auto width = static_cast<std::size_t>(c.indices.back()) + 1;
        if (dense.size() < width) {
            dense.resize(width, 0.0);
        }
    };
    cover(cut);
    for (std::size_t k = 0; k < cut.indices.size(); ++k) {
        dense[cut.indices[k]] = cut.values[k];
    }

    bool rejected = false;
    for (const auto& entry : cuts_) {
        const Cut& existing = entry.cut;
        if (entry.invalidated || existing.valid_cutoff != cut.valid_cutoff) {
            continue;
        }
        scan_work_ += kScanTicks * (cut.indices.size() + existing.indices.size());
        cover(existing);
        Real dot = 0.0;
        for (std::size_t k = 0; k < existing.indices.size(); ++k) {
            dot += dense[existing.indices[k]] * existing.values[k];
        }
        // Too parallel — only keep if strictly better efficacy.
        if (std::abs(dot) / (norm * entry.norm) > parallelism_threshold_ &&
            cut.efficacy <= existing.efficacy) {
            rejected = true;
            break;
        }
    }

    for (const Index j : cut.indices) {
        dense[j] = 0.0;
    }
    return rejected;
}

bool CutPool::isDuplicate(const Cut& cut, Real norm) {
    const std::size_t size = cut.indices.size();
    scan_work_ += kScanTicks * size;
    const auto [first, last] = by_support_.equal_range(supportHash(cut.indices));
    return std::any_of(first, last, [&](const auto& item) {
        const Entry& entry = cuts_[item.second];
        if (entry.invalidated || entry.cut.valid_cutoff != cut.valid_cutoff ||
            cut.efficacy > entry.cut.efficacy || entry.cut.indices != cut.indices) {
            return false;
        }
        scan_work_ += kScanTicks * size;
        const Real dot =
            std::inner_product(cut.values.begin(), cut.values.end(), entry.cut.values.begin(), 0.0);
        if (std::abs(dot) / (norm * entry.norm) < kMinCosine) {
            return false;
        }
        // The pooled cut must bound every side this one does: a'x <= b is no
        // duplicate of a'x >= c, but it is of -a'x >= -b.
        const bool has_upper = (dot > 0.0 ? entry.cut.upper : -entry.cut.lower) < kInf;
        const bool has_lower = (dot > 0.0 ? entry.cut.lower : -entry.cut.upper) > -kInf;
        return (has_upper || cut.upper == kInf) && (has_lower || cut.lower == -kInf);
    });
}

bool CutPool::hasParallelSide(const Cut& cut, Real norm, std::uint64_t& work) const {
    const std::size_t size = cut.indices.size();
    const auto matches = [&](const Entry& entry) {
        if (entry.cut.indices.size() != size) {
            return false;
        }
        work += kScanTicks * size;
        if (entry.cut.indices != cut.indices) {
            return false;
        }
        const Real cosine = std::inner_product(cut.values.begin(), cut.values.end(),
                                               entry.cut.values.begin(), 0.0) /
                            (norm * entry.norm);
        return (cosine >= kMinCosine && entry.cut.upper != kInf) ||
               (-cosine >= kMinCosine && entry.cut.lower != -kInf);
    };
    if (!duplicates_only_) {
        return std::ranges::any_of(cuts_, matches);
    }
    work += kScanTicks * size;
    const auto [first, last] = by_support_.equal_range(supportHash(cut.indices));
    return std::any_of(first, last, [&](const auto& item) { return matches(cuts_[item.second]); });
}

bool CutPool::addCut(Cut cut) {
    // The pool screens every cut itself, so no path into it can bypass
    // isNumericallySafeCut (issue #212).
    if (!isNumericallySafeCut(cut)) {
        return false;
    }

    // Check minimum efficacy.
    if (cut.efficacy < min_efficacy_) {
        return false;
    }

    const Real norm = euclideanNorm(cut.values);
    if (duplicates_only_ ? isDuplicate(cut, norm) : tooParallel(cut, norm)) {
        return false;
    }

    cuts_.push_back({.cut = std::move(cut), .id = next_id_++, .norm = norm});
    indexEntry(size() - 1);
    return true;
}

void CutPool::ageAll(std::span<const Real> primals, Real active_tol, std::span<const Real> guide) {
    for (auto& entry : cuts_) {
        if (entry.invalidated) {
            continue;
        }
        auto& cut = entry.cut;
        auto nearBinding = [&](std::span<const Real> point) {
            const Real activity = cutLhs(cut, point);
            return (cut.upper < kInf && std::abs(activity - cut.upper) <= active_tol) ||
                   (cut.lower > -kInf && std::abs(activity - cut.lower) <= active_tol);
        };
        if (nearBinding(primals) || (!guide.empty() && nearBinding(guide))) {
            cut.age = 0;
        } else {
            ++cut.age;
        }
    }
}

void CutPool::purge(Int age_threshold) {
    purge(age_threshold, nullptr);
}

void CutPool::purge(Int age_threshold, Index* next) {
    const auto expired = [age_threshold](const Entry& entry) {
        return entry.invalidated || entry.cut.age > age_threshold;
    };
    if (next != nullptr) {
        const Index before = std::clamp(*next, Index{0}, size());
        *next = before -
                static_cast<Index>(std::count_if(cuts_.begin(), cuts_.begin() + before, expired));
    }
    if (std::erase_if(cuts_, expired) > 0) {
        rebuildIndex();
    }
}

std::vector<Index> CutPool::topByEfficacy(Index k, CutFamily skip_installed_family) const {
    std::vector<Index> indices;
    indices.reserve(cuts_.size());
    for (Index i = 0; i < size(); ++i) {
        const auto& [cut, installed, invalidated, id, norm] = cuts_[i];
        if (!invalidated && !cut.requiresCutoff() &&
            (!installed || skip_installed_family == CutFamily::Unknown ||
             cut.family != skip_installed_family)) {
            indices.push_back(i);
        }
    }

    // Partial sort to get top-k.
    const Index n = std::clamp(k, Index{0}, static_cast<Index>(indices.size()));
    std::partial_sort(
        indices.begin(), indices.begin() + n, indices.end(),
        [this](Index a, Index b) { return cuts_[a].cut.efficacy > cuts_[b].cut.efficacy; });

    indices.resize(static_cast<std::size_t>(n));
    return indices;
}

std::vector<Index> CutPool::uninstalledByEfficacy() const {
    std::vector<Index> indices;
    for (Index i = 0; i < size(); ++i) {
        const auto& [cut, installed, invalidated, id, norm] = cuts_[i];
        if (!installed && !invalidated && cut.isUnconditionalGlobal() &&
            std::isfinite(cut.efficacy)) {
            indices.push_back(i);
        }
    }
    std::ranges::sort(indices, [this](Index a, Index b) {
        const Real a_efficacy = cuts_[a].cut.efficacy;
        const Real b_efficacy = cuts_[b].cut.efficacy;
        return a_efficacy == b_efficacy ? a < b : a_efficacy > b_efficacy;
    });
    return indices;
}

std::vector<Index> CutPool::violatedByEfficacy(std::span<const Real> primals, Real min_violation,
                                               std::span<const Real> guide) const {
    std::vector<std::pair<Index, Real>> ranked;
    for (Index i = 0; i < size(); ++i) {
        const auto& [cut, installed, invalidated, id, norm] = cuts_[i];
        if (installed || invalidated || cut.requiresCutoff()) {
            continue;
        }
        const Real violation = guide.empty()
                                   ? cutViolation(cut, primals)
                                   : std::max(cutViolation(cut, primals), cutViolation(cut, guide));
        if (violation < min_violation) {
            continue;
        }
        const Real norm_sq =
            std::inner_product(cut.values.begin(), cut.values.end(), cut.values.begin(), 0.0);
        const Real efficacy = violation / std::sqrt(norm_sq);
        if (std::isfinite(efficacy) && efficacy >= min_efficacy_) {
            ranked.emplace_back(i, efficacy);
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });
    std::vector<Index> indices;
    indices.reserve(ranked.size());
    for (const auto& [index, efficacy] : ranked) {
        indices.push_back(index);
    }
    return indices;
}

std::vector<Index> CutPool::selectNearOrthogonal(std::span<const Real> primals,
                                                 std::span<const Real> col_lower,
                                                 std::span<const Real> col_upper) {
    constexpr Real kFeasTol = 1e-6;
    constexpr Real kMaxParallelism = 0.1;

    struct Candidate {
        Real score = 0.0;
        Index entry = 0;
        Real sign = 1.0;  // -1 for a cut violated at its lower side
    };
    std::vector<Candidate> ranked;
    for (Index i = 0; i < size(); ++i) {
        Entry& entry = cuts_[i];
        Cut& cut = entry.cut;
        if (entry.installed || entry.invalidated || !cut.isUnconditionalGlobal()) {
            continue;
        }
        scan_work_ += kScanTicks * cut.indices.size();
        const Real violation = cutViolation(cut, primals);
        if (violation <= kFeasTol) {
            continue;
        }
        cut.age = 0;
        // Coefficients at their least activity don't count: they would rank a
        // lifted cut behind the weaker cut without them.
        const Real sign = cut.upper < kInf && cutLhs(cut, primals) > cut.upper ? 1.0 : -1.0;
        Real norm_sq = 0.0;
        Int active = 0;
        for (std::size_t k = 0; k < cut.indices.size(); ++k) {
            const Index j = cut.indices[k];
            if (sign * cut.values[k] > 0.0 ? primals[j] > col_lower[j] + kFeasTol
                                           : primals[j] < col_upper[j] - kFeasTol) {
                norm_sq += cut.values[k] * cut.values[k];
                ++active;
            }
        }
        if (active > 0) {
            ranked.push_back({violation / (active * std::sqrt(norm_sq)), i, sign});
        }
    }
    if (ranked.empty()) {
        return {};
    }
    std::ranges::sort(ranked, [](const Candidate& a, const Candidate& b) {
        return a.score != b.score ? a.score > b.score : a.entry < b.entry;
    });

    best_score_ = std::max(best_score_, ranked.front().score);
    const Real min_score = min_score_factor_ * best_score_;
    auto kept = static_cast<std::size_t>(std::ranges::count_if(
        ranked, [min_score](const Candidate& c) { return c.score >= min_score; }));
    if (kept <= ranked.size() / 20) {
        kept = std::max<std::size_t>(ranked.size() / 2, 1);
        min_score_factor_ = ranked[kept - 1].score / best_score_;
    } else if (kept == ranked.size()) {
        min_score_factor_ = ranked.back().score / best_score_;
    }
    ranked.resize(kept);

    // Each candidate as a dense vector, against the cuts taken so far.
    std::vector<Real> dense(primals.size(), 0.0);
    std::vector<Candidate> taken;
    for (const Candidate& c : ranked) {
        const Entry& entry = cuts_[c.entry];
        for (std::size_t k = 0; k < entry.cut.indices.size(); ++k) {
            dense[entry.cut.indices[k]] = entry.cut.values[k];
        }
        scan_work_ += kScanTicks * entry.cut.indices.size();
        const bool parallel = std::ranges::any_of(taken, [&](const Candidate& t) {
            const Entry& other = cuts_[t.entry];
            scan_work_ += kScanTicks * other.cut.indices.size();
            Real dot = 0.0;
            for (std::size_t k = 0; k < other.cut.indices.size(); ++k) {
                dot += dense[other.cut.indices[k]] * other.cut.values[k];
            }
            return c.sign * t.sign * dot > kMaxParallelism * entry.norm * other.norm;
        });
        for (const Index j : entry.cut.indices) {
            dense[j] = 0.0;
        }
        if (!parallel) {
            taken.push_back(c);
        }
    }

    std::vector<Index> selected;
    selected.reserve(taken.size());
    for (const Candidate& c : taken) {
        selected.push_back(c.entry);
    }
    return selected;
}

void CutPool::markInstalled(std::span<const Index> indices) {
    for (const Index index : indices) {
        cuts_[index].installed = true;
    }
}

void CutPool::takeBack(std::uint64_t id, const Cut& cut) {
    auto entry = std::ranges::find(cuts_, id, &Entry::id);
    if (entry == cuts_.end()) {
        entry =
            cuts_.insert(cuts_.end(), {.cut = cut, .id = id, .norm = euclideanNorm(cut.values)});
        indexEntry(size() - 1);
    }
    entry->installed = false;
    entry->cut.age = 1;
}

void CutPool::invalidate(std::span<const Index> indices) {
    for (const Index index : indices) {
        cuts_[index].invalidated = true;
    }
}

std::vector<const Cut*> CutPool::inactiveGlobalCuts(Int limit, std::span<const Index> selected,
                                                    Index* next) const {
    std::vector<const Cut*> candidates;
    const Index count = size();
    Index i = next != nullptr && *next >= 0 && *next < count ? *next : 0;
    for (Index scanned = 0; scanned < count && static_cast<Int>(candidates.size()) < limit;
         ++scanned) {
        const auto& [cut, installed, invalidated, id, norm] = cuts_[i];
        if (!installed && !invalidated && cut.isUnconditionalGlobal() &&
            std::ranges::find(selected, i) == selected.end()) {
            candidates.push_back(&cut);
        }
        i = i + 1 == count ? 0 : i + 1;
    }
    if (next != nullptr) {
        *next = i;
    }
    return candidates;
}

}  // namespace mipx
