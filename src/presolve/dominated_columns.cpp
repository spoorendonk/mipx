// Translated from HiGHS 1.16.1; see dominated_columns.h.

#include "dominated_columns.h"

#include "cdouble.h"
#include "mipx/lp_problem.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>

namespace mipx {

namespace {

using cdouble_detail::CDouble;

/// A side or bound this large counts as infinite, as in presolve.cpp.
constexpr Real kHugeBound = 1e20;
/// A bound the rows imply on an integer column may miss a whole number by
/// this much and still stand for it.
constexpr Real kIntegerSlack = 1e-6;

bool finite(Real v) {
    return std::abs(v) < kHugeBound;
}

bool isWhole(Real v) {
    return std::floor(v) == v;
}

/// The least or greatest activity of a row: the sum of its finite terms and
/// the number of infinite ones.
struct Activity {
    CDouble sum;
    Index infinite = 0;

    void add(Real a, Real bound, int times) {
        if (finite(bound)) {
            // The product as a pair, so that taking it out again leaves nothing.
            CDouble term(bound);
            term *= a;
            if (times > 0) {
                sum += term;
            } else {
                sum -= term;
            }
        } else {
            infinite += times;
        }
    }
};

/// A row's or a column's nonzeros as (index, value) pairs.
struct Terms {
    SparseVectorView view;

    struct Iterator {
        const Index* index;
        const Real* value;

        std::pair<Index, Real> operator*() const { return {*index, *value}; }
        Iterator& operator++() {
            ++index;
            ++value;
            return *this;
        }
        bool operator!=(const Iterator& other) const { return index != other.index; }
    };
    [[nodiscard]] Iterator begin() const { return {view.indices.data(), view.values.data()}; }
    [[nodiscard]] Iterator end() const {
        return {view.indices.data() + view.indices.size(), nullptr};
    }
};

/// A column read upwards (sign 1: x) or downwards (sign -1: -x).
struct Literal {
    Index col;
    int sign;

    Literal operator-() const { return {col, -sign}; }
};

class DominatedColumnSearch {
public:
    DominatedColumnSearch(const LpProblem& view, std::span<const Real> cost,
                          std::int64_t work_limit, const Deadline& deadline)
        : view_(view), cost_(cost), work_limit_(work_limit), poll_(deadline, kPollStride) {
        loadActivities();
        loadSignatures();
    }

    DominatedColumns run() {
        std::vector<Entry> entries = collectEntries();
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
            return std::tie(a.rows.first, a.rows.second, a.literal.col, a.literal.sign) <
                   std::tie(b.rows.first, b.rows.second, b.literal.col, b.literal.sign);
        });
        for (std::size_t start = 0; start < entries.size() && !stopped();) {
            std::size_t end = start + 1;
            while (end < entries.size() && entries[end].rows.first == entries[start].rows.first &&
                   entries[end].rows.second == entries[start].rows.second) {
                ++end;
            }
            // The columns of a group share both rows, and so their candidates.
            // A column alone checks the second row after the cheaper
            // signature test instead.
            collectCandidates(entries[start].rows, end - start > 1);
            for (std::size_t i = start; i < end && !stopped(); ++i) {
                if (!fixedCol(entries[i].literal.col)) {
                    searchDominatedBy(entries[i].literal, entries[i].rows);
                }
            }
            start = end;
        }
        return std::move(out_);
    }

private:
    static constexpr long long kPollStride = 1 << 16;

    /// The two shortest rows a column needs its dominated columns to be in,
    /// -1 if there is none.
    struct RequiredRows {
        Index first = -1;
        Index second = -1;
    };
    struct Entry {
        RequiredRows rows;
        Literal literal;
    };
    /// The rows, hashed to 64 bits, where a column has a positive or a
    /// negative coefficient once the row is written as <=. A row with two
    /// finite sides is in both.
    struct Signature {
        std::uint64_t positive = 0;
        std::uint64_t negative = 0;
    };

    [[nodiscard]] bool hasUpper(Index row) const { return finite(view_.row_upper[row]); }
    [[nodiscard]] bool hasLower(Index row) const { return finite(view_.row_lower[row]); }
    [[nodiscard]] bool integral(Index col) const {
        return view_.col_type[col] != VarType::Continuous;
    }
    [[nodiscard]] bool fixedCol(Index col) const { return !(lower_[col] < upper_[col]); }
    /// The bound the literal reaches as it rises, and as it falls, as a value
    /// of the column.
    [[nodiscard]] Real top(Literal x) const { return x.sign > 0 ? upper_[x.col] : lower_[x.col]; }
    [[nodiscard]] Real bottom(Literal x) const {
        return x.sign > 0 ? lower_[x.col] : upper_[x.col];
    }

    void loadActivities() {
        lower_ = view_.col_lower;
        upper_ = view_.col_upper;
        least_.resize(static_cast<std::size_t>(view_.num_rows));
        greatest_.resize(static_cast<std::size_t>(view_.num_rows));
        row_length_.assign(static_cast<std::size_t>(view_.num_rows), 0);
        for (Index i = 0; i < view_.num_rows; ++i) {
            for (const auto [j, a] : Terms{view_.matrix.row(i)}) {
                least_[i].add(a, a > 0.0 ? lower_[j] : upper_[j], 1);
                greatest_[i].add(a, a > 0.0 ? upper_[j] : lower_[j], 1);
                row_length_[i] += fixedCol(j) ? 0 : 1;
            }
        }
    }

    void loadSignatures() {
        signatures_.resize(static_cast<std::size_t>(view_.num_cols));
        for (Index i = 0; i < view_.num_rows; ++i) {
            // Fibonacci hashing: the product's top six bits.
            const std::uint64_t bit =
                std::uint64_t{1} << ((static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL) >> 58);
            for (const auto [j, a] : Terms{view_.matrix.row(i)}) {
                if (a > 0.0 ? hasUpper(i) : hasLower(i)) {
                    signatures_[j].positive |= bit;
                }
                if (a > 0.0 ? hasLower(i) : hasUpper(i)) {
                    signatures_[j].negative |= bit;
                }
            }
        }
    }

    [[nodiscard]] Signature signature(Literal x) const {
        Signature s = signatures_[x.col];
        if (x.sign < 0) {
            std::swap(s.positive, s.negative);
        }
        return s;
    }

    /// Every literal with a positive coefficient in some row, with its
    /// required rows. The others need no search: what they dominate is found
    /// from the other column of the pair, read the other way.
    [[nodiscard]] std::vector<Entry> collectEntries() const {
        std::vector<Entry> entries;
        for (Index j = 0; j < view_.num_cols; ++j) {
            if (fixedCol(j)) {
                continue;
            }
            for (const int sign : {-1, 1}) {
                RequiredRows rows;
                bool has_positive = false;
                for (const auto [i, a] : Terms{view_.matrix.col(j)}) {
                    if (!hasUpper(i) && !hasLower(i)) {
                        continue;
                    }
                    const bool positive = sign * (hasUpper(i) ? a : -a) > 0.0;
                    has_positive = has_positive || positive;
                    if (!positive && !(hasUpper(i) && hasLower(i))) {
                        continue;
                    }
                    if (shorter(i, rows.first)) {
                        rows.second = rows.first;
                        rows.first = i;
                    } else if (shorter(i, rows.second)) {
                        rows.second = i;
                    }
                }
                if (has_positive) {
                    entries.push_back({rows, {j, sign}});
                }
            }
        }
        return entries;
    }

    [[nodiscard]] bool shorter(Index row, Index than) const {
        return than == -1 || std::tie(row_length_[row], row) < std::tie(row_length_[than], than);
    }

    /// The column's coefficient in `row`, 0 if it is not there.
    [[nodiscard]] Real coefficient(Index row, Index col) {
        ++out_.work;
        const SparseVectorView entries = view_.matrix.col(col);
        const auto at = std::lower_bound(entries.indices.begin(), entries.indices.end(), row);
        return at != entries.indices.end() && *at == row
                   ? entries.values[static_cast<std::size_t>(at - entries.indices.begin())]
                   : 0.0;
    }

    void collectCandidates(const RequiredRows& rows, bool filter) {
        candidates_.clear();
        for (const auto [k, a] : Terms{view_.matrix.row(rows.first)}) {
            ++out_.work;
            if (fixedCol(k) ||
                (filter && rows.second != -1 && coefficient(rows.second, k) == 0.0)) {
                continue;
            }
            candidates_.emplace_back(k, a);
        }
    }

    /// Whether the coefficients of the dominating and of the dominated
    /// literal allow the domination in `row`.
    [[nodiscard]] bool allows(Index row, Real dominating, Real dominated) const {
        return !(hasUpper(row) && dominating > dominated) &&
               !(hasLower(row) && dominating < dominated);
    }

    /// Whether x dominates y in the objective and in every row.
    [[nodiscard]] bool dominates(Literal x, Literal y) {
        if (x.sign * cost_[x.col] > y.sign * cost_[y.col]) {
            return false;
        }
        const SparseVectorView xs = view_.matrix.col(x.col);
        const SparseVectorView ys = view_.matrix.col(y.col);
        std::size_t p = 0;
        std::size_t q = 0;
        while (p < xs.indices.size() || q < ys.indices.size()) {
            ++out_.work;
            const bool from_x =
                q == ys.indices.size() || (p < xs.indices.size() && xs.indices[p] <= ys.indices[q]);
            const bool from_y =
                p == xs.indices.size() || (q < ys.indices.size() && ys.indices[q] <= xs.indices[p]);
            const Index row = from_x ? xs.indices[p] : ys.indices[q];
            if (!allows(row, from_x ? x.sign * xs.values[p] : 0.0,
                        from_y ? y.sign * ys.values[q] : 0.0)) {
                return false;
            }
            p += from_x ? 1 : 0;
            q += from_y ? 1 : 0;
        }
        return true;
    }

    /// The activity of the other columns that limits the literal x, whose
    /// column has the coefficient a, in `row`, or nothing if it is infinite:
    /// their least if x rises with the row, else their greatest. `other`, if
    /// it is in the row, counts at its top.
    [[nodiscard]] std::optional<CDouble> restWithout(Index row, Literal x, Real a,
                                                     Literal other = {-1, 1},
                                                     Real other_a = 0.0) const {
        const bool least = x.sign * a > 0.0;
        const auto bound = [&](Index col, Real coef) {
            return (coef > 0.0) == least ? lower_[col] : upper_[col];
        };
        Activity rest = least ? least_[row] : greatest_[row];
        rest.add(a, bound(x.col, a), -1);
        if (other_a != 0.0) {
            rest.add(other_a, bound(other.col, other_a), -1);
            rest.add(other_a, top(other), 1);
        }
        return rest.infinite == 0 ? std::optional(rest.sum) : std::nullopt;
    }

    /// Whether the rows and the other columns' bounds alone keep the literal
    /// from passing its top. Once they do, they do for good, as the bounds
    /// only tighten; a "no" holds until the next column is fixed.
    [[nodiscard]] bool topImplied(Literal x) {
        std::int64_t& known = implied_[2 * static_cast<std::size_t>(x.col) + (x.sign > 0 ? 1 : 0)];
        const auto fixings = static_cast<std::int64_t>(out_.fixed.size());
        if (known == kImplied || known == fixings) {
            return known == kImplied;
        }
        const bool implied = !finite(top(x)) || rowsImplyTop(x);
        known = implied ? kImplied : fixings;
        return implied;
    }

    [[nodiscard]] bool rowsImplyTop(Literal x) {
        for (const auto [i, a] : Terms{view_.matrix.col(x.col)}) {
            ++out_.work;
            if (const std::optional<CDouble> rest = restWithout(i, x, a);
                rest && rowCaps(i, x, a, *rest, top(x))) {
                return true;
            }
        }
        return false;
    }

    /// Whether `row` keeps the literal from passing `value`, a value of its
    /// column, while the other columns add up to `rest` (see restWithout).
    [[nodiscard]] bool rowCaps(Index row, Literal x, Real a, const CDouble& rest,
                               Real value) const {
        const Real coef = x.sign * a;
        // coef * literal <= upper - rest, or >= lower - rest: the side that
        // bounds the literal from above.
        if (!(coef > 0.0 ? hasUpper(row) : hasLower(row))) {
            return false;
        }
        const Real side = coef > 0.0 ? view_.row_upper[row] : view_.row_lower[row];
        const auto most = static_cast<Real>((side - rest) / CDouble(coef));
        return (integral(x.col) ? std::floor(most + kIntegerSlack) : most) <= x.sign * value;
    }

    /// Whether some optimum with `other` at its top has x at its bottom, if
    /// there is an optimum with `other` at its top: because a row then forces
    /// x there, or because x can fall there at no cost and every row is met
    /// whatever the remaining columns do.
    [[nodiscard]] bool fallsWith(Literal x, Literal other) {
        const SparseVectorView others = view_.matrix.col(other.col);
        std::size_t p = 0;
        bool can_fall = x.sign * cost_[x.col] >= 0.0;
        for (const auto [i, a] : Terms{view_.matrix.col(x.col)}) {
            ++out_.work;
            for (; p < others.indices.size() && others.indices[p] < i; ++p) {
                ++out_.work;
            }
            const bool shared = p < others.indices.size() && others.indices[p] == i;
            const std::optional<CDouble> rest =
                restWithout(i, x, a, other, shared ? others.values[p] : 0.0);
            if (rest && rowCaps(i, x, a, *rest, bottom(x))) {
                return true;
            }
            // The side that x nears as it falls.
            const bool rises = x.sign * a < 0.0;
            if (can_fall && (rises ? hasUpper(i) : hasLower(i))) {
                can_fall =
                    rest && (rises ? *rest + CDouble(bottom(x)) * a <= CDouble(view_.row_upper[i])
                                   : *rest + CDouble(bottom(x)) * a >= CDouble(view_.row_lower[i]));
            }
        }
        return can_fall;
    }

    /// Whether a column may be fixed at `value`: a finite bound, whole on an
    /// integer column, and small enough to fold into the objective and the
    /// sides.
    [[nodiscard]] bool fixable(Index col, Real value) const {
        if (!finite(value) || (integral(col) && !isWhole(value)) || !finite(cost_[col] * value)) {
            return false;
        }
        const SparseVectorView entries = view_.matrix.col(col);
        return std::all_of(entries.values.begin(), entries.values.end(),
                           [value](Real a) { return finite(a * value); });
    }

    void fix(Index col, Real value) {
        for (const auto [i, a] : Terms{view_.matrix.col(col)}) {
            least_[i].add(a, a > 0.0 ? lower_[col] : upper_[col], -1);
            greatest_[i].add(a, a > 0.0 ? upper_[col] : lower_[col], -1);
            least_[i].add(a, value, 1);
            greatest_[i].add(a, value, 1);
        }
        lower_[col] = value;
        upper_[col] = value;
        out_.fixed.emplace_back(col, value);
    }

    /// Fix x or y if x dominates y and one of the cases in the header holds.
    void compare(Literal x, Literal y) {
        // The shift moves both columns by the same amount, in whole steps if
        // either is integer. Such steps take an integer column to a whole
        // bound, but not always a continuous one to its bound.
        const bool can_lower = (!integral(x.col) || integral(y.col)) && fixable(y.col, bottom(y));
        const bool can_raise = (!integral(y.col) || integral(x.col)) && fixable(x.col, top(x));
        const bool top_implied = can_lower && topImplied(x);
        if ((!top_implied && !can_raise) || !dominates(x, y)) {
            return;
        }
        if (top_implied) {
            fix(y.col, bottom(y));
        } else if (topImplied(-y)) {
            fix(x.col, top(x));
        } else if (can_lower) {  // Two columns of the same kind.
            if (fallsWith(-x, -y)) {
                fix(x.col, top(x));
            } else if (fallsWith(y, x)) {
                fix(y.col, bottom(y));
            }
        }
    }

    /// Compare x with the candidates, themselves or negated, until x is fixed.
    void searchDominatedBy(Literal x, const RequiredRows& rows) {
        const Signature sx = signature(x);
        const Real first = x.sign * coefficient(rows.first, x.col);
        const Real second = rows.second != -1 ? x.sign * coefficient(rows.second, x.col) : 0.0;
        for (const auto [k, a] : candidates_) {
            ++out_.work;
            if (stopped() || fixedCol(x.col)) {
                return;
            }
            if (k == x.col) {
                continue;
            }
            for (const int sign : {x.sign, -x.sign}) {
                const Literal y{k, sign};
                const Signature sy = signature(y);
                if (fixedCol(k) || fixedCol(x.col) || (sx.positive & ~sy.positive) != 0 ||
                    (sy.negative & ~sx.negative) != 0 || !allows(rows.first, first, sign * a)) {
                    continue;
                }
                if (rows.second != -1 &&
                    !allows(rows.second, second, sign * coefficient(rows.second, k))) {
                    continue;
                }
                compare(x, y);
            }
        }
    }

    /// Past the work limit or the deadline, which is read every kPollStride
    /// units of work.
    [[nodiscard]] bool stopped() {
        const auto fixings = static_cast<std::int64_t>(out_.fixed.size());
        out_.stopped = out_.stopped || out_.work > work_limit_ + kDominatedColumnBonus * fixings ||
                       poll_.passed(out_.work - polled_);
        polled_ = out_.work;
        return out_.stopped;
    }

    static constexpr std::int64_t kImplied = -2;

    const LpProblem& view_;
    std::span<const Real> cost_;
    std::int64_t work_limit_;
    DeadlinePoll poll_;
    std::int64_t polled_ = 0;

    /// The columns' bounds with the fixings so far, and the rows' activities
    /// under them.
    std::vector<Real> lower_;
    std::vector<Real> upper_;
    std::vector<Activity> least_;
    std::vector<Activity> greatest_;
    /// Columns not fixed at the start, per row.
    std::vector<Index> row_length_;
    std::vector<Signature> signatures_;
    /// By literal: kImplied, or the number of fixings at which its top was
    /// found not implied, -1 if it was not looked at.
    std::vector<std::int64_t> implied_ =
        std::vector<std::int64_t>(2 * static_cast<std::size_t>(view_.num_cols), -1);
    /// The current group's candidates, with their coefficients in its first
    /// row.
    std::vector<std::pair<Index, Real>> candidates_;
    DominatedColumns out_;
};

}  // namespace

DominatedColumns findDominatedColumns(const LpProblem& view, std::span<const Real> cost,
                                      std::int64_t work_limit, const Deadline& deadline) {
    return DominatedColumnSearch(view, cost, work_limit, deadline).run();
}

}  // namespace mipx
