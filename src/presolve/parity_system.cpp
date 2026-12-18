#include "parity_system.h"

#include <algorithm>
#include <bit>
#include <cstddef>

namespace mipx {

namespace {

using Word = std::uint64_t;

constexpr std::size_t kWordBits = 64;

bool testBit(const Word* row, std::size_t bit) {
    return ((row[bit / kWordBits] >> (bit % kWordBits)) & 1U) != 0;
}

void flipBit(Word* row, std::size_t bit) {
    row[bit / kWordBits] ^= Word{1} << (bit % kWordBits);
}

void addTo(Word* target, const Word* source, std::size_t words) {
    for (std::size_t w = 0; w < words; ++w) {
        target[w] ^= source[w];
    }
}

}  // namespace

void ParitySystem::addRow(std::span<const Index> cols, bool odd) {
    const std::size_t begin = cols_.size();
    cols_.insert(cols_.end(), cols.begin(), cols.end());
    rows_.push_back({begin, cols_.size(), odd});
}

ParitySystem::Result ParitySystem::solve(std::uint64_t max_word_ops,
                                         std::uint64_t max_words) const {
    Result result;

    // The columns that occur, numbered in order; bit n is the right-hand side.
    std::vector<std::size_t> number(
        cols_.empty() ? 0 : static_cast<std::size_t>(std::ranges::max(cols_)) + 1, 0);
    for (const Index j : cols_) {
        number[static_cast<std::size_t>(j)] = 1;
    }
    std::vector<Index> names;
    for (std::size_t j = 0; j < number.size(); ++j) {
        if (number[j] != 0) {
            number[j] = names.size();
            names.push_back(static_cast<Index>(j));
        }
    }
    const std::size_t n = names.size();
    const std::size_t words = n / kWordBits + 1;

    std::vector<std::size_t> order(rows_.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::ranges::stable_sort(order, {},
                             [&](std::size_t i) { return rows_[i].end - rows_[i].begin; });

    // Forward: each row loses the pivots of the rows kept before it, so a kept
    // row holds no earlier pivot. Half the work is left for the way back. The
    // work counts the words combined and one for each pivot tested.
    std::vector<Word> bits;
    std::vector<std::size_t> pivots;
    std::uint64_t work = 0;
    const auto rowAt = [&](std::size_t k) { return bits.data() + k * words; };
    for (std::size_t i = 0; i < order.size(); ++i) {
        const std::size_t rank = pivots.size();
        if (work >= max_word_ops / 2 || (rank + 1) * words > max_words) {
            result.rows_skipped = static_cast<Index>(order.size() - i);
            break;
        }
        work += rank + words;

        bits.resize((rank + 1) * words, 0);
        Word* row = rowAt(rank);
        const Row& given = rows_[order[i]];
        for (std::size_t p = given.begin; p < given.end; ++p) {
            flipBit(row, number[static_cast<std::size_t>(cols_[p])]);
        }
        if (given.odd) {
            flipBit(row, n);
        }
        for (std::size_t k = 0; k < rank; ++k) {
            if (testBit(row, pivots[k])) {
                addTo(row, rowAt(k), words);
                work += words;
            }
        }

        std::size_t w = 0;
        while (w < words && row[w] == 0) {
            ++w;
        }
        if (w == words) {  // Follows from the rows before it.
            bits.resize(rank * words);
            continue;
        }
        const std::size_t pivot =
            w * kWordBits + static_cast<std::size_t>(std::countr_zero(row[w]));
        if (pivot == n) {  // 0 = 1
            result.infeasible = true;
            return result;
        }
        pivots.push_back(pivot);
    }

    // Back, from the last row: each loses the later pivots too, by adding their
    // rows, which hold no pivot but their own by then. A pivot is then given by
    // the columns without one, which are free, so its parity is known just when
    // its row holds none of them. Stopping at the limit leaves later pivots in
    // the rows not reached, which then fix nothing unless they hold none.
    std::vector<Word> is_pivot(words, 0);
    std::vector<std::size_t> pivot_row(n, 0);
    for (std::size_t k = pivots.size(); k-- > 0;) {
        if (work >= max_word_ops) {
            result.back_stopped = true;
            break;
        }
        work += words;
        Word* row = rowAt(k);
        for (std::size_t w = 0; w < words; ++w) {
            for (Word left = row[w] & is_pivot[w]; left != 0; left &= left - 1) {
                const std::size_t pivot =
                    w * kWordBits + static_cast<std::size_t>(std::countr_zero(left));
                addTo(row, rowAt(pivot_row[pivot]), words);
                work += words;
            }
        }
        flipBit(is_pivot.data(), pivots[k]);
        pivot_row[pivots[k]] = k;
    }
    for (std::size_t k = 0; k < pivots.size(); ++k) {
        Word* row = rowAt(k);
        const bool odd = testBit(row, n);
        if (odd) {
            flipBit(row, n);
        }
        flipBit(row, pivots[k]);
        if (std::all_of(row, row + words, [](Word w) { return w == 0; })) {
            result.fixed.push_back({names[pivots[k]], odd});
        }
    }
    std::ranges::sort(result.fixed, {}, &FixedParity::col);
    return result;
}

}  // namespace mipx
