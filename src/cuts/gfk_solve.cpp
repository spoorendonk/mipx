// Translated from HiGHS 1.16.1; see gfk_solve.h.

#include "gfk_solve.h"

namespace mipx {

Index GFkSolver::splay(Index col, Index root) {
    if (root == -1) {
        return -1;
    }

    // The trees of the smaller and of the larger columns, and where the next
    // node of each is attached.
    Index smaller = -1;
    Index larger = -1;
    Index* smaller_tail = &smaller;
    Index* larger_tail = &larger;

    while (true) {
        if (col < entry_col_[root]) {
            const Index child = left_[root];
            if (child == -1) {
                break;
            }
            if (col < entry_col_[child]) {
                left_[root] = right_[child];
                right_[child] = root;
                root = child;
                if (left_[root] == -1) {
                    break;
                }
            }
            *larger_tail = root;
            larger_tail = &left_[root];
            root = left_[root];
        } else if (col > entry_col_[root]) {
            const Index child = right_[root];
            if (child == -1) {
                break;
            }
            if (col > entry_col_[child]) {
                right_[root] = left_[child];
                left_[child] = root;
                root = child;
                if (right_[root] == -1) {
                    break;
                }
            }
            *smaller_tail = root;
            smaller_tail = &right_[root];
            root = right_[root];
        } else {
            break;
        }
    }

    *smaller_tail = left_[root];
    *larger_tail = right_[root];
    left_[root] = smaller;
    right_[root] = larger;
    return root;
}

void GFkSolver::link(Index pos) {
    const Index col = entry_col_[pos];
    const Index row = entry_row_[pos];

    next_[pos] = col_head_[col];
    prev_[pos] = -1;
    col_head_[col] = pos;
    if (next_[pos] != -1) {
        prev_[next_[pos]] = pos;
    }
    ++col_size_[col];

    Index& root = row_root_[row];
    if (root == -1) {
        left_[pos] = -1;
        right_[pos] = -1;
    } else {
        root = splay(col, root);
        if (col < entry_col_[root]) {
            left_[pos] = left_[root];
            right_[pos] = root;
            left_[root] = -1;
        } else {
            assert(col > entry_col_[root]);
            right_[pos] = right_[root];
            left_[pos] = root;
            right_[root] = -1;
        }
    }
    root = pos;
    ++row_size_[row];
}

void GFkSolver::unlink(Index pos) {
    const Index col = entry_col_[pos];
    const Index row = entry_row_[pos];

    const Index next = next_[pos];
    const Index prev = prev_[pos];
    if (next != -1) {
        prev_[next] = prev;
    }
    if (prev != -1) {
        next_[prev] = next;
    } else {
        col_head_[col] = next;
    }
    --col_size_[col];

    Index& root = row_root_[row];
    root = splay(col, root);
    assert(root == pos);  // a row holds a column once
    if (left_[pos] == -1) {
        root = right_[pos];
    } else {
        // No larger column is left in this tree, so its new root has no right
        // child.
        root = splay(col, left_[pos]);
        right_[root] = right_[pos];
    }
    --row_size_[row];

    entry_value_[pos] = 0;
    free_slots_.push(pos);
}

void GFkSolver::storeRowPositions(Index pos) {
    if (pos == -1) {
        return;
    }
    assert(stack_.empty());
    stack_.push_back(pos);
    while (!stack_.empty()) {
        pos = stack_.back();
        stack_.pop_back();
        row_positions_.push_back(pos);
        row_pos_col_sizes_.push_back(col_size_[entry_col_[pos]]);
        if (left_[pos] != -1) {
            stack_.push_back(left_[pos]);
        }
        if (right_[pos] != -1) {
            stack_.push_back(right_[pos]);
        }
    }
}

Index GFkSolver::findNonzero(Index row, Index col) {
    Index& root = row_root_[row];
    if (root == -1) {
        return -1;
    }
    root = splay(col, root);
    return entry_col_[root] == col ? root : -1;
}

void GFkSolver::addNonzero(Index row, Index col, unsigned value) {
    assert(findNonzero(row, col) == -1);
    Index pos = -1;
    if (free_slots_.empty()) {
        pos = static_cast<Index>(entry_value_.size());
        entry_value_.push_back(value);
        entry_row_.push_back(row);
        entry_col_.push_back(col);
        next_.push_back(-1);
        prev_.push_back(-1);
        left_.push_back(-1);
        right_.push_back(-1);
    } else {
        pos = free_slots_.top();
        free_slots_.pop();
        entry_value_[pos] = value;
        entry_row_[pos] = row;
        entry_col_[pos] = col;
    }
    link(pos);
}

}  // namespace mipx
