#pragma once

#include "../gpu/layer.h"

// The feasibility jump on a GPU (#1104): many searches at once on one model, a group
// of lanes each, with its own start and random numbers. gpu_jump.h runs it.
//
// The jump and the weights are those of Luteberget and Sartor's Feasibility Jump, as
// in pre_root_feasibility_jump.cpp: a column jumps to the value that minimizes the
// weighted violation of its rows, and at a local minimum each violated row gains 1 in
// weight. What differs, because of how a GPU works:
//
// - No score is kept. The CPU's search updates the scores of all columns that share a
//   row with the one that moved, which is many scattered writes for one move. Here
//   each lane draws a violated row and a column of it, and computes that column's jump
//   and score from the row activities; the group makes the best of these moves. Only
//   a column of a violated row can have a score above 0 without a weight on the
//   objective, so the draw misses none.
// - So "no improving column" is not known, only that none of the lanes' draws
//   improves. That counts as the local minimum. The group then raises the weights and
//   makes the best move in one violated row, over all of its columns when it has no
//   more than there are lanes, else over a draw of them.
// - A jump target is always computed from the current rows. The CPU's first search
//   keeps the target of a column until it moves.
//
// With a cutoff row (#1105) the same kernel looks for points better than a given one.
// The row is the model's last, holds the costs, and has an upper side for each search. A
// search can also have a weight on the objective in its scores. At a point it does not end
// but makes lift moves: a costed column moves as far as its rows let it in the direction
// that lowers the cost, the best of the lanes' draws first, until some draws in a row
// find none.
//
// Precision: values, coefficients, sides and activities are pairs of floats, about 48
// bits, and the activities are summed anew at the start of each call. Scores, and the
// choice among a column's breakpoints, are single floats: an error there costs a worse
// move, not a wrong activity.

namespace mipx::gpu {

/// Smallest score that counts as an improvement.
#define GPU_JUMP_SCORE_TOL 1e-6f

struct JumpParams {
    uint num_rows;
    uint num_cols;
    uint max_steps;  ///< Moves of one group in one call.
    uint max_work;   ///< Matrix entries the busiest lane visits in one call.
    uint seed;
    float feas_tol;
    uint cutoff_row;  ///< The last row when it holds the costs, else num_rows: none.
    uint lift_tries;  ///< Draws without a lift move after which a point is final.
};

/// One search between two calls.
struct JumpStatus {
    uint step;          ///< Moves so far, which also keys the random numbers.
    uint start;         ///< The number of its start, another key.
    uint active;        ///< 0: this call skips it.
    uint num_violated;  ///< 0 after a call: a point, by the kernel's arithmetic.
    uint minima;        ///< Local minima so far.
    uint work;          ///< Visits of the last call.
    // Of a search with a cutoff row, in that row's scale.
    FloatPair cutoff;        ///< The row's upper side.
    float objective_weight;  ///< Of a lower cost in a move's score.
    float cost;              ///< The row's activity after the call.
};

/// The model, by rows and by columns, without fixed columns.
struct JumpModel {
    GPU_DEVICE const uint* row_start;
    GPU_DEVICE const uint* row_index;
    GPU_DEVICE const FloatPair* row_value;
    GPU_DEVICE const uint* col_start;
    GPU_DEVICE const uint* col_index;
    GPU_DEVICE const FloatPair* col_value;
    GPU_DEVICE const FloatPair* row_lower;
    GPU_DEVICE const FloatPair* row_upper;
    GPU_DEVICE const FloatPair* col_lower;
    GPU_DEVICE const FloatPair* col_upper;
    GPU_DEVICE const uint* col_integral;
};

/// One search's own memory.
struct JumpState {
    GPU_DEVICE FloatPair* value;     ///< Per column.
    GPU_DEVICE FloatPair* activity;  ///< Per row.
    GPU_DEVICE float* weight;        ///< Two per row: the lower side's, the upper side's.
    GPU_DEVICE uint* violated;       ///< The violated rows, num_violated of them.
    GPU_DEVICE uint* position;       ///< Per row: 1 + its place in `violated`, or 0.
    uint cutoff_row;
    FloatPair cutoff;
    float objective_weight;
};

struct JumpMove {
    FloatPair target;
    float score;
    uint col;
    uint valid;
};

/// Memory a group shares.
struct JumpGroup {
    JumpMove move[GPU_LANE_COUNT];
    uint count[GPU_LANE_COUNT];
    uint visits[GPU_LANE_COUNT];
    uint row[GPU_LANE_COUNT];
    uint toggled[GPU_LANE_COUNT];
    JumpMove best;
    FloatPair change;
    uint escape_row;
    uint num_violated;
    uint work;
    uint minima;
    uint lift_misses;
};

GPU_FN FloatPair upperSide(JumpModel m, JumpState s, uint i) {
    if (i == s.cutoff_row) {
        return s.cutoff;
    }
    return m.row_upper[i];
}

/// -1 when the activity is below the lower side, 1 when it is above the upper one.
GPU_FN int violatedSide(JumpModel m, JumpState s, uint i, FloatPair activity, float tol) {
    const FloatPair lower = m.row_lower[i];
    if (isFinite(lower) && subtract(lower, activity).hi > tol) {
        return -1;
    }
    const FloatPair upper = upperSide(m, s, i);
    if (isFinite(upper) && subtract(activity, upper).hi > tol) {
        return 1;
    }
    return 0;
}

/// Weighted violation of a row after a change of its activity, less that before it.
GPU_FN float costIncrease(JumpModel m, JumpState s, uint i, FloatPair change) {
    const FloatPair before = s.activity[i];
    const FloatPair after = add(before, change);
    float cost = 0.0f;
    const FloatPair lower = m.row_lower[i];
    if (isFinite(lower)) {
        const float miss_before = subtract(lower, before).hi;
        const float miss_after = subtract(lower, after).hi;
        cost += s.weight[2 * i] * ((miss_after > 0.0f ? miss_after : 0.0f) -
                                   (miss_before > 0.0f ? miss_before : 0.0f));
    }
    const FloatPair upper = upperSide(m, s, i);
    if (isFinite(upper)) {
        const float miss_before = subtract(before, upper).hi;
        const float miss_after = subtract(after, upper).hi;
        cost += s.weight[2 * i + 1] * ((miss_after > 0.0f ? miss_after : 0.0f) -
                                       (miss_before > 0.0f ? miss_before : 0.0f));
    }
    return cost;
}

GPU_FN float jumpScore(JumpModel m, JumpState s, uint j, FloatPair target) {
    const FloatPair change = subtract(target, s.value[j]);
    float score = 0.0f;
    for (uint k = m.col_start[j]; k < m.col_start[j + 1]; ++k) {
        const uint i = m.col_index[k];
        const FloatPair moved = multiply(m.col_value[k], change);
        score -= costIncrease(m, s, i, moved);
        if (i == s.cutoff_row) {
            score -= s.objective_weight * moved.hi;
        }
    }
    return score;
}

GPU_FN FloatPair clampToBounds(JumpModel m, uint j, FloatPair x) {
    const FloatPair lower = m.col_lower[j];
    const FloatPair upper = m.col_upper[j];
    if (isFinite(lower) && less(x, lower)) {
        return lower;
    }
    if (isFinite(upper) && less(upper, x)) {
        return upper;
    }
    return x;
}

/// A breakpoint of a column's cost: where a side of one of its rows is met exactly.
struct Breakpoint {
    float at;      ///< As a change of the column's value.
    float rise;    ///< How much the slope rises there.
    uint falling;  ///< 1: the cost falls towards it from the left.
    uint valid;
};

/// Breakpoint 2k + side of entry k, for side 0 (lower) and 1 (upper). A side that the
/// row's activity is within `tol` of is at 0: a jump leaves the activity a rounding error
/// off the side it meets, and to correct that is no move.
GPU_FN Breakpoint breakpoint(JumpModel m, JumpState s, uint k, uint side, float tol) {
    Breakpoint p;
    p.valid = 0;
    p.at = 0.0f;
    p.rise = 0.0f;
    p.falling = 0;
    const uint i = m.col_index[k];
    const FloatPair bound = side == 0 ? m.row_lower[i] : upperSide(m, s, i);
    const float coeff = m.col_value[k].hi;
    if (!isFinite(bound) || coeff == 0.0f) {
        return p;
    }
    const float miss = subtract(bound, s.activity[i]).hi;
    p.at = magnitude(miss) <= tol ? 0.0f : miss / coeff;
    p.rise = s.weight[2 * i + side] * magnitude(coeff);
    p.falling = (side == 0) == (coeff > 0.0f) ? 1 : 0;
    p.valid = isFinite(p.at) ? 1 : 0;
    return p;
}

/// The value, other than the current one, to which a column with more than two values
/// jumps: its smallest minimizer of the weighted violation. The cost is convex and
/// piecewise linear, so that is the first breakpoint, or bound, from which on the slope
/// is not below 0. A search by random pivots finds it in about log2 passes over the
/// column and needs no memory to sort in. At the current value it takes another one,
/// for the move out of a local minimum. Counts its passes in `passes`.
GPU_FN FloatPair minimizeColumn(JumpModel m, JumpState s, uint j, uint key, float tol,
                                GPU_GROUP uint* passes) {
    const FloatPair current = s.value[j];
    const uint begin = m.col_start[j];
    const uint end = m.col_start[j + 1];
    const bool bounded_below = isFinite(m.col_lower[j]);
    const bool bounded_above = isFinite(m.col_upper[j]);
    const float least = bounded_below ? subtract(m.col_lower[j], current).hi : -3.4e38f;
    const float most = bounded_above ? subtract(m.col_upper[j], current).hi : 3.4e38f;

    // The slope left of every breakpoint, the slope at the lower bound, a first pivot
    // within the bounds, and another breakpoint in case the current value is best.
    float leftmost = 0.0f;
    float rises = 0.0f;
    float at_least = 0.0f;
    uint inside = 0;
    uint pivot = 0;
    uint others = 0;
    uint other = 0;
    for (uint q = 2 * begin; q < 2 * end; ++q) {
        const Breakpoint p = breakpoint(m, s, q / 2, q % 2, tol);
        if (p.valid == 0) {
            continue;
        }
        rises += p.rise;
        leftmost -= p.falling != 0 ? p.rise : 0.0f;
        at_least += p.at <= least ? p.rise : 0.0f;
        if (p.at > least && p.at < most) {
            key = nextKey(key, q);
            if (below(key, ++inside) == 0) {
                pivot = q;
            }
            if (p.at != 0.0f && below(mix(key), ++others) == 0) {
                other = q;
            }
        }
    }
    ++*passes;
    // The sums are of single floats: a slope this close to 0 counts as 0.
    const float flat = -1e-6f * rises;

    bool found = false;
    uint best = 0;
    FloatPair target = current;
    if (bounded_below && leftmost + at_least >= flat) {
        target = m.col_lower[j];
    } else {
        float low = least;
        float high = most;
        while (inside > 0) {
            const float at = breakpoint(m, s, pivot / 2, pivot % 2, tol).at;
            float slope = leftmost;
            uint left = 0;
            uint right = 0;
            uint left_pivot = 0;
            uint right_pivot = 0;
            for (uint q = 2 * begin; q < 2 * end; ++q) {
                const Breakpoint p = breakpoint(m, s, q / 2, q % 2, tol);
                if (p.valid == 0) {
                    continue;
                }
                slope += p.at <= at ? p.rise : 0.0f;
                if (p.at > low && p.at < at) {
                    key = nextKey(key, q);
                    if (below(key, ++left) == 0) {
                        left_pivot = q;
                    }
                } else if (p.at > at && p.at < high) {
                    key = nextKey(key, q);
                    if (below(key, ++right) == 0) {
                        right_pivot = q;
                    }
                }
            }
            ++*passes;
            if (slope >= flat) {
                found = true;
                best = pivot;
                high = at;
                inside = left;
                pivot = left_pivot;
            } else {
                low = at;
                inside = right;
                pivot = right_pivot;
            }
        }
        if (!found && bounded_above) {
            target = m.col_upper[j];
        }
    }

    const bool integral = m.col_integral[j] != 0;
    for (uint attempt = 0; attempt < 2; ++attempt) {
        if (found && breakpoint(m, s, best / 2, best % 2, tol).at == 0.0f) {
            target = current;
        } else if (found) {
            const uint i = m.col_index[best / 2];
            const FloatPair bound = best % 2 == 0 ? m.row_lower[i] : upperSide(m, s, i);
            const FloatPair step = divide(subtract(bound, s.activity[i]), m.col_value[best / 2]);
            target = clampToBounds(m, j, add(current, step));
        }
        if (integral) {
            // A convex cost has its best integer next to its best value.
            const FloatPair down = floorPair(target);
            if (!equal(down, target)) {
                const FloatPair up = clampToBounds(m, j, add(down, makePair(1.0f, 0.0f)));
                *passes += 2;
                target = jumpScore(m, s, j, up) > jumpScore(m, s, j, down) ? up : down;
            }
        }
        if (!equal(target, current) || integral || others == 0) {
            break;
        }
        found = true;
        best = other;
    }
    if (equal(target, current)) {
        // One step to a side, for an integer column or one without a breakpoint.
        const float sign = (mix(key) & 1u) != 0 ? 1.0f : -1.0f;
        target = clampToBounds(m, j, add(current, makePair(sign, 0.0f)));
        if (equal(target, current)) {
            target = clampToBounds(m, j, add(current, makePair(-sign, 0.0f)));
        }
    }
    return target;
}

/// The jump of column j and its score.
GPU_FN JumpMove jumpOf(JumpModel m, JumpState s, uint j, uint key, float tol,
                       GPU_GROUP uint* visits) {
    uint passes = 1;
    JumpMove move;
    move.col = j;
    const FloatPair lower = m.col_lower[j];
    const FloatPair upper = m.col_upper[j];
    const bool two_values = m.col_integral[j] != 0 && isFinite(lower) && isFinite(upper) &&
                            equal(subtract(upper, lower), makePair(1.0f, 0.0f));
    if (two_values) {
        move.target = equal(s.value[j], lower) ? upper : lower;
    } else {
        move.target = minimizeColumn(m, s, j, key, tol, visits);
        passes += *visits;
    }
    move.valid = equal(move.target, s.value[j]) ? 0 : 1;
    move.score = move.valid != 0 ? jumpScore(m, s, j, move.target) : 0.0f;
    *visits = passes * (m.col_start[j + 1] - m.col_start[j]);
    return move;
}

/// The lift move of the column in entry k of the cutoff row, at a point: as far as the
/// column's bounds and its rows allow in the direction that lowers the cost. Its score is
/// what it takes off the cost. None when nothing is in the way: the model is unbounded.
GPU_FN JumpMove liftOf(JumpModel m, JumpState s, uint k, float tol, GPU_GROUP uint* visits) {
    const uint j = m.row_index[k];
    const FloatPair value = s.value[j];
    const bool down = m.row_value[k].hi > 0.0f;
    const bool integral = m.col_integral[j] != 0;
    JumpMove move;
    move.col = j;
    move.target = value;
    move.valid = 0;
    move.score = 0.0f;
    const FloatPair end = down ? m.col_lower[j] : m.col_upper[j];
    bool limited = isFinite(end);
    FloatPair room = makePair(0.0f, 0.0f);
    if (limited) {
        room = down ? subtract(value, end) : subtract(end, value);
    }
    *visits = m.col_start[j + 1] - m.col_start[j];
    for (uint e = m.col_start[j]; e < m.col_start[j + 1]; ++e) {
        const uint i = m.col_index[e];
        if (i == s.cutoff_row) {
            continue;
        }
        const FloatPair rate = down ? negate(m.col_value[e]) : m.col_value[e];
        const bool rises = rate.hi > 0.0f;
        const FloatPair side = rises ? m.row_upper[i] : m.row_lower[i];
        if (!isFinite(side)) {
            continue;
        }
        FloatPair slack = rises ? subtract(side, s.activity[i]) : subtract(s.activity[i], side);
        if (integral) {
            // So that a rounding error in the activity does not cost a whole step.
            slack = add(slack, makePair(0.5f * tol, 0.0f));
        }
        if (slack.hi <= 0.0f) {
            return move;
        }
        const FloatPair step = divide(slack, rises ? rate : negate(rate));
        if (!limited || less(step, room)) {
            room = step;
            limited = true;
        }
    }
    if (!limited || !isFinite(room)) {
        return move;
    }
    if (integral) {
        room = floorPair(room);
    }
    move.target = clampToBounds(m, j, down ? subtract(value, room) : add(value, room));
    move.score = magnitude(m.row_value[k].hi) * room.hi;
    move.valid = equal(move.target, value) ? 0 : 1;
    return move;
}

/// Best of the lanes' moves, the first of equals; and the work of the busiest lane.
GPU_FN void pickBest(GPU_GROUP JumpGroup* group) {
    group->best.valid = 0;
    uint busiest = 0;
    for (uint l = 0; l < kLanes; ++l) {
        busiest = group->visits[l] > busiest ? group->visits[l] : busiest;
        if (group->move[l].valid != 0 &&
            (group->best.valid == 0 || group->move[l].score > group->best.score)) {
            group->best = group->move[l];
        }
    }
    group->work += busiest;
}

/// Sums the activities anew and lists the violated rows, in row order.
GPU_FN void refreshRows(Self self, JumpParams params, JumpModel m, JumpState s,
                        GPU_GROUP JumpGroup* group) {
    const uint share = (params.num_rows + kLanes - 1) / kLanes;
    GPU_LANES(self, lane) {
        const uint first = lane * share;
        const uint last = first + share < params.num_rows ? first + share : params.num_rows;
        uint violated = 0;
        for (uint i = first; i < last; ++i) {
            FloatPair activity = makePair(0.0f, 0.0f);
            for (uint k = m.row_start[i]; k < m.row_start[i + 1]; ++k) {
                activity = add(activity, multiply(m.row_value[k], s.value[m.row_index[k]]));
            }
            s.activity[i] = activity;
            const bool is_violated = violatedSide(m, s, i, activity, params.feas_tol) != 0;
            s.position[i] = is_violated ? 1 : 0;
            violated += is_violated ? 1 : 0;
        }
        group->count[lane] = violated;
    }
    GPU_SYNC();
    GPU_SINGLE(self) {
        uint sum = 0;
        for (uint l = 0; l < kLanes; ++l) {
            const uint count = group->count[l];
            group->count[l] = sum;
            sum += count;
        }
        group->num_violated = sum;
    }
    GPU_SYNC();
    GPU_LANES(self, lane) {
        const uint first = lane * share;
        const uint last = first + share < params.num_rows ? first + share : params.num_rows;
        uint place = group->count[lane];
        for (uint i = first; i < last; ++i) {
            if (s.position[i] != 0) {
                s.violated[place] = i;
                s.position[i] = ++place;
            }
        }
    }
    GPU_SYNC();
}

/// Makes the group's best move: the column's value, its rows' activities, and the list
/// of violated rows, which one lane keeps so that its order is the same each time.
GPU_FN void makeMove(Self self, JumpParams params, JumpModel m, JumpState s,
                     GPU_GROUP JumpGroup* group) {
    const uint begin = m.col_start[group->best.col];
    const uint end = m.col_start[group->best.col + 1];
    GPU_SINGLE(self) {
        const uint j = group->best.col;
        group->change = subtract(group->best.target, s.value[j]);
        s.value[j] = group->best.target;
        group->work += (end - begin) / kLanes + 1;
    }
    GPU_SYNC();
    for (uint first = begin; first < end; first += kLanes) {
        GPU_LANES(self, lane) {
            group->toggled[lane] = 0;
            const uint k = first + lane;
            if (k >= end) {
                continue;
            }
            const uint i = m.col_index[k];
            const FloatPair activity = add(s.activity[i], multiply(m.col_value[k], group->change));
            s.activity[i] = activity;
            const bool is_violated = violatedSide(m, s, i, activity, params.feas_tol) != 0;
            group->row[lane] = i;
            group->toggled[lane] = is_violated != (s.position[i] != 0) ? 1 : 0;
        }
        GPU_SYNC();
        GPU_SINGLE(self) {
            for (uint l = 0; l < kLanes; ++l) {
                if (group->toggled[l] == 0) {
                    continue;
                }
                const uint i = group->row[l];
                const uint place = s.position[i];
                if (place == 0) {
                    s.violated[group->num_violated] = i;
                    s.position[i] = ++group->num_violated;
                } else {
                    const uint moved = s.violated[--group->num_violated];
                    s.violated[place - 1] = moved;
                    s.position[moved] = place;
                    s.position[i] = 0;
                }
            }
        }
        GPU_SYNC();
    }
}

/// The best lift move of the lanes' draws from the cutoff row, which has `size` entries, or
/// a miss.
GPU_FN void liftStep(Self self, JumpParams params, JumpModel m, JumpState s, uint step_key,
                     GPU_GROUP JumpGroup* group) {
    const uint begin = m.row_start[params.cutoff_row];
    const uint size = m.row_start[params.cutoff_row + 1] - begin;
    GPU_LANES(self, lane) {
        group->visits[lane] = 0;
        group->move[lane].valid = 0;
        if (size <= kLanes && lane >= size) {
            continue;
        }
        const uint k = begin + (size <= kLanes ? lane : below(nextKey(step_key, lane), size));
        group->move[lane] = liftOf(m, s, k, params.feas_tol, &group->visits[lane]);
    }
    GPU_SYNC();
    GPU_SINGLE(self) {
        pickBest(group);
        if (group->best.valid != 0 && !(group->best.score > GPU_JUMP_SCORE_TOL)) {
            group->best.valid = 0;
        }
        // With every entry looked at, one miss is final.
        group->lift_misses = group->best.valid != 0
                                 ? 0
                                 : (size <= kLanes ? params.lift_tries : group->lift_misses + 1);
    }
    GPU_SYNC();
    if (group->best.valid != 0) {
        makeMove(self, params, m, s, group);
    }
}

/// One call: up to max_steps moves of one search. It ends early at a point, with a cutoff
/// row once no lift move is found there.
GPU_FN void feasibilityJump(Self self, JumpParams params, JumpModel m, JumpState s,
                            GPU_DEVICE JumpStatus* status, GPU_GROUP JumpGroup* group) {
    if (status->active == 0) {
        return;
    }
    const uint base = nextKey(nextKey(params.seed, self.group), status->start);
    const uint first_step = status->step;
    GPU_SINGLE(self) {
        group->work = 0;
        group->minima = 0;
        group->lift_misses = params.cutoff_row < params.num_rows ? 0 : params.lift_tries;
    }
    refreshRows(self, params, m, s, group);

    uint step = first_step;
    while (step < first_step + params.max_steps && group->work < params.max_work &&
           (group->num_violated > 0 || group->lift_misses < params.lift_tries)) {
        const uint step_key = nextKey(base, step);
        if (group->num_violated == 0) {
            liftStep(self, params, m, s, step_key, group);
            ++step;
            continue;
        }
        const uint num_violated = group->num_violated;
        GPU_LANES(self, lane) {
            const uint key = nextKey(step_key, lane);
            group->visits[lane] = 0;
            group->move[lane].valid = 0;
            const uint i = s.violated[below(key, num_violated)];
            const uint size = m.row_start[i + 1] - m.row_start[i];
            if (size == 0) {
                continue;
            }
            const uint j = m.row_index[m.row_start[i] + below(mix(key), size)];
            group->move[lane] =
                jumpOf(m, s, j, nextKey(key, 1), params.feas_tol, &group->visits[lane]);
        }
        GPU_SYNC();
        GPU_SINGLE(self) {
            pickBest(group);
            if (group->best.valid != 0 && !(group->best.score > GPU_JUMP_SCORE_TOL)) {
                group->best.valid = 0;
            }
        }
        GPU_SYNC();
        if (group->best.valid == 0) {
            GPU_LANES(self, lane) {
                for (uint v = lane; v < num_violated; v += kLanes) {
                    const uint i = s.violated[v];
                    const int side = violatedSide(m, s, i, s.activity[i], params.feas_tol);
                    s.weight[2 * i + (side > 0 ? 1 : 0)] += 1.0f;
                }
            }
            GPU_SINGLE(self) {
                group->escape_row = s.violated[below(nextKey(step_key, kLanes), num_violated)];
                group->work += num_violated / kLanes + 1;
                ++group->minima;
            }
            GPU_SYNC();
            GPU_LANES(self, lane) {
                const uint key = nextKey(step_key, kLanes + 1 + lane);
                group->visits[lane] = 0;
                group->move[lane].valid = 0;
                const uint begin = m.row_start[group->escape_row];
                const uint size = m.row_start[group->escape_row + 1] - begin;
                if (size <= kLanes && lane >= size) {
                    continue;
                }
                const uint j = m.row_index[begin + (size <= kLanes ? lane : below(key, size))];
                group->move[lane] =
                    jumpOf(m, s, j, nextKey(key, 1), params.feas_tol, &group->visits[lane]);
            }
            GPU_SYNC();
            GPU_SINGLE(self) {
                pickBest(group);
            }
            GPU_SYNC();
        }
        if (group->best.valid != 0) {
            makeMove(self, params, m, s, group);
        }
        ++step;
    }

    GPU_SINGLE(self) {
        status->step = step;
        status->num_violated = group->num_violated;
        status->minima += group->minima;
        status->work = group->work;
        if (params.cutoff_row < params.num_rows) {
            status->cost = s.activity[params.cutoff_row].hi;
        }
    }
}

}  // namespace mipx::gpu

#if defined(__METAL_VERSION__)
kernel void feasibilityJumpMain(
    constant mipx::gpu::JumpParams& params [[buffer(0)]],
    device const uint* row_start [[buffer(1)]], device const uint* row_index [[buffer(2)]],
    device const mipx::gpu::FloatPair* row_value [[buffer(3)]],
    device const uint* col_start [[buffer(4)]], device const uint* col_index [[buffer(5)]],
    device const mipx::gpu::FloatPair* col_value [[buffer(6)]],
    device const mipx::gpu::FloatPair* row_lower [[buffer(7)]],
    device const mipx::gpu::FloatPair* row_upper [[buffer(8)]],
    device const mipx::gpu::FloatPair* col_lower [[buffer(9)]],
    device const mipx::gpu::FloatPair* col_upper [[buffer(10)]],
    device const uint* col_integral [[buffer(11)]],
    device mipx::gpu::FloatPair* value [[buffer(12)]],
    device mipx::gpu::FloatPair* activity [[buffer(13)]], device float* weight [[buffer(14)]],
    device uint* violated [[buffer(15)]], device uint* position [[buffer(16)]],
    device mipx::gpu::JumpStatus* status [[buffer(17)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    using namespace mipx::gpu;
    threadgroup JumpGroup memory;
    const Self self = {group, lane};
    const JumpModel model = {row_start, row_index, row_value, col_start, col_index,   col_value,
                             row_lower, row_upper, col_lower, col_upper, col_integral};
    const ulong rows = static_cast<ulong>(group) * params.num_rows;
    const JumpState state = {value + static_cast<ulong>(group) * params.num_cols,
                             activity + rows,
                             weight + 2 * rows,
                             violated + rows,
                             position + rows,
                             params.cutoff_row,
                             status[group].cutoff,
                             status[group].objective_weight};
    feasibilityJump(self, params, model, state, status + group, &memory);
}
#endif
