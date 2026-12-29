"""Tests of MIPfeas's score (#1101)."""

from __future__ import annotations

import math

import mipfeas_score as mipfeas
import pytest


@pytest.mark.parametrize(
    ("value", "z", "gap"),
    [
        (50.0, 40.0, 0.2),
        (-40.0, -50.0, 0.2),
        (0.5, 0.0, 0.5),  # over 1, not over the larger value
        (0.0, -3.0, 1.0),
        (1.0, -0.001, 1.0),  # opposite signs, however close
        (40.00001, 40.0, 0.0),  # rounded to 6 decimals
        (39.0, 40.0, 0.0),
    ],
)
def test_penalty(value: float, z: float, gap: float) -> None:
    assert mipfeas.penalty(value, z) == pytest.approx(gap)


def test_a_solve_without_a_point_scores_two() -> None:
    assert mipfeas.score([], 40.0, 10.0, floor=40.0).total == 2.0
    late = mipfeas.score([(10.0, 40.0)], 40.0, 10.0, floor=40.0)
    assert (late.total, late.first) == (2.0, None)


def test_the_score_is_the_wait_and_the_points_over_the_limit() -> None:
    found = mipfeas.score([(2.0, 50.0), (4.0, 45.0), (12.0, 40.0)], 40.0, 10.0, floor=40.0)
    assert found.waiting == pytest.approx(2 * 2.0 / 10)
    assert found.points == pytest.approx((2 * 0.2 + 6 * 5 / 45) / 10, abs=1e-6)
    assert (found.first, found.refused) == (2.0, "")
    assert found.last == pytest.approx(5 / 45, abs=1e-6)


@pytest.mark.parametrize(
    ("value", "floor", "total"),
    [(39.0, 40.0, 2.0), (39.0, 39.0, 0.2), (39.0, -math.inf, 0.2), (39.99999, 40.0, 0.2)],
)
def test_a_point_better_than_the_optimum_scores_two(
    value: float, floor: float, total: float
) -> None:
    assert mipfeas.score([(1.0, value)], 40.0, 10.0, floor=floor).total == pytest.approx(total)


def test_a_wrong_point_past_the_limit_scores_two_as_well() -> None:
    assert mipfeas.score([(1.0, 50.0), (10.2, 30.0)], 40.0, 10.0, floor=40.0).total == 2.0


@pytest.mark.parametrize(
    ("ended", "gap", "refused"),
    [(5.0, 0.0, True), (5.0, 1e-3, False), (9.5, 0.0, False), (None, 0.0, False)],
)
def test_an_early_end_with_a_worse_point_scores_two(
    ended: float | None, gap: float, refused: bool
) -> None:
    found = mipfeas.score([(1.0, 100.05)], 100.0, 10.0, floor=100.0, ended=ended, gap=gap)
    assert (found.total == 2.0) == refused == bool(found.refused)
    assert found.waiting == pytest.approx(0.2)  # the wait is the same either way


def test_an_early_end_a_hair_above_the_reference_is_right() -> None:
    found = mipfeas.score([(1.0, 0.110287)], 0.1102836, 10.0, floor=0.1102836, ended=5.0)
    assert not found.refused


def test_the_losses_average_to_the_ratio_of_the_means() -> None:
    scores = {
        "a": (mipfeas.Score(2.0, 0.0), mipfeas.Score(0.1, 0.1, 1.0, 0.0)),
        "b": (mipfeas.Score(0.0, 0.05, 1.0, 0.0), mipfeas.Score(0.0, 0.3, 1.0, 0.1)),
    }
    means = [mipfeas.geomean([p[i].total for p in scores.values()], 0.001) for i in (0, 1)]
    mean_loss = sum(map(mipfeas.loss, scores.values())) / 2
    assert mean_loss == pytest.approx(math.log((means[0] + 0.001) / (means[1] + 0.001)))
    text = mipfeas.section(scores, 10.0)
    assert "| with a point that counts, of 2 | 1 | 2 |  |" in text
    assert text.index("| a |") < text.index("| b |")  # the largest loss first
