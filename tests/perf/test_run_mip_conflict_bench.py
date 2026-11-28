from typing import cast

import pytest
from run_instance_gate import Reference
from run_mip_conflict_bench import (
    ARMS,
    CORPUS,
    PILOT,
    PROP_ARMS,
    PROP_CORPUS,
    PROP_PILOT,
    PROP_PRODUCERS,
    PROP_SHORT_ANCHORS,
    RAPID_ARMS,
    RAPID_CORPUS,
    RAPID_PILOT,
    RAPID_SHORT_ANCHORS,
    SUITES,
    TERMINAL_WORK,
    Suite,
    anchor_passes,
    check_reference,
    compare_anchor,
    parse_args,
    parse_propagation_metrics,
    parse_rapid_metrics,
    root_propagation,
)


@pytest.mark.parametrize(
    ("status", "sense", "objective", "root", "bound", "reference", "expected"),
    [
        ("Optimal", "min", "10", "8", "10", Reference("opt", 10), "match"),
        ("Node limit", "max", "8", "12", "11", Reference("opt", 10), "consistent limit"),
        ("Time limit", "min", None, None, "-inf", Reference("opt", 10), "consistent limit"),
        (
            "Node limit",
            "min",
            "12",
            "8",
            "11",
            Reference("opt", 10),
            "dual bound excludes reference optimum",
        ),
        (
            "Node limit",
            "max",
            "8",
            "9",
            "11",
            Reference("opt", 10),
            "dual bound excludes reference optimum",
        ),
        (
            "Time limit",
            "max",
            "11",
            "12",
            "12",
            Reference("opt", 10),
            "incumbent improves on reference optimum",
        ),
        ("Infeasible", "min", None, "8", "inf", Reference("inf"), "match"),
        (
            "Node limit",
            "min",
            "12",
            "8",
            "9",
            Reference("inf"),
            "incumbent on reference-infeasible instance",
        ),
    ],
)
def test_reference_check(
    status: str,
    sense: str,
    objective: str | None,
    root: str | None,
    bound: str,
    reference: Reference,
    expected: str,
) -> None:
    assert (
        check_reference(
            {
                "status": status,
                "sense": sense,
                "objective": objective,
                "root_bound": root,
                "final_bound": bound,
            },
            reference,
        )
        == expected
    )


def test_rapid_telemetry_keeps_first_incumbent_and_restart_spacing() -> None:
    log = """Rapid bench attempt: start
Rapid bench phase: name=rapid_learning seconds=0.001
Rapid bench working incumbent: source=rounding seconds=0.1 value=22
Rapid bench bound: node=128 lp_iters=162 seconds=0.12 value=19
Rapid bench restart: node=128 conflict=1 spacing=127 required=96 open=50
Root rapid learning: bounds=8 tree_cutoffs=4
Rapid bench summary: restarts=1 dropped=0 seconds=0.14
"""
    parsed = parse_rapid_metrics(log, 1, ["--root-rapid-learning"])
    assert parsed["solver_seconds"] == 0.14
    assert parsed["rapid_attempts"] == [
        {
            "bounds": [{"node": "128", "lp_iters": "162", "seconds": "0.12", "value": "19"}],
            "restarts": [{"node": 128, "conflict": 1, "spacing": 127, "required": 96, "open": 50}],
            "phases_seconds": {"rapid_learning": 0.001},
            "first_working_incumbent": {"source": "rounding", "seconds": "0.1", "value": "22"},
        }
    ]
    with pytest.raises(ValueError, match="restart trace"):
        parse_rapid_metrics(log, 0, [])
    with pytest.raises(ValueError, match="restart spacing"):
        parse_rapid_metrics(log.replace("required=96", "required=192"), 1, [])


def test_anchor_distinguishes_outcome_mismatches_from_wall_dependent_work() -> None:
    anchor: dict[str, object] = dict.fromkeys(TERMINAL_WORK, 0)
    anchor.update(
        check="match",
        status="Optimal",
        objective="8",
        final_bound="8",
        root_bound="7",
        sense="min",
        input_continuous_cols=0,
        learning_and_allowance={},
        rapid_attempts=[],
    )
    assert compare_anchor(anchor, anchor.copy(), "baseline")
    changed = {**anchor, "nodes": 3}
    assert not compare_anchor(anchor, changed, "baseline")
    assert compare_anchor(anchor, changed, "root-allowance")
    assert changed["anchor_check"] == "wall-dependent counters differ: nodes"
    assert not compare_anchor(anchor, {**changed, "final_bound": "9"}, "root-allowance")


def test_full_anchor_requires_terminal_match() -> None:
    limited: dict[str, object] = {"check": "consistent limit", "status": "Node limit"}
    assert not anchor_passes(limited, "flugpl", RAPID_SHORT_ANCHORS)
    assert anchor_passes(limited, "pk1", RAPID_SHORT_ANCHORS)
    assert not anchor_passes({**limited, "status": "Time limit"}, "pk1", RAPID_SHORT_ANCHORS)
    assert anchor_passes({"check": "match", "status": "Optimal"}, "flugpl", RAPID_SHORT_ANCHORS)


PROPAGATION_LOG = """\
Rapid bench attempt: start
Root cut propagation: tightenings=29 backed_out=0 row_visits=38 budget_exhaustions=0
Root cut inference (visits/tightenings): rows=24/34 cliques=0/0 implications=0/0
Root cutoff feedback: objective=0 reduced_cost=1 rows=8 resolves=1 backed_out=0
Propagation scheduler root rows calls=38 work=38 endpoints=42 deferrals=9 empty=0 budget=2 \
deadline=0 contradiction=0
Propagation scheduler tree reduced_cost calls=211 work=422 endpoints=161 deferrals=0 empty=120 \
budget=0 deadline=0 contradiction=0
Tree cut propagation: row_visits=5524 clique_visits=0 implication_visits=0 tightenings=86 \
resolves=189 backouts=0 budget_exhaustions=91
Status: Node limit
"""


def test_propagation_lines_parse_by_label_and_split_root_from_tree() -> None:
    [parsed] = parse_propagation_metrics(PROPAGATION_LOG)
    assert parsed["Root cut inference (visits/tightenings)"]["rows"] == "24/34"
    assert parsed["Propagation scheduler tree reduced_cost"]["endpoints"] == "161"
    assert "Root inactive cut propagation" not in parsed
    [root] = root_propagation({"propagation": [parsed]})
    assert set(root) == {
        "Root cut propagation",
        "Root cut inference (visits/tightenings)",
        "Root cutoff feedback",
        "Propagation scheduler root rows",
    }
    body = PROPAGATION_LOG.split("\n", 1)[1]
    with pytest.raises(ValueError, match="repeated propagation line"):
        parse_propagation_metrics(PROPAGATION_LOG + body)
    with pytest.raises(ValueError, match="before the first solve attempt"):
        parse_propagation_metrics(body)


def test_resolve_after_failed_postsolve_check_keeps_both_attempts() -> None:
    attempts = parse_propagation_metrics(PROPAGATION_LOG + PROPAGATION_LOG)
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]


def propagation_anchor(check: str) -> dict[str, object]:
    anchor: dict[str, object] = dict.fromkeys(TERMINAL_WORK, 0)
    anchor.update(
        check=check,
        status="Optimal" if check == "match" else "Node limit",
        objective="8",
        final_bound="8",
        root_bound="7",
        sense="min",
        input_continuous_cols=0,
        learning_and_allowance={},
        rapid_attempts=[],
        propagation=parse_propagation_metrics(PROPAGATION_LOG),
    )
    return anchor


def test_limited_propagation_anchor_compares_root_counters_only() -> None:
    anchor = propagation_anchor("consistent limit")
    [parsed] = cast("list[dict[str, object]]", anchor["propagation"])
    tree = {**parsed, "Tree cut propagation": {"tightenings": "85"}}
    assert compare_anchor(anchor, {**anchor, "propagation": [tree]}, "tree")
    root = {**parsed, "Root cutoff feedback": {"rows": "7"}}
    result = {**anchor, "propagation": [root]}
    assert not compare_anchor(anchor, result, "cutoff")
    assert result["anchor_check"] == "anchor counters differ: root propagation counters"


def test_terminal_propagation_anchor_compares_tree_counters_too() -> None:
    anchor = propagation_anchor("match")
    assert compare_anchor(anchor, anchor.copy(), "tree")
    [parsed] = cast("list[dict[str, object]]", anchor["propagation"])
    tree = {**parsed, "Tree cut propagation": {"tightenings": "85"}}
    result = {**anchor, "propagation": [tree]}
    assert not compare_anchor(anchor, result, "tree")
    assert result["anchor_check"] == "anchor counters differ: propagation counters"


def test_suite_table_keeps_the_conflict_and_rapid_settings() -> None:
    assert SUITES["conflict"] == Suite(ARMS, CORPUS, PILOT, (), 1, 200, traced=False)
    assert SUITES["rapid-learning"] == Suite(
        RAPID_ARMS, RAPID_CORPUS, RAPID_PILOT, RAPID_SHORT_ANCHORS, 3, 1800, traced=True
    )
    assert SUITES["propagation"].traced


def test_arms_must_belong_to_the_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    common = ["prog", "--binary", "b", "--build-id", "x", "--miplib-dir", "d", "--output", "o"]
    common += ["--suite", "propagation", "--time-limit", "30"]
    monkeypatch.setattr("sys.argv", [*common, "--arms", "scheduler", "default"])
    assert parse_args().arms == ["scheduler", "default"]
    monkeypatch.setattr("sys.argv", [*common, "--arms", "restarts"])
    with pytest.raises(SystemExit):
        parse_args()


def test_propagation_arms_pair_each_producer_with_its_neighbours() -> None:
    assert len(PROP_ARMS) == 15
    assert PROP_ARMS["default"] == ()
    substrate = set(PROP_ARMS["baseline"])
    assert set(PROP_ARMS["scheduler"]) - substrate == {"--propagation-scheduler"}
    assert len(PROP_ARMS["scheduler"]) == len(substrate) + 1
    for name in ("cutoff", "inference", "inactive", "tree"):
        added = set(PROP_ARMS[name]) - substrate
        assert added == set(PROP_PRODUCERS[name])
        removed = set(PROP_ARMS["scheduled"]) - set(PROP_ARMS[f"no-{name}"])
        assert removed == set(PROP_PRODUCERS[name])
    assert set(PROP_ARMS["scheduled"]) - set(PROP_ARMS["combined"]) == {"--propagation-scheduler"}
    assert set(PROP_ARMS["rows-cap"]) - set(PROP_ARMS["rows"]) == {
        "--root-cut-propagation-row-budget",
        "600",
    }
    assert set(PROP_SHORT_ANCHORS) <= set(PROP_CORPUS)
    assert set(PROP_PILOT) <= set(PROP_CORPUS)
