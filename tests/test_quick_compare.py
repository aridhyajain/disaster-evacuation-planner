"""Tests for eval/quick_compare.py: the multi-seed comparison table."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from env.graph import InvalidValueError
from env.hazard import HazardType
from eval.quick_compare import (
    COLUMNS,
    METHODS,
    ComparisonRow,
    Stat,
    compare,
    format_table,
    main,
    run_one,
    split_replans,
)

TINY = Path(__file__).resolve().parent.parent / "maps" / "tiny.json"
LABELS = ["bfs", "ucs", "astar", "static"]


@pytest.fixture(scope="module")
def tiny_rows() -> list[ComparisonRow]:
    """The comparison on tiny with 6 agents and seeds 0 .. 2, computed once per module."""
    return compare(TINY, 6, 3)


def test_rows_cover_the_four_methods(tiny_rows: list[ComparisonRow]) -> None:
    assert [r.method for r in tiny_rows] == LABELS
    assert [(r.planner, r.replan) for r in tiny_rows] == [
        ("bfs", True), ("ucs", True), ("astar", True), ("astar", False),
    ]
    assert all(r.n_seeds == 3 for r in tiny_rows)
    assert [m[0] for m in METHODS] == LABELS


def test_all_columns_are_present_and_defined(tiny_rows: list[ComparisonRow]) -> None:
    keys = [key for key, _, _ in COLUMNS]
    assert len(keys) == 10
    fields = {f.name for f in dataclasses.fields(ComparisonRow)}
    assert set(keys) <= fields
    for row in tiny_rows:
        for key in keys:
            stat = getattr(row, key)
            assert isinstance(stat, Stat)
            assert stat.mean is not None and stat.std is not None and stat.n == 3, key


def test_compare_is_deterministic() -> None:
    assert compare(TINY, 6, 3) == compare(TINY, 6, 3)


def test_the_statistics_are_the_mean_and_sample_std_over_the_seeds(
    tiny_rows: list[ComparisonRow],
) -> None:
    astar = next(r for r in tiny_rows if r.method == "astar")
    results = [run_one(TINY, 6, seed, "astar", True) for seed in range(3)]
    nodes = [r.total_nodes_expanded for r in results]
    assert astar.total_nodes_expanded.mean == pytest.approx(np.mean(nodes))
    assert astar.total_nodes_expanded.std == pytest.approx(np.std(nodes, ddof=1))
    times = [r.worst_evacuation_time for r in results]
    assert astar.worst_evacuation_time.mean == pytest.approx(np.mean(times))
    assert astar.pct_evacuated.mean == pytest.approx(np.mean([r.pct_evacuated for r in results]))


def test_seeds_are_0_to_n_minus_1_and_one_seed_has_zero_std() -> None:
    (row,) = [r for r in compare(TINY, 6, 1) if r.method == "ucs"]
    only = run_one(TINY, 6, 0, "ucs", True)
    assert row.total_wait_steps == Stat(float(only.total_wait_steps), 0.0, 1)


def test_the_static_row_is_the_replan_false_baseline() -> None:
    rows = compare(TINY, 8, 4, hazard_type=HazardType.EARTHQUAKE, n_ignitions=2, max_steps=40)
    static = next(r for r in rows if r.method == "static")
    results = [
        run_one(TINY, 8, s, "astar", False, hazard_type=HazardType.EARTHQUAKE, n_ignitions=2,
                max_steps=40)
        for s in range(4)
    ]
    assert static.replans.mean == pytest.approx(np.mean([split_replans(r)[0] for r in results]))
    assert static.replans.mean == 0.0  # a static agent never replans for a real reason


def test_split_replans_separates_the_no_plan_retries() -> None:
    result = run_one(TINY, 3, 0, "astar", True)
    mixed = dataclasses.replace(
        result, total_replan_events=12, replans_by_reason={"no_plan": 9, "road_blocked": 3}
    )
    assert split_replans(mixed) == (3, 9)
    none = dataclasses.replace(result, total_replan_events=0, replans_by_reason={})
    assert split_replans(none) == (0, 0)


def test_no_plan_retries_are_reported_in_their_own_column() -> None:
    # Earthquake with many ignitions on a 10-road map strands agents: they retry "no_plan".
    kwargs = dict(hazard_type=HazardType.EARTHQUAKE, n_ignitions=5, max_steps=30)
    rows = compare(TINY, 6, 5, **kwargs)
    for row in rows:
        direct = [run_one(TINY, 6, s, row.planner, row.replan, **kwargs) for s in range(5)]
        assert row.replans.mean + row.no_plan_retries.mean == pytest.approx(
            np.mean([r.total_replan_events for r in direct])
        )
        assert row.no_plan_retries.mean == pytest.approx(
            np.mean([r.replans_by_reason.get("no_plan", 0) for r in direct])
        )
    assert any(r.no_plan_retries.mean > 0 for r in rows)  # the test really exercises it
    assert all(r.n_stranded.mean > 0 for r in rows)


def test_undefined_statistic_when_nobody_arrives() -> None:
    rows = compare(TINY, 0, 2)  # no agents: no evacuation time is defined
    assert all(r.mean_evacuation_time == Stat(None, None, 0) for r in rows)
    assert all(r.pct_evacuated == Stat(0.0, 0.0, 2) for r in rows)
    assert "-" in format_table(rows)


def test_compare_validation() -> None:
    with pytest.raises(InvalidValueError, match="n_seeds"):
        compare(TINY, 5, 0)
    with pytest.raises(InvalidValueError, match="n_seeds"):
        compare(TINY, 5, True)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        compare(TINY, -1, 2)
    with pytest.raises(FileNotFoundError):
        compare(TINY.parent / "atlantis.json", 5, 2)


def test_format_table_has_every_column_and_every_method(tiny_rows: list[ComparisonRow]) -> None:
    text = format_table(tiny_rows)
    header = text.splitlines()[0]
    assert header.split()[0] == "method"
    for _, short, long_name in COLUMNS:
        assert short in header
        assert long_name in text  # the legend
    for label in LABELS:
        assert any(line.startswith(label) for line in text.splitlines())
    assert "excluding 'no_plan'" in text


def test_command_line_prints_the_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--map", "tiny", "--agents", "6", "--seeds", "3"]) == 0
    out = capsys.readouterr().out
    assert "map tiny, 6 agents, seeds 0..2" in out
    for _, short, _ in COLUMNS:
        assert short in out
    for label in LABELS:
        assert label in out


def test_command_line_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--map", "tiny", "--agents", "6", "--seeds", "3", "--hazard", "flood"]
    main(argv)
    first = capsys.readouterr().out
    main(argv)
    assert capsys.readouterr().out == first


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--seeds", "0"], "must be an integer >= 1"),
        (["--agents", "-3"], "must be an integer >= 0"),
        (["--map", "atlantis"], "map 'atlantis' not found"),
        (["--hazard", "tornado"], "invalid choice"),
    ],
)
def test_command_line_rejects_bad_arguments(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err
