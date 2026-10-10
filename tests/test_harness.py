"""Tests for eval/harness.py: the Phase 2 evaluation harness (extends quick_compare)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from env.graph import InvalidValueError
from env.hazard import HazardType
from eval import quick_compare
from eval.harness import (
    COLUMNS,
    METHODS,
    HarnessRow,
    Method,
    aggregate,
    compare,
    format_table,
    main,
    method_by_label,
    rows_to_json,
    run_all,
    run_one,
)
from eval.quick_compare import ComparisonRow, Stat
from sim.scenario import build_scenario

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TINY = MAPS_DIR / "tiny.json"
LABELS = ["bfs", "ucs", "astar", "static", "coordinated"]


@pytest.fixture(scope="module")
def tiny_rows() -> list[HarnessRow]:
    """The harness on tiny with 6 agents and seeds 0 .. 2, computed once per module."""
    return compare(TINY, 6, 3)


def test_methods_extend_those_of_quick_compare() -> None:
    assert [m.label for m in METHODS] == LABELS
    assert [(m.label, m.planner, m.replan) for m in METHODS[:4]] == list(quick_compare.METHODS)
    assert METHODS[4] == Method("coordinated", "astar", True, coordinated=True)
    assert not any(m.coordinated for m in METHODS[:4])
    assert method_by_label("static") == METHODS[3]
    with pytest.raises(InvalidValueError, match="unknown method"):
        method_by_label("dfs")


def test_columns_extend_those_of_quick_compare() -> None:
    assert COLUMNS[:10] == quick_compare.COLUMNS  # same keys, headers and meanings
    assert [key for key, _, _ in COLUMNS[10:]] == ["mean_exposure", "mean_congestion"]
    fields = {f.name for f in dataclasses.fields(HarnessRow)}
    assert {key for key, _, _ in COLUMNS} <= fields
    assert issubclass(HarnessRow, ComparisonRow)


def test_rows_cover_every_method_in_order(tiny_rows: list[HarnessRow]) -> None:
    assert [r.method for r in tiny_rows] == LABELS
    assert [r.coordinated for r in tiny_rows] == [False] * 4 + [True]
    for row in tiny_rows:
        assert row.n_seeds == 3
        for key, _, _ in COLUMNS:
            stat = getattr(row, key)
            assert isinstance(stat, Stat) and stat.n == 3, (row.method, key)


def test_baseline_rows_equal_quick_compare(tiny_rows: list[HarnessRow]) -> None:
    for mine, theirs in zip(tiny_rows[:4], quick_compare.compare(TINY, 6, 3)):
        for field in dataclasses.fields(ComparisonRow):
            assert getattr(mine, field.name) == getattr(theirs, field.name), field.name


def test_the_coordinated_row_is_the_coordinated_scenario(tiny_rows: list[HarnessRow]) -> None:
    row = tiny_rows[4]
    results = [build_scenario(TINY, 6, seed, coordinated=True).run() for seed in range(3)]
    assert row.pct_evacuated.mean == pytest.approx(np.mean([r.pct_evacuated for r in results]))
    assert row.mean_exposure.mean == pytest.approx(np.mean([r.mean_exposure for r in results]))
    assert row.shelter_capacity_violations.mean == 0.0
    assert row == aggregate(METHODS[4], results)


def test_run_one_and_run_all() -> None:
    method = method_by_label("coordinated")
    single = run_one(TINY, 6, 1, method)
    assert single == build_scenario(TINY, 6, 1, coordinated=True).run()
    runs = run_all(TINY, 6, 2, methods=["coordinated", "astar"])
    assert list(runs) == ["coordinated", "astar"]
    assert runs["coordinated"][1] == single
    assert runs["astar"][0] == build_scenario(TINY, 6, 0).run()
    with pytest.raises(InvalidValueError, match="Method"):
        run_one(TINY, 6, 1, "astar")  # type: ignore[arg-type]


def test_a_subset_of_methods_and_options_reach_every_run() -> None:
    kwargs = dict(hazard_type=HazardType.EARTHQUAKE, n_ignitions=2, max_steps=40, cutoff=5,
                  vulnerable_share=0.5)
    rows = compare(TINY, 8, 2, methods=["astar", "coordinated"], **kwargs)  # type: ignore[arg-type]
    assert [r.method for r in rows] == ["astar", "coordinated"]
    direct = [
        build_scenario(TINY, 8, s, hazard_type=HazardType.EARTHQUAKE, n_ignitions=2,
                       max_steps=40, cutoff=5, vulnerable_share=0.5, coordinated=True).run()
        for s in range(2)
    ]
    assert rows[1] == aggregate(METHODS[4], direct)


def test_compare_is_deterministic() -> None:
    assert compare(TINY, 5, 2) == compare(TINY, 5, 2)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_seeds": 0}, "n_seeds"),
        ({"n_seeds": True}, "n_seeds"),
        ({"methods": []}, "methods is empty"),
        ({"methods": ["astar", "astar"]}, "must not repeat"),
        ({"methods": ["dijkstra"]}, "unknown method"),
    ],
)
def test_validation(kwargs: dict[str, object], message: str) -> None:
    args = {"n_seeds": 2, **kwargs}
    with pytest.raises(InvalidValueError, match=message):
        compare(TINY, 5, **args)  # type: ignore[arg-type]


def test_format_table_and_json(tiny_rows: list[HarnessRow]) -> None:
    text = format_table(tiny_rows)
    header = text.splitlines()[0]
    for _, short, long_name in COLUMNS:
        assert short in header and long_name in text
    for label in LABELS:
        assert any(line.startswith(label) for line in text.splitlines())
    data = json.loads(rows_to_json(tiny_rows))
    assert [d["method"] for d in data] == LABELS
    assert data[4]["coordinated"] is True
    assert set(data[0]["mean_exposure"]) == {"mean", "std", "n"}


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "rows.json"
    argv = ["--map", "tiny", "--agents", "6", "--seeds", "3", "--json", str(target)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "map tiny, 6 agents, seeds 0..2" in out and "coordinated" in out
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(
        rows_to_json(compare(TINY, 6, 3))
    )
    assert main(["--map", "tiny", "--agents", "4", "--seeds", "2", "--methods",
                 "static, coordinated", "--vulnerable", "0.3"]) == 0
    out = capsys.readouterr().out
    assert "vulnerable share 0.3" in out
    # Lines: header, blank, column header, separator, then one row per method.
    lines = [line.split()[0] for line in out.splitlines()[4:6]]
    assert lines == ["static", "coordinated"]


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--seeds", "0"], "must be an integer >= 1"),
        (["--methods", "dfs"], "unknown method"),
        (["--map", "atlantis"], "map 'atlantis' not found"),
        (["--vulnerable", "2"], "between 0 and 1"),
    ],
)
def test_command_line_rejects_bad_arguments(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_an_unwritable_json_gives_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    argv = ["--map", "tiny", "--agents", "2", "--seeds", "1", "--json", str(blocker / "r.json")]
    assert main(argv) == 1
    assert capsys.readouterr().err.startswith("error:")
