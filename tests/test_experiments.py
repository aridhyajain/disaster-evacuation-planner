"""Tests for the Phase 3 experiments, ``eval/experiments.py`` (Phase 3 addendum)."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import io
import json
from pathlib import Path

import pytest

from env.graph import InvalidValueError, load_map, map_to_dict
from env.hazard import HazardParams, HazardType
from eval import experiments
from eval.experiments import (
    AGENT_COUNTS,
    BELIEF_METRICS,
    DEFAULT_SENSOR_NOISE,
    GRID_SIZES,
    METHOD_LABELS,
    METHOD_STYLE,
    METRICS,
    NOISE_LEVELS,
    NOISE_METHOD_LABELS,
    NOISE_PLOT_METRICS,
    NOISE_REFERENCE_LABELS,
    PLOT_METRICS,
    SPREAD_PROBS,
    SWEEPS,
    build_sweep,
    grid_recipe,
    main,
    plot_metric,
    publish,
    results_readme,
    run_scenario,
    run_sweep,
    sweep_to_csv,
    sweep_to_dict,
    sweep_to_json,
)
from eval.harness import REGISTRY, method_by_label, run_one

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TIGHT = MAPS_DIR / "city_grid_tight.json"
CAMPUS = MAPS_DIR / "campus.json"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def run_main(arguments: list[str]) -> tuple[int, str]:
    """Run the command line and return ``(exit code, what it printed to stdout)``."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = main(arguments)
    return code, output.getvalue()


@pytest.fixture(scope="module")
def quick(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """One ``--quick`` run of all sweeps: ``(output folder, printed text)``."""
    out = tmp_path_factory.mktemp("quick")
    code, text = run_main(["--quick", "--out", str(out)])
    assert code == 0
    return out, text


def expected_files(name: str) -> list[str]:
    metrics = NOISE_PLOT_METRICS if name == "noise" else PLOT_METRICS
    return [f"{name}.json", f"{name}.csv"] + [f"{name}_{metric}.png" for metric in metrics]


# ------------------------------------------------------------------ what is swept


def test_the_sweeps_and_methods_are_as_documented(tmp_path: Path) -> None:
    assert SWEEPS == ("agent_count", "spread", "map_size", "noise")
    assert METHOD_LABELS == ("static", "astar", "coordinated", "belief", "responder")
    assert NOISE_METHOD_LABELS == ("belief", "responder")
    assert NOISE_REFERENCE_LABELS == ("astar", "coordinated")
    assert AGENT_COUNTS == (50, 100, 150, 200)
    assert SPREAD_PROBS == (0.05, 0.10, 0.15, 0.20)
    assert GRID_SIZES == (6, 8, 10, 14)
    assert NOISE_LEVELS == (0.0, 0.1, 0.2, 0.3, 0.4)
    assert DEFAULT_SENSOR_NOISE == 0.1
    # every method is a harness method, and the belief-based ones of the registry are swept
    belief_based = {method.label for method in REGISTRY if method.belief_view}
    assert belief_based == set(NOISE_METHOD_LABELS) <= set(METHOD_LABELS)
    assert not any(method_by_label(label).belief_view for label in NOISE_REFERENCE_LABELS)
    assert set(METHOD_STYLE) == set(METHOD_LABELS)
    assert len({colour for colour, _, _, _ in METHOD_STYLE.values()}) == len(METHOD_LABELS)

    fire = HazardParams.for_type(HazardType.FIRE)
    agent_count = build_sweep("agent_count", tmp_path)
    assert [point.n_agents for point in agent_count.points] == [50, 100, 150, 200]
    assert all(point.map_path == TIGHT for point in agent_count.points)
    assert agent_count.methods == METHOD_LABELS and agent_count.reference_methods == ()

    spread = build_sweep("spread", tmp_path)
    assert [point.hazard_params.spread_prob for point in spread.points] == [0.05, 0.10, 0.15, 0.20]  # type: ignore[union-attr]
    assert spread.points[1].hazard_params == fire
    assert all(
        dataclasses.replace(point.hazard_params, spread_prob=0.1) == fire  # type: ignore[type-var]
        and point.n_agents == 100 and point.map_path == TIGHT
        for point in spread.points
    )

    noise = build_sweep("noise", tmp_path)
    assert [point.sensor_noise for point in noise.points] == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert noise.methods == NOISE_METHOD_LABELS
    assert noise.reference_methods == NOISE_REFERENCE_LABELS
    assert all(point.n_agents == 100 and point.max_steps == 300 for point in noise.points)

    for spec in (agent_count, spread):
        assert all(point.sensor_noise == DEFAULT_SENSOR_NOISE for point in spec.points)
    with pytest.raises(InvalidValueError):
        build_sweep("alpha", tmp_path)


def test_the_map_size_rule(tmp_path: Path) -> None:
    assert [grid_recipe(size)["n_agents"] for size in GRID_SIZES] == [36, 64, 100, 196]
    assert [grid_recipe(size)["shelter_capacity"] for size in GRID_SIZES] == [13, 23, 35, 69]
    for size in GRID_SIZES:
        recipe = grid_recipe(size)
        ratio = 3 * recipe["shelter_capacity"] / recipe["n_agents"]
        assert 1.05 <= ratio < 1.10  # about 105 % of the agents, never less
    with pytest.raises(InvalidValueError):
        grid_recipe(2)

    spec = build_sweep("map_size", tmp_path)
    assert [point.tick for point in spec.points] == ["6x6", "8x8", "10x10", "14x14"]
    assert [point.n_agents for point in spec.points] == [36, 64, 100, 196]
    assert all(point.map_path.parent == tmp_path / "maps" for point in spec.points)
    for point, size in zip(spec.points, GRID_SIZES):
        graph = load_map(point.map_path)
        assert len(graph.nodes()) == size * size == point.n_agents
        capacity = sum(graph.shelter_capacity(node) for node in graph.shelters())
        assert len(graph.shelters()) == 3 and capacity == 3 * grid_recipe(size)["shelter_capacity"]
    # seeded generation: writing the maps again gives byte-identical files
    again = build_sweep("map_size", tmp_path / "again")
    for first, second in zip(spec.points, again.points):
        assert first.map_path.read_bytes() == second.map_path.read_bytes()
    # the 10x10 point is the layout and capacity of maps/city_grid_tight.json
    generated = map_to_dict(load_map(spec.points[2].map_path))
    tight = map_to_dict(load_map(TIGHT))
    generated.pop("name"), tight.pop("name")
    assert generated == tight


def test_quick_sweeps_have_two_points_and_small_scenarios(tmp_path: Path) -> None:
    for name in SWEEPS:
        spec = build_sweep(name, tmp_path, quick=True)
        assert len(spec.points) == 2
        assert all(point.n_agents <= 36 and point.max_steps == 60 for point in spec.points)
        assert spec.methods == build_sweep(name, tmp_path).methods


# ------------------------------------------------------------------ one run


@pytest.mark.parametrize("label", ["static", "astar", "coordinated", "belief", "responder"])
def test_without_the_swept_settings_a_run_equals_the_harness_run(label: str) -> None:
    """sensor_noise=None and hazard_params=None: exactly ``eval.harness.run_one``."""
    method = method_by_label(label)
    result, accuracy = run_scenario(CAMPUS, 40, 3, method)
    assert result == run_one(CAMPUS, 40, 3, method)
    assert (accuracy is None) == (not method.belief_view)


def test_sensor_noise_reaches_only_the_belief_based_methods() -> None:
    astar = method_by_label("astar")
    assert run_scenario(TIGHT, 30, 2, astar, sensor_noise=0.3)[0] == run_one(TIGHT, 30, 2, astar)
    belief = method_by_label("belief")
    noisy, accuracy = run_scenario(TIGHT, 30, 2, belief, sensor_noise=0.3)
    assert accuracy is not None and all(0.0 <= value <= 1.0 for value in accuracy)
    exact, exact_accuracy = run_scenario(TIGHT, 30, 2, belief, sensor_noise=0.0)
    assert exact_accuracy == (1.0, 1.0, 1.0)
    assert noisy.planner == exact.planner == "belief"


def test_hazard_params_reach_the_run() -> None:
    fire = HazardParams.for_type(HazardType.FIRE)
    astar = method_by_label("astar")
    assert run_scenario(TIGHT, 30, 5, astar, hazard_params=fire)[0] == run_one(TIGHT, 30, 5, astar)
    still = dataclasses.replace(fire, spread_prob=0.0, growth_rate=0.0)
    calm, _ = run_scenario(TIGHT, 30, 5, astar, hazard_params=still)
    assert calm.total_replan_events == 0 and calm.pct_evacuated == 100.0
    with pytest.raises(InvalidValueError):
        run_scenario(TIGHT, 30, 5, "astar")  # type: ignore[arg-type]


def test_belief_accuracy_is_taken_at_the_end_of_the_evacuation() -> None:
    """campus, 150 agents, seed 3, noise 0.4: some agents never arrive and the run lasts
    until max_steps, when every road is blocked and every road is believed blocked. The
    accuracy is the one of the last arrival, not that trivial final state."""
    result, accuracy = run_scenario(CAMPUS, 150, 3, method_by_label("belief"), sensor_noise=0.4)
    assert result.steps_run == 300 and result.pct_evacuated < 100.0
    assert accuracy is not None and accuracy[2] < 0.9


# ------------------------------------------------------------------ the quick run


def test_quick_writes_the_json_csv_and_png_files(quick: tuple[Path, str]) -> None:
    out, text = quick
    for name in SWEEPS:
        for filename in expected_files(name):
            path = out / filename
            assert path.is_file() and path.stat().st_size > 0, filename
            assert f"wrote {path}" in text
            if filename.endswith(".png"):
                assert path.read_bytes().startswith(PNG_SIGNATURE)
                assert path.stat().st_size > 10_000
    assert sorted(p.name for p in (out / "maps").iterdir()) == ["grid_4x4.json", "grid_6x6.json"]
    assert not (out / "README.md").exists()


def test_quick_json_has_mean_std_and_n_for_every_point_and_method(quick: tuple[Path, str]) -> None:
    out, _ = quick
    plain_metrics = [key for key, _, _ in METRICS if key not in BELIEF_METRICS]
    for name in SWEEPS:
        data = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        assert data["sweep"] == name and data["quick"] is True
        assert data["n_seeds"] == 3 and data["seeds"] == "0..2"
        assert data["command"] == f"python -m eval.experiments --sweeps {name} --seeds 3 --quick"
        assert len(data["x_values"]) == 2 == len(data["x_ticks"])
        methods = data["methods"] + data["reference_methods"]
        assert methods == (
            ["belief", "responder", "astar", "coordinated"] if name == "noise" else list(METHOD_LABELS)
        )
        assert [(p["x"], p["method"]) for p in data["points"]] == [
            (x, method) for x in data["x_values"] for method in methods
        ]
        for point in data["points"]:
            belief_based = method_by_label(point["method"]).belief_view
            expected = plain_metrics + (list(BELIEF_METRICS) if belief_based else [])
            assert list(point["stats"]) == expected
            assert point["reference"] == (point["method"] in data["reference_methods"])
            for key in plain_metrics:
                stat = point["stats"][key]
                assert set(stat) == {"mean", "std", "n"}
                if key not in ("mean_evacuation_time", "worst_evacuation_time"):
                    assert stat["n"] == 3 and stat["std"] >= 0.0
            assert 0.0 <= point["stats"]["pct_evacuated"]["mean"] <= 100.0
    noise = json.loads((out / "noise.json").read_text(encoding="utf-8"))
    by_key = {(p["x"], p["method"]): p["stats"] for p in noise["points"]}
    assert by_key[(0.0, "belief")]["belief_f1"] == {"mean": 1.0, "std": 0.0, "n": 3}
    assert by_key[(0.3, "belief")]["belief_f1"]["mean"] < 1.0
    # the true-state reference methods are the same runs at every noise level
    assert by_key[(0.0, "astar")] == by_key[(0.3, "astar")]
    assert by_key[(0.0, "coordinated")] == by_key[(0.3, "coordinated")]


def test_quick_csv_has_the_same_numbers_as_the_json(quick: tuple[Path, str]) -> None:
    out, _ = quick
    for name in SWEEPS:
        data = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        with (out / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(data["points"])
        for row, point in zip(rows, data["points"]):
            assert row["sweep"] == name and row["method"] == point["method"]
            assert float(row["x"]) == point["x"] and int(row["n_seeds"]) == 3
            for key, _, _ in METRICS:
                stat = point["stats"].get(key)
                if stat is None or stat["mean"] is None:
                    assert row[f"{key}_mean"] == "" and row[f"{key}_std"] == ""
                else:
                    assert float(row[f"{key}_mean"]) == stat["mean"]
                    assert float(row[f"{key}_std"]) == stat["std"]
                    assert int(row[f"{key}_n"]) == stat["n"]


def test_the_same_call_twice_gives_identical_json_and_csv(
    quick: tuple[Path, str], tmp_path: Path
) -> None:
    out, _ = quick
    code, _ = run_main(["--quick", "--out", str(tmp_path)])
    assert code == 0
    for name in SWEEPS:
        for suffix in ("json", "csv"):
            first = (out / f"{name}.{suffix}").read_bytes()
            assert first == (tmp_path / f"{name}.{suffix}").read_bytes(), f"{name}.{suffix}"


def test_progress_and_tables_are_printed(quick: tuple[Path, str]) -> None:
    _, text = quick
    assert "4 sweep(s), seeds 0..2 (quick)" in text
    for name in SWEEPS:
        assert f"[{name} 1/2]" in text and f"[{name} 2/2]" in text
    assert text.count("expected total duration: about") == 1
    assert text.index("[agent_count 1/2]") < text.index("expected total duration") < text.index(
        "[agent_count 2/2]"
    )
    assert "%evac" in text and "belief_F1" in text and "total runtime:" in text


# ------------------------------------------------------------------ python interface


def test_run_sweep_is_deterministic_and_serialises(tmp_path: Path) -> None:
    spec = build_sweep("noise", tmp_path, quick=True)
    seen: list[int] = []
    first = run_sweep(spec, 2, quick=True, on_point=lambda index, seconds: seen.append(index))
    second = run_sweep(spec, 2, quick=True)
    assert seen == [0, 1]
    assert sweep_to_json(first) == sweep_to_json(second)
    assert sweep_to_csv(first) == sweep_to_csv(second)
    assert json.loads(sweep_to_json(first)) == sweep_to_dict(first)
    stat = first.stat(0.0, "belief", "belief_f1")
    assert stat is not None and stat.n == 2
    assert first.stat(0.0, "astar", "belief_f1") is None
    assert first.stat(9.9, "belief", "pct_evacuated") is None
    for bad in (0, 1.5, True):
        with pytest.raises(InvalidValueError):
            run_sweep(spec, bad)  # type: ignore[arg-type]


def test_plot_metric_writes_a_png(tmp_path: Path) -> None:
    result = run_sweep(build_sweep("noise", tmp_path, quick=True), 2, quick=True)
    path = tmp_path / "plots" / "f1.png"
    plot_metric(result, "belief_f1", path)
    assert path.read_bytes().startswith(PNG_SIGNATURE)
    with pytest.raises(InvalidValueError):
        plot_metric(result, "peak_congestion", tmp_path / "x.png")


def test_publish_copies_the_files_and_writes_the_readme(
    quick: tuple[Path, str], tmp_path: Path
) -> None:
    out, _ = quick
    files = [out / filename for name in ("spread", "noise") for filename in expected_files(name)]
    results = tmp_path / "results"
    published = publish(files, results)
    assert [path.name for path in published] == [path.name for path in files] + ["README.md"]
    for path in files:
        assert (results / path.name).read_bytes() == path.read_bytes()
    readme = (results / "README.md").read_text(encoding="utf-8")
    assert readme == results_readme(results)
    for path in files:
        assert f"`{path.name}`" in readme
    assert "python -m eval.experiments --sweeps noise --seeds 3 --quick" in readme
    assert "agent_count" not in readme  # only the sweeps that are in the folder
    assert "| noise | method | %evac | mean_t | worst_t | wait_steps | cap_viol | belief_F1 |" in readme


# ------------------------------------------------------------------ command line errors


@pytest.mark.parametrize(
    "arguments",
    [
        ["--sweeps", "alpha"],
        ["--sweeps", "noise,noise"],
        ["--sweeps", ","],
        ["--seeds", "0"],
        ["--quick", "--publish"],
        ["--bogus"],
    ],
)
def test_command_line_rejects_bad_arguments(
    arguments: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments + ["--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_unwritable_output_folder_gives_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    assert main(["--quick", "--sweeps", "noise", "--seeds", "1", "--out", str(blocker)]) == 1
    assert "error" in capsys.readouterr().err


def test_the_module_has_no_pyplot_and_no_window() -> None:
    source = Path(experiments.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any("pyplot" in line for line in imports)
    assert "from matplotlib.backends.backend_agg import FigureCanvasAgg" in imports
    assert ".show(" not in source
