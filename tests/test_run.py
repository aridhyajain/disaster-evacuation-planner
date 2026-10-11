"""Tests for sim/run.py: the command-line entry point, called through main(argv)."""

from __future__ import annotations

import dataclasses
import gc
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import pytest
from PIL import Image

from env.hazard import HazardParams, HazardType
from sim.run import MAPS_DIR, available_maps, main, resolve_map_path
from sim.scenario import build_scenario

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL = ["--map", "tiny", "--agents", "6", "--seed", "1", "--max-steps", "60"]


def test_main_runs_on_tiny_and_prints_the_key_metrics(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(SMALL) == 0
    out = capsys.readouterr().out
    for key in (
        "evacuated", "evacuation time", "stranded at the end", "waiting", "congestion",
        "shelters (load/cap)", "capacity violations", "planning", "search effort",
        "hazard exposure", "steps run", "6/6 (100.0 %)", "planner    astar, replanning on",
    ):
        assert key in out, key
    assert "wrote" not in out  # no files unless asked


def test_the_printed_numbers_are_those_of_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(SMALL) == 0
    out = capsys.readouterr().out
    result = build_scenario(REPO_ROOT / "maps" / "tiny.json", 6, 1, max_steps=60).run()
    assert f"{result.n_arrived}/6" in out
    assert f"worst {result.worst_evacuation_time}" in out
    assert f"{result.total_nodes_expanded} nodes expanded" in out
    assert f"steps run              {result.steps_run}" in out


def test_main_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    main(SMALL)
    first = capsys.readouterr().out
    main(SMALL)
    assert capsys.readouterr().out == first


def test_json_png_and_gif_are_written_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_path, png_path, gif_path = (tmp_path / "out" / n for n in ("r.json", "f.png", "a.gif"))
    argv = SMALL + ["--json", str(json_path), "--png", str(png_path), "--gif", str(gif_path)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    for path in (json_path, png_path, gif_path):
        assert path.is_file() and path.stat().st_size > 0
        assert str(path) in out
    assert png_path.read_bytes()[:4] == b"\x89PNG"
    assert gif_path.read_bytes()[:4] == b"GIF8"
    expected = build_scenario(REPO_ROOT / "maps" / "tiny.json", 6, 1, max_steps=60).run()
    assert json.loads(json_path.read_text(encoding="utf-8")) == expected.to_dict()


def gif_frames(path: Path) -> int:
    """Number of frames of a GIF file."""
    with Image.open(path) as image:
        return int(getattr(image, "n_frames", 1))


def test_gif_step_uses_every_nth_frame_and_always_the_last(tmp_path: Path) -> None:
    tiny = REPO_ROOT / "maps" / "tiny.json"
    crowd = ["--map", "tiny", "--agents", "40", "--seed", "2", "--max-steps", "60"]
    assert build_scenario(tiny, 6, 1, max_steps=60).run().steps_run == 4  # SMALL: t = 0 .. 3
    assert build_scenario(tiny, 40, 2, max_steps=60).run().steps_run == 10  # crowd: t = 0 .. 9
    every, fourth, huge = (tmp_path / n for n in ("every.gif", "fourth.gif", "huge.gif"))
    assert main(SMALL + ["--gif", str(every)]) == 0  # default: --gif-step 1
    assert main(crowd + ["--gif", str(fourth), "--gif-step", "4"]) == 0
    assert main(SMALL + ["--gif", str(huge), "--gif-step", "1000"]) == 0
    assert gif_frames(every) == 4  # every timestep
    assert gif_frames(fourth) == 4  # timesteps 0, 4, 8 and the last one, 9
    assert gif_frames(huge) == 2  # the first and the last timestep


def test_gif_step_is_passed_to_save_gif_and_does_not_change_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import viz.animate

    calls: list[dict[str, Any]] = []

    def fake_save_gif(path: Path, graph: Any, trace: Any, **kwargs: Any) -> Path:
        calls.append({"path": path, "frames": len(trace), **kwargs})
        return Path(path)

    monkeypatch.setattr(viz.animate, "save_gif", fake_save_gif)
    target = tmp_path / "a.gif"
    assert main(SMALL + ["--gif", str(target)]) == 0
    plain = capsys.readouterr().out
    assert main(SMALL + ["--gif", str(target), "--gif-step", "7"]) == 0
    stepped = capsys.readouterr().out
    assert [call["frame_step"] for call in calls] == [1, 7]
    assert calls[0]["frames"] == calls[1]["frames"]  # the whole trace is handed over
    assert plain == stepped  # the summary (the run itself) is unaffected


def test_gif_step_without_gif_is_accepted_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(SMALL + ["--gif-step", "3"]) == 0
    assert "wrote" not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_only_the_requested_outputs_are_written(tmp_path: Path) -> None:
    assert main(SMALL + ["--json", str(tmp_path / "only.json")]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["only.json"]


def test_no_window_without_animate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    def fail() -> None:
        raise AssertionError("an interactive window was opened without --animate")

    monkeypatch.setattr(plt, "show", fail)
    assert main(SMALL + ["--png", str(tmp_path / "f.png"), "--gif", str(tmp_path / "a.gif")]) == 0


@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")
def test_animate_opens_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    shown: list[int] = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(len(plt.get_fignums())))
    assert main(SMALL + ["--animate"]) == 0
    assert shown == [1]  # one figure, shown once
    plt.close("all")
    gc.collect()  # the stubbed show() rendered nothing; collect while the warning is filtered


def test_zero_agents_still_writes_a_png(tmp_path: Path) -> None:
    target = tmp_path / "empty.png"
    assert main(["--map", "tiny", "--agents", "0", "--png", str(target)]) == 0
    assert target.stat().st_size > 0


def test_static_flag_is_the_static_route_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "s.json"
    argv = ["--map", "campus", "--agents", "30", "--seed", "3", "--static", "--json", str(target)]
    assert main(argv) == 0
    assert "static route (no replanning)" in capsys.readouterr().out
    expected = build_scenario(REPO_ROOT / "maps" / "campus.json", 30, 3, replan=False).run()
    assert json.loads(target.read_text(encoding="utf-8")) == expected.to_dict()


def test_hazard_options_override_the_preset(tmp_path: Path) -> None:
    target = tmp_path / "h.json"
    argv = [
        "--map", "city_grid", "--agents", "20", "--seed", "2", "--hazard", "flood",
        "--ignitions", "3", "--spread", "0.4", "--growth", "0.2", "--planner", "ucs",
        "--max-steps", "80", "--cutoff", "30", "--json", str(target),
    ]
    assert main(argv) == 0
    params = dataclasses.replace(
        HazardParams.for_type(HazardType.FLOOD), spread_prob=0.4, growth_rate=0.2
    )
    expected = build_scenario(
        REPO_ROOT / "maps" / "city_grid.json", 20, 2, hazard_type=HazardType.FLOOD,
        n_ignitions=3, hazard_params=params, planner="ucs", max_steps=80, cutoff=30,
    ).run()
    got = json.loads(target.read_text(encoding="utf-8"))
    assert got == expected.to_dict()
    assert got["cutoff"] == 30 and got["planner"] == "ucs" and got["seed"] == 2


def test_the_map_can_be_a_path(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--map", str(MAPS_DIR / "tiny.json"), "--agents", "3"]) == 0
    assert "map        tiny" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--planner", "dijkstra"], "invalid choice: 'dijkstra'"),
        (["--hazard", "tornado"], "invalid choice: 'tornado'"),
        (["--agents", "-1"], "must be an integer >= 0"),
        (["--agents", "many"], "not an integer"),
        (["--seed", "-5"], "must be an integer >= 0"),
        (["--max-steps", "0"], "must be an integer >= 1"),
        (["--cutoff", "-1"], "must be an integer >= 0"),
        (["--spread", "1.5"], "between 0 and 1"),
        (["--growth", "-0.1"], "between 0 and 1"),
        (["--spread", "nan"], "between 0 and 1"),
        (["--map", "no_such_map"], "map 'no_such_map' not found"),
        (["--gif", "run.png"], "ending in .gif"),
        (["--gif-step", "0"], "must be an integer >= 1"),
        (["--gif-step", "-2"], "must be an integer >= 1"),
        (["--gif-step", "2.5"], "not an integer"),
        (["--png", "frame.gif"], "ending in .png"),
        (["--no-such-option"], "unrecognized arguments"),
    ],
)
def test_bad_arguments_are_rejected_with_a_clear_message(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--map", "tiny"] + argv if "--map" not in argv else argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""  # nothing is run
    assert message in captured.err
    assert "usage:" in captured.err


def test_the_message_for_an_unknown_map_lists_the_available_maps(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--map", "atlantis"]) == 2
    err = capsys.readouterr().err
    for name in ("campus", "city_grid", "city_grid_overfull", "city_grid_tight", "tiny"):
        assert name in err


def test_a_value_the_scenario_rejects_is_reported_not_raised(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--map", "tiny", "--ignitions", "999"]) == 2  # more than 10 roads
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.out == ""


def test_an_unwritable_output_gives_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")  # a FILE where the output folder should be
    assert main(SMALL + ["--json", str(blocker / "r.json")]) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_help_exits_with_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    assert "--map" in capsys.readouterr().out


# ------------------------------------------------------------------ map resolution


def test_resolve_map_path_by_name_and_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the repository's maps/ must be found from anywhere
    assert resolve_map_path("tiny") == MAPS_DIR / "tiny.json"
    assert resolve_map_path(MAPS_DIR / "campus.json") == MAPS_DIR / "campus.json"
    assert resolve_map_path("maps/city_grid.json") == REPO_ROOT / "maps" / "city_grid.json"
    own = tmp_path / "mine.json"
    own.write_text((MAPS_DIR / "tiny.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert resolve_map_path("mine.json") == Path("mine.json")
    assert resolve_map_path(str(own)) == own


def test_resolve_map_path_unknown_raises() -> None:
    with pytest.raises(FileNotFoundError, match="available maps"):
        resolve_map_path("atlantis")
    with pytest.raises(FileNotFoundError):
        resolve_map_path("maps/atlantis.json")


def test_available_maps_lists_the_sample_maps() -> None:
    assert {
        "tiny", "campus", "city_grid", "city_grid_tight", "city_grid_overfull"
    } <= set(available_maps())


# ------------------------------------------------------------------ python -m sim.run


def test_runs_as_a_module() -> None:
    done: Any = subprocess.run(
        [sys.executable, "-m", "sim.run", "--map", "tiny", "--agents", "3", "--seed", "0"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "Disaster evacuation run" in done.stdout


# ------------------------------------------------------------------ Phase 2: --coordinated, --vulnerable


def test_coordinated_flag_runs_the_coordinated_method(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "c.json"
    argv = ["--map", "city_grid_tight", "--agents", "100", "--seed", "7", "--coordinated",
            "--json", str(target)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "planner    coordinated, space-time A*, reservations, shelter admission" in out
    assert "capacity violations    0 agents beyond capacity" in out
    expected = build_scenario(REPO_ROOT / "maps" / "city_grid_tight.json", 100, 7,
                              coordinated=True).run()
    assert json.loads(target.read_text(encoding="utf-8")) == expected.to_dict()


def test_vulnerable_option_reaches_the_scenario(tmp_path: Path) -> None:
    target = tmp_path / "v.json"
    assert main(SMALL + ["--vulnerable", "0.5", "--coordinated", "--json", str(target)]) == 0
    expected = build_scenario(REPO_ROOT / "maps" / "tiny.json", 6, 1, max_steps=60,
                              coordinated=True, vulnerable_share=0.5).run()
    assert json.loads(target.read_text(encoding="utf-8")) == expected.to_dict()


@pytest.mark.parametrize(
    "argv",
    [
        ["--coordinated", "--static"],
        ["--coordinated", "--planner", "ucs"],
    ],
)
def test_coordinated_conflicts_are_reported(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(SMALL + argv) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "coordinated" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("value", ["1.5", "-0.1", "half"])
def test_bad_vulnerable_share_is_rejected(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(SMALL + ["--vulnerable", value]) == 2
    assert "--vulnerable" in capsys.readouterr().err


def test_belief_and_responders_options_reach_scenario(tmp_path: Path) -> None:
    target = tmp_path / "br.json"
    assert main(SMALL + ["--belief", "--responders", "2", "--json", str(target)]) == 0
    expected = build_scenario(REPO_ROOT / "maps" / "tiny.json", 6, 1, max_steps=60,
                              belief_view=True, n_responders=2).run()
    assert json.loads(target.read_text(encoding="utf-8")) == expected.to_dict()

