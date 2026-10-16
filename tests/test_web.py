"""Tests for the replay website (web/): recorded runs, exporter and local server."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from web import export_runs
from web.serve import make_server

WEB = Path(__file__).resolve().parent.parent / "web"
RUNS = json.loads((WEB / "runs.json").read_text(encoding="utf-8"))


def test_runs_json_has_every_combination() -> None:
    expected = {
        f"{m}|{n}|{s}"
        for m in export_runs.METHODS
        for n in export_runs.AGENT_COUNTS
        for s in export_runs.SEEDS
    }
    assert set(RUNS["runs"]) == expected


@pytest.mark.parametrize("key", sorted(RUNS["runs"]))
def test_recorded_run_is_consistent(key: str) -> None:
    run = RUNS["runs"][key]
    n_roads = len(RUNS["map"]["edges"])
    n_shelters = len(RUNS["map"]["shelters"])
    frames, m = run["frames"], run["m"]
    assert frames[0]["t"] == 0 and frames[0]["n"] == 0
    for f in frames:
        assert len(f["a"]) % 3 == 0
        assert all(0 <= i < n_roads for i in f["b"])
        assert all(0 <= i < n_roads for i, _ in f["h"])
        assert len(f["l"]) == n_shelters and sum(f["l"]) == f["n"]
    # The last frame is the end state, so it agrees with the run's own metrics.
    assert frames[-1]["n"] == m["arrived"]
    assert m["arrived"] + m["stranded"] <= m["n"]


def test_export_reproduces_the_committed_run() -> None:
    """The simulator is seeded, so exporting again gives exactly what is committed."""
    key = "coordinated|50|3"
    fresh = export_runs.record_run(export_runs.MAP_PATH, 50, 3, **export_runs.METHODS["coordinated"])
    assert fresh == RUNS["runs"][key]


def test_local_server_serves_page_data_and_plots() -> None:
    server = make_server(port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for path in ("web/index.html", "web/runs.json", "docs/results/noise_belief_f1.png"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=10) as r:
                assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()
