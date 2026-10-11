"""Unit tests for Phase 3 evaluation harness and belief experiments."""

from __future__ import annotations

from pathlib import Path
import pytest

from eval.belief_metrics import evaluate_belief_accuracy
from eval.harness import compare, method_by_label, run_one
from search.world_view import BeliefWorldView
from sim.scenario import build_scenario

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TINY = MAPS_DIR / "tiny.json"


def test_phase3_methods_available() -> None:
    """Belief and responder methods are accessible via method_by_label."""
    m_belief = method_by_label("belief")
    assert m_belief.label == "belief"
    assert m_belief.belief_view is True

    m_resp = method_by_label("responder")
    assert m_resp.label == "responder"
    assert m_resp.n_responders == 2


def test_run_one_belief_and_responder() -> None:
    """run_one executes scenarios for belief and responder methods."""
    res_belief = run_one(TINY, n_agents=4, seed=1, method=method_by_label("belief"), max_steps=10)
    assert res_belief.n_agents == 4
    assert res_belief.steps_run > 0

    res_resp = run_one(TINY, n_agents=4, seed=1, method=method_by_label("responder"), max_steps=10)
    # The RunResult counts the 4 evacuees only: the 2 responders are not evacuees (DD-038).
    assert res_resp.n_agents == 4
    assert res_resp.steps_run > 0


def test_compare_with_phase3_methods() -> None:
    """compare aggregates rows for Phase 3 methods."""
    rows = compare(TINY, n_agents=4, n_seeds=2, methods=["belief", "responder"], max_steps=10)
    assert len(rows) == 2
    assert rows[0].method == "belief"
    assert rows[0].belief_view is True
    assert rows[1].method == "responder"
    assert rows[1].n_responders == 2


def test_belief_accuracy_metrics() -> None:
    """evaluate_belief_accuracy produces valid precision, recall, and accuracy numbers."""
    sim = build_scenario(TINY, n_agents=2, seed=1, belief_view=True)
    report = evaluate_belief_accuracy(sim.env, sim.agents[0].view)  # type: ignore

    assert 0.0 <= report.accuracy <= 1.0
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert 0.0 <= report.f1 <= 1.0

