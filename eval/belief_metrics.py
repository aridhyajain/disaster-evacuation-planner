"""Metrics for evaluating road blockage belief accuracy against ground truth (Phase 3).

Computes precision, recall, accuracy, and F1 score of blockage detection
by comparing an agent's BeliefWorldView against the Environment's true state.

Full reference documentation: ``eval/belief_metrics.txt``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from env.environment import Environment
from env.graph import EdgeKey, InvalidValueError, edge_key
from search.world_view import BeliefWorldView


@dataclass(frozen=True)
class BeliefAccuracyReport:
    """Evaluation metrics for belief quality against ground truth.

    Attributes:
        tp: True positives (believed blocked & truly blocked).
        fp: False positives (believed blocked & truly clear).
        tn: True negatives (believed clear & truly clear).
        fn: False negatives (believed clear & truly blocked).
        accuracy: (TP + TN) / Total.
        precision: TP / (TP + FP) or 1.0 if denominator is 0.
        recall: TP / (TP + FN) or 1.0 if denominator is 0.
        f1: Harmonic mean of precision and recall.
    """

    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float


def evaluate_belief_accuracy(env: Environment, view: BeliefWorldView) -> BeliefAccuracyReport:
    """Compare a BeliefWorldView against true environment blockages.

    Args:
        env: The Environment containing ground truth hazards.
        view: The BeliefWorldView whose beliefs are being evaluated.

    Returns:
        BeliefAccuracyReport with classification metrics.
    """
    if not isinstance(env, Environment):
        raise InvalidValueError(f"env must be an Environment, got {env!r}")
    if not isinstance(view, BeliefWorldView):
        raise InvalidValueError(f"view must be a BeliefWorldView, got {view!r}")

    blocked = {edge_key(u, v) for u, v in env.graph.edges() if env.is_blocked(u, v)}
    return score_blocked_beliefs(env.graph.edges(), blocked, view)


def score_blocked_beliefs(
    edges: Iterable[EdgeKey], truly_blocked: Iterable[EdgeKey], view: BeliefWorldView
) -> BeliefAccuracyReport:
    """Compare a BeliefWorldView against a given set of truly blocked roads.

    The same counts and scores as ``evaluate_belief_accuracy``, for a true state that is
    handed in instead of read from an ``Environment`` (for example the state of an earlier
    timestep).

    Args:
        edges: Every road to score.
        truly_blocked: The roads that are blocked in truth (roads outside ``edges`` are ignored).
        view: The BeliefWorldView whose beliefs are being evaluated.

    Returns:
        BeliefAccuracyReport with classification metrics.
    """
    if not isinstance(view, BeliefWorldView):
        raise InvalidValueError(f"view must be a BeliefWorldView, got {view!r}")
    blocked = {edge_key(u, v) for u, v in truly_blocked}
    tp = fp = tn = fn = 0

    for u, v in edges:
        true_blocked = edge_key(u, v) in blocked
        believed_blocked = view.is_blocked(u, v)

        if believed_blocked and true_blocked:
            tp += 1
        elif believed_blocked and not true_blocked:
            fp += 1
        elif not believed_blocked and not true_blocked:
            tn += 1
        else:
            fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return BeliefAccuracyReport(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )

