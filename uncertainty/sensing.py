"""Noisy road sensors and the belief update that feeds a ``BeliefWorldView`` (Phase 3 addendum).

This is the part of the uncertainty pipeline that turns the TRUE road state into what the
planners are allowed to see:

    true blocked / not blocked            (Environment, read by the sensors only)
        -> SensorNetwork.sense            one noisy SensorReport per road and timestep
        -> BeliefTracker.update           P(blocked | reports so far), by likelihood weighting
        -> BeliefWorldView.set_risk       what risk(u, v) / is_blocked(u, v) return

``BeliefSensing`` bundles the two steps; the simulation engine calls ``observe(env)`` once
per timestep, before the agents decide (``Simulation(sensing=...)``).

The belief is ONE shared estimate for the whole run (a fusion centre): every agent of a
scenario holds the same ``BeliefWorldView``. All randomness comes from the two Generators
handed in (sensor noise and likelihood-weighting samples); the environment's Generator is
never used.

Full reference documentation: ``uncertainty/sensing.txt``.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from env.environment import Environment
from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, edge_key
from env.hazard import HazardType
from search.world_view import BeliefWorldView
from uncertainty.bayes_net import BayesNetParams, RoadBeliefNetwork, SensorReport

# Largest sensor noise accepted: at 0.5 a report says nothing about the road.
MAX_SENSOR_NOISE = 0.5

# Likelihood-weighting particles per road and timestep.
DEFAULT_LW_SAMPLES = 500


def noise_params(noise: float, base: BayesNetParams = BayesNetParams()) -> BayesNetParams:
    """The network parameters of a sensor with noise level ``noise``.

    ``sensor_true_positive = 1 - noise`` and ``sensor_false_positive = noise``: the sensor
    gives the wrong answer with probability ``noise`` whatever the true state. Every other
    field is taken from ``base``.

    Raises:
        InvalidValueError: If ``noise`` is not a number in [0, 0.5] or ``base`` is not a
            ``BayesNetParams``.
    """
    valid = isinstance(noise, Real) and not isinstance(noise, bool) and math.isfinite(noise)
    if not valid or not 0.0 <= noise <= MAX_SENSOR_NOISE:
        raise InvalidValueError(
            f"sensor noise must be a number in [0, {MAX_SENSOR_NOISE}], got {noise!r}"
        )
    if not isinstance(base, BayesNetParams):
        raise InvalidValueError(f"base must be a BayesNetParams, got {base!r}")
    return dataclasses.replace(
        base, sensor_true_positive=1.0 - float(noise), sensor_false_positive=float(noise)
    )


def _require_generator(name: str, rng: object) -> np.random.Generator:
    """Return ``rng`` if it is a ``numpy.random.Generator``, else raise."""
    if not isinstance(rng, np.random.Generator):
        raise InvalidValueError(f"{name} must be a numpy.random.Generator, got {rng!r}")
    return rng


class SensorNetwork:
    """One noisy blocked / not-blocked sensor on every road of a map.

    A sensor on a blocked road reports "blocked" with probability ``true_positive``; a
    sensor on a road that is not blocked reports "blocked" with probability
    ``false_positive``. The sensors of one timestep are independent of each other and of
    every earlier timestep.
    """

    def __init__(
        self,
        graph: RoadGraph,
        rng: np.random.Generator,
        true_positive: float,
        false_positive: float,
    ) -> None:
        """Create the sensors of ``graph``.

        Args:
            graph: The road graph (only its list of roads is used).
            rng: The SENSOR Generator. One ``rng.random(number of roads)`` draw per
                ``sense`` call.
            true_positive: P(report blocked | road blocked), in [0, 1].
            false_positive: P(report blocked | road not blocked), in [0, 1].

        Raises:
            InvalidValueError: For an argument of the wrong type or out of range.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        self._rng = _require_generator("rng", rng)
        # BayesNetParams validates the two probabilities.
        params = BayesNetParams(
            sensor_true_positive=true_positive, sensor_false_positive=false_positive
        )
        self._true_positive = params.sensor_true_positive
        self._false_positive = params.sensor_false_positive
        self._edges: tuple[EdgeKey, ...] = tuple(sorted(graph.edges()))

    @property
    def true_positive(self) -> float:
        """P(report blocked | road blocked)."""
        return self._true_positive

    @property
    def false_positive(self) -> float:
        """P(report blocked | road not blocked)."""
        return self._false_positive

    @property
    def edges(self) -> tuple[EdgeKey, ...]:
        """The roads that carry a sensor, in report order (sorted ``edge_key``)."""
        return self._edges

    def sense(self, env: Environment) -> tuple[SensorReport, ...]:
        """Read every sensor once: one ``SensorReport`` per road, in sorted road order.

        Reads the TRUE blocked state of ``env`` (this is the sensor, not a planner) and
        advances the sensor Generator by exactly one draw of ``len(edges)`` numbers, whatever
        the state of the roads.

        Raises:
            InvalidValueError: If ``env`` is not an ``Environment``.
        """
        if not isinstance(env, Environment):
            raise InvalidValueError(f"env must be an Environment, got {env!r}")
        draws = self._rng.random(len(self._edges))
        reports: list[SensorReport] = []
        for key, draw in zip(self._edges, draws):
            rate = self._true_positive if env.is_blocked(*key) else self._false_positive
            reports.append(SensorReport(edge=key, blocked=bool(draw < rate)))
        return tuple(reports)


class BeliefTracker:
    """Keeps P(blocked) of every road in a ``BeliefWorldView`` up to date from sensor reports.

    One ``update`` is one step of a Bayes filter per road:

    1. PRIOR. The larger of (a) the belief of the previous timestep and (b) the network's
       ``prior_prob(k)``, where ``k`` is the number of neighbouring roads that were believed
       blocked (the hazard-spread term). The result is kept inside
       ``[prior_blocked, 1 - prior_blocked]``, so no run of reports can freeze a belief at 0
       or 1: a blocked road can be cleared and a clear road can catch fire.
    2. POSTERIOR. A ``RoadBeliefNetwork`` with that prior conditions it on the road's
       report(s) of this timestep with ``likelihood_weighting``.

    All roads are updated from the beliefs of the previous timestep (synchronous), in the
    order of the reports. The spread term does not compound from step to step: it is a floor
    under the prior, not an increment (see DD-039).
    """

    def __init__(
        self,
        graph: RoadGraph,
        view: BeliefWorldView,
        params: BayesNetParams,
        rng: np.random.Generator,
        hazard_type: HazardType | None = None,
        n_samples: int = DEFAULT_LW_SAMPLES,
    ) -> None:
        """Create a tracker that writes into ``view``.

        Args:
            graph: The road graph (topology only: which roads share a node).
            view: The belief view to update (kept by reference).
            params: Sensor rates, ``prior_blocked`` and ``spread_boost`` of the network.
            rng: The INFERENCE Generator, used only for the likelihood-weighting samples.
            hazard_type: Passed to ``RoadBeliefNetwork.prior_prob`` (scales the spread).
            n_samples: Likelihood-weighting particles per road and update (int >= 1).

        Raises:
            InvalidValueError: For an argument of the wrong type or out of range.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not isinstance(view, BeliefWorldView):
            raise InvalidValueError(f"view must be a BeliefWorldView, got {view!r}")
        if not isinstance(params, BayesNetParams):
            raise InvalidValueError(f"params must be a BayesNetParams, got {params!r}")
        if hazard_type is not None and not isinstance(hazard_type, HazardType):
            raise InvalidValueError(f"hazard_type must be a HazardType, got {hazard_type!r}")
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
            raise InvalidValueError(f"n_samples must be an int >= 1, got {n_samples!r}")
        self._graph = graph
        self._view = view
        self._params = params
        self._rng = _require_generator("rng", rng)
        self._hazard_type = hazard_type
        self._n_samples = n_samples
        self._edges: tuple[EdgeKey, ...] = tuple(sorted(graph.edges()))
        self._floor = min(params.prior_blocked, 1.0 - params.prior_blocked)
        self._network = RoadBeliefNetwork(params)

    @property
    def view(self) -> BeliefWorldView:
        """The belief view this tracker writes into."""
        return self._view

    @property
    def params(self) -> BayesNetParams:
        """The network parameters (sensor rates, prior, spread)."""
        return self._params

    @property
    def n_samples(self) -> int:
        """Likelihood-weighting particles per road and update."""
        return self._n_samples

    def update(self, reports: tuple[SensorReport, ...] | list[SensorReport]) -> None:
        """Fold the sensor reports of one timestep into the view.

        A road without a report in ``reports`` keeps its belief. Several reports on one road
        are used together (conditionally independent given the road state).

        Raises:
            InvalidValueError: If a report is not a ``SensorReport`` or names an unknown road.
        """
        by_road: dict[EdgeKey, list[SensorReport]] = {}
        for report in reports:
            if not isinstance(report, SensorReport):
                raise InvalidValueError(f"reports must be SensorReport objects, got {report!r}")
            if not self._graph.has_edge(*report.edge):
                raise InvalidValueError(f"sensor report for an unknown road {report.edge!r}")
            by_road.setdefault(edge_key(*report.edge), []).append(report)

        view = self._view
        threshold = view.block_threshold
        old = {key: view.risk(*key) for key in self._edges}
        blocked_at: dict[NodeId, int] = {}
        for (u, v), risk in old.items():
            if risk >= threshold:
                blocked_at[u] = blocked_at.get(u, 0) + 1
                blocked_at[v] = blocked_at.get(v, 0) + 1

        for key, road_reports in by_road.items():
            u, v = key
            risk = old[key]
            # Two different roads share at most one node, so this counts every believed-
            # blocked neighbouring road once; the road itself is at both ends.
            neighbours = blocked_at.get(u, 0) + blocked_at.get(v, 0)
            if risk >= threshold:
                neighbours -= 2
            prior = max(risk, self._network.prior_prob(neighbours, hazard_type=self._hazard_type))
            prior = min(max(prior, self._floor), 1.0 - self._floor)
            network = RoadBeliefNetwork(dataclasses.replace(self._params, prior_blocked=prior))
            posterior = network.likelihood_weighting(
                self._n_samples, self._rng, sensor_reports=road_reports
            )
            view.set_risk(u, v, posterior)


@dataclass(frozen=True)
class BeliefSensing:
    """The sensors and the belief update of one run: what ``Simulation(sensing=...)`` takes.

    Attributes:
        sensors: Produces the reports of a timestep from the true state.
        tracker: Folds them into the shared ``BeliefWorldView``.
    """

    sensors: SensorNetwork
    tracker: BeliefTracker

    def __post_init__(self) -> None:
        if not isinstance(self.sensors, SensorNetwork):
            raise InvalidValueError(f"sensors must be a SensorNetwork, got {self.sensors!r}")
        if not isinstance(self.tracker, BeliefTracker):
            raise InvalidValueError(f"tracker must be a BeliefTracker, got {self.tracker!r}")

    @property
    def view(self) -> BeliefWorldView:
        """The belief view that is kept up to date."""
        return self.tracker.view

    def observe(self, env: Environment) -> tuple[SensorReport, ...]:
        """Read the sensors, update the belief and return the reports of this timestep."""
        reports = self.sensors.sense(env)
        self.tracker.update(reports)
        return reports
