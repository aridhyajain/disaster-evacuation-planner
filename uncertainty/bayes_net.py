"""Bayesian uncertainty model for disaster evacuation planning (Phase 3).

Provides a transparent Bayesian network representation and likelihood weighting
inference for estimating the posterior probability of road blockages given noisy
evidence from sensors and responders.

Full reference documentation: ``uncertainty/bayes_net.txt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Any, Mapping

import numpy as np

from env.graph import EdgeKey, InvalidValueError, edge_key
from env.hazard import HazardType


def _require_prob(name: str, value: Any) -> float:
    """Validate that value is a real number in [0, 1] and return as float."""
    valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not valid or value < 0.0 or value > 1.0:
        raise InvalidValueError(f"{name} must be a number in [0, 1], got {value!r}")
    return float(value)


def _require_generator(rng: Any) -> np.random.Generator:
    """Validate that rng is a numpy.random.Generator."""
    if not isinstance(rng, np.random.Generator):
        raise InvalidValueError(
            f"rng must be a numpy.random.Generator, got {rng!r}"
        )
    return rng


@dataclass(frozen=True)
class SensorReport:
    """Noisy report from a roadside or aerial sensor.

    Attributes:
        edge: Canonical edge key of the road.
        blocked: True if the sensor observed a blockage, False otherwise.
        confidence: Sensor confidence in [0, 1] (defaults to 1.0).
    """

    edge: EdgeKey
    blocked: bool
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not (isinstance(self.edge, tuple) and len(self.edge) == 2):
            raise InvalidValueError(f"edge must be a 2-tuple, got {self.edge!r}")
        if not isinstance(self.blocked, bool):
            raise InvalidValueError(f"blocked must be a bool, got {self.blocked!r}")
        _require_prob("confidence", self.confidence)


@dataclass(frozen=True)
class ResponderReport:
    """High-fidelity observation from an emergency responder agent.

    Attributes:
        edge: Canonical edge key of the road.
        blocked: True if the responder observed a blockage, False otherwise.
        cleared: True if the responder just cleared this road.
    """

    edge: EdgeKey
    blocked: bool
    cleared: bool = False

    def __post_init__(self) -> None:
        if not (isinstance(self.edge, tuple) and len(self.edge) == 2):
            raise InvalidValueError(f"edge must be a 2-tuple, got {self.edge!r}")
        if not isinstance(self.blocked, bool):
            raise InvalidValueError(f"blocked must be a bool, got {self.blocked!r}")
        if not isinstance(self.cleared, bool):
            raise InvalidValueError(f"cleared must be a bool, got {self.cleared!r}")


@dataclass(frozen=True)
class BayesNetParams:
    """Conditional probability table parameters for road blockage inference.

    Attributes:
        prior_blocked: Prior probability that a road is blocked without evidence.
        spread_boost: Additional probability of blockage per hazardous neighboring road.
        sensor_true_positive: P(SensorReport=blocked | Blocked=True).
        sensor_false_positive: P(SensorReport=blocked | Blocked=False).
        responder_true_positive: P(ResponderReport=blocked | Blocked=True).
        responder_false_positive: P(ResponderReport=blocked | Blocked=False).
    """

    prior_blocked: float = 0.05
    spread_boost: float = 0.15
    sensor_true_positive: float = 0.85
    sensor_false_positive: float = 0.05
    responder_true_positive: float = 0.98
    responder_false_positive: float = 0.01

    def __post_init__(self) -> None:
        _require_prob("prior_blocked", self.prior_blocked)
        _require_prob("spread_boost", self.spread_boost)
        _require_prob("sensor_true_positive", self.sensor_true_positive)
        _require_prob("sensor_false_positive", self.sensor_false_positive)
        _require_prob("responder_true_positive", self.responder_true_positive)
        _require_prob("responder_false_positive", self.responder_false_positive)


class RoadBeliefNetwork:
    """Bayesian Network model for estimating road blockage probabilities.

    Structure for a road e:
      - Prior: P(Blocked) based on prior_blocked and neighboring hazardous roads k.
      - Evidence children:
        * SensorReport: P(SensorReport | Blocked)
        * ResponderReport: P(ResponderReport | Blocked)
    """

    def __init__(self, params: BayesNetParams = BayesNetParams()) -> None:
        if not isinstance(params, BayesNetParams):
            raise InvalidValueError(f"params must be a BayesNetParams, got {params!r}")
        self._params = params

    @property
    def params(self) -> BayesNetParams:
        return self._params

    def prior_prob(
        self,
        hazardous_neighbors: int = 0,
        hazard_type: HazardType | None = None,
    ) -> float:
        """Compute the prior probability P(Blocked=True) given hazardous neighbors and hazard type.

        P(Blocked=True | k) = 1 - (1 - prior_blocked) * (1 - spread_boost)^k
        """
        if not isinstance(hazardous_neighbors, (int, np.integer)) or hazardous_neighbors < 0:
            raise InvalidValueError(
                f"hazardous_neighbors must be int >= 0, got {hazardous_neighbors!r}"
            )
        if hazard_type is not None and not isinstance(hazard_type, HazardType):
            raise InvalidValueError(f"hazard_type must be a HazardType, got {hazard_type!r}")
        k = int(hazardous_neighbors)
        # Type-specific modulation if provided
        boost = self._params.spread_boost
        if hazard_type == HazardType.FIRE:
            boost = min(1.0, boost * 1.2)
        elif hazard_type == HazardType.FLOOD:
            boost = min(1.0, boost * 1.0)
        elif hazard_type == HazardType.EARTHQUAKE:
            boost = min(1.0, boost * 1.5)

        p_not = (1.0 - self._params.prior_blocked) * ((1.0 - boost) ** k)
        return float(np.clip(1.0 - p_not, 0.0, 1.0))

    def exact_posterior(
        self,
        hazardous_neighbors: int = 0,
        sensor_reports: list[SensorReport] | None = None,
        responder_reports: list[ResponderReport] | None = None,
        hazard_type: HazardType | None = None,
    ) -> float:
        """Calculate the exact posterior probability P(Blocked=True | Evidence).

        Uses Bayes' rule with conditional independence of sensor/responder reports.
        """
        # If any responder cleared this road, blockage posterior is 0.0
        if responder_reports:
            for rep in responder_reports:
                if rep.cleared:
                    return 0.0

        p_b1 = self.prior_prob(hazardous_neighbors, hazard_type=hazard_type)
        p_b0 = 1.0 - p_b1

        likelihood_b1 = 1.0
        likelihood_b0 = 1.0

        if sensor_reports:
            for s in sensor_reports:
                # Modulate detection probability by sensor confidence
                conf = s.confidence
                p_tp = conf * self._params.sensor_true_positive + (1.0 - conf) * 0.5
                p_fp = conf * self._params.sensor_false_positive + (1.0 - conf) * 0.5

                if s.blocked:
                    likelihood_b1 *= p_tp
                    likelihood_b0 *= p_fp
                else:
                    likelihood_b1 *= (1.0 - p_tp)
                    likelihood_b0 *= (1.0 - p_fp)

        if responder_reports:
            for r in responder_reports:
                p_tp = self._params.responder_true_positive
                p_fp = self._params.responder_false_positive

                if r.blocked:
                    likelihood_b1 *= p_tp
                    likelihood_b0 *= p_fp
                else:
                    likelihood_b1 *= (1.0 - p_tp)
                    likelihood_b0 *= (1.0 - p_fp)

        joint_b1 = p_b1 * likelihood_b1
        joint_b0 = p_b0 * likelihood_b0
        total = joint_b1 + joint_b0

        if total <= 0.0:
            return p_b1
        return float(np.clip(joint_b1 / total, 0.0, 1.0))

    def likelihood_weighting(
        self,
        n_samples: int,
        rng: np.random.Generator,
        hazardous_neighbors: int = 0,
        sensor_reports: list[SensorReport] | None = None,
        responder_reports: list[ResponderReport] | None = None,
        hazard_type: HazardType | None = None,
    ) -> float:
        """Estimate P(Blocked=True | Evidence) using Likelihood Weighting sampling.

        Args:
            n_samples: Number of particles to sample (int >= 1).
            rng: numpy.random.Generator for random draws.
            hazardous_neighbors: Number of hazardous adjacent roads.
            sensor_reports: Observed sensor readings.
            responder_reports: Observed responder reports.
            hazard_type: Optional HazardType for spread dynamics prior.

        Returns:
            Estimated probability in [0, 1].
        """
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
            raise InvalidValueError(f"n_samples must be an int >= 1, got {n_samples!r}")
        _require_generator(rng)

        # Immediate override if cleared
        if responder_reports:
            for rep in responder_reports:
                if rep.cleared:
                    return 0.0

        p_prior = self.prior_prob(hazardous_neighbors, hazard_type=hazard_type)

        # Precompute weights for state Blocked=True and Blocked=False
        def compute_weight(blocked_state: bool) -> float:
            w = 1.0
            if sensor_reports:
                for s in sensor_reports:
                    conf = s.confidence
                    p_tp = conf * self._params.sensor_true_positive + (1.0 - conf) * 0.5
                    p_fp = conf * self._params.sensor_false_positive + (1.0 - conf) * 0.5
                    p_pos = p_tp if blocked_state else p_fp
                    w *= p_pos if s.blocked else (1.0 - p_pos)

            if responder_reports:
                for r in responder_reports:
                    p_tp = self._params.responder_true_positive
                    p_fp = self._params.responder_false_positive
                    p_pos = p_tp if blocked_state else p_fp
                    w *= p_pos if r.blocked else (1.0 - p_pos)
            return w

        weight_b1 = compute_weight(True)
        weight_b0 = compute_weight(False)

        # Sample Blocked from prior
        samples = rng.random(n_samples) < p_prior
        w_b1_total = float(np.sum(samples)) * weight_b1
        w_b0_total = float(np.sum(~samples)) * weight_b0
        total_weight = w_b1_total + w_b0_total

        if total_weight <= 0.0:
            # Fallback to analytical prior if all weights degenerate
            return p_prior

        return float(np.clip(w_b1_total / total_weight, 0.0, 1.0))

