"""Unit tests for the Bayesian uncertainty model and inference (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from env.graph import InvalidValueError
from uncertainty.bayes_net import (
    BayesNetParams,
    ResponderReport,
    RoadBeliefNetwork,
    SensorReport,
)


def test_bayes_net_params_validation() -> None:
    """Invalid parameter values raise InvalidValueError."""
    params = BayesNetParams()
    assert 0.0 <= params.prior_blocked <= 1.0

    with pytest.raises(InvalidValueError):
        BayesNetParams(prior_blocked=-0.1)
    with pytest.raises(InvalidValueError):
        BayesNetParams(prior_blocked=1.5)
    with pytest.raises(InvalidValueError):
        BayesNetParams(sensor_true_positive="high")  # type: ignore


def test_sensor_and_responder_reports() -> None:
    """SensorReport and ResponderReport validate inputs."""
    edge = ("node1", "node2")
    s = SensorReport(edge=edge, blocked=True, confidence=0.8)
    assert s.edge == edge
    assert s.blocked is True
    assert s.confidence == 0.8

    r = ResponderReport(edge=edge, blocked=False, cleared=True)
    assert r.cleared is True

    with pytest.raises(InvalidValueError):
        SensorReport(edge="not_a_tuple", blocked=True)  # type: ignore
    with pytest.raises(InvalidValueError):
        SensorReport(edge=edge, blocked=True, confidence=1.5)
    with pytest.raises(InvalidValueError):
        ResponderReport(edge=edge, blocked="yes")  # type: ignore


def test_prior_probabilities() -> None:
    """Prior blockage probability increases with hazardous neighbors."""
    from env.hazard import HazardType

    bn = RoadBeliefNetwork(BayesNetParams(prior_blocked=0.05, spread_boost=0.15))
    p0 = bn.prior_prob(0)
    p1 = bn.prior_prob(1)
    p2 = bn.prior_prob(2)

    assert p0 == pytest.approx(0.05)
    assert p1 > p0
    assert p2 > p1
    assert p2 <= 1.0

    # Type modulation: Earthquake > Fire >= Flood
    p_eq = bn.prior_prob(1, hazard_type=HazardType.EARTHQUAKE)
    p_fire = bn.prior_prob(1, hazard_type=HazardType.FIRE)
    p_flood = bn.prior_prob(1, hazard_type=HazardType.FLOOD)
    assert p_eq > p_fire >= p_flood

    with pytest.raises(InvalidValueError):
        bn.prior_prob(-1)
    with pytest.raises(InvalidValueError):
        bn.prior_prob(1, hazard_type="volcano")  # type: ignore


def test_exact_posterior_with_sensor_evidence() -> None:
    """Sensor report updates blockage posterior in expected direction."""
    bn = RoadBeliefNetwork()
    edge = ("u", "v")
    prior = bn.prior_prob(0)

    # Positive sensor report should increase probability of blockage
    s_pos = SensorReport(edge=edge, blocked=True, confidence=0.9)
    post_pos = bn.exact_posterior(0, sensor_reports=[s_pos])
    assert post_pos > prior

    # Negative sensor report should decrease probability of blockage
    s_neg = SensorReport(edge=edge, blocked=False, confidence=0.9)
    post_neg = bn.exact_posterior(0, sensor_reports=[s_neg])
    assert post_neg < prior


def test_exact_posterior_with_responder_cleared() -> None:
    """Responder clearing drops blockage posterior to zero."""
    bn = RoadBeliefNetwork()
    edge = ("u", "v")
    s_pos = SensorReport(edge=edge, blocked=True)
    r_clear = ResponderReport(edge=edge, blocked=False, cleared=True)

    post = bn.exact_posterior(3, sensor_reports=[s_pos], responder_reports=[r_clear])
    assert post == 0.0


def test_likelihood_weighting_reproducibility() -> None:
    """Identical RNG seeds give identical likelihood weighting estimates."""
    bn = RoadBeliefNetwork()
    edge = ("u", "v")
    s = SensorReport(edge=edge, blocked=True, confidence=0.8)

    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)

    res1 = bn.likelihood_weighting(500, rng1, hazardous_neighbors=1, sensor_reports=[s])
    res2 = bn.likelihood_weighting(500, rng2, hazardous_neighbors=1, sensor_reports=[s])

    assert res1 == res2


def test_likelihood_weighting_approximates_exact() -> None:
    """Likelihood weighting converges to exact posterior with large sample count."""
    bn = RoadBeliefNetwork()
    edge = ("u", "v")
    s = SensorReport(edge=edge, blocked=True, confidence=0.85)

    exact = bn.exact_posterior(1, sensor_reports=[s])
    rng = np.random.default_rng(999)
    estimate = bn.likelihood_weighting(10000, rng, hazardous_neighbors=1, sensor_reports=[s])

    assert estimate == pytest.approx(exact, abs=0.03)


def test_likelihood_weighting_cleared_edge() -> None:
    """Likelihood weighting returns 0.0 when cleared by responder."""
    bn = RoadBeliefNetwork()
    edge = ("u", "v")
    r_clear = ResponderReport(edge=edge, blocked=False, cleared=True)
    rng = np.random.default_rng(42)

    est = bn.likelihood_weighting(100, rng, hazardous_neighbors=2, responder_reports=[r_clear])
    assert est == 0.0


def test_likelihood_weighting_validation() -> None:
    """Likelihood weighting validates arguments."""
    bn = RoadBeliefNetwork()
    rng = np.random.default_rng(42)

    with pytest.raises(InvalidValueError):
        bn.likelihood_weighting(0, rng)
    with pytest.raises(InvalidValueError):
        bn.likelihood_weighting(100, None)  # type: ignore

