"""Unit tests for communication bus and messaging (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from comms.bus import CommunicationBus, Message
from env.graph import InvalidValueError, RoadGraph


def make_graph() -> RoadGraph:
    g = RoadGraph("test_net")
    g.add_node("n0", 0.0, 0.0)
    g.add_node("n1", 10.0, 0.0)
    g.add_node("n2", 100.0, 0.0)
    g.add_edge("n0", "n1", capacity=5, length=10.0)
    g.add_edge("n1", "n2", capacity=5, length=90.0)
    return g


def test_message_validation() -> None:
    """Message validates sender, time, and node arguments."""
    m = Message(sender_id=1, time=0, sender_node="n0", payload="data")
    assert m.sender_id == 1
    assert m.time == 0
    assert m.payload == "data"

    with pytest.raises(InvalidValueError):
        Message(sender_id=-1, time=0, sender_node="n0", payload="data")
    with pytest.raises(InvalidValueError):
        Message(sender_id=0, time=-5, sender_node="n0", payload="data")
    with pytest.raises(InvalidValueError):
        Message(sender_id=0, time=0, sender_node="", payload="data")


def test_delivery_timing_and_outbox_buffering() -> None:
    """Messages sent at step t are not delivered until advance_step() at step t+1."""
    graph = make_graph()
    rng = np.random.default_rng(42)
    bus = CommunicationBus(graph, rng)

    msg = Message(sender_id=0, time=0, sender_node="n0", payload="report")
    bus.broadcast(msg)

    # Before advance_step: nothing in inbox
    assert bus.receive_for_node("n1", recipient_id=1) == []

    # Advance to next timestep: message is now deliverable
    bus.advance_step()
    msgs = bus.receive_for_node("n1", recipient_id=1)
    assert len(msgs) == 1
    assert msgs[0] == msg


def test_communication_radius_filter() -> None:
    """Messages outside radius are not delivered."""
    graph = make_graph()
    rng = np.random.default_rng(42)
    # n0 to n1 is dist 10; n0 to n2 is dist 100
    bus = CommunicationBus(graph, rng, radius=20.0)

    msg = Message(sender_id=0, time=0, sender_node="n0", payload="alert")
    bus.broadcast(msg)
    bus.advance_step()

    # Within radius (dist 10 <= 20)
    assert len(bus.receive_for_node("n1", recipient_id=1)) == 1

    # Outside radius (dist 100 > 20)
    assert len(bus.receive_for_node("n2", recipient_id=2)) == 0


def test_message_loss_and_reproducibility() -> None:
    """Message loss drops packets according to loss_rate and is reproducible."""
    graph = make_graph()
    msg = Message(sender_id=0, time=0, sender_node="n0", payload="heartbeat")

    # Zero loss: 100% delivered
    rng0 = np.random.default_rng(100)
    bus_loss0 = CommunicationBus(graph, rng0, loss_rate=0.0)
    bus_loss0.broadcast(msg)
    bus_loss0.advance_step()
    assert len(bus_loss0.receive_for_node("n1", recipient_id=1)) == 1

    # Full loss: 0% delivered
    rng1 = np.random.default_rng(100)
    bus_loss1 = CommunicationBus(graph, rng1, loss_rate=1.0)
    bus_loss1.broadcast(msg)
    bus_loss1.advance_step()
    assert len(bus_loss1.receive_for_node("n1", recipient_id=1)) == 0

    # Reproducibility with identical RNG state
    bus_a = CommunicationBus(graph, np.random.default_rng(777), loss_rate=0.5)
    bus_b = CommunicationBus(graph, np.random.default_rng(777), loss_rate=0.5)

    for b in (bus_a, bus_b):
        for _ in range(20):
            b.broadcast(msg)
        b.advance_step()

    res_a = [m.payload for m in bus_a.receive_for_node("n1", recipient_id=1)]
    res_b = [m.payload for m in bus_b.receive_for_node("n1", recipient_id=1)]
    assert res_a == res_b


def test_no_self_delivery() -> None:
    """Sender does not receive its own broadcast."""
    graph = make_graph()
    rng = np.random.default_rng(42)
    bus = CommunicationBus(graph, rng)

    msg = Message(sender_id=5, time=0, sender_node="n0", payload="data")
    bus.broadcast(msg)
    bus.advance_step()

    # Same agent ID should receive nothing
    assert bus.receive_for_node("n0", recipient_id=5) == []
    # Different agent ID at same node should receive it
    assert len(bus.receive_for_node("n0", recipient_id=6)) == 1

