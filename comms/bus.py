"""Communication bus for local broadcast and message delivery (Phase 3).

Supports local-radius broadcast with packet loss and delivery timing aligned
with simulation timesteps (messages broadcast at t are received at t + 1).

Full reference documentation: ``comms/bus.txt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Iterable, Sequence

import numpy as np

from env.graph import InvalidValueError, NodeId, RoadGraph


def _require_fraction(name: str, value: Any) -> float:
    """Validate that value is a real number in [0, 1]."""
    valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not valid or value < 0.0 or value > 1.0:
        raise InvalidValueError(f"{name} must be a number in [0, 1], got {value!r}")
    return float(value)


def _require_radius(name: str, value: Any) -> float:
    """Validate that value is a number >= 0 or +inf."""
    valid = isinstance(value, Real) and not isinstance(value, bool)
    if not valid or value < 0.0 or (math.isnan(value)):
        raise InvalidValueError(f"{name} must be a number >= 0 (or inf), got {value!r}")
    return float(value)


def _require_generator(rng: Any) -> np.random.Generator:
    """Validate that rng is a numpy.random.Generator."""
    if not isinstance(rng, np.random.Generator):
        raise InvalidValueError(f"rng must be a numpy.random.Generator, got {rng!r}")
    return rng


@dataclass(frozen=True)
class Message:
    """One message broadcast by an agent.

    Attributes:
        sender_id: Id of the broadcasting agent (int >= 0).
        time: Timestep when the message was broadcast.
        sender_node: Node from which the message was broadcast.
        payload: The message content (e.g. road report, observation dict).
    """

    sender_id: int
    time: int
    sender_node: NodeId
    payload: Any

    def __post_init__(self) -> None:
        if isinstance(self.sender_id, bool) or not isinstance(self.sender_id, (int, np.integer)) or self.sender_id < 0:
            raise InvalidValueError(f"sender_id must be an int >= 0, got {self.sender_id!r}")
        if isinstance(self.time, bool) or not isinstance(self.time, (int, np.integer)) or self.time < 0:
            raise InvalidValueError(f"time must be an int >= 0, got {self.time!r}")
        if not isinstance(self.sender_node, str) or not self.sender_node:
            raise InvalidValueError(f"sender_node must be a non-empty string, got {self.sender_node!r}")


class CommunicationBus:
    """Local-radius message broadcast bus with stochastic message loss.

    Delivery timing (DD-012):
      Messages broadcast during step t are buffered and delivered at step t + 1.
    """

    def __init__(
        self,
        graph: RoadGraph,
        rng: np.random.Generator,
        radius: float = float("inf"),
        loss_rate: float = 0.0,
    ) -> None:
        """Initialize communication bus.

        Args:
            graph: RoadGraph for geometric distance calculations.
            rng: Dedicated numpy.random.Generator for message loss draws.
            radius: Communication radius (Euclidean distance). Messages beyond this are not received.
            loss_rate: Packet loss probability in [0, 1].
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        self._graph = graph
        self._rng = _require_generator(rng)
        self._radius = _require_radius("radius", radius)
        self._loss_rate = _require_fraction("loss_rate", loss_rate)
        self._outbox: list[Message] = []
        self._inbox: list[Message] = []

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def loss_rate(self) -> float:
        return self._loss_rate

    def broadcast(self, message: Message) -> None:
        """Queue a message into the bus outbox to be delivered in the next timestep."""
        if not isinstance(message, Message):
            raise InvalidValueError(f"message must be a Message, got {message!r}")
        self._outbox.append(message)

    def advance_step(self) -> None:
        """Advance bus clock: moves pending outbox messages to the inbox for delivery."""
        self._inbox = list(self._outbox)
        self._outbox.clear()

    def receive_for_node(self, recipient_node: NodeId, recipient_id: int | None = None) -> list[Message]:
        """Deliver messages available at recipient_node within communication radius.

        Args:
            recipient_node: Current node of the recipient.
            recipient_id: Optional agent ID of recipient (to avoid self-delivery).

        Returns:
            List of successfully received Message objects.
        """
        if not self._graph.has_node(recipient_node):
            raise InvalidValueError(f"unknown node {recipient_node!r} in map {self._graph.name!r}")

        delivered: list[Message] = []
        for msg in self._inbox:
            if recipient_id is not None and msg.sender_id == recipient_id:
                continue

            # Check communication radius
            if math.isfinite(self._radius):
                dist = self._graph.euclidean(msg.sender_node, recipient_node)
                if dist > self._radius:
                    continue

            # Check packet loss
            if self._loss_rate > 0.0:
                if self._rng.random() < self._loss_rate:
                    continue

            delivered.append(msg)
        return delivered
