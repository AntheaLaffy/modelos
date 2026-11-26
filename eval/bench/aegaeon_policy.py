"""Aegaeon policy components; no execution engine or benchmark defaults.

Source: https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf, Algorithms 1/2
and equations 2/3. Callers supply execution/transition cost observations.
This module neither profiles a device nor pretends to preserve live KV.
"""
from collections import deque
from dataclasses import dataclass, field
from math import fsum, isfinite
from typing import Any, Callable, Sequence


@dataclass
class PrefillGroup:
    model: str
    pending: deque = field(default_factory=deque)
    admitted: int = 0


class GroupedPrefill:
    """Group same-model arrivals with an accumulative cap, pop one request.

    estimate(queue_index, groups) supplies the remaining execution and model
    transition cost for that queue. Opaque request objects stay with their
    original identities; consuming one never replenishes a group's slots.
    """

    def __init__(self, instances: int, estimate: Callable, group_limit: int = 8):
        if instances < 1 or group_limit < 1:
            raise ValueError('Positive instance count and group limit required')
        self.queues = [deque() for _ in range(instances)]
        self.estimate = estimate
        self.group_limit = group_limit

    def add(self, model: str, request: Any) -> int:
        for index, queue in enumerate(self.queues):
            for group in queue:
                if group.model == model and group.admitted < self.group_limit:
                    group.pending.append(request)
                    group.admitted += 1
                    return index
        index = min(range(len(self.queues)),
                    key=lambda i: self.estimate(i, tuple(self.queues[i])))
        self.queues[index].append(PrefillGroup(model, deque([request]), 1))
        return index

    def pop(self, instance: int) -> Any:
        queue = self.queues[instance]
        group = queue[0]
        request = group.pending.popleft()
        if not group.pending:
            queue.popleft()
        return request


@dataclass(frozen=True)
class DecodeCost:
    batch: Any
    model: str
    step_seconds: float


@dataclass(frozen=True)
class DecodeTurn:
    batch: Any
    model: str
    quota_seconds: float


def decoding_round(costs: Sequence[DecodeCost], deadline_seconds: float,
                   transition_seconds: float, max_quota_seconds: float = 4.0
                   ) -> tuple[DecodeTurn, ...]:
    """Freeze one round, with same-model batches adjacent and paper quotas.

    Costs must describe the actual batches and the sum of transitions in this
    round. No default device costs are supplied. Physical execution, per-batch
    KV admission and changes arriving during the round belong to the adapter.
    A zero transition estimate has no finite positive turn under equations
    2/3; it needs an explicit execution decision rather than a made-up cost.
    """
    if not costs:
        return ()
    values = [deadline_seconds, transition_seconds, max_quota_seconds,
              *(cost.step_seconds for cost in costs)]
    if any(not isfinite(v) or v <= 0 for v in values):
        raise ValueError('Finite positive observed costs and targets required')
    inverse_n = [cost.step_seconds / deadline_seconds for cost in costs]
    total = fsum(inverse_n)
    # Calculate alpha-S directly to avoid cancellation with large S.
    slack = max(transition_seconds * max(inverse_n) / max_quota_seconds,
                0.5 - total)
    grouped = {}
    for cost, weight in zip(costs, inverse_n):
        grouped.setdefault(cost.model, []).append(
            DecodeTurn(cost.batch, cost.model, transition_seconds * weight / slack))
    return tuple(turn for group in grouped.values() for turn in group)
