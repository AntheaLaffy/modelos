"""Selected-request execution steps for vLLM's synchronous InprocClient.

This selects actual scheduler work before get_output executes the model step.
It does not free, copy or restore GPU KV/weights and has no HTTP/background
engine. A caller owns one model engine and serializes all access through here.
"""
from threading import RLock
from math import isfinite
from time import monotonic


class InprocBatchStepper:
    def __init__(self, client):
        self.client = client
        self.core = client.engine_core
        if self.core.batch_queue is not None:
            raise ValueError('Drain overlapping batches before using synchronous turns')
        self.scheduler = self.core.scheduler
        self._lock = RLock()
        self._stepping = False

    def add_request(self, request):
        with self._lock:
            self.client.add_request(request)

    def abort_requests(self, request_ids):
        with self._lock:
            self.client.abort_requests(request_ids)

    def step(self, request_ids):
        """Execute at most one native get_output for this batch's live IDs.

        Non-selected requests retain their Request objects and cache ownership.
        Native preemptions, completions and queue transfers of selected requests
        remain authoritative. A finished/aborted request is never resurrected.
        """
        with self._lock:
            if self._stepping:
                raise RuntimeError('A model execution step is already in progress')
            selected = set(request_ids)
            scheduler = self.scheduler
            names = ('running', 'waiting', 'skipped_waiting')
            before = {name: list(getattr(scheduler, name)) for name in names}
            if not any(req.request_id in selected for q in before.values() for req in q):
                return None
            self._stepping = True
            try:
                for name in names:
                    queue = getattr(scheduler, name)
                    hidden = [r for r in before[name] if r.request_id not in selected]
                    if name == 'running':
                        queue[:] = [r for r in before[name] if r.request_id in selected]
                    else:
                        queue.remove_requests(hidden)
                return self.client.get_output()
            finally:
                # Fill the original selected positions with the engine's current
                # sequence. New admissions/preemptions keep that sequence's order.
                for name in names:
                    queue = getattr(scheduler, name)
                    current = list(queue)
                    remaining = iter(current)
                    restored = []
                    for request in before[name]:
                        if request.request_id in selected:
                            replacement = next(remaining, None)
                            if replacement is not None:
                                restored.append(replacement)
                        elif scheduler.requests.get(request.request_id) is request:
                            restored.append(request)
                    restored.extend(remaining)
                    if name == 'running':
                        queue[:] = restored
                    else:
                        queue.remove_requests(list(queue))
                        for request in restored:
                            queue.add_request(request)
                self._stepping = False

    def iter_turn(self, request_ids, quota_seconds, clock=monotonic):
        """Yield real engine outputs until the quota or this batch ends.

        The final atomic model step may cross the quota boundary. No sleep,
        output throttling, fabricated token or discarded final output is used.
        Model/KV residency must already be established by the caller.
        """
        if not isfinite(quota_seconds) or quota_seconds <= 0:
            raise ValueError('A finite positive quota is required')
        request_ids = tuple(request_ids)
        deadline = clock() + quota_seconds
        while clock() < deadline:
            output = self.step(request_ids)
            if output is None:
                break
            yield output
