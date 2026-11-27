"""Grouped request lifecycle on one GPU, with explicit observed cost inputs.

Single-device adaptation: a tick executes one grouped-FCFS prefill request,
then one weighted decode round. These logical phases are serialized, unlike
the paper's physical prefill/decode GPU pools. No default device costs exist.
"""
from collections import deque
from dataclasses import dataclass, field
from math import fsum, isfinite
from threading import RLock
from typing import Callable
from eval.bench.aegaeon_policy import GroupedPrefill, DecodeCost, decoding_round


@dataclass
class Ticket:
    request_id: str
    model: str
    prompt: object
    params: dict
    prompt_tokens: int
    emit: Callable
    registered: bool = False
    cancelled: bool = False
    output_tokens: int = 0


@dataclass(frozen=True)
class Work:
    model: str
    tickets: tuple
    phase: str

    @property
    def request_ids(self):
        return tuple(t.request_id for t in self.tickets)


@dataclass
class DecodeBatch:
    model: str
    tickets: list = field(default_factory=list)


@dataclass(frozen=True)
class Costs:
    prefill: Callable  # Ticket -> estimated seconds from observed costs.
    decode: Callable  # Work -> estimated native step seconds.
    transition: Callable  # (Work | None, Work) -> estimated switching seconds.


class SingleGPUController:
    def __init__(self, clients, costs, deadline_seconds, max_quota_seconds=4.0):
        self.clients, self.costs = dict(clients), costs
        self.deadline_seconds, self.max_quota_seconds = deadline_seconds, max_quota_seconds
        self.lock = RLock()
        self.requests, self.batches = {}, []
        self.cancelled = deque()
        self.active = None
        self.prefill = GroupedPrefill(1,self._estimate_prefill)

    def _estimate_prefill(self, instance, groups):
        total, previous = 0.0, self.active
        for group in groups:
            live = tuple(t for t in group.pending if not t.cancelled)
            if not live:
                continue
            work = Work(group.model,live,'prefill')
            total += self.costs.transition(previous,work)
            total += fsum(self.costs.prefill(t) for t in live)
            previous = work
        return total

    def submit(self, request_id, model, prompt, params, prompt_tokens, emit):
        self.clients[model]
        with self.lock:
            if request_id in self.requests:
                raise ValueError('Request ID already active')
            ticket = Ticket(request_id,model,prompt,dict(params),prompt_tokens,emit)
            self.prefill.add(model,ticket)
            self.requests[request_id] = ticket
        return ticket

    def cancel(self, request_id):
        with self.lock:
            ticket = self.requests.get(request_id)
            if ticket is None or ticket.cancelled:
                return False
            ticket.cancelled = True
            self.cancelled.append(ticket)
            return True

    def _live(self, ticket):
        return self.requests.get(ticket.request_id) is ticket and not ticket.cancelled

    def _drain_cancelled(self):
        while True:
            with self.lock:
                if not self.cancelled:
                    return
                ticket = self.cancelled.popleft()
            if ticket.registered:
                self.clients[ticket.model].call('abort',request_ids=[ticket.request_id])
            with self.lock:
                if self.requests.get(ticket.request_id) is ticket:
                    self.requests.pop(ticket.request_id)

    def _deliver(self, frames):
        for frame in frames or ():
            with self.lock:
                ticket = self.requests.get(frame['request_id'])
                if ticket is None or ticket.cancelled:
                    continue
                ticket.output_tokens += sum(len(c['token_ids']) for c in frame['outputs'])
                if frame['finished']:
                    self.requests.pop(ticket.request_id)
            ticket.emit(frame)

    def _select(self, work):
        previous = self.active
        if previous is None or previous.model != work.model:
            if previous is not None:
                self.clients[previous.model].call('park',sleep_weights=True)
            self.clients[work.model].call('wake')
        elif set(previous.request_ids) != set(work.request_ids):
            self.clients[work.model].call('park',sleep_weights=False)
            self.clients[work.model].call('wake')
        self.active = work

    def _compact(self):
        with self.lock:
            for batch in self.batches:
                batch.tickets[:] = [t for t in batch.tickets if self._live(t)]
            self.batches[:] = [b for b in self.batches if b.tickets]

    def _attach_decode(self, ticket):
        self._compact()
        for batch in self.batches:
            if batch.model == ticket.model:
                candidate = [t.request_id for t in batch.tickets] + [ticket.request_id]
                if self.clients[ticket.model].call('batch_fits',request_ids=candidate):
                    batch.tickets.append(ticket)
                    return
        # No estimate is used to reject a singleton. The native engine handles
        # its real resource admission, transfer and any execution failure.
        self.batches.append(DecodeBatch(ticket.model,[ticket]))

    def run_prefill_one(self):
        self._drain_cancelled()
        while True:
            with self.lock:
                if not self.prefill.queues[0]:
                    return False
                ticket = self.prefill.pop(0)
                if self._live(ticket):
                    break
        work = Work(ticket.model,(ticket,),'prefill')
        self._select(work)
        self.clients[ticket.model].call('add',request_id=ticket.request_id,
                                      prompt=ticket.prompt,params=ticket.params)
        ticket.registered = True
        first_output = False
        while not first_output:
            self._drain_cancelled()
            with self.lock:
                if not self._live(ticket):
                    return True
            frames = self.clients[ticket.model].call('step',request_ids=[ticket.request_id])
            self._deliver(frames)
            first_output = any(f['request_id']==ticket.request_id and
                               (f['finished'] or any(c['token_ids'] for c in f['outputs']))
                               for f in frames)
        with self.lock:
            live = self._live(ticket)
        if live:
            self._attach_decode(ticket)
        return True

    def run_decode_round(self):
        self._drain_cancelled();self._compact()
        with self.lock:
            grouped = {}
            for batch in self.batches:
                grouped.setdefault(batch.model,[]).append(Work(batch.model,tuple(batch.tickets),'decode'))
            worklist = [work for group in grouped.values() for work in group]
        if not worklist:
            return False
        transitions, previous = [], self.active
        for work in worklist:
            cost = self.costs.transition(previous,work)
            if not isfinite(cost) or cost < 0:
                raise ValueError('Transition costs must be finite and nonnegative')
            transitions.append(cost);previous = work
        overhead = fsum(transitions)
        if overhead:
            costs = [DecodeCost(work,work.model,self.costs.decode(work)) for work in worklist]
            turns = decoding_round(costs,self.deadline_seconds,overhead,self.max_quota_seconds)
        else:
            # With no transition cost, use a single atomic native step per
            # batch. Do not invent a positive cost to divide equations 2/3.
            turns = [None] * len(worklist)
        for index,turn in enumerate(turns):
            self._drain_cancelled()
            work = turn.batch if turn is not None else worklist[index]
            with self.lock:
                tickets = tuple(t for t in work.tickets if self._live(t))
            if not tickets:
                continue
            work = Work(work.model,tickets,'decode');self._select(work)
            client = self.clients[work.model]
            if turn is None:
                self._deliver(client.call('step',request_ids=list(work.request_ids)))
            else:
                for frames in client.turn(work.request_ids,turn.quota_seconds):
                    self._deliver(frames)
        self._compact()
        return True

    def tick(self):
        prefill = self.run_prefill_one()
        decode = self.run_decode_round()
        return prefill or decode

    def has_work(self):
        with self.lock:
            return bool(self.requests or self.prefill.queues[0] or self.cancelled)

    def close(self):
        with self.lock:
            for ticket in self.requests.values():
                if not ticket.cancelled:
                    ticket.cancelled = True;self.cancelled.append(ticket)
        error = None
        try:
            self._drain_cancelled()
        except Exception as failure:
            error = failure
        for client in self.clients.values():
            try:
                client.close()
            except Exception as failure:
                if error is None:
                    error = failure
        with self.lock:
            self.requests.clear();self.cancelled.clear()
            self.prefill.queues[0].clear();self.batches.clear();self.active = None
        if error is not None:
            raise error
