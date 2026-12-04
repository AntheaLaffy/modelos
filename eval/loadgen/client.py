#!/usr/bin/env python3
"""Open-loop HTTP/SSE load generator: one arrival schedule, per-token accounting.

It reads one config, sends the corpus (or the recorded replay) at the scheduled
arrivals, counts the tokens the server actually emits, and writes a summary and
one row per request. It judges nothing about the server's speed: the summary is
the measurement, and the exact gate is the reference comparison the gates
module already defines.

Two arrival modes. `poisson` draws exponential gaps at the configured rate for
the configured window. `replay` uses each row's own `arrival_ns`, scaled by
`replay_time_scale`, so a recorded trace re-runs at a different speed without
changing the trace.

The summary keeps every field the closed measurements read: completion and
exact counts, the token and text mismatch split, per-token SSE qualification,
dispatch and queue percentiles, TTFT/TPOT/latency quantiles, both SLOs, and a
row per logical model. A field is `null` when it was not measured rather than
zero, because a zero is a result.
"""

import argparse
import signal
import ctypes
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SHAPES = ["128/128", "64/1", "512/1", "1024/1"]
MIXED = [0.64, 0.12, 0.12, 0.12]


def now_ns():
    return time.monotonic_ns()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, q):
    """Nearest rank over all offers; an absent/infinite rank is unavailable."""
    if not values:
        return None
    ordered = sorted(values)
    value = ordered[max(1, math.ceil(q * len(ordered))) - 1]
    return value if math.isfinite(value) else None


def ids(row):
    return [int(v) for v in row] if isinstance(row, list) else []


class Case:
    """One corpus or replay row: what to send, and what it should return."""

    __slots__ = ("id", "shape", "text", "budget", "arrival", "model_id",
                 "prefix_group", "client", "input_tokens", "tool_ns", "after", "url", "model",
                 "reference", "reference_text", "has_reference", "text_gate", "protocol", "engine",
                 "slo", "cache_prompt")

    def __init__(self, row, *, reference_engine, final_text_gate, url, model):
        self.id = str(row.get("case_id", ""))
        self.shape = str(row.get("shape", ""))
        self.text = str(row.get("text", ""))
        require(self.id and self.text, "case_id and text required")
        slash = self.shape.find("/")
        require(slash > 0, "Bad shape")
        self.budget = int(self.shape[slash + 1:])
        require(self.budget > 0, "Zero output budget")
        self.arrival = 0
        self.model_id = ""
        self.prefix_group = ""
        self.client = ""
        self.input_tokens = 0
        # A recorded agent's turn follows its previous tool call; -1 when the
        # row records no tool time (the run's think time applies).
        self.tool_ns = -1
        # The requests whose answers this one waits for (an agent's subagent
        # fan-out and join); empty for a client's plain sequence.
        self.after = ()
        self.url = url
        self.model = model
        self.protocol = self.engine = ""
        # (TTFT ms, time-a-token ms) this request is judged by when the run
        # names per-model targets (`slo`); None keeps the fixed tiers only.
        self.slo = None
        self.cache_prompt = None
        reference = (row.get("references") or {}).get(reference_engine)
        self.reference = ids(reference.get("output_ids")) if reference else []
        self.reference_text = str(reference.get("output_text", "")) if reference else ""
        self.text_gate = final_text_gate
        # A reference is usable only when the run gates on text or on the whole
        # token budget: a short reference cannot judge a full stream.
        self.has_reference = bool(reference) and bool(self.reference_text) and (
            self.text_gate or len(self.reference) == self.budget
        )

    def replay_fields(self, row):
        """Take the recorded arrival and routing of a replay row, and check it."""
        arrival = row.get("arrival_ns")
        require(isinstance(arrival, int) and arrival >= 0,
                "Nonnegative integer arrival_ns required")
        self.arrival = arrival
        self.model_id = str(row.get("model_id", ""))
        self.prefix_group = str(row.get("prefix_group", ""))
        # The client that sends it: a recorded agent's turns are one client's.
        self.client = str(row.get("client", "") or self.prefix_group)
        self.input_tokens = int(row.get("input_tokens", 0))
        tool = row.get("tool_s")
        self.tool_ns = -1 if tool is None else int(float(tool) * 1e9)
        require(tool is None or self.tool_ns >= 0, "Nonnegative tool_s required")
        after = row.get("after") or ()
        require(isinstance(after, (list, tuple)) and all(isinstance(x, str) and x for x in after),
                "after lists case ids")
        self.after = tuple(after)
        require(
            self.input_tokens > 0
            and int(row.get("output_tokens", -1)) == self.budget
            and self.shape == f"{self.input_tokens}/{self.budget}",
            "Replay consistent positive token lengths required",
        )


class Request:
    """One live request: what the server emitted, and when."""

    __slots__ = ("case", "due", "offset", "dispatched", "enqueued", "text",
                 "tokens", "events", "first", "last", "done", "output_count",
                 "known_count", "token_ids", "terminal", "done_marker",
                 "single_events", "complete", "exact", "error", "status", "finished", "cached_input_tokens")

    def __init__(self, case, offset):
        self.case = case
        self.offset = offset
        self.finished = threading.Event()
        self.due = 0
        self.dispatched = 0
        self.enqueued = 0
        self.text = ""
        self.tokens = []
        self.events = []
        self.first = 0
        self.last = 0
        self.done = 0
        self.output_count = 0
        self.known_count = False
        self.token_ids = False
        self.terminal = False
        self.done_marker = False
        self.single_events = True
        self.complete = False
        self.exact = False
        self.error = ""
        self.status = 0
        self.cached_input_tokens = None

    def observed(self, count, stamp):
        """Record a server-reported token count; a jump is a coalesced event."""
        added = count - self.output_count if count > self.output_count else 0
        if added:
            if not self.first:
                self.first = stamp
            self.last = stamp
            self.events.append(stamp)
            if added != 1:
                self.single_events = False
        self.output_count = count
        self.known_count = True

    def tpot(self):
        return 0 if self.output_count <= 1 else (self.last - self.first) / 1e6 / (self.output_count - 1)

    def ttft(self):
        return (self.first - self.due) / 1e6 if self.first else math.inf

    def latency(self):
        return (self.done - self.due) / 1e6


def sse(request, line, protocol, engine):
    """Apply one SSE line: the ids, the text, the terminal label and the count."""
    if not line.startswith("data:"):
        return
    payload = line[5:].strip()
    if not payload:
        return
    if payload == "[DONE]":
        request.done_marker = True
        return
    try:
        body = json.loads(payload)
    except ValueError:
        request.error = "Malformed SSE JSON"
        return
    stamp = now_ns()
    if body.get("error"):
        # Streaming servers may return HTTP200 and put the actual refusal in
        # this frame instead of stderr. Preserve it in the raw request receipt.
        request.error = "Server SSE error: " + payload
        return
    cached = ((body.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
    if cached is None:
        cached = (body.get('meta_info') or {}).get('cached_tokens')
    if isinstance(cached, int) and cached >= 0:
        request.cached_input_tokens = cached
    if protocol == "sglang":
        if isinstance(body.get("output_ids"), list):
            next_ids = ids(body["output_ids"])
            meta = body.get("meta_info") or {}
            count = meta.get("completion_tokens")
            count = int(count) if isinstance(count, int) else len(next_ids)
            # Retain the latest reported output; intermediate prefixes are
            # observations of the same request, not new tokens.
            if count >= 0:
                if len(next_ids) >= count:
                    request.tokens = next_ids[:count]
                elif len(request.tokens) + len(next_ids) == count:
                    request.tokens.extend(next_ids)
                else:
                    request.tokens = next_ids
                request.token_ids = True
                request.observed(count, stamp)
        if isinstance(body.get("text"), str):
            request.text = body["text"]
        meta = body.get("meta_info") or {}
        if meta.get("finish_reason"):
            request.terminal = True
        count = meta.get("completion_tokens")
        if isinstance(count, int) and count >= 0:
            request.observed(count, stamp)
    else:
        choices = body.get("choices") or []
        if choices:
            choice = choices[0]
            if isinstance(choice.get("text"), str):
                request.text += choice["text"]
            if protocol == "openai-chat":
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str) and content:
                    request.text += content
                    if not request.first:request.first = stamp
                    request.last = stamp
                    request.events.append(stamp)
                    # Content chunks do not prove one token per SSE event.
                    request.single_events = False
            if isinstance(choice.get("token_ids"), list):
                request.tokens.extend(ids(choice["token_ids"]))
                request.token_ids = True
                request.observed(len(request.tokens), stamp)
            if choice.get("finish_reason"):
                request.terminal = True
        # TRT-LLM suppresses ids when detokenizing; continuous usage still
        # supplies lengths and timing, and final text differences are reported.
        usage = body.get("usage") or {}
        count = usage.get("completion_tokens")
        if isinstance(count, int) and count >= 0:
            if protocol == "openai-chat" and request.first:
                # Final usage gives real counts, not a later token timestamp.
                request.output_count = count;request.known_count = True
            else:request.observed(count, stamp)


# The interactive SLO's first-token target, which `summarize` and
# `models_rows` judge requests by; a ModelOS request carries it as its deadline.
INTERACTIVE_TTFT_MS = 500


def request_headers(headers, engine, deadline_ms=INTERACTIVE_TTFT_MS, interval_ms=None, trace_id=None):
    """The headers one request is sent with. ModelOS wakes a parked Instance
    by its waiting requests' deadlines (`X-Deadline-Ms`, os/server/http.rs
    `deadline_ms`): the first-token target this request is judged by, the
    interactive SLO's unless the run names per-model targets. Other engines
    get the run's headers unchanged."""
    if engine != "modelos":
        return headers
    sent = dict(headers, **{"X-Deadline-Ms": str(round(deadline_ms))})
    if trace_id is not None:
        sent["X-ModelOS-Request-Id"] = str(trace_id)
    if interval_ms:
        # Its time-a-token target: each later token's deadline in the engine,
        # which orders its batches and paces Steps across models.
        sent["X-Token-Interval-Ms"] = str(round(interval_ms))
    return sent


def model_slo(cases, config):
    """Each logical model's TTFT and time-a-token targets times the run's scale.

    `slo` = {"scale": s, "models": {model_id: {"ttft_ms": t, "tpot_ms": p}}}
    (docs/osdi/experiments.md RQ1: targets per model, tightened by a scale).
    Every logical model of the run needs its own targets. Returns the scale,
    or None when the run names no targets and only the fixed tiers apply."""
    slo = config.get("slo")
    if not slo:
        return None
    scale = float(slo.get("scale", 1))
    require(math.isfinite(scale) and scale > 0, "Positive finite slo scale required")
    models = slo.get("models") or {}
    for case in cases:
        target = models.get(case.model_id)
        require(isinstance(target, dict)
                and all(isinstance(target.get(k), (int, float)) and target[k] > 0 for k in ("ttft_ms", "tpot_ms")),
                "Each logical model needs positive slo ttft_ms and tpot_ms: " + case.model_id)
        case.slo = (target["ttft_ms"] * scale, target["tpot_ms"] * scale)
    return scale


def body_for(request, protocol, engine, model):
    """The request body, in the protocol the engine speaks."""
    case = request.case
    if protocol == "openai-chat":
        return {"stream": True, "model": model,
                "messages": [{"role": "user", "content": case.text}],
                "temperature": 0, "max_tokens": case.budget, "ignore_eos": True,
                "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
                "stream_options": {"include_usage": True}}
    if protocol == "sglang":
        body = {"stream": True}
        # ModelOS picks the Instance by route; a name would be a second
        # mechanism for the same choice.
        if not (engine == "modelos" and model == "perf"):
            body["model"] = model
        body["text"] = case.text
        body["sampling_params"] = {
            "temperature": 0,
            "max_new_tokens": case.budget,
            "stream_interval": 1,
            "ignore_eos": True,
        }
        return body
    body = {"stream": True, "model": model, "prompt": case.text,
            "temperature": 0, "max_tokens": case.budget, "ignore_eos": True}
    if engine not in ("trtllm", "llamacpp"):
        body["return_token_ids"] = True
        body["stream_interval"] = 1
    elif engine == "trtllm":
        body["detokenize"] = True
    body["stream_options"] = {"include_usage": True}
    if getattr(case, "cache_prompt", None) is not None:
        body["cache_prompt"] = case.cache_prompt
    return body


def read_stream(request, protocol, engine, response):
    """Consume a whole SSE response, applying each line as it arrives."""
    pending = b""
    for chunk in response:
        pending += chunk
        if len(pending) > 4 << 20:
            request.error = "Oversized SSE line"
            return
        while True:
            end = pending.find(b"\n")
            if end < 0:
                break
            line = pending[:end]
            if line.endswith(b"\r"):
                line = line[:-1]
            pending = pending[end + 1:]
            sse(request, line.decode("utf-8", "replace"), protocol, engine)
    if pending:
        sse(request, pending.decode("utf-8", "replace"), protocol, engine)


def run_request(request, protocol, engine, headers, timeout):
    """Send one request and judge it; returns nothing, fills the request."""
    import urllib.error
    import urllib.request

    case = request.case
    protocol = case.protocol or protocol;engine = case.engine or engine
    body = json.dumps(body_for(request, protocol, engine, case.model)).encode()
    deadline = case.slo[0] if case.slo else INTERACTIVE_TTFT_MS
    message = urllib.request.Request(case.url, data=body,
                                     headers=request_headers(headers, engine, deadline,
                                                             case.slo[1] if case.slo else None, request.dispatched),
                                     method="POST")
    try:
        with urllib.request.urlopen(message, timeout=timeout) as response:
            request.status = response.status
            read_stream(request, protocol, engine, response)
    except urllib.error.HTTPError as error:
        request.status = error.code
        request.error = f"HTTP {error.code}"
    except (urllib.error.URLError, OSError) as error:
        request.error = repr(error)
    request_done = now_ns()
    request.complete = (
        request.status == 200
        and request.known_count
        and request.output_count == case.budget
    )
    if request.complete and case.has_reference:
        request.exact = exact_gate(case, request)
    # Publish terminal state last so an interrupt snapshot never reads a
    # completed timestamp with still-unset verdict/token fields.
    request.done = request_done


def dispatch(request, protocol, engine, headers, timeout):
    """One arrival, from its scheduled send to its terminal event.

    The loop stamps `enqueued` when the arrival becomes ready and `dispatched`
    when it starts this thread, so `producer_us` is the loop's own lateness
    and `owner_queue_us` covers the thread start plus the server's wait.
    """
    run_request(request, protocol, engine, headers, timeout)


def exact_gate(case, request):
    """The reference predicate: final text, and ids unless the run gates on text."""
    require_text_equal = case.text_gate
    if not require_text_equal and not request.token_ids:
        return False
    if request.text != case.reference_text:
        return False
    if require_text_equal:
        return True
    return request.tokens == case.reference


def models_rows(requests, seconds):
    """One row per logical model: its own completion and its own SLO."""
    by_model = {}
    for request in requests:
        row = by_model.setdefault(request.case.model_id, dict(
            requests=0, complete=0, ttft=[], end=[], slo=0, slo_tight=0, target=0,
            slo_target=request.case.slo))
        row["requests"] += 1
        if request.complete:
            row["complete"] += 1
        if request.first:
            row["ttft"].append(request.ttft())
        if request.complete:
            row["end"].append(request.latency())
        # The same rule the whole-run SLO uses, applied per model: a count of
        # models meeting one SLO cannot be read off a run total.
        if request.complete and request.ttft() <= INTERACTIVE_TTFT_MS and request.tpot() <= 30:
            row["slo"] += 1
        if request.complete and request.ttft() <= 100 and request.tpot() <= 30:
            row["slo_tight"] += 1
        if met_target(request):
            row["target"] += 1
    rows = []
    for model_id, row in by_model.items():
        count = row["requests"]
        rows.append(dict(
            model_id=model_id,
            requests=count,
            complete=row["complete"],
            fraction_complete=row["complete"] / count if count else None,
            due_to_first_p50_ms=quantile(row["ttft"], 0.5),
            due_to_first_p99_ms=quantile(row["ttft"], 0.99),
            due_to_end_p50_ms=quantile(row["end"], 0.5),
            due_to_end_p99_ms=quantile(row["end"], 0.99),
            slo_requests=row["slo"],
            fraction_slo=row["slo"] / count if count else None,
            meets_interactive_slo=row["slo"] >= 0.99 * count,
            slo_requests_100ms=row["slo_tight"],
            fraction_slo_100ms=row["slo_tight"] / count if count else None,
            meets_slo_100ms=row["slo_tight"] >= 0.99 * count,
        ))
        if row["slo_target"]:
            rows[-1].update(
                slo_target_ttft_ms=row["slo_target"][0],
                slo_target_tpot_ms=row["slo_target"][1],
                slo_target_requests=row["target"],
                fraction_slo_target=row["target"] / count if count else None)
    return rows


def met_target(request):
    """A complete stream within its own model's scaled TTFT and time-a-token targets."""
    target = request.case.slo
    return bool(target) and request.complete and request.ttft() <= target[0] and request.tpot() <= target[1]


def target_row(requests, rows):
    """Attainment of the per-model targets over the run, and the models at 90%
    (the capacity rule docs/osdi/experiments.md RQ1 takes from Aegaeon)."""
    judged = [request for request in requests if request.case.slo]
    if not judged:
        return None
    met = sum(met_target(request) for request in judged)
    return dict(
        boundary=("each request against its own model's TTFT and time-a-token targets times "
                  "the run's scale; a failed or short stream never meets them"),
        requests=len(judged), met=met, attainment=met / len(judged),
        models=sum(1 for row in rows if "fraction_slo_target" in row),
        models_at_90pct=sum(1 for row in rows if (row.get("fraction_slo_target") or 0) >= 0.9))


def request_timings(requests):
    """Compact request observations carried into the benchmark results line."""
    return [dict(case_id=r.case.id, session=r.case.prefix_group,
        input_tokens=r.case.input_tokens, recorded_output_tokens=r.case.budget,
        observed_output_tokens=r.output_count, submitted=bool(r.dispatched),
        cached_input_tokens=r.cached_input_tokens,
        finished=bool(r.done), complete=r.complete,
        # Refusal/short-stream latency is not successful token generation.
        ttft_ms=r.ttft() if r.complete and r.first else None,
        first_response_ms=r.ttft() if r.first else None,
        tpot_ms=r.tpot() if r.complete else None,
        per_token_sse_qualified=r.complete and r.single_events,
        error=r.error or None) for r in requests]


def jobs_row(requests, gpus, elapsed_s=None):
    """A job completes only if every PLANNED turn of its session completes.

    Includes recorded tools from the first due time through the last answer.
    Interrupted runs supply their full plan and actual elapsed replay span;
    terminal-only request summaries must never turn a session prefix into a job.
    """
    sessions = {}
    for request in requests:
        if request.case.prefix_group:
            sessions.setdefault(request.case.prefix_group, []).append(request)
    if not sessions:
        return None
    rows = []
    for name, members in sessions.items():
        completed = sum(r.complete for r in members)
        done = [r.done for r in members if r.done]
        first_due = min(r.due for r in members)
        complete = completed == len(members)
        rows.append(dict(session=name, planned_turns=len(members),
            complete_turns=completed, finished_turns=len(done),
            complete=complete, miss=not complete,
            completion_time_s=(max(done)-first_due)/1e9 if complete else None,
            observed_elapsed_s=max(0., (max(done)-first_due)/1e9) if done else None))
    seconds = [r['completion_time_s'] for r in rows if r['complete']]
    terminal = [r.done for r in requests if r.done]
    span = elapsed_s if elapsed_s is not None else (
        max(0., (max(terminal)-min(r.due for r in requests))/1e9) if terminal else 0.)
    mean = sum(seconds)/len(seconds) if seconds else None
    return dict(boundary='one job is all planned turns of a recorded session; '
            'first turn due to last answer, recorded tools included; unfinished or failed sessions are misses',
        offered=len(rows), complete=len(seconds), misses=len(rows)-len(seconds),
        turns=sum(len(m) for m in sessions.values()), sessions=rows,
        latency_p50_s=quantile(seconds, .5), latency_p99_s=quantile(seconds, .99),
        latency_mean_s=mean, jobs_per_hour_per_user=3600/mean if mean else None,
        jobs_per_hour_per_gpu=len(seconds)*3600/span/gpus if span>0 and gpus>0 else None,
        measured_span_s=span, gpus=gpus)


def summarize(requests, seconds, guest_cpu, client_cpu, *, final_text_gate,
              replay, gpus=1):
    """Every field the closed measurements read, with None for unmeasured."""
    offered = {request.case.text for request in requests}
    dispatch, producer, queue, add = [], [], [], []
    ttft, tpot, latency = [], [], []
    complete = exact = mismatch = unavailable = coalesced = tokens = 0
    slo = [0, 0]
    slo_exact = [0, 0]
    for request in requests:
        dispatch.append((request.dispatched - request.due) / 1e3)
        producer.append((request.enqueued - request.due) / 1e3)
        queue.append((request.dispatched - request.enqueued) / 1e3)
        add.append((request.done - request.dispatched) / 1e3)
        ttft.append(request.ttft())
        latency.append(request.latency())
        if not request.complete:
            continue
        complete += 1
        tokens += request.output_count
        tpot.append(request.tpot())
        coalesced += 0 if request.single_events else 1
        if request.exact:
            exact += 1
        elif request.case.has_reference:
            mismatch += 1
        else:
            unavailable += 1
        for index in range(2):
            if request.ttft() <= (2000 if index else INTERACTIVE_TTFT_MS) and request.tpot() <= (100 if index else 30):
                slo[index] += 1
                if request.exact:
                    slo_exact[index] += 1
    total = len(requests)
    offered_unavailable = sum(not request.case.has_reference for request in requests)
    summary = dict(
        corpus_unique_prompts=len(offered),
        corpus_reused_requests=total - len(offered),
        corpus_sampling="fixed seeded shuffle, cyclic reuse when exhausted; request arrival RNG unchanged",
        requests=total,
        complete=complete,
        failed_or_short=total - complete,
        requests_without_first_token=sum(not request.first for request in requests),
        exact_streams=exact,
        mismatched_complete_streams=mismatch,
        exact_gate_unavailable=unavailable,
        offered_reference_unavailable=offered_unavailable,
        coalesced_token_streams=coalesced,
        per_token_sse_qualified=coalesced == 0,
        complete_output_tokens=tokens,
        arrival_window_s=seconds,
        exact_gate="final_text" if final_text_gate else "token_ids_and_text",
        dispatch_p999_us=quantile(dispatch, 0.999),
        dispatch_qualified=(quantile(dispatch, 0.999) if dispatch else 0) < 100,
        mismatch_rate_complete=(
            mismatch / complete if complete and not unavailable else None),
        mismatch_rate_offered=(None if offered_unavailable else mismatch / total if total else None),
        producer_p999_us=quantile(producer, 0.999),
        owner_queue_p999_us=quantile(queue, 0.999),
        add_handle_p999_us=quantile(add, 0.999),
        guest_host_cpu_seconds=guest_cpu,
        guest_host_cpu_seconds_per_1000_output_tokens=(
            guest_cpu * 1000 / tokens if tokens and guest_cpu is not None else None),
        generator_cpu_seconds=client_cpu,
        cpu_accounting_version=2,
        cpu_boundary=(
            "accounting-v2: cgroup usage_usec or unique Tgid thread-group utime+stime; "
            "entire arrival window plus response drain; excludes generator; null without "
            "target counters"),
        arrival_mode="replay" if replay else "poisson",
    )
    # P99.9 needs 20000 requests to mean anything; below that it is a maximum
    # wearing a percentile's name, so it is left out.
    for name, values in (("ttft", ttft), ("tpot", tpot), ("complete_latency", latency)):
        summary[f"{name}_p50_ms"] = quantile(values, 0.5)
        summary[f"{name}_p99_ms"] = quantile(values, 0.99)
        if total >= 20000 and len(values) >= 20000:
            summary[f"{name}_p999_ms"] = quantile(values, 0.999)
    for index in range(2):
        name = "server_slo" if index else "interactive_slo"
        summary[name] = dict(
            goodput_rps_without_exact=slo[index] / seconds,
            goodput_rps_with_exact=(None if offered_unavailable else slo_exact[index] / seconds),
            fraction_slo_without_exact=slo[index] / total if total else None,
            fraction_slo_with_exact=(None if offered_unavailable else slo_exact[index] / total if total else None),
            rate_meets_99pct_without_exact=slo[index] >= 0.99 * total,
            rate_meets_99pct_with_exact=(
                None if offered_unavailable else slo_exact[index] >= 0.99 * total),
        )
    summary["models"] = models_rows(requests, seconds)
    targets = target_row(requests, summary["models"])
    if targets is not None:
        summary["scaled_slo"] = targets
    summary["jobs"] = jobs_row(requests, gpus)
    if replay and summary["jobs"] is not None:
        summary["request_timings"] = request_timings(requests)
    return summary


def process_cpu(pids):
    """Thread-group CPU seconds of the guest's processes, or None."""
    if not pids:
        return None
    total = 0.0
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        total += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return total


def self_cpu():
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def parse_cases(config, replay):
    """Read the corpus or the replay file into cases."""
    protocol_engine = str(config.get("engine", ""))
    reference_engine = str(config.get("reference_engine") or protocol_engine)
    final_text_gate = protocol_engine == "trtllm"
    path = Path(config["replay" if replay else "corpus"])
    cases = []
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        case = Case(row, reference_engine=reference_engine,
                    final_text_gate=final_text_gate,
                    url=str(config.get("url", "")), model=str(config.get("model", "")))
        case.cache_prompt = config.get("cache_prompt")
        if replay:
            case.replay_fields(row)
        cases.append(case)
    require(cases, "Empty corpus/replay")
    if replay:
        # Arrivals keep file order, so a trace reads the way it was recorded.
        for earlier, later in zip(cases, cases[1:]):
            require(later.arrival >= earlier.arrival,
                    "Replay arrivals must retain file order (ties allowed)")
    return cases, final_text_gate


def route_models(cases, config, protocol):
    """Give every logical model its own endpoint, and refuse collapse."""
    model_map = config.get("model_map") or {}
    logical = {case.model_id for case in cases}
    instances = set()
    for model_id in logical:
        route = model_map.get(model_id)
        require(len(logical) == 1 or route,
                "Multiple logical models require explicit model_map to separately activated instances")
        endpoint = str(route.get("url")) if route else str(config.get("url", ""))
        target = str(route.get("model")) if route else str(config.get("model", ""))
        require(endpoint.startswith("http://") and target,
                "Each model_map route requires direct HTTP url and model")
        # SGLang selects by endpoint. ModelOS likewise selects the numeric
        # /generate/<Instance> route; JSON model names only label the request.
        # OpenAI-compatible workers may select by the body's model instead.
        shared_by_body = protocol != "sglang"
        instance = endpoint + "\n" + target if shared_by_body else endpoint
        # The refusal stays for a server that picks by endpoint alone, and for
        # two routes that name the same model: those really are one worker.
        require(instance not in instances,
                "Distinct logical models must not collapse onto the same worker instance")
        instances.add(instance)
        for case in cases:
            if case.model_id == model_id:
                case.url, case.model = endpoint, target
                case.protocol = str(route.get("protocol", protocol)) if route else protocol
                case.engine = str(route.get("engine", config.get("engine", ""))) if route else str(config.get("engine", ""))
                require(case.protocol in ("sglang", "openai", "openai-chat"), "Unknown model route protocol")


def schedule(cases, config, replay, duration):
    """The arrival plan: (case, offset nanoseconds) in dispatch order."""
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)
    plan = []
    if replay:
        scale = float(config.get("replay_time_scale", 1))
        require(math.isfinite(scale) and scale > 0,
                "Positive finite replay_time_scale required")
        for case in cases:
            plan.append((case, round(case.arrival * scale)))
        return plan, (plan[-1][1] // 1_000_000_000) + 1 if plan else duration
    rate = float(config.get("rate", 0))
    require(rate > 0 and duration > 0, "Positive rate/duration required")
    shape = str(config.get("shape", ""))
    require(shape in ("mixed", "128/128"),
            "Plan open-loop shape must be 128/128 or mixed")
    groups = {name: [] for name in SHAPES}
    for index, case in enumerate(cases):
        if case.shape in groups:
            groups[case.shape].append(index)
    for members in groups.values():
        rng.shuffle(members)
    cursor = {name: 0 for name in SHAPES}
    offset = 0.0
    while True:
        offset += rng.expovariate(rate)
        if offset >= duration:
            break
        if shape == "mixed":
            pick = rng.random()
            running = 0.0
            chosen = 0
            for index, weight in enumerate(MIXED):
                running += weight
                if pick < running:
                    chosen = index
                    break
        else:
            chosen = 0
        name = SHAPES[chosen]
        require(groups[name], "Corpus has no prompts for requested shape")
        members = groups[name]
        case = cases[members[cursor[name] % len(members)]]
        cursor[name] += 1
        plan.append((case, int(offset * 1e9)))
    require(plan, "Empty arrival trace")
    return plan, duration


def write_observed(config, indexed_requests, base):
    raw_path = config.get("raw_output")
    if raw_path:
        with open(raw_path, "w") as stream:
            for index, request in indexed_requests:
                stream.write(json.dumps(dict(
                    request_index=index,
                    case_id=request.case.id,
                    shape=request.case.shape,
                    model_id=request.case.model_id,
                    prefix_group=request.case.prefix_group,
                    input_tokens=request.case.input_tokens,
                    cached_input_tokens=request.cached_input_tokens,
                    arrival_ns=request.case.arrival,
                    due_offset_ns=request.offset,
                    done_offset_ns=request.done - base if request.done else None,
                    first_token_monotonic_ns=request.first,
                    trace_id=request.dispatched,
                    dispatch_us=(request.dispatched - request.due) / 1e3 if request.dispatched else None,
                    ttft_ms=request.ttft() if request.first else None,
                    tpot_ms=request.tpot() if request.complete else None,
                    output_tokens=request.output_count,
                    http_status=request.status,
                    token_ids_available=request.token_ids,
                    complete=request.complete,
                    exact=request.exact,
                    error=request.error or None,
                    output_text=request.text,
                    output_ids=request.tokens,
                )) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())

    engine = str(config.get("engine", ""))
    url = str(config.get("url", ""))
    model = str(config.get("model", ""))
    protocol = str(config.get("protocol", ""))
    replay = bool(config.get("replay"))
    require(protocol in ("sglang", "openai", "openai-chat"), "protocol must be sglang, openai or openai-chat")
    require(url.startswith("http://"), "Use direct HTTP/TCP, no proxy or TLS")
    require(engine and model, "engine and model are required")
    fixture = bool(config.get("unit_fixture"))
    require(not fixture or bool(config.get("diagnostic")),
            "Unit affinity requires diagnostic=true")
    duration = float(config.get("duration_s", 0) or 0)

    cases, final_text_gate = parse_cases(config, replay)
    if replay:
        route_models(cases, config, protocol)
    scale = model_slo(cases, config)
    plan, duration = schedule(cases, config, replay, duration)

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    headers.update(config.get("headers") or {})
    timeout = int(config.get("timeout_ms", 30000)) / 1000
    pids = [int(pid) for pid in config.get("qemu_pids") or []]
    requests = [Request(case, offset) for case, offset in plan]
    guest_before, client_before = process_cpu(pids), self_cpu()
    base = now_ns() + 200_000_000
    # One thread per arrival, started at its own due time. A trace's rate is
    # what the server is offered: a serial loop cannot offer more than one
    # connection's worth at once, so it measures its own round trip and the
    # table's depth is never exercised.
    # A 256 KiB stack keeps thousands of blocked arrivals cheap: each thread
    # waits in its own socket, so the interpreter's lock is free to start the
    # next one. Under the job's 8 GiB RLIMIT_AS, 512 KiB stacks held about
    # 10,500 waiting threads, fewer than RQ1 rate-4 (19,200 requests) keeps
    # open against a saturated server.
    threading.stack_size(256 << 10)
    # glibc gives new threads their own malloc arenas, each reserving up to
    # 64 MiB of address space, so thousands of waiting requests exhaust the
    # job's inherited RLIMIT_AS (eval/memory.py; 8 GiB for host processes)
    # while resident memory stays small: RQ1 rate-4 (19,200 requests) on
    # 11-27 ended in MemoryError at 572 MB RSS. The threads wait in their
    # sockets, so two shared arenas are enough.
    try:
        ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX
    except (OSError, AttributeError):
        pass
    for request in requests:
        request.due = base + request.offset
    threads = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def interrupted(number, frame):
        finished = [r for r in requests if r.done]
        seconds = max((now_ns() - base) / 1e9, 1e-9)
        summary = summarize(finished, seconds, None, self_cpu() - client_before,
            final_text_gate=final_text_gate, replay=replay, gpus=int(config.get("gpus", 1)))
        summary.update(config=config, pass_=False, partial=True, interrupted_signal=number,
            planned_requests=len(requests), unfinished_requests=len(requests)-len(finished),
            boundary='Interrupted summary of terminal requests only; raw observations retain the full plan and in-flight responses. Not full-window SLO or full-run throughput.')
        summary["jobs"] = jobs_row(requests, int(config.get("gpus", 1)), elapsed_s=seconds)
        if replay and summary["jobs"] is not None:
            summary["request_timings"] = request_timings(requests)
        write_observed(config, enumerate(requests), base)
        Path(config["output"]).write_text(json.dumps(summary, allow_nan=False) + "\n")
        # All files above are closed. Exit without waiting for blocked request
        # threads; the owning process group is already being stopped.
        os._exit(128 + number)

    signal.signal(signal.SIGTERM, interrupted)
    timer = None
    if config.get("window_s"):
        timer = threading.Timer(float(config['window_s']) + .2,
                                lambda: os.kill(os.getpid(), signal.SIGTERM))
        timer.daemon = True
        timer.start()
    if config.get("closed_clients"):
        # A recorded agent sends its next turn once its last answer arrived
        # and its tool call ran for its recorded time (the run's think time
        # when the row records none); clients run beside each other. A
        # client's first request keeps its recorded arrival.
        think = int(float(config.get("think_s", 0)) * 1e9)
        if any(request.case.after for request in requests):
            # Recorded agents with subagents (AgentX): a request starts once
            # every request it follows has answered and its recorded gap has
            # passed, so a subagent fan-out runs at once and the next main
            # turn joins it. A request that follows none keeps its arrival.
            by_id = {request.case.id: request for request in requests}
            require(all(name in by_id for request in requests for name in request.case.after),
                    "after names a case of this run")

            def follow(request):
                try:
                    before = [by_id[name] for name in request.case.after]
                    for prior in before:
                        prior.finished.wait()
                    if before:
                        delay = request.case.tool_ns if request.case.tool_ns >= 0 else think
                        answered = max(prior.done or now_ns() for prior in before)
                        request.due = max(answered, base) + delay
                        request.offset = request.due - base
                    request.enqueued = now_ns()
                    while now_ns() < request.due:
                        time.sleep(max(0.0, (request.due - now_ns()) / 1e9 - 0.001))
                    request.dispatched = now_ns()
                    dispatch(request, protocol, engine, headers, timeout)
                finally:
                    request.finished.set()

            for request in requests:
                thread = threading.Thread(target=follow, args=(request,))
                thread.start()
                threads.append(thread)
        else:
            lanes = {}
            for request in requests:
                lanes.setdefault(request.case.client, []).append(request)

            def lane(members):
                for index, request in enumerate(members):
                    if index:
                        delay = request.case.tool_ns if request.case.tool_ns >= 0 else think
                        request.due = max(members[index - 1].done, base) + delay
                        request.offset = request.due - base
                    request.enqueued = now_ns()
                    while now_ns() < request.due:
                        time.sleep(max(0.0, (request.due - now_ns()) / 1e9 - 0.001))
                    request.dispatched = now_ns()
                    dispatch(request, protocol, engine, headers, timeout)

            for members in lanes.values():
                thread = threading.Thread(target=lane, args=(members,))
                thread.start()
                threads.append(thread)
    for request in requests if not config.get("closed_clients") else ():
        request.enqueued = now_ns()
        while now_ns() < request.due:
            pass
        request.dispatched = now_ns()
        thread = threading.Thread(target=dispatch, args=(request, protocol, engine, headers, timeout))
        try:
            thread.start()
        except RuntimeError as error:
            # The address space holds no further waiting thread. This arrival
            # is a failed request, counted with the others, and the replay
            # goes on: an overloaded server must not end the measurement.
            request.error = f"client could not start a request thread: {error}"
            request.done = now_ns()
            request.complete = False
            continue
        threads.append(thread)
    for thread in threads:
        thread.join()
    if timer is not None:
        timer.cancel()
    guest_after, client_after = process_cpu(pids), self_cpu()

    summary = summarize(
        requests, duration, (guest_after - guest_before) if guest_after is not None else None,
        client_after - client_before, final_text_gate=final_text_gate, replay=replay,
        gpus=int(config.get("gpus", 1)))
    summary["config"] = config
    summary["replay_time_scale"] = float(config.get("replay_time_scale", 1))
    if scale is not None:
        summary["scaled_slo"]["scale"] = scale
    # A unit fixture runs on the host's own cores, so its affinity is a
    # fixture's, not the plan's; a real run pins the plan's four cores.
    summary["plan_affinity_qualified"] = not fixture
    summary["diagnostic"] = (
        fixture or not config.get("launcher_manifest") or bool(config.get("diagnostic")))
    summary["boundary"] = (
        "compiled recorded-arrival text HTTP/SSE TCP; arbitrary per-row lengths/model "
        "identity; reference preparation and warmup excluded"
        if replay else
        "compiled Poisson text HTTP/SSE TCP; server tokenization/detokenization; warm "
        "engine; cold restore excluded; TPOT=(last token-first token)/(output tokens-1); "
        "failed/short streams never goodput")
    summary["dispatch_boundary"] = (
        "scheduled arrival to dispatch, including cross-core queue delay; milliseconds of "
        "network connect/receive remain in TTFT")
    summary["pass_"] = True

    write_observed(config, enumerate(requests), base)
    Path(config["output"]).write_text(json.dumps(summary, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False))
    signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as error:
        print(f"LOADGEN_ERROR {error}", file=sys.stderr)
        sys.exit(1)
