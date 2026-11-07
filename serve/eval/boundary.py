#!/usr/bin/env python3
"""One upstream SGLang HTTP/SSE client, with real server-side text processing.

The upstream one_batch_server builds an ID payload even for text datasets. Only
that envelope is changed here, after its request timer starts. The same adapter
is used for stock SGLang, the Linux Rust control and ModelOS. SSE bytes are
retained cheaply and checked after the upstream latency timer has stopped.
"""

import json
from types import SimpleNamespace
from serve.eval.gates import ExactGate


class Detokenizer:
    """Reuse SGLang's incremental batch decoder, including prompt context."""

    def __init__(self, tokenizer, accounting):
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager
        from sglang.srt.managers.schedule_batch import INIT_INCREMENTAL_DETOKENIZATION_OFFSET

        self.offset = INIT_INCREMENTAL_DETOKENIZATION_OFFSET
        self.manager = DetokenizerManager.__new__(DetokenizerManager)
        self.manager.tokenizer = tokenizer
        self.manager.vocab_size = len(tokenizer)
        self.manager.decode_status = {}
        self.manager.disable_tokenizer_batch_decode = False
        self.pending = []
        self.accounting = accounting

    async def decode(self, rid, prompt, token, first, finished):
        import asyncio

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self.pending:
            loop.call_soon(self.flush)
        context = prompt[-self.offset :] if first else []
        self.pending.append((rid, context + [token], len(context), finished, future))
        return await future

    def flush(self):
        import time

        pending, self.pending = self.pending, []
        start = time.thread_time_ns()
        batch = SimpleNamespace(
            rids=[r[0] for r in pending],
            decode_ids=[r[1] for r in pending],
            read_offsets=[r[2] for r in pending],
            finished_reasons=[{"type": "length"} if r[3] else None for r in pending],
            decoded_texts=[""] * len(pending),
            skip_special_tokens=[True] * len(pending),
            spaces_between_special_tokens=[True] * len(pending),
            no_stop_trim=[False] * len(pending),
        )
        try:
            texts = self.manager._decode_batch_token_id_output(batch)
            for row, text in zip(pending, texts):
                if not row[4].done():
                    row[4].set_result(text)
        except BaseException as error:
            for row in pending:
                if not row[4].done():
                    row[4].set_exception(error)
        finally:
            self.accounting["detokenize_ns"] += time.thread_time_ns() - start


def parse_stream(lines, streams, output_len, backend, token_ids=True):
    """Validate completion and per-token SSE before any numerical credit."""
    outputs = [[] for _ in range(streams)]
    texts = ["" for _ in range(streams)]
    counts = [0] * streams
    finished = set()
    done = False

    def require(ok, message):
        if not ok:
            raise AssertionError(message)

    def update(index, count, reason):
        require(0 <= index < streams, "Unexpected stream index")
        previous = counts[index]
        require(
            type(count) is int and previous <= count <= output_len,
            "Invalid or regressing completion count",
        )
        require(count - previous <= 1, "Coalesced token SSE")
        counts[index] = count
        if reason is not None:
            reason = reason.get("type") if isinstance(reason, dict) else reason
            require(reason in ("length", "stop"), "Aborted HTTP stream")
            require(count == output_len, "Short terminal stream")
            finished.add(index)

    for line in lines:
        if isinstance(line, str):
            line = line.encode()
        if not line.startswith(b"data:"):
            continue
        require(not done, "Data after terminal DONE")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            continue
        data = json.loads(payload)
        require("error" not in data, "HTTP stream error")
        if backend == "vllm":
            for choice in data.get("choices", []):
                index = choice["index"]
                require(0 <= index < streams, "Unexpected stream index")
                texts[index] += choice.get("text", "")
                if choice.get("token_ids") is not None:
                    outputs[index].extend(choice["token_ids"])
                    count = len(outputs[index])
                else:
                    count = (data.get("usage") or {}).get("completion_tokens", counts[index])
                update(index, count, choice.get("finish_reason"))
        else:
            index = data["index"]
            require(0 <= index < streams, "Unexpected stream index")
            count = data["meta_info"]["completion_tokens"]
            tokens = data.get("output_ids", [])
            before = outputs[index]
            require(type(count) is int and counts[index] <= count <= output_len,
                    "Invalid or regressing completion count")
            if len(tokens) >= count:
                # Stock SGLang may serialize an already-extended cumulative
                # list beside an earlier event's completion count. Credit only
                # that count's prefix; terminal output must still be complete.
                require(data["meta_info"].get("finish_reason") is None or len(tokens) == count,
                        "Terminal token/count mismatch")
                require(tokens[: len(before)] == before, "Cumulative token prefix changed")
                outputs[index] = tokens[:count]
            else:
                require(len(before) + len(tokens) == count, "Token/count mismatch")
                outputs[index].extend(tokens)
            texts[index] = data.get("text", texts[index])
            update(index, count, data["meta_info"].get("finish_reason"))
    require(
        done and len(finished) == streams and counts == [output_len] * streams,
        "Incomplete/short HTTP stream or missing DONE",
    )
    available = all(len(tokens) == output_len for tokens in outputs)
    require(not token_ids or available, "Missing response token IDs")
    return outputs, texts, counts, available


def measure(
    url,
    cases,
    input_len,
    output_len,
    result_filename,
    run_name,
    accounting=None,
    *,
    backend="sglang",
    model_name="perf",
    token_ids=True,
    strict_gate=True,
    cache_policy="flush",
    on_first_token=None,
):
    import requests
    from sglang.benchmark import one_batch_server as harness

    original_dataset = harness.get_dataset
    original_post = requests.post
    original_flush = harness._flush_cache_with_retry
    original_metrics = harness.get_cache_tokens_from_metrics
    received = []
    first_seen = False
    response_headers = []
    assert cache_policy in ("flush", "block-reuse-disabled", "preflushed"), cache_policy
    if cache_policy != "flush":
        if cache_policy == "block-reuse-disabled":
            assert backend == "vllm" and not token_ids, "Only explicitly configured TRT skips reset"
        else:
            assert backend == "sglang" and token_ids, "Preflushed idle uses the SGLang text adapter"

        # The caller either disabled reuse in TRT or flushed before the idle
        # interval. Do not wake an idle service with an extra reset request.
        def disabled_cache(*args, **kwargs):
            pass

        harness._flush_cache_with_retry = disabled_cache
        if cache_policy == "preflushed":
            harness.get_cache_tokens_from_metrics = lambda *a, **k: None
    texts = {tuple(c["input_ids"]): c["text"] for c in cases}
    harness.get_dataset = lambda *args, **kw: [
        SimpleNamespace(prompt=c["input_ids"]) for c in cases
    ]

    def post(endpoint, *args, **kwargs):
        payload = kwargs.get("json")
        generation = endpoint.endswith("/generate") or endpoint.endswith("/v1/completions")
        if endpoint.endswith("/v1/completions") and payload:
            payload = dict(payload)
            payload["prompt"] = [texts[tuple(ids)] for ids in payload["prompt"]]
            payload["stream_options"] = dict(include_usage=True, continuous_usage_stats=True)
            if token_ids:
                payload.update(return_token_ids=True, stream_interval=1)
            else:
                payload["detokenize"] = True
            kwargs["json"] = payload
        if endpoint.endswith("/generate") and payload and "input_ids" in payload:
            payload = dict(payload)
            payload["text"] = [texts[tuple(ids)] for ids in payload.pop("input_ids")]
            kwargs["json"] = payload
        if generation and accounting is not None:
            accounting["before"] = accounting["begin"]()
        response = original_post(endpoint, *args, **kwargs)
        if generation:
            response.raise_for_status()
            response_headers.append(response.elapsed.total_seconds())
            original_lines = response.iter_lines

            def lines(*a, **kw):
                try:
                    for line in original_lines(*a, **kw):
                        nonlocal first_seen
                        if on_first_token is not None and not first_seen and line.startswith(b"data:"):
                            import time
                            arrival = time.monotonic_ns()
                            payload = line[5:].strip()
                            if payload != b"[DONE]":
                                data = json.loads(payload)
                                positive = any(c.get("token_ids") for c in data.get("choices",[])) if backend=="vllm" else data.get("meta_info",{}).get("completion_tokens",0)>0
                                if positive:
                                    first_seen = True
                                    on_first_token(arrival)
                        received.append(line)
                        yield line
                finally:
                    if accounting is not None:
                        accounting["after"] = accounting["end"]()

            response.iter_lines = lines
        return response

    requests.post = post
    try:
        measured = harness.run_one_case(
            url=url,
            batch_size=len(cases),
            input_len=input_len,
            output_len=output_len,
            temperature=0,
            ignore_eos=True,
            return_logprob=False,
            stream_interval=1,
            input_len_step_percentage=0,
            run_name=run_name,
            result_filename=str(result_filename),
            tokenizer=None,
            dataset_name="random-ids",
            backend=backend,
            model_name=model_name,
        )
    finally:
        harness.get_dataset = original_dataset
        requests.post = original_post
        harness._flush_cache_with_retry = original_flush
        harness.get_cache_tokens_from_metrics = original_metrics
    outputs, output_texts, counts, available = parse_stream(
        received, len(cases), output_len, backend, token_ids
    )
    matches = []
    gate = ExactGate()
    for case, tokens, text in zip(cases, outputs, output_texts):
        has_reference = "output_text" in case and (not token_ids or "output_ids" in case)
        matched = has_reference and gate.matches(
            case.get("output_ids"), case["output_text"], tokens, text, token_ids
        )
        matches.append(matched)
        if strict_gate and has_reference:
            assert matched, ("exact HTTP token/text gate", case.get("case_id"), tokens, text)
    row = vars(measured).copy()
    row.update(
        protocol_completed=True,
        per_token_sse_qualified=True,
        complete_streams=len(cases),
        token_ids_available=available,
        completion_token_counts=counts,
        exact_streams=sum(matches),
        expected_streams=sum(("output_ids" if token_ids else "output_text") in c for c in cases),
        exact_gate="token_ids_and_text" if token_ids else "final_text",
        cache_policy=cache_policy,
        client_response_headers_s=response_headers,
        client_ttft_s=measured.last_ttft,
        client_stream_tail_s=measured.latency - measured.last_ttft,
        client_timing_boundary="headers: requests send through HTTP response headers, including TCP/server wait; TTFT: upstream send through first token; tail: first token through complete SSE; overlapping intervals, not an additive server partition",
    )
    prompt_rate = output_len == 1 and input_len >= 512
    row.update(
        boundary="HTTP/SSE TCP, server tokenization and detokenization, warm engine; cold restore excluded",
        output_texts=output_texts,
        rate_unit="prompt tok/s" if prompt_rate else "output tok/s",
        full_tokens_per_second=len(cases)
        * (input_len if prompt_rate else output_len)
        / measured.latency,
        matched_tokens_per_second=measured.input_throughput
        if prompt_rate
        else measured.output_throughput
        if output_len > 1
        else len(cases) / measured.latency,
    )
    return row, outputs if available else [None] * len(cases)


def original_worker(url, case, *, backend, model_name, token_ids=True, timeout=120):
    """Untimed B1 final-output oracle; SSE cadence belongs to the timed replay.

    Use the engine's own normal non-streaming API. Never reconstruct response
    tokens from text or reuse an output from the timed replay as its reference.
    """
    import urllib.request

    budget = case["output_tokens"]
    body = dict(stream=False)
    if backend == "sglang":
        body.update(
            text=case["text"],
            sampling_params=dict(temperature=0, max_new_tokens=budget, ignore_eos=True),
        )
        endpoint = "/generate"
    else:
        body.update(
            model=model_name, prompt=case["text"], temperature=0, max_tokens=budget, ignore_eos=True
        )
        if token_ids:
            body["return_token_ids"] = True
        else:
            body["detokenize"] = True
        endpoint = "/v1/completions"
    request = urllib.request.Request(
        url + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        data = json.load(response)
    if backend == "sglang":
        meta = data["meta_info"]
        count, reason = meta["completion_tokens"], meta["finish_reason"]
        text, tokens = data["text"], data.get("output_ids")
    else:
        choice = data["choices"][0]
        count, reason = data["usage"]["completion_tokens"], choice["finish_reason"]
        text, tokens = choice["text"], choice.get("token_ids")
    if isinstance(reason, dict):
        reason = reason.get("type")
    if reason not in ("length", "stop") or count != budget or not isinstance(text, str):
        raise ValueError("Incomplete/aborted original-worker response: " + case["case_id"])
    if token_ids and (
        not isinstance(tokens, list)
        or len(tokens) != budget
        or any(type(token) is not int for token in tokens)
    ):
        raise ValueError("Missing original-worker token IDs: " + case["case_id"])
    ref = dict(
        output_text=text,
        original_worker_batch=1,
        reference_boundary="untimed non-streaming original worker; full output budget",
        gate="token_ids_and_text" if token_ids else "final_text",
    )
    if token_ids:
        ref["output_ids"] = tokens
    return ref
