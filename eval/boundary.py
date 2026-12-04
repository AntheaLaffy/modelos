#!/usr/bin/env python3
"""One upstream SGLang HTTP/SSE client, with real server-side text processing.

The upstream one_batch_server builds an ID payload even for text datasets. Only
that envelope is changed here, after its request timer starts. The same adapter
is used for stock SGLang, the Linux Rust control and ModelOS. SSE bytes are
retained cheaply and parsed after the upstream latency timer has stopped;
completion counts decide inclusion, while token/text differences are reported.
"""

import json
from types import SimpleNamespace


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
    """Collect final output/counts; cadence, DONE and ID differences are metrics."""
    outputs = [[] for _ in range(streams)]
    texts = ["" for _ in range(streams)]
    counts = [0] * streams
    for line in lines:
        if isinstance(line, str):
            line = line.encode()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            data = json.loads(payload)
        except (ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        if backend == "vllm":
            if not token_ids and streams == 1 and isinstance(usage := (data.get("usage") or {}).get("completion_tokens"), int):
                counts[0] = usage
            for choice in data.get("choices", []):
                index = choice.get("index", 0)
                if not isinstance(index, int) or not 0 <= index < streams:
                    continue
                texts[index] += choice.get("text", (choice.get("delta") or {}).get("content")) or ""
                if choice.get("token_ids") is not None:
                    outputs[index].extend(choice["token_ids"])
                    counts[index] = len(outputs[index])
                else:
                    usage = (data.get("usage") or {}).get("completion_tokens")
                    if isinstance(usage, int):
                        counts[index] = usage
        else:
            index = data.get("index", 0)
            if not isinstance(index, int) or not 0 <= index < streams:
                continue
            meta = data.get("meta_info") or {}
            tokens = data.get("output_ids") or []
            count = meta.get("completion_tokens")
            if not isinstance(count, int):
                count = len(outputs[index]) + len(tokens)
            if len(tokens) >= count:
                outputs[index] = tokens[:count]
            elif len(outputs[index]) + len(tokens) == count:
                outputs[index].extend(tokens)
            elif tokens:
                outputs[index] = tokens
            texts[index] = data.get("text", texts[index])
            counts[index] = count
    available = all(len(tokens) == output_len for tokens in outputs)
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
    endpoint_override=None,
    model_name="perf",
    token_ids=True, headers=None,
    strict_gate=False,
    cache_policy="flush",
    on_first_token=None,
):
    import requests
    from sglang.benchmark import one_batch_server as harness

    original_dataset = harness.get_dataset
    original_post = requests.post
    original_flush = harness._flush_cache_with_retry
    original_metrics = harness.get_cache_tokens_from_metrics
    original_finish = harness.validate_finish_reason
    finish_reasons = []
    received = []
    first_seen = False
    response_headers = []
    if cache_policy != "flush":
        # The caller either disabled reuse in TRT or flushed before the idle
        # interval. Do not wake an idle service with an extra reset request.
        def disabled_cache(*args, **kwargs):
            pass

        harness._flush_cache_with_retry = disabled_cache
        if cache_policy in ("preflushed", "cache-prompt-disabled"):
            harness.get_cache_tokens_from_metrics = lambda *a, **k: None
    texts = {tuple(c["input_ids"]): c["text"] for c in cases}
    harness.get_dataset = lambda *args, **kw: [
        SimpleNamespace(prompt=c["input_ids"]) for c in cases
    ]

    def post(endpoint, *args, **kwargs):
        # A scene may select a native Instance by path. The harness builds
        # `url + "/generate"` itself, so the selection is applied here, at the
        # one place every POST passes through -- the same rewrite perf_client
        # does for a routed closed scene. The kind is decided from the path the
        # harness asked for, because the selected one ends in an Instance id.
        kind = ("completions" if str(endpoint).endswith("/v1/completions")
                else "generate" if str(endpoint).endswith("/generate") else None)
        if endpoint_override and kind:
            endpoint = str(endpoint)[: -len("/v1/completions" if kind == "completions"
                                            else "/generate")] + endpoint_override
        kwargs["headers"] = dict(kwargs.get("headers") or {}, **(headers or {}))
        payload = kwargs.get("json")
        generation = kind is not None
        if kind == "completions" and payload:
            payload = dict(payload)
            payload["prompt"] = [texts[tuple(ids)] for ids in payload["prompt"]]
            payload["stream_options"] = dict(include_usage=True, continuous_usage_stats=True)
            if cache_policy == "cache-prompt-disabled":
                payload["cache_prompt"] = False
                payload["stream_options"] = dict(include_usage=True)
            if token_ids:
                payload.update(return_token_ids=True, stream_interval=1)
            elif cache_policy != "cache-prompt-disabled":
                payload["detokenize"] = True
            if endpoint_override and endpoint_override.endswith('/chat/completions'):
                payload['messages'] = [dict(role='user', content=payload.pop('prompt')[0])]
            kwargs["json"] = payload
        if kind == "generate" and payload and "input_ids" in payload:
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
                        # llama.cpp's OpenAI-compatible stream carries `data: null`
                        # frames between a batch's choices; the upstream batch
                        # client parses every `data:` frame as an object
                        # (bench-qwen3-06b-b128-llamacpp-1795897382422915382,
                        # TypeError at one_batch_server.run_one_case). They carry
                        # no token, so they are kept out of the client's stream.
                        if line.startswith(b"data:") and line[5:].strip() == b"null":
                            continue
                        if on_first_token is not None and not first_seen and line.startswith(b"data:"):
                            import time
                            arrival = time.monotonic_ns()
                            payload = line[5:].strip()
                            if payload != b"[DONE]":
                                data = json.loads(payload)
                                positive = (any(c.get("token_ids") or (not token_ids and c.get("text", (c.get("delta") or {}).get("content"))) for c in data.get("choices", [])) if backend == "vllm" else data.get("meta_info", {}).get("completion_tokens", 0) > 0)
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
    # Upstream validates the terminal reason after streaming. Under the shared
    # completion-count policy it remains an observation, including abort.
    harness.validate_finish_reason = lambda reason, **kwargs: finish_reasons.append(reason)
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
        harness.validate_finish_reason = original_finish
    outputs, output_texts, counts, available = parse_stream(
        received, len(cases), output_len, backend, token_ids
    )
    matches = []
    for case, tokens, text in zip(cases, outputs, output_texts):
        has_reference = "output_text" in case and (not token_ids or "output_ids" in case)
        matched = has_reference and text == case["output_text"] and (
            not token_ids or tokens == case.get("output_ids"))
        matches.append(matched)
    row = vars(measured).copy()
    row.update(
        protocol_completed=counts == [output_len] * len(cases),
        finish_reasons=finish_reasons,
        per_token_sse_qualified=None,
        complete_streams=sum(count == output_len for count in counts),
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


def original_worker(url, case, *, backend, model_name, token_ids=True, timeout=120,
                    endpoint_override=None, headers=None):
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
        # A scene may name a different path for the same OpenAI-shaped reply:
        # Strata's wrapper serves /v1/chat/completions, not /v1/completions,
        # and a chat path takes `messages` rather than `prompt`.
        endpoint = endpoint_override or "/v1/completions"
        if endpoint.endswith("/chat/completions"):
            body.pop("prompt", None)
            body["messages"] = [{"role": "user", "content": case["text"]}]
    request = urllib.request.Request(
        url + endpoint, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})}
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
        text, tokens = choice.get("text", (choice.get("message") or {}).get("content", "")), choice.get("token_ids")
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
