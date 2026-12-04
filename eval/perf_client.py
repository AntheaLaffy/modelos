#!/usr/bin/env python3
"""Isolate native-library failures; use one upstream client for production APIs."""

import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
sys.path.insert(0, str(REPO))
from eval.gates import policy  # noqa: E402 (snapshot source root)
from eval.counters import decode as decode_counters

def flush_cache(base, endpoint, headers):
    """Post a cache flush, carrying the scene's auth headers.

    The stock sglang helper posts with no headers; an engine that requires a
    key on every endpoint (Strata) answers 401 without them.
    """
    import urllib.request
    request = urllib.request.Request(base + endpoint, data=b"", method="POST")
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    with urllib.request.urlopen(request, timeout=30) as reply:
        return reply.status


job = Path(sys.argv[1])
result = dict(pass_=False, closed_loops=[], open_loops=[])


def save(path, row):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(row, indent=2) + "\n")
    temporary.replace(path)


try:
    os.sched_setaffinity(0, {20, 21, 22, 23})
    cfg = json.loads((job / "job.json").read_text())
    initialized = dict(client_initialized=True)
    if cfg.get("cold_sample") or not cfg.get("lifecycle", {}).get("recorded_replay"):
        from sglang.benchmark import one_batch_server as harness
        import torch
        initialized["torch"] = torch.__version__
    save(job / "client-ready.json", initialized)
    while not (job / "client-start.json").exists():
        time.sleep(0.1)
    cfg = json.loads((job / "job.json").read_text())
    activation = json.loads((job / "client-start.json").read_text())
    # The harness flushes the cache itself, with requests.post and no headers.
    # An engine that authenticates every endpoint (Strata) answers 401 there,
    # so the scene's auth headers become the process-wide default for this
    # client; nothing else in the job posts without them.
    if cfg.get("headers"):
        import requests
        _session = requests.Session()
        _session.headers.update(cfg["headers"])
        requests.post = _session.post
    if cfg.get("no_cache_flush"):
        # The harness always flushes at entry. An engine that serves no
        # cache-flush route (Strata's wrapper has /v1/models, /health, /props
        # and /slots only) answers 404; the scene says it has none.
        import sglang.benchmark.one_batch_server as _obs
        _obs._flush_cache_with_retry = lambda *a, **k: None
    base = activation["base"]
    # The frozen pre-UEFI control keeps its pinned payload and production
    # ModelOS protocol/oracle. Canonical ModelOS still boots its one NVMe ESP.
    engine = "modelos" if cfg["engine"] == "modelos-control" else cfg["engine"]
    # An engine may say which HTTP dialect it speaks: Strata serves the SGLang
    # protocol (/generate, /flush_cache) without being named sglang-*, so a
    # scene names the cache-flush endpoint rather than relying on the prefix.
    # A scene names the HTTP dialect its engine speaks: Strata's wrapper
    # answers /v1/chat/completions and a SGLang-style /generate, not the
    # /v1/completions form the vLLM backend posts.
    if cfg.get("http_backend"):
        backend = cfg["http_backend"]
    elif cfg.get("cache_flush") == "/flush_cache":
        backend = "sglang"
    else:
        backend = "sglang" if engine.startswith("sglang") or engine == "modelos" else "vllm"
    token_ids = engine not in ("trtllm", "llamacpp")
    from eval.boundary import measure

    options = dict(
        backend=backend,
        model_name=activation["served_model"],
        token_ids=token_ids,
        strict_gate=False,
        cache_policy=("cache-prompt-disabled" if engine == "llamacpp" else
                      "flush" if token_ids else "block-reuse-disabled"),
    )
    # A scene may name the path its engine answers, when it is neither
    # /generate nor /v1/completions. Our own reference request takes it as a
    # keyword; the harness builds its URLs itself, so for the harness the path
    # is rewritten at the one place every POST passes through.
    endpoint_override = cfg.get("http_endpoint")
    if endpoint_override:
        import requests
        _original_post = requests.post

        def _post(path, *args, **kwargs):
            for generated in ("/v1/completions", "/generate"):
                if str(path).endswith(generated):
                    path = str(path)[: -len(generated)] + endpoint_override
                    break
            if endpoint_override.endswith("/chat/completions"):
                body = kwargs.get("json")
                if isinstance(body, dict) and "prompt" in body:
                    body = dict(body)
                    body["messages"] = [{"role": "user", "content": body.pop("prompt")}]
                    kwargs["json"] = body
            return _original_post(path, *args, **kwargs)

        requests.post = _post
    if cfg.get("cold_sample"):
        from eval.cold import run_client
        result=run_client(job,cfg,activation)
        raise SystemExit(0 if result["pass_"] else 1)
    if cfg.get("lifecycle"):
        from eval.lifecycle import run
        result=run(job,cfg,activation)
        raise SystemExit(0 if result["pass_"] else 1)
    if cfg.get("replay") or cfg.get("replays"):
        from eval.arrivals import run

        result = run(job, cfg, activation, harness=harness)
        raise SystemExit(0 if result["pass_"] else 1)
    pools = {}
    for path in [cfg["corpus"], cfg.get("long_corpus")]:
        if not path:
            continue
        with Path(path).open() as source:
            for line in source:
                c = json.loads(line)
                pools.setdefault(c["shape"], []).append(c)
    shapes = (
        [("128/128", b) for b in cfg.get("batches", [1, 4, 16, 32, 64])]
        + [(s, 1) for s in ["64/1", "512/1", "1024/1"]]
        + [("2048/128", b) for b in [1, 16]]
    )
    shapes = [tuple(x) for x in cfg.get("closed_shapes", shapes)]
    import urllib.request

    current_path = None
    paths = cfg.get("gpu_paths") or [None]
    if any(path not in (None, "auto", "captured", "native") for path in paths):
        raise ValueError("Unknown GPU path")

    def server_metrics():
        """Cumulative histogram sums and counts from the server's /metrics."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base + "/metrics", timeout=10) as reply:
            text = reply.read().decode()
        values = {}
        for line in text.splitlines():
            name, _, value = line.rpartition(" ")
            if name and not line.startswith("#") and name.split("{")[0].endswith(("_sum", "_count")):
                values[name] = float(value)
        return values

    def select_path(path):
        global current_path
        if path == current_path:
            return
        request = urllib.request.Request(
            base + "/modelos_gpu_path/" + path, method="POST", data=b""
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            request, timeout=10
        ) as reply:
            if reply.status != 200 or json.load(reply) != {}:
                raise ValueError("GPU path selection failed")
        current_path = path

    def capture_phase(label):
        if cfg.get("timeline_capture"):
            (job / "kernel-capture/phase").write_text(label)

    for gpu_path, shape, batch, repeat in [
        (path, s, b, r)
        for path in paths
        for s, b in shapes
        for r in range(cfg.get("closed_repeats", 5))
    ]:
        select_path(gpu_path)
        assert len(pools.get(shape, [])) >= batch, ("Missing exact-length corpus", shape, batch)
        input_len, output_len = map(int, shape.split("/"))
        group = [c for c in pools[shape] if c.get("batch", batch) == batch][:batch]
        assert len(group) == batch, ("Missing batch-specific original-worker corpus", shape, batch)
        if engine == "modelos":
            expected = []
            for c in group:
                ref = c["references"][cfg.get("reference_engine") or engine]
                expected.append(
                    dict(c, output_ids=ref["output_ids"], output_text=ref["output_text"])
                )
        else:
            capture_phase(f"reference-{shape}-B{batch}-R{repeat}")
            original, ids = measure(
                base,
                group,
                input_len,
                output_len,
                job / "reference-harness.jsonl",
                f"original-worker-{shape}-B{batch}",
                **options,
            )
            expected = [
                dict(c, output_text=text, **({"output_ids": tokens} if tokens is not None else {}))
                for c, tokens, text in zip(group, ids, original["output_texts"])
            ]
        idle_s = cfg.get("idle_seconds", 0)
        observed_idle_s = None
        measured_options = options
        if idle_s:
            # Reset before the quiet interval. The timed call must be the
            # first service traffic after sleep, including no metrics query.
            flush_cache(base, "/flush_cache" if backend == "sglang" else "/reset_prefix_cache",
                        cfg.get("headers"))
            idle_begin = time.monotonic_ns()
            time.sleep(idle_s)
            observed_idle_s = (time.monotonic_ns() - idle_begin) / 1e9
            measured_options = dict(options, cache_policy="preflushed")
        capture_phase(f"production-{shape}-B{batch}-R{repeat}")
        before = server_metrics() if cfg.get("server_metrics") else None
        measured, output = measure(
            base,
            expected,
            input_len,
            output_len,
            job / "closed-harness.jsonl",
            f"production-{gpu_path or engine}-{shape}-B{batch}",
            **measured_options,
        )
        after = server_metrics() if before is not None else None
        # Keep the failed gate reviewable outside Git, without selecting responses.
        with (job / "closed-gates.jsonl").open("a") as gates:
            for c, tokens, text in zip(expected, output, measured["output_texts"]):
                gates.write(
                    json.dumps(
                        dict(
                            gpu_path=gpu_path,
                            shape=shape,
                            batch=batch,
                            case_id=c.get("case_id"),
                            expected_ids=c.get("output_ids"),
                            actual_ids=tokens,
                            expected_text=c["output_text"],
                            actual_text=text,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        matching_tokens = sum(
            sum(a == b for a, b in zip(t, c["output_ids"]))
            for t, c in zip(output, expected)
            if t is not None
        )
        row = dict(
            gpu_path=gpu_path,
            batch=batch,
            input_tokens=input_len,
            output_tokens=output_len,
            latency_s=measured["latency"],
            client_response_headers_s=measured["client_response_headers_s"],
            client_ttft_s=measured["client_ttft_s"],
            client_stream_tail_s=measured["client_stream_tail_s"],
            client_timing_boundary=measured["client_timing_boundary"],
            output_tokens_per_second=batch * output_len / measured["latency"],
            qualified=measured["complete_streams"] == batch,
            complete_streams=measured["complete_streams"],
            completion_token_counts=measured["completion_token_counts"],
            protocol_completed=measured["protocol_completed"],
            per_token_sse_qualified=measured["per_token_sse_qualified"],
            token_gate=f"{matching_tokens}/{batch * output_len}"
            if token_ids
            else f"{measured['exact_streams']}/{batch} exact final texts",
            exact_streams=measured["exact_streams"],
            stream_mismatch_rate=1 - measured["exact_streams"] / batch,
            token_mismatch_rate=1 - matching_tokens / (batch * output_len) if token_ids else None,
            exact_gate=measured["exact_gate"],
        )
        if after is not None:
            row["server_metrics"] = dict(
                deltas={k: v - before.get(k, 0.0) for k, v in after.items() if v != before.get(k, 0.0)},
                boundary="server's own histogram sums and counts read before and after this one request "
                "(the measurement's cache flush precedes it); the server's stage boundaries")
        if idle_s:
            row.update(requested_idle_s=idle_s, observed_idle_s=observed_idle_s,
                       idle_boundary="Cache flush completes before host sleep; no reset or metrics traffic between sleep and timed text HTTP/SSE request; retained engine, initial provider preparation included")
        row.update(
            repeat=repeat,
            gate_policy=policy(
                dict(
                    requests=batch,
                    complete=measured["complete_streams"],
                    mismatched_complete_streams=batch - measured["exact_streams"],
                    protocol_completed=measured["protocol_completed"],
                    per_token_sse_qualified=measured["per_token_sse_qualified"],
                ),
                engine,
                batch=batch,
            ),
        )
        result["closed_loops"].append(row)
        if shape == "128/128" and batch == 1:
            result["closed_loop"] = row
        save(job / "client-progress.json", result)
    # Independent original production endpoint vectors. The same rule is used
    # for every engine, with no response-based selection of a stable subset.
    # An explicit empty list means no open loop; only a missing key takes the
    # default, so a closed-only scene does not run a rate it never named.
    if "open_rates" in cfg:
        rates = list(cfg["open_rates"])
    else:
        rates = [cfg.get("open_rate", 32)]
    # An open loop needs a pool sized for its peak rate; a closed-only scene
    # has none, and `max` on an empty list is itself an error.
    open_pool = (
        math.ceil(max(rates) * max(cfg.get("open_duration", 2), cfg.get("warmup_duration", 5)) * 1.2)
        + 32
        if rates else 0
    )
    reference_cases = max(256, open_pool)
    # A closed-only scene needs no open-loop pool: it measures its declared
    # shapes and nothing else, so a scene may cap the reference set. Strata
    # serves one sequence at a time, and each extra pass is a full model run.
    if cfg.get("closed_shapes") and not cfg.get("open_rates"):
        reference_cases = min(reference_cases, max(
            1, sum(batch for _shape, batch in cfg["closed_shapes"])))
    if engine == "modelos" or (engine == "llamacpp" and cfg.get("reference_corpus")):
        import shutil

        shutil.copyfile(cfg["reference_corpus"], job / "reference-corpus.jsonl")
    elif cfg.get("open_shapes", [cfg.get("open_shape", "128/128")]):
        # Closed-only interleaved turns already obtained their independent
        # original-worker outputs above; do not generate an unused open pool.
        with (job / "reference-corpus.jsonl").open("w") as dest:
            # A scene that measures one shape needs a reference only for that
            # shape; building the rest costs a full Strata pass each and an
            # unused pool can hand the harness an empty batch, which divides by
            # a zero TTFT.
            wanted = {shape for shape, _batch in (cfg.get("closed_shapes") or [])}
            for shape in [s for s in ["128/128", "64/1", "512/1", "1024/1"] if not wanted or s in wanted]:
                cases = pools.get(shape, [])[:reference_cases]
                if not cases:
                    continue
                input_len, output_len = map(int, shape.split("/"))
                for start in range(0, len(cases), 64):
                    group = cases[start : start + 64]
                    capture_phase(f"reference-pool-{shape}-{start}")
                    row, outputs = measure(
                        base,
                        group,
                        input_len,
                        output_len,
                        job / "reference-harness.jsonl",
                        "original-worker-reference",
                        endpoint_override=endpoint_override,
                        **options,
                    )
                    for c, tokens, text in zip(group, outputs, row["output_texts"]):
                        recorded = dict(
                            c,
                            references={
                                engine: dict(
                                    output_ids=tokens,
                                    output_text=text,
                                    original_worker_batch=len(group),
                                    gate="token_ids_and_text" if token_ids else "final_text",
                                )
                            },
                        )
                        dest.write(json.dumps(recorded, separators=(",", ":")) + "\n")

    def flush():
        # A scene whose engine has no cache-flush route declares it, the same
        # way the harness's entry flush is skipped.
        if token_ids and not cfg.get("no_cache_flush"):
            flush_cache(base, "/flush_cache" if backend == "sglang" else "/reset_prefix_cache",
                        cfg.get("headers"))

    load = dict(
        engine=engine,
        reference_engine=cfg.get("reference_engine", engine),
        protocol="sglang" if backend == "sglang" else "openai",
        model=activation["served_model"],
        url=base + ("/generate" if backend == "sglang" else "/v1/completions"),
        corpus=str(job / "reference-corpus.jsonl"),
        shape=cfg.get("open_shape", "128/128"),
        rate=cfg.get("open_rate", 32),
        duration_s=cfg.get("open_duration", 2),
        seed=20261105,
        diagnostic=True,
        launcher_manifest=activation["launcher"],
        qemu_pids=activation["qemu_pids"],
    )

    if engine == "llamacpp":
        load.update(cache_prompt=False, final_text_gate=True)

    def trace(config, name):
        config = dict(
            config, output=str(job / (name + ".json")), raw_output=str(job / (name + ".jsonl"))
        )
        path = job / (name + "-config.json")
        save(path, config)
        profile = None
        if engine == "modelos" and cfg.get("component_profiles"):
            profile = dict(boundary="same open arrival window plus response drain; aggregate owner/compose/submit/device elapsed intervals, not a per-request additive P99 partition")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                request = urllib.request.Request(base + "/modelos_profile/reset", method="POST", data=b"")
                with opener.open(request, timeout=10) as reply:
                    profile["reset_status"] = reply.status
            except (OSError, ValueError) as error:
                profile["reset_error"] = repr(error)
        subprocess.run([str(job / "loadgen"), str(path)], check=True)
        row = json.loads(Path(config["output"]).read_text())
        if profile is not None:
            try:
                with opener.open(base + "/modelos_stats", timeout=10) as reply:
                    stats = json.load(reply)
                profile.update(stats=stats, counters=decode_counters(stats))
            except (OSError, ValueError) as error:
                profile["sample_error"] = repr(error)
            save(job / (name + "-profile.json"), profile)
            row["counter_profile"] = profile
        return row

    for gpu_path, shape in [
        (path, shape)
        for path in paths
        for shape in cfg.get("open_shapes", [cfg.get("open_shape", "128/128")])
    ] if rates else []:
        select_path(gpu_path)
        for rate in rates:
            load.update(rate=rate, shape=shape)
            tag = f"{gpu_path or engine}-" + shape.replace("/", "-") + f"-{rate}"
            result["stage"] = f"representative untimed {shape} workload warmup at {rate} requests/s"
            save(job / "client-progress.json", result)
            flush()
            trace(dict(load, duration_s=cfg.get("warmup_duration", 5)), f"open-{tag}-warmup")
            for repeat in range(cfg.get("open_repeats", 3)):
                flush()
                result["stage"] = (
                    f"compiled open-loop {shape} production diagnostic at {rate} requests/s"
                )
                save(job / "client-progress.json", result)
                row = trace(dict(load, seed=load["seed"] + repeat), f"open-{tag}-{repeat}")
                row["gpu_path"] = gpu_path
                # A rate sweep is allowed to be past capacity: the SLO
                # fraction is the answer there, so short requests are the
                # observation, not a failed trace.
                row["gate_policy"] = policy(row, engine, open_loop=True,
                                            saturation_expected=bool(cfg.get("open_rates")))
                result["open_loops"].append(row)
                if "open_loop" not in result:
                    result["open_loop"] = row
                save(job / "client-progress.json", result)
    # Run diagnostics only after every latency/trace series. They never enter
    # the uninstrumented timing populations above and retain identical gates.
    if cfg.get("component_profiles"):
        if engine != "modelos":
            raise ValueError("Component counters require the ModelOS owner")
        result["component_profiles"] = []
        diagnostic_shapes = cfg.get("component_shapes", [
            ["128/128",batch] for batch in cfg.get("component_batches",[1,64])
        ])
        for gpu_path in paths:
            select_path(gpu_path)
            repeats = {}
            for shape,batch in diagnostic_shapes:
                key = (shape, batch)
                repeat = repeats.get(key, 0)
                repeats[key] = repeat + 1
                input_len,output_len=map(int,shape.split("/"))
                tag=f"B{batch}" if shape=="128/128" else f"{input_len}-{output_len}-B{batch}"
                if repeat:
                    tag += f"-r{repeat}"
                group = [c for c in pools[shape] if c.get("batch", batch) == batch][:batch]
                expected = [dict(c, **c["references"][cfg.get("reference_engine") or engine]) for c in group]
                # Qualify and warm this provider/shape before resetting clocks.
                # This request is excluded from every latency population.
                warm, warm_outputs = measure(
                    base, expected, input_len, output_len, job / "component-warmup-harness.jsonl",
                    f"component-warmup-{gpu_path}-{tag}", **options,
                )
                warm_ok = warm["complete_streams"] == batch
                save(job / f"component-warmup-{gpu_path}-{tag}.json",
                     dict(gpu_path=gpu_path, batch=batch, qualified=warm_ok,
                          actual_ids=warm_outputs, expected_ids=[c["output_ids"] for c in expected],
                          boundary="untimed shape qualification/warmup, excluded from latency populations"))
                # kernel_times also stamps every native kernel's completion
                # (ROLE_NATIVE_KERNEL lines in the guest log); a diagnostic.
                request = urllib.request.Request(
                    base + ("/modelos_profile/kernels" if cfg.get("kernel_times") else "/modelos_profile/reset"),
                    method="POST", data=b"",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=10) as reply:
                    if reply.status != 200:
                        raise ValueError("Component counter reset failed")
                measured, outputs = measure(
                    base,
                    expected,
                    input_len,
                    output_len,
                    job / "component-harness.jsonl",
                    f"component-{gpu_path}-{tag}",
                    **options,
                )
                with opener.open(base + "/modelos_stats", timeout=10) as reply:
                    stats = json.load(reply)
                qualified = measured["complete_streams"] == batch
                row = dict(
                    gpu_path=gpu_path,
                    batch=batch,
                    shape=shape,
                    repeat=repeat,
                    decode_steps=output_len-1,
                    qualified=qualified,
                    measurement=measured,
                    stats=stats,
                    counters=decode_counters(stats),
                    boundary="profiled diagnostic after shape warmup, excluded from uninstrumented latency populations; reset invalidates counted preparation; common counters cover prefill and decode; emit nested in compose; device includes fences/copies and overlaps owner/poll; client headers/TTFT/tail overlap server intervals, not an additive partition",
                    actual_ids=outputs,
                    expected_ids=[c["output_ids"] for c in expected],
                    actual_texts=measured["output_texts"],
                    expected_texts=[c["output_text"] for c in expected],
                )
                save(job / f"component-{gpu_path}-{tag}.json", row)
                result["component_profiles"].append(row)
    result["closed_exact_qualified"] = all(r["exact_streams"] == r["batch"] for r in result["closed_loops"])
    # A capture needs the timeline, not an exact completion count: Strata
    # stops on its own stop token at 121 of 128 tokens, and the kernel trace is
    # complete either way. The scene says so.
    if cfg.get("gate_completion", True):
        result["qualified"] = all(r["gate_policy"]["pass_"] for r in result["closed_loops"]) and all(
            r["gate_policy"]["pass_"]
            for r in result["open_loops"]
        )
    else:
        result["qualified"] = True
    result["execution_completed"] = True
    result["pass_"] = result["qualified"]
    if not result["qualified"]:
        result["error"] = (
            "Requests did not complete with expected output token counts; mismatch rates retained"
        )
except Exception as e:
    result.update(error=repr(e), traceback=traceback.format_exc())
finally:
    save(job / "client-done.json", result)
raise SystemExit(0 if result["pass_"] else 1)
