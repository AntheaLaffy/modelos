#!/usr/bin/env python3
"""Migrated owner capability checks; launched only by the unified GPU suite."""

import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
job = Path(sys.argv[1])
cfg = json.loads((job / "config.json").read_text())


def save(path, row):
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(row, indent=2) + "\n")
    temp.replace(path)


result = dict(
    pass_=False,
    diagnostic=True,
    rows=[],
    gate_tokens=0,
    idle=[],
    closed_only=cfg.get("closed_only", False),
)
try:
    os.sched_setaffinity(0, {20, 21, 22, 23})
    from sglang.benchmark import one_batch_server as harness

    harness.DEFAULT_TIMEOUT = 30
    import torch

    assert (torch.ones(2, 2) @ torch.ones(2, 2)).tolist() == [[2.0, 2.0], [2.0, 2.0]]
    from serve.eval.boundary import measure
    from serve.eval.gates import Oracle, require_owner_trace

    gate = Oracle(cfg["text_reference"], cfg["gate_library"])
    save(job / "ready.json", dict(torch=torch.__version__))
    while not (job / "start.json").exists():
        time.sleep(0.1)
    activation = json.loads((job / "start.json").read_text())
    base = activation["base"]
    references = gate.cases
    cases = {}
    for row in references:
        if row.get("phase") == "warmup":
            continue
        inputs = row["input_ids"]
        outputs = row["output_ids"]
        batch = len(inputs) if isinstance(inputs[0], list) else 1
        for i, (ids, tokens) in enumerate(
            zip(inputs if batch > 1 else [inputs], outputs if batch > 1 else [outputs])
        ):
            item = dict(
                input_ids=ids, output_ids=tokens, text=row["text"][i] if batch > 1 else row["text"]
            )
            if "output_text" in row:
                item["output_text"] = row["output_text"][i] if batch > 1 else row["output_text"]
            cases.setdefault((len(ids), len(tokens), batch), []).append(item)

    def stats():
        return requests.get(base + "/modelos_stats", timeout=10).json()

    def drain():
        deadline = time.monotonic() + 10
        while True:
            current = stats()
            if current["live"] == 0:
                return current
            assert time.monotonic() < deadline, "Requests did not drain"
            time.sleep(0.01)

    for shape in map(
        tuple,
        cfg.get("closed_shapes")
        or [(128, 128, 1), (128, 128, 16), (128, 128, 64), (64, 1, 1), (512, 1, 1)],
    ):
        input_len, output_len, batch = shape
        result["stage"] = f"{input_len}/{output_len} B{batch}"
        save(job / "progress.json", result)
        group = cases[shape]
        assert len(group) >= batch and len(group) % batch == 0
        for start in range(0, len(group), batch):
            selected = group[start : start + batch]
            row, outputs = measure(
                base,
                selected,
                input_len,
                output_len,
                job / "gate.jsonl",
                "M1-worker-gate",
                strict_gate=False,
            )
            # Preserve all responses before the same exact gate fails, rather than
            # losing the other rows when the first mismatch raises inside the client.
            with (job / "worker-gate-vectors.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            shape=shape,
                            start=start,
                            outputs=outputs,
                            expected=[c["output_ids"] for c in selected],
                            output_texts=row["output_texts"],
                            expected_texts=[c.get("output_text") for c in selected],
                        )
                    )
                    + "\n"
                )
            assert row["expected_streams"] == batch and row["exact_streams"] == batch, (
                "text HTTP exact token/text gate",
                shape,
                start,
                row["exact_streams"],
                batch,
            )
            result["gate_tokens"] += batch * output_len
        for repeat in range(3):
            row, _ = measure(
                base, group[:batch], input_len, output_len, job / "timed.jsonl", "M1-text"
            )
            result["rows"].append(
                dict(
                    input_len=input_len,
                    output_len=output_len,
                    batch=batch,
                    repeat=repeat,
                    output_tokens_per_second=batch * output_len / row["latency"],
                    latency_s=row["latency"],
                    gate_tokens=batch * output_len,
                )
            )
        save(job / "progress.json", result)
    if cfg.get("prefix_tokens"):
        # A real text request populates the precharged immutable KV bank. Repeated
        # requests must skip exactly that prefix while retaining the complete
        # independent worker vectors. Exact shared prefixes hit across distinct
        # suffixes; different prefixes and explicit flushes must miss.
        prefix_tokens = cfg["prefix_tokens"]
        long_length = 512 if prefix_tokens == 128 else 1088
        result["prefix"] = []
        result["prefix_tokens"] = prefix_tokens
        long_cases = cases[(long_length, 128, 1)]
        assert len(long_cases) >= 2
        same_prefix = (
            long_cases[0]["input_ids"][:prefix_tokens] == long_cases[1]["input_ids"][:prefix_tokens]
        )
        assert same_prefix == (prefix_tokens == 1024)
        assert long_cases[0]["input_ids"] != long_cases[1]["input_ids"]
        sequence = [("miss-A", long_cases[0], True, False), ("hit-A", long_cases[0], False, True)]
        sequence += (
            [
                ("shared-B", long_cases[1], False, True),
                ("flush-B", long_cases[1], True, False),
                ("shared-A", long_cases[0], False, True),
            ]
            if same_prefix
            else [
                ("miss-B", long_cases[1], False, False),
                ("hit-B", long_cases[1], False, True),
                ("flush-B", long_cases[1], True, False),
            ]
        )
        for label, case, flush, hit in sequence:
            before = drain()
            if flush:
                requests.post(base + "/flush_cache", timeout=30).raise_for_status()
            row, _ = measure(
                base,
                [case],
                long_length,
                128,
                job / "prefix.jsonl",
                "M1-prefix-" + label,
                cache_policy="preflushed",
            )
            after = drain()
            hits = after["prefix_hits"] - before["prefix_hits"]
            publishes = after["prefix_publishes"] - before["prefix_publishes"]
            assert hits == int(hit) and publishes == int(not hit), (label, before, after)
            assert after["prefix_skipped_tokens"] - before[
                "prefix_skipped_tokens"
            ] == prefix_tokens * int(hit)
            result["gate_tokens"] += 128
            result["prefix"].append(
                dict(
                    case=label,
                    hits=hits,
                    publishes=publishes,
                    ttft_ms=row["last_ttft"] * 1000,
                    latency_s=row["latency"],
                    exact_tokens=128,
                )
            )
        # Disconnect a cache reader, invalidate lookup, then require an unrelated
        # source stream to survive and release every arena after its GPU fence.
        case = long_cases[1]
        got = []
        with requests.post(
            base + "/generate",
            json=dict(
                text=case["text"],
                stream=True,
                sampling_params=dict(
                    temperature=0, max_new_tokens=128, ignore_eos=True, stream_interval=1
                ),
            ),
            stream=True,
            timeout=(5, 30),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                got = json.loads(line[5:])["output_ids"]
                if len(got) >= 4:
                    break
        assert 4 <= len(got) < 128 and got == case["output_ids"][: len(got)], (
            "Cancelled cached reader differs from worker"
        )
        drain()
        requests.post(base + "/flush_cache", timeout=30).raise_for_status()
        measure(
            base,
            [long_cases[0]],
            long_length,
            128,
            job / "prefix.jsonl",
            "M1-prefix-survivor",
            cache_policy="preflushed",
        )
        result["gate_tokens"] += 128
        result["prefix_cancelled_tokens"] = len(got)
    if not cfg.get("closed_only"):
        # Functional cancellation uses the pre-existing cross-bucket worker fixtures,
        # separate from every timed/Poisson corpus; no measured responses are filtered.
        vectors = cases[(128, 128, 1)]
        assert len(vectors) >= 2, "Cancellation requires two own-worker vectors"
        import aiohttp

        async def cancel_pair():
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:

                async def request(cancel):
                    case = vectors[0 if cancel else 1 % len(vectors)]
                    got = []
                    terminal = None
                    async with session.post(
                        base + "/generate",
                        json=dict(
                            text=case["text"],
                            stream=True,
                            sampling_params=dict(
                                temperature=0,
                                max_new_tokens=128,
                                ignore_eos=True,
                                stream_interval=1,
                            ),
                        ),
                    ) as response:
                        response.raise_for_status()
                        async for line in response.content:
                            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                                continue
                            data = json.loads(line[5:])
                            got = data["output_ids"]
                            terminal = data["meta_info"].get("finish_reason")
                            if cancel and len(got) >= 4:
                                response.close()
                                return len(got)
                    assert terminal is not None, ("short survivor stream", len(got))
                    gate.check(case["output_ids"], case["output_text"], got, data["text"])
                    return len(got)

                return await asyncio.gather(request(True), request(False))

        result["cancellation"] = asyncio.run(cancel_pair())
        for sample in range(cfg.get("idle_samples", 5)):
            requests.post(base + "/flush_cache", timeout=30).raise_for_status()
            time.sleep(5)
            row, _ = measure(
                base,
                cases[(128, 128, 1)][:1],
                128,
                128,
                job / "idle.jsonl",
                "M1-idle",
                cache_policy="preflushed",
            )
            result["idle"].append(
                dict(idle_s=5, ttft_ms=row["last_ttft"] * 1000, token_gate="128/128")
            )
        load = json.loads(Path(cfg["open_config"]).read_text())
        load.update(
            owner_component_timers=True,
            url=base + "/generate",
            qemu_pids=activation["qemu_pids"],
            launcher_manifest=activation["launcher"],
            output=str(job / "open.json"),
            raw_output=str(job / "open.jsonl"),
        )
        save(job / "open-config.json", load)
        requests.post(base + "/flush_cache", timeout=30).raise_for_status()
        requests.post(base + "/modelos_profile/reset", timeout=30).raise_for_status()
        subprocess.run([cfg["loadgen"], str(job / "open-config.json")], check=True)
        result["open"] = json.loads((job / "open.json").read_text())
        result["open_policy"] = require_owner_trace(result["open"])
    deadline = time.monotonic() + 10
    while True:
        result["stats"] = stats()
        if result["stats"]["live"] == 0:
            break
        assert time.monotonic() < deadline, "Requests did not drain"
        time.sleep(0.01)
    assert result["stats"]["admitted"] == result["stats"]["released"]
    if not cfg.get("closed_only"):
        assert result["stats"]["cancellations"] > 0, "HTTP disconnect did not cancel a Request"
    result["pass_"] = True
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
finally:
    save(job / "done.json", result)
raise SystemExit(0 if result["pass_"] else 1)
