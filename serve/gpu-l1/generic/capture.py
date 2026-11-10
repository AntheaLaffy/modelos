#!/usr/bin/env python3
"""Reference-guest capture of coupled production programs in one address space."""

import asyncio

import json
import os
import secrets
import signal
import sys
from pathlib import Path


async def main():
    import aiohttp

    run = Path(sys.argv[1])
    config = Path(os.environ["MODELOS_FAMILY_CONFIG"])
    fixture = json.loads((config / "requests.json").read_text())
    command = json.loads((config / "command.json").read_text())

    if isinstance(fixture["warmup"]["input_ids"][0], list):
        i = command.index("--cuda-graph-bs-decode")
        j = i + 1
        while j < len(command) and not command[j].startswith("--"):
            j += 1
        command[i + 1 : j] = list(
            map(
                str, sorted({1, len(fixture["warmup"]["input_ids"]), *map(int, command[i + 1 : j])})
            )
        )
    command += [
        "--disable-chunked-prefix-cache",
        "--skip-server-warmup",
        "--max-total-tokens",
        str(fixture.get("family_max_total_tokens", 65536)),
    ]
    hooks = run / "hooks"
    hooks.mkdir()
    (hooks / "sitecustomize.py").write_text(
        "import importlib.machinery,importlib.util,sys,runpy\n"
        + 's=importlib.machinery.PathFinder.find_spec("sitecustomize",[p for p in sys.path if p!=%r])\n'
        % str(hooks)
        + "if s is not None:\n m=importlib.util.module_from_spec(s)\n s.loader.exec_module(m)\n"
        + (
            "runpy.run_path(%r)\n" % os.environ["MODELOS_COLD_HOOK"]
            if os.environ.get("MODELOS_COLD_HOOK")
            else ""
        )
        + "runpy.run_path(%r)\n" % str(Path(__file__).with_name("family-hook.py"))
    )
    (run / "phase").write_text("warmup")
    key = secrets.token_hex(32)
    (run / "round-policy.json").write_text(json.dumps(dict(prefill_tokens=8192)))
    environment = dict(os.environ, **fixture.get("environment", {}))
    pythonpath = environment.get("PYTHONPATH", "")
    environment.update(
        MODELOS_FAMILY_CAPTURE=str(run),
        MODELOS_IMAGE_CAPTURE=str(run),
        L1_TRACE_DELTA="1",
        LD_PRELOAD=os.environ.get(
            "MODELOS_IMAGE_RECORDER", "/workspaces/kernels/image-build/recorder.so"
        ),
        PYTHONPATH=str(hooks) + (os.pathsep + pythonpath if pythonpath else ""),
    )
    # Observe ordinary command-buffer pages on first write in every family
    # capture. Otherwise each doorbell scans unchanged registered memory,
    # making even the untimed original-worker oracle take minutes. USERD and
    # doorbell stores keep their original trap; full checkpoints are unchanged.
    environment["MODELOS_IMAGE_DIRTY_HOST"] = "1"
    if fixture.get("family_output_dma"):
        environment["MODELOS_FAMILY_OUTPUT_DMA"] = "1"
    if fixture.get("family_step_budgets"):
        environment["MODELOS_FAMILY_ROUND_POLICY"] = "1"
    if fixture.get("family_joined_graph"):
        environment["MODELOS_FAMILY_JOINED_GRAPH"] = "1"
    if fixture.get("family_completion_events"):
        environment["MODELOS_FAMILY_COMPLETION_EVENTS"] = "1"
    process = await asyncio.create_subprocess_exec(
        *command,
        "--api-key",
        key,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )

    async def logging():
        with (run / "server.log").open("w") as log:
            async for line in process.stdout:
                log.write(line.decode(errors="replace").replace(key, "[temporary credential]"))
                log.flush()

    logger = asyncio.create_task(logging())
    try:
        async with aiohttp.ClientSession(
            headers={"Authorization": "Bearer " + key}, timeout=aiohttp.ClientTimeout(total=1200)
        ) as client:
            unreachable = None
            for _ in range(1200):
                if process.returncode is not None:
                    raise RuntimeError(f"Engine exited ({process.returncode}) before readiness: {unreachable}")
                try:
                    async with client.get(
                        "http://127.0.0.1:8000/model_info", timeout=aiohttp.ClientTimeout(total=2)
                    ) as r:
                        if r.status == 200:
                            break
                        unreachable = f"model_info returned HTTP {r.status}"
                except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                    unreachable = repr(error)

                await asyncio.sleep(1)
            else:
                raise TimeoutError(f"Engine not ready after 1200 s: {unreachable}")
            extra = fixture.get("family_cases", [])
            cases = [fixture["warmup"], *fixture["capture"], *extra]

            def selected(index, case):
                if index == 0 or fixture.get("capture_focus", "all") in ["all", "serving-family"]:
                    return True
                ids = case["input_ids"]
                batch = len(ids) if isinstance(ids[0], list) else 1
                length = len(ids[0]) if isinstance(ids[0], list) else len(ids)
                if fixture.get("capture_focus") == "buckets-24-48":
                    return batch in [24, 48]
                return batch == 1 and (
                    length == 128 or (length == 512 and case.get("prefill_tokens") == 128)
                )

            reference_path = os.environ.get("MODELOS_FAMILY_REFERENCE")
            supplied = json.loads(Path(reference_path).read_text()) if reference_path else []
            current = fixture.get("reference_policy") == "current-worker"

            def signature(case):
                return (
                    json.dumps(
                        dict(input_ids=case["input_ids"], prefill_tokens=case["prefill_tokens"])
                    )
                    if "prefill_tokens" in case
                    else json.dumps(case["input_ids"])
                )

            profile = (
                dict(
                        version=1,
                        command=command,
                        environment=fixture.get("environment", {}),
                        cases=[
                            dict(
                                input_ids=c["input_ids"],
                                outputs=c.get("outputs", 128),
                                **(
                                    dict(prefill_tokens=c["prefill_tokens"])
                                    if "prefill_tokens" in c
                                    else {}
                                ),
                            )
                            for c in cases
                        ],
                )
            )
            compatible = isinstance(supplied, dict) and supplied.get("profile") == profile
            if os.environ.get("MODELOS_FAMILY_REFERENCE_REQUIRED") == "1":
                assert compatible, (
                    "Explicit original-worker cache does not match this exact kernel/fixture profile"
                )
            if isinstance(supplied, dict) and not compatible and not current:
                raise ValueError(
                    "Reference cache belongs to a different serving profile; use --fresh-reference"
                )
            qualified = supplied["rows"] if compatible else [] if current else supplied
            original_text = {}

            async def request(case, budget):
                if fixture.get("family_step_budgets"):
                    policy = run / "round-policy.next"
                    policy.write_text(
                        json.dumps(dict(prefill_tokens=case.get("prefill_tokens", 8192)))
                    )
                    policy.replace(run / "round-policy.json")
                body = dict(
                    model="perf",
                    prompt=case["input_ids"],
                    max_tokens=budget,
                    temperature=0,
                    stream=True,
                    return_token_ids=True,
                    ignore_eos=True,
                )
                if case.get("cache_salt"):
                    body["cache_salt"] = case["cache_salt"]
                batched = isinstance(case["input_ids"][0], list)
                tokens = [[] for _ in range(len(case["input_ids"]) if batched else 1)]
                text = [""] * len(tokens)
                async with client.post("http://127.0.0.1:8000/v1/completions", json=body) as r:
                    assert r.status == 200, (r.status, await r.text())
                    async for line in r.content:
                        if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                            continue
                        for choice in json.loads(line[6:]).get("choices", []):
                            tokens[choice["index"]].extend(choice.get("token_ids") or [])
                            text[choice["index"]] += choice.get("text") or ""
                assert all(len(t) == budget for t in tokens)
                if (run / "phase").read_text().strip() == "warmup":
                    original_text[signature(case)] = dict(
                        output_text=text if batched else text[0], tokens=budget
                    )
                return tokens if batched else tokens[0]

            if fixture.get("cold_control"):
                assert compatible, "Cold control needs the prebuilt independent worker reference"
                selected = []
                shapes = set()
                for case in cases[1:]:
                    ids = case["input_ids"]
                    shape = (len(ids), len(ids[0])) if isinstance(ids[0], list) else (1, len(ids))
                    if shape not in shapes:
                        selected.append(case)
                        shapes.add(shape)
                cases = [cases[0], *selected]
            # Generate the gate with the original worker call, before compiling
            # prefill. Legacy composed-provider corpora need not have identical
            # BF16 reduction semantics and cannot qualify this engine image.
            if current:
                # Stabilize the production compiler's shape choices before
                # obtaining an independent oracle or replaying a cached one.
                warmed = set()
                for i, case in enumerate(cases):
                    if not selected(i, case):
                        continue
                    ids = case["input_ids"]
                    batched = isinstance(ids[0], list)
                    shape = (len(ids), len(ids[0])) if batched else (1, len(ids))
                    if shape in warmed:
                        continue
                    warmed.add(shape)
                    async with client.post("http://127.0.0.1:8000/flush_cache?timeout=30") as r:
                        assert r.status == 200
                    await request(case, min(3, case.get("outputs", 128)))
            unmodified = {signature(r): r["output_ids"] for r in qualified}
            budgets = {}
            for i, case in enumerate(cases):
                if not selected(i, case):
                    continue
                identity = signature(case)
                budget = (
                    3 if i == 0 else case.get("outputs", len(case.get("output_ids", [])) or 128)
                )
                budgets[identity] = max(budgets.get(identity, 0), budget)
            for i, case in enumerate(cases):
                if not selected(i, case):
                    continue
                identity = signature(case)
                cached = unmodified.get(identity)
                batched = isinstance(case["input_ids"][0], list)
                if cached and len(cached[0] if batched else cached) >= budgets[identity]:
                    continue
                async with client.post("http://127.0.0.1:8000/flush_cache?timeout=30") as r:
                    assert r.status == 200
                unmodified[identity] = await request(case, budgets[identity])
            if not current:
                for i, case in enumerate(fixture["capture"], 1):
                    if not selected(i, case):
                        continue
                    expected = next(
                        r["output_ids"] for r in qualified if signature(r) == signature(case)
                    )
                    assert unmodified[signature(case)] == expected, (
                        "Original engine differs from its qualified reference"
                    )
            (run / "unmodified-reference.json").write_text(json.dumps(unmodified))
            if fixture.get("require_fixture_reference"):
                for i, case in enumerate(cases[1:], 1):
                    if not selected(i, case):
                        continue
                    assert unmodified[signature(case)] == case["output_ids"], (
                        "independent original-worker full token gate",
                        i,
                    )
            (run / "reference-cache.json").write_text(
                json.dumps(
                    dict(
                        format="modelos-family-reference-v1",
                        profile=profile,
                        rows=[
                            dict(
                                **(
                                    json.loads(k)
                                    if isinstance(json.loads(k), dict)
                                    else dict(input_ids=json.loads(k))
                                ),
                                output_ids=v,
                            )
                            for k, v in unmodified.items()
                        ],
                    )
                )
            )
            rows = []
            qualified_tokens = 0
            for i, case in enumerate(cases):
                if not selected(i, case):
                    continue
                async with client.post("http://127.0.0.1:8000/flush_cache?timeout=30") as r:
                    assert r.status == 200
                batched = isinstance(case["input_ids"][0], list)
                budget = (
                    case.get("outputs", 128)
                    if i and fixture.get("capture_full_gate")
                    else min(3, case.get("outputs", 128))
                )
                if i == 1 and fixture.get("verify_initial_prefix"):
                    (run / "phase").write_text("warmup")
                    eager = await request(case, budget)
                    expected = unmodified[signature(case)]
                    assert eager == (
                        [t[:budget] for t in expected] if batched else expected[:budget]
                    ), ("unmodified token gate", i, eager)
                    async with client.post("http://127.0.0.1:8000/flush_cache?timeout=30") as r:
                        assert r.status == 200
                (run / "phase").write_text("warmup" if i == 0 else "case-%d" % i)
                tokens = await request(case, budget)
                expected = unmodified[signature(case)]
                if i:
                    # Preserve every row before asserting the full gate. A
                    # late BF16 or graph conversion difference must not be
                    # mistaken for a native replay/publication defect.
                    with (run / "graph-gate-vectors.jsonl").open("a") as gate:
                        gate.write(
                            json.dumps(
                                dict(
                                    case=i,
                                    input_ids=case["input_ids"],
                                    actual=tokens,
                                    expected=expected,
                                    budget=budget,
                                )
                            )
                            + "\n"
                        )
                    assert tokens == (
                        [t[:budget] for t in expected] if batched else expected[:budget]
                    ), ("stock token gate", i, tokens)
                    qualified_tokens += sum(len(t) for t in tokens) if batched else len(tokens)
                full_budget = case.get("outputs", 128)
                complete = (
                    [t[:full_budget] for t in expected] if batched else expected[:full_budget]
                )
                row = dict(
                    case,
                    phase="warmup" if i == 0 else "case-%d" % i,
                    input_ids=case["input_ids"],
                    output_ids=complete if i else tokens,
                )
                if "text" in case:
                    original = original_text[signature(case)]
                    assert original["tokens"] == full_budget, "Incomplete independent worker text"
                    row["output_text"] = original["output_text"]
                rows.append(row)
                print("FAMILY_REFERENCE", i, len(tokens), flush=True)
            (run / "reference.json").write_text(json.dumps(rows))
            text_rows = [row for row in rows if row["phase"] != "warmup" and "text" in row]
            if text_rows:
                (run / "text-reference.json").write_text(json.dumps(text_rows) + "\n")
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 30)
            except asyncio.TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        await logger
    programs = list(run.glob("programs-*.json"))
    assert len(programs) == 1, programs
    pid = programs[0].stem.split("-")[-1]
    trace = run / ("events-" + pid + ".bin")
    assert trace.is_file() and trace.stat().st_size > 0, "No recorder payload"
    keys = json.loads(programs[0].read_text())
    assert any(k.startswith("prefill-") for k in keys) and any(
        k.startswith("decode-") for k in keys
    )
    (run / "result.json").write_text(
        json.dumps(
            dict(
                family_capture=True,
                full_generation_gate=bool(fixture.get("capture_full_gate")),
                gate_tokens=qualified_tokens,
            )
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
