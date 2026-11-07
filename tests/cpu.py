"""Migrated real TCP/compiled-load and CPU role checks from kernel/test-role.py."""

import json
import subprocess


def traffic(vm, job, root, case, loss=0):
    before = control(vm.host)
    if loss:
        subprocess.run(
            ["tc", "qdisc", "add", "dev", vm.tap, "root", "netem", "loss", f"{loss}%"], check=True
        )
    corpus = root / "fixture-corpus.jsonl"
    with corpus.open("w") as stream:
        for i in range(1000):
            stream.write(
                json.dumps(
                    dict(
                        case_id=f"fixture-{i}",
                        shape="128/128",
                        text=case["text"],
                        references={
                            "role-fixture": dict(
                                output_ids=case["output_ids"], output_text=case["output_text"]
                            )
                        },
                    )
                )
                + "\n"
            )
    config = dict(
        engine="role-fixture",
        protocol="sglang",
        model="checked-CPU-fixture",
        url=f"http://{vm.host}:8000/generate",
        corpus=str(corpus),
        shape="128/128",
        rate=8,
        duration_s=30,
        seed=20261105,
        diagnostic=True,
        allow_repeated_prompts=True,
        io_spin=True,
        qemu_pids=[vm.pid, *map(int, vm.record["vhost_threads"])],
        launcher_manifest=str(vm.run_dir / "launcher.json"),
        timeout_ms=60000,
        output=str(root / "loadgen.json"),
        raw_output=str(root / "requests.jsonl"),
        capture_reference=True,
    )
    path = root / "loadgen-config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    with vm.client_affinity(), (root / "loadgen.log").open("w") as log:
        subprocess.run(
            [str(job / "loadgen"), str(path)],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    summary = json.loads((root / "loadgen.json").read_text())
    rows = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
    assert summary["requests"] == summary["complete"] == summary["exact_streams"] == len(rows)
    assert summary["complete_output_tokens"] == len(rows) * 128
    assert summary["per_token_sse_qualified"] and not summary["exact_gate_unavailable"]
    assert not summary["mismatched_complete_streams"]
    for row in rows:
        assert row["complete"] and row["exact"]
        assert row["output_ids"] == case["output_ids"] and row["output_text"] == case["output_text"]
    after = control(vm.host)
    assert after["admitted"] - before["admitted"] == len(rows)
    assert after["done"] - before["done"] == len(rows)
    assert after["tokens_out"] - before["tokens_out"] == summary["complete_output_tokens"]
    assert after["tokens_in"] - before["tokens_in"] == len(rows) * case["input_length"]
    assert after["live"] == after["queued"] == after["running"] == 0
    summary["owner_stats"] = dict(before=before, after=after)
    if loss:
        qdisc = json.loads(
            subprocess.check_output(["tc", "-s", "-j", "qdisc", "show", "dev", vm.tap], text=True)
        )
        summary["netem_drops"] = sum(row.get("drops", 0) for row in qdisc)
        assert summary["netem_drops"] > 0
        subprocess.run(["tc", "qdisc", "del", "dev", vm.tap, "root"], check=True)
    return summary


def control(host, action="stats"):
    from serve.client import control as owner_control

    return owner_control(action, f"http://{host}:8000")


def wait_state(host, state):
    import time

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        result = control(host)
        if result["models"][0]["state"] == state:
            return result
        assert result["models"][0]["state"] != "failed", result
        time.sleep(0.01)
    raise AssertionError((state, result))


def management(host, case):
    """Real CPU guest: drain an admitted B64 stream under output backpressure."""
    import http.client

    before = control(host)
    conn = http.client.HTTPConnection(host, 8000, timeout=30)
    body = json.dumps(
        dict(
            text=[case["text"]] * 64,
            stream=True,
            sampling_params=dict(
                temperature=0, max_new_tokens=128, ignore_eos=True, stream_interval=1
            ),
        )
    )
    conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200
    draining = control(host, "drain")
    assert not draining["admission_open"]
    refused = http.client.HTTPConnection(host, 8000, timeout=30)
    try:
        refused.request("POST", "/generate", body, {"Content-Type": "application/json"})
        reply = refused.getresponse()
        assert reply.status == 503 and "admission closed" in reply.read().decode()
    finally:
        refused.close()
    tokens = [[] for _ in range(64)]
    terminal = set()
    done = False
    try:
        while line := response.readline():
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                done = True
                break
            row = json.loads(line[6:])
            i = row.get("index", 0)
            assert 0 <= i < 64 and i not in terminal, row
            ids = row["output_ids"]
            assert ids[: len(tokens[i])] == tokens[i]
            assert len(tokens[i]) <= len(ids) <= len(tokens[i]) + 1
            # Only a terminal event may repeat the final cumulative token list.
            reason = row.get("meta_info", {}).get("finish_reason")
            assert len(ids) == len(tokens[i]) + 1 or reason is not None, row
            tokens[i] = ids
            if reason is not None:
                assert ids == case["output_ids"] and row["text"] == case["output_text"]
                terminal.add(i)
    finally:
        conn.close()
    assert done and len(terminal) == 64
    drained = wait_state(host, "drained")
    assert drained["drained"] and drained["live"] == drained["queued"] == drained["running"] == 0
    assert drained["admitted"] - before["admitted"] == drained["done"] - before["done"] == 64
    assert drained["tokens_out"] - before["tokens_out"] == sum(map(len, tokens)) == 8192
    assert drained["tokens_in"] - before["tokens_in"] == case["input_length"] * 64
    assert drained["refused"] > before["refused"]
    assert sum(drained["step_time_ns"]["counts"]) > sum(before["step_time_ns"]["counts"])
    # CPU fixture model owns no GPU object; all Image/system objects stay constant.
    resident = None
    unloaded = None
    for _ in range(32):
        control(host, "unload")
        current = wait_state(host, "unloaded")
        signature = (current["objects"], current["bytes"])
        if unloaded is None:
            unloaded = signature
        assert signature == unloaded
        control(host, "load")
        current = wait_state(host, "ready")
        signature = (current["objects"], current["bytes"])
        if resident is None:
            resident = signature
        assert signature == resident and current["admission_open"]
        assert current["admitted"] == current["done"] == drained["done"]
    return dict(before=before, draining=draining, drained=drained, reloads=32, final=control(host))


def gpu_management(host, cases, request, paths=()):
    """The same GPU guest and exact predicate, across full Image retirement."""
    import statistics

    b64 = [c for c in cases if c["batch"] == 64]
    assert len(b64) == 2
    # Use both original-worker vectors on each side, with one untimed warmup.
    request(host, b64[0])
    before = [request(host, c) for _ in range(5) for c in b64]
    loaded = control(host)
    cycles, exact_after_reload = [], []
    for cycle in range(3):
        control(host, "unload")
        unloaded = wait_state(host, "unloaded")
        assert unloaded["live"] == unloaded["queued"] == unloaded["running"] == 0
        assert unloaded["objects"] < loaded["objects"]
        assert sum(unloaded["bytes"]["vram"]) < sum(loaded["bytes"]["vram"])
        control(host, "load")
        ready = wait_state(host, "ready")
        assert ready["objects"] == loaded["objects"]
        checked = {}
        for path in paths or [None]:
            if path is not None:
                import urllib.request

                command = urllib.request.Request(
                    f"http://{host}:8000/modelos_gpu_path/{path}", data=b"", method="POST"
                )
                with urllib.request.urlopen(command, timeout=10) as reply:
                    assert json.load(reply) == {}
            rows = [request(host, case) for case in cases]
            exact_after_reload.extend(rows)
            checked[path or "default"] = rows
        # Compare the same residency phase: native's first exact request
        # promotes staged weights. Ready alone still owns their RAM backing.
        restored = control(host)
        assert restored["objects"] == loaded["objects"]
        assert restored["bytes"] == loaded["bytes"]
        cycles.append(dict(cycle=cycle, unloaded=unloaded, ready=ready, restored=restored, paths=checked))
    request(host, b64[0])
    after = [request(host, c) for _ in range(5) for c in b64]
    final = control(host)
    assert final["admitted"] == final["done"]
    return dict(
        loaded=loaded,
        unloaded=unloaded,
        restored=restored,
        final=final,
        reloads=len(cycles),
        cycles=cycles,
        exact_after_reload=exact_after_reload,
        b64_before=before,
        b64_after=after,
        b64_before_median_ms=statistics.median(x["complete_ms"] for x in before),
        b64_after_median_ms=statistics.median(x["complete_ms"] for x in after),
        boundary="same-image B64 before/after unload+load; counter increment overhead is not isolated",
    )
