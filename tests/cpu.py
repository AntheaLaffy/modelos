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
    rows = [json.loads(line) for line in (root / "requests.jsonl").read_text().split("\n") if line.strip()]
    assert summary["requests"] == summary["complete"] == len(rows)
    assert summary["complete_output_tokens"] == len(rows) * 128
    for row in rows:assert row["complete"]
    after = control(vm.host)
    summary["owner_stats"] = dict(before=before, after=after)
    if loss:
        qdisc = json.loads(
            subprocess.check_output(["tc", "-s", "-j", "qdisc", "show", "dev", vm.tap], text=True)
        )
        summary["netem_drops"] = sum(row.get("drops", 0) for row in qdisc)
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
    if response.status != 200:
        raise RuntimeError("CPU management generate HTTP"+str(response.status)+": "+response.read().decode(errors="replace"))
    draining = control(host, "drain")
    refused = http.client.HTTPConnection(host, 8000, timeout=30)
    try:
        refused.request("POST", "/generate", body, {"Content-Type": "application/json"})
        reply = refused.getresponse()
        refused_reply=dict(status=reply.status,body=reply.read().decode(errors="replace"))
    finally:
        refused.close()
    tokens = [[] for _ in range(64)]
    terminal = set()
    counts=[0]*len(tokens);texts=[""]*len(tokens);unindexed_events=0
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
            if not 0 <= i < len(tokens):
                unindexed_events+=1;continue
            ids=row.get("output_ids")
            if ids is not None:tokens[i]=ids
            texts[i]=row.get("text",texts[i])
            metadata=row.get("meta_info",{})
            counts[i]=metadata.get("completion_tokens",len(tokens[i]))
            if metadata.get("finish_reason") is not None:terminal.add(i)
    finally:
        conn.close()
    assert counts == [128]*len(tokens), ("Incomplete management output",counts)
    mismatch=[dict(token_ids=actual!=case["output_ids"],text=text!=case["output_text"]) for actual,text in zip(tokens,texts)]
    drained = wait_state(host, "drained")
    # Keep residency snapshots from each completed reload as observations.
    reloads=[]
    for _ in range(32):
        control(host, "unload")
        current = wait_state(host, "unloaded")
        unloaded=current
        control(host, "load")
        current = wait_state(host, "ready")
        reloads.append(dict(unloaded=unloaded,ready=current))
    return dict(before=before,draining=draining,drained=drained,reloads=32,reload_samples=reloads,final=control(host),
        output_counts=counts,output_ids=tokens,output_text=texts,mismatches=mismatch,
        done_marker=done,terminal_events=len(terminal),unindexed_events=unindexed_events,refused_reply=refused_reply)


def gpu_management(host, cases, request, paths=()):
    """The same completion predicate across GPU Image retirement; differences are data."""
    import statistics

    largest_batch=max(case["batch"] for case in cases)
    batches=[case for case in cases if case["batch"]==largest_batch]
    # Use both original-worker vectors on each side, with one untimed warmup.
    request(host, batches[0])
    before = [request(host, c) for _ in range(5) for c in batches]
    loaded = control(host)
    cycles, exact_after_reload = [], []
    for cycle in range(3):
        control(host, "unload")
        unloaded = wait_state(host, "unloaded")
        control(host, "load")
        ready = wait_state(host, "ready")
        checked = {}
        for path in paths or [None]:
            if path is not None:
                import urllib.request

                command = urllib.request.Request(
                    f"http://{host}:8000/modelos_gpu_path/{path}", data=b"", method="POST"
                )
                with urllib.request.urlopen(command, timeout=10) as reply:
                    json.load(reply)
            rows = [request(host, case) for case in cases]
            exact_after_reload.extend(rows)
            checked[path or "default"] = rows
        # Report the same residency phase: native's first completed request
        # promotes staged weights. Ready alone still owns their RAM backing.
        restored = control(host)
        cycles.append(dict(cycle=cycle, unloaded=unloaded, ready=ready, restored=restored, paths=checked))
    request(host, batches[0])
    after = [request(host, c) for _ in range(5) for c in batches]
    final = control(host)
    return dict(
        loaded=loaded,
        unloaded=unloaded,
        restored=restored,
        final=final,
        reloads=len(cycles),
        cycles=cycles,
        exact_after_reload=exact_after_reload,
        batch=largest_batch,
        batch_before=before,
        batch_after=after,
        batch_before_median_ms=statistics.median(x["complete_ms"] for x in before),
        batch_after_median_ms=statistics.median(x["complete_ms"] for x in after),
        boundary=f"same-image B{largest_batch} before/after unload+load; counter increment overhead is not isolated",
    )
