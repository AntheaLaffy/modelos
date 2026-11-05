"""Migrated real TCP/compiled-load and CPU role checks from kernel/test-role.py."""

import json
import subprocess


def traffic(vm, job, root, case, loss=0):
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
    if loss:
        qdisc = json.loads(
            subprocess.check_output(["tc", "-s", "-j", "qdisc", "show", "dev", vm.tap], text=True)
        )
        summary["netem_drops"] = sum(row.get("drops", 0) for row in qdisc)
        assert summary["netem_drops"] > 0
        subprocess.run(["tc", "qdisc", "del", "dev", vm.tap, "root"], check=True)
    return summary
