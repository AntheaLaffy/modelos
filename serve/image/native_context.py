"""Prepare an idle-context component input for the same kernel and disk loader.

This replaces the plan and unused captured payload for a diagnostic guest. It
does not create a second kernel, engine, VM setup, or model correctness claim.
"""

import json
from pathlib import Path

from serve.hw.m3.compile_boot import compile
from serve.image.disk import digest, prepare as prepare_disk


def prepare(producer, build, output, images):
    producer, build, output = map(Path, (producer, build, output))
    output.mkdir(exist_ok=False)
    receipt = producer / "done.json"
    metadata = json.loads(receipt.read_text())
    if not metadata.get("pass_") or len(metadata.get("captures", [])) != 2:
        raise ValueError("Require an admitted paired native input producer")
    tapes = []
    for row in metadata["captures"]:
        tape = Path(row["tape"])
        if row["dropped"] or row["exhaustions"] or digest(tape) != row["sha256"]:
            raise ValueError("Changed or incomplete native capture")
        tapes.append(tape)
    plan = output / "plan.bin"
    actual = compile(tapes[0], plan, full=True, peer=tapes[1])
    if (
        not actual["native_context"]
        or actual["native_context"] != metadata["plan"]["native_context"]
    ):
        raise ValueError("Native ownership/context changed")
    old = json.loads((build / "image.json").read_text())
    # Only diagnostic component execution consumes this placeholder. Falling
    # through to the captured model engine is explicitly rejected by the kernel.
    unused = output / "unused-captured-model.bin"
    unused.write_bytes(bytes(8))
    segments = [
        (
            r["kind"],
            r["physical"],
            plan if r["kind"] == 4 else unused if r["kind"] == 3 else Path(r["path"]),
        )
        for r in old["segments"]
    ]
    disk, sha = prepare_disk(output, images, segments, old["arenas"])
    result = dict(
        format="modelos-native-context-replay-v1",
        disk=str(disk),
        disk_sha256=sha,
        producer_receipt=str(receipt),
        producer_receipt_sha256=digest(receipt),
        plan=str(plan),
        plan_sha256=digest(plan),
        boundary="same-kernel idle-context component diagnostic; no native model inference",
    )
    target = output / "context.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    return target
