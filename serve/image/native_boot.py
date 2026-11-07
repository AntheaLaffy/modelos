"""Admit the paired producer's idle native handoff for the canonical build.

Only bootstrap is replayed. The semantic model payload and live Step builder
own serving; no captured model programs or resource tables enter this build.
"""

import json
import shutil
from pathlib import Path
import struct

from serve.hw.m3.compile_boot import compile, records


def promote(producer, output):
    """Publish immutable input objects, preserving their producer identity."""
    producer, output = Path(producer), Path(output)
    receipt = producer / "done.json"
    raw = receipt.read_bytes()
    source = json.loads(raw)
    captures = source.get("captures", [])
    context = source.get("plan", {}).get("native_context", {})
    if (
        not source.get("pass_")
        or len(captures) != 2
        or context.get("version") != 2
        or context.get("copy_class") != 0xCAB5
    ):
        raise ValueError("Require an admitted paired native producer")
    output.mkdir(parents=True, exist_ok=False)
    try:
        rows = []
        for row in captures:
            path = Path(row["tape"])
            if row["dropped"] or row["exhaustions"] or not path.is_file():
                raise ValueError("Incomplete producer recording")
            rows.append(
                dict(
                    path=str(path.resolve()),
                    bytes=path.stat().st_size,
                    dropped=0,
                    exhaustions=0,
                )
            )
        manifest = dict(
            format="modelos-native-bootstrap-v1",
            pass_=True,
            captures=rows,
            plan=dict(native_context=context),
            producer_receipt=str(receipt),
            boundary="fixed paired bootstrap inputs; no model-serving qualification",
        )
        path = output / "bootstrap.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return path
    except BaseException:
        shutil.rmtree(output)
        raise


def prepare(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "input.json").unlink(missing_ok=True)
    producer = Path(config["directory"])
    receipt = producer / "bootstrap.json"
    metadata = json.loads(receipt.read_text())
    captures = metadata.get("captures", [])
    if (
        metadata.get("format") != "modelos-native-bootstrap-v1"
        or not metadata.get("pass_")
        or len(captures) != 2
    ):
        raise ValueError("Require paired native bootstrap inputs")
    tapes = []
    for row in captures:
        name = row.get("file")
        tape = Path(row["path"]) if "path" in row else producer / name
        if (
            (name is not None and (Path(name).name != name or name in (".", "..")))
            or tape.is_symlink()
            or row["dropped"]
            or row["exhaustions"]
            or tape.stat().st_size != row["bytes"]
        ):
            raise ValueError("Incomplete native bootstrap capture")
        tapes.append(tape)
    plan = output / "plan.bin"
    candidate = output / "plan.bin.next"
    try:
        actual = compile(tapes[0], candidate, full=True, peer=tapes[1])
        context = actual.get("native_context")
        if (
            not context
            or context != metadata.get("plan", {}).get("native_context")
            or context.get("version") != 2
            or context.get("copy_class") != 0xCAB5
        ):
            candidate.unlink(missing_ok=True)
            raise ValueError("Native bootstrap ownership/context differs")
        owners = [data for _, _, _, kind, data in records(tapes[0]) if kind == 41]
        if len(owners) != 1 or len(owners[0]) != 64:
            raise ValueError("Missing producer-owned native placement")
        owner = dict(
            zip(
                (
                    "version",
                    "vram",
                    "vram_bytes",
                    "va",
                    "va_bytes",
                    "physical_handle",
                    "virtual_handle",
                    "channel",
                ),
                struct.unpack("<8Q", owners[0]),
            )
        )
        if owner["version"] != 1 or owner["channel"] != context["channel"]:
            raise ValueError("Different producer channel/placement")
        report = dict(
            producer=str(producer),
            owner=owner,
            native_context=context,
            plan=str(plan),
            boundary="paired bootstrap input; no captured model serving",
        )
        candidate.replace(plan)
        (output / "input.json").write_text(json.dumps(report, indent=2) + "\n")
        return plan, report
    finally:
        candidate.unlink(missing_ok=True)
