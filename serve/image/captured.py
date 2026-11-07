# SPDX-License-Identifier: MIT
"""Admit paired bootstrap ownership and the qualified captured program inputs."""

import json
import shutil
import struct
from pathlib import Path


def prepare(config, target):
    root, target = Path(config["directory"]), Path(target)
    manifest = root / "input.json"
    data = json.loads(manifest.read_text())
    expected = {
        "plan.bin",
        "memory.bin",
        "state-data.h",
        "family-data.h",
        "bringup-aliases.h",
    }
    if (
        data.get("format") != "modelos-dual-path-input-v1"
        or set(data["files"]) != expected
    ):
        raise ValueError("Incomplete dual-path input")
    named = config.get("program")
    if not named:
        raise ValueError("Image requires a named bring-up program; captured plan is an offline check")
    for name in data["files"]:
        if name == "plan.bin" and named:
            continue
        if not (root / name).is_file() or (root / name).is_symlink():
            raise ValueError("Changed dual-path input: " + name)
    owner = data["owner"]
    if len(owner) != 8 or owner[0] != 1 or owner[2] < 4 << 30 or owner[4] < 32 << 30:
        raise ValueError("Missing real dual-path owner reservation")
    captured_bytes = data["captured_device_bytes"]
    if type(captured_bytes) is not int or captured_bytes < 0 or owner[2] + captured_bytes > 32 << 30:
        raise ValueError("Captured and native reservations exceed device capacity")
    target.mkdir(parents=True, exist_ok=True)
    for name in expected - {"plan.bin", "memory.bin"}:
        shutil.copyfile(root / name, target / name)
    report = dict(
        format=data["format"],
        files=[str(root / name) for name in sorted(expected)],
        producer=str(root),
        captured_device_bytes=captured_bytes,
        owner=dict(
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
                owner,
            )
        ),
    )
    from serve.hw.m3.program import emit, operations

    plan = target / "named-boot.bin"
    generated = emit(named["directory"], plan, named.get("parameters"))
    owners, roots, ends = [], 0, 0
    for kind, address, value, payload in operations(plan):
        if kind == 29:
            owners.append(payload)
        elif kind == 27:
            roots += 1
        elif kind == 0:
            ends += 1
    if owners != [struct.pack("<8Q", *owner)] or roots != 1 or ends != 1:
        plan.unlink(missing_ok=True)
        raise ValueError("Named bootstrap ownership or handoff differs")
    report["named_program"] = generated
    report["program"] = named
    report["files"] = [str(root / name) for name in sorted(expected - {"plan.bin"})]
    return plan, root / "memory.bin", report
