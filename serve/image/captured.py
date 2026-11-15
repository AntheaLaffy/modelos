# SPDX-License-Identifier: MIT
"""Admit paired bootstrap ownership and the qualified captured program inputs."""

import json
import shutil
import struct
from pathlib import Path


def prepare_headers(config, target):
    """Compile both program backends; boot ownership is selected separately."""
    root, target = Path(config['directory']), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for name in ('state-data.h', 'family-data.h', 'bringup-aliases.h'):
        shutil.copyfile(root / name, target / name)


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
    if len(owner) != 8 or owner[0] != 1 or owner[2] <= 0 or owner[4] <= 0:
        raise ValueError("Missing real dual-path owner reservation")
    captured_bytes = data["captured_device_bytes"]
    if type(captured_bytes) is not int or captured_bytes < 0 or owner[2] + captured_bytes > 32 << 30:
        raise ValueError("Captured and native reservations exceed device capacity")
    prepare_headers(config, target)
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
    from kernels.capture.program import emit, operations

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


def promote(producer, reference, output, driver):
    """Publish a paired resource handoff beside its unchanged program data.

    The records are actual CPU aliases and RM reservations. No free memory is
    inferred from an address gap or from the size declared by an older input.
    """
    import os
    from kernels.capture.replay import records
    from kernels.capture.program import import_capture

    producer, reference, output, driver = map(Path, (producer, reference, output, driver))
    receipt = json.loads((producer / "done.json").read_text())
    if not receipt.get("pass_") or len(receipt.get("captures", [])) != 2:
        raise ValueError("Resource producer has no complete paired handoff")
    metadata = [
        [(address, kind, data) for _, _, address, kind, data in records(Path(row["tape"]))
         if kind in (39, 40, 41)]
        for row in receipt["captures"]
    ]
    if metadata[0] != metadata[1]:
        raise ValueError("Resource ownership/alias records differ between captures")
    aliases, tokens, owner, context = {}, {}, None, None
    for address, kind, data in metadata[0]:
        if kind == 39:
            index, offset, size, cls = struct.unpack("<4Q", data)
            if index not in aliases:
                if offset:
                    raise ValueError("Missing first CPU alias page")
                aliases[index] = [address, size, cls]
            else:
                current = aliases[index]
                if offset != current[1] or address != current[0] + offset or cls != current[2]:
                    raise ValueError("Resource requires a noncontiguous CPU alias")
                current[1] += size
        elif kind == 40 and not address:
            context = struct.unpack("<4Q", data)
        elif kind == 40:
            tokens[address - 1] = struct.unpack("<3Q", data)[2]
        elif kind == 41:
            owner = list(struct.unpack("<8Q", data))
    if context is None or owner is None or set(aliases) != set(range(context[2])) or set(tokens) != set(range(context[3])):
        raise ValueError("Incomplete resource alias/token/owner handoff")
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name in ("state-data.h", "family-data.h"):
            shutil.copyfile(reference / name, output / name)
        os.link(reference / "memory.bin", output / "memory.bin")
        shutil.copyfile(producer / "plan.bin", output / "plan.bin")
        rows = [aliases[i] for i in range(context[2])]
        header = "/* Actual paired producer-owned aliases. */\n"
        header += "static const struct m3_alias m3_aliases[]={" + ",".join(
            "{%dULL,%dULL,%d}" % tuple(row) for row in rows) + "};\n"
        header += "static const u32 m3_tokens[]={" + ",".join(
            str(tokens[i]) + "U" for i in range(context[3])) + "};\n"
        header += f"static const u64 m3_doorbell={context[0]}ULL;\n"
        (output / "bringup-aliases.h").write_text(header)
        manifest = dict(
            format="modelos-dual-path-input-v1",
            files=["plan.bin", "memory.bin", "state-data.h", "family-data.h", "bringup-aliases.h"],
            owner=owner,
            captured_device_bytes=sum(size for _, size, cls in rows if cls == 0x40),
            producer_receipt=str(producer / "done.json"),
            reference=str(reference),
            boundary="paired real resource ownership; serving execution still to be measured",
        )
        (output / "input.json").write_text(json.dumps(manifest, indent=2) + "\n")
        named = output / "bringup"
        import_capture(output / "plan.bin", named, driver)
        return dict(directory=str(output), program=dict(directory=str(named)))
    except BaseException:
        # Only this invocation's newly created publication directory is owned.
        shutil.rmtree(output)
        raise
