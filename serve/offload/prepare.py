# SPDX-License-Identifier: MIT
"""Prepare the retained layer-47 production CPU oracle for the one image.

The fixture is immutable handoff evidence, never generated from the candidate's
output. Rebuild production dispatch/math from this checkout and compare its
mailbox execution with these retained Linux-object output bytes at boot.
"""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zlib


def prepare(repo, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = Path("/workspaces/build/core-step/role-expert")
    metadata = json.loads((source / "expert-fixture.json").read_text())
    if metadata["dispatch"]["layer"] != 47 or metadata["expected_bytes"] != 102400:
        raise ValueError("Unexpected retained expert oracle")
    with (source / "image.raw").open("rb") as stream:
        header = stream.read(512)
        _, size, sector, crc, kind = struct.unpack_from("<QQQII", header, 96)
        if kind != 3 or size > 16 << 20:
            raise ValueError("Unexpected retained component payload")
        stream.seek(sector * 512)
        payload = stream.read(size)
    if len(payload) != size or payload[:8] != b"MOSEXP1\0":
        raise ValueError("Incomplete expert oracle payload")
    if zlib.crc32(payload) != crc:
        raise ValueError("Corrupt retained expert payload")
    weights, expected, expected_offset = struct.unpack_from("<3Q", payload, 8)
    if (
        weights > len(payload) - 512
        or expected != metadata["expected_bytes"]
        or expected_offset < 512 + weights
        or expected_offset + expected != len(payload)
        or zlib.crc32(payload[expected_offset:]) != metadata["crc"]
    ):
        raise ValueError("Invalid retained expert output oracle")
    (output / "expert.bin").write_bytes(payload)
    for name in ("strata-tier-data.h", "strata-dispatch-data.h"):
        shutil.copyfile(source / name, output / name)
    subprocess.run(["python3", str(repo / "serve/core/strata-dispatch-build.py")], check=True)
    objects = [
        Path("/workspaces/build/core-strata") / path
        for path in ("cpu-dispatch/dispatch.o", "cpu-production/production.o")
    ]
    private = []
    for path in objects:
        destination = output / path.name
        shutil.copyfile(path, destination)
        private.append(destination)
    return (
        output / "expert.bin",
        private,
        dict(
            boundary=metadata["boundary"],
            source_capture="/workspaces/build/core-strata/runs/20261105T043105Z-matrix",
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            source_headers={
                name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in ("strata-tier-data.h", "strata-dispatch-data.h")
            },
            objects={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in objects},
            diagnostic=True,
        ),
    )
