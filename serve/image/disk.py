# SPDX-License-Identifier: MIT
"""Publish one immutable MOSGPU01 disk with CRCs and atomic output."""

import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib


def prepare(output, directory, segments, arenas, reuse_only=False):
    output, directory = Path(output), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = output / "image.json"
    layout = [
        dict(
            kind=kind,
            physical=pa,
            bytes=path.stat().st_size,
            path=str(path.resolve()),
            modified_ns=path.stat().st_mtime_ns,
        )
        for kind, pa, path in segments
    ]
    arenas = [list(a) for a in arenas]
    cached = json.loads(metadata.read_text()) if metadata.exists() else None
    old_disk = Path(cached.get("disk", output / "image.raw")) if cached else None
    keys = ("kind", "physical", "bytes", "path")
    reusable = (
        cached
        and cached.get("arenas") == arenas
        and old_disk.is_file()
        and [{k: r.get(k) for k in keys} for r in cached["segments"]]
        == [{k: r[k] for k in keys} for r in layout]
    )
    if reusable:
        # Deterministic generators may rewrite identical bytes. Compare only
        # those changed timestamps against their existing immutable segment,
        # in bounded chunks; a changed byte still refuses code-only reuse.
        with old_disk.open("rb") as stored:
            for row, old in zip(layout, cached["segments"]):
                if row["modified_ns"] == old.get("modified_ns"):
                    continue
                stored.seek(old["sector"] * 512)
                remaining = row["bytes"]
                with Path(row["path"]).open("rb") as source:
                    while remaining:
                        block = source.read(min(4 << 20, remaining))
                        if not block or block != stored.read(len(block)):
                            reusable = False
                            break
                        remaining -= len(block)
                    if source.read(1):
                        reusable = False
                if not reusable:
                    break
    if reusable:
        disk = old_disk
        for row, old in zip(layout, cached["segments"]):
            row["sector"] = old["sector"]
        producer_commit = cached.get("producer_commit")
    else:
        if reuse_only:
            raise ValueError(
                "--code-only refused: missing or stale disk inputs; run ./modelos build"
            )
        header = bytearray(512)
        struct.pack_into(
            "<8sIIII", header, 0, b"MOSGPU01", 1, 0, len(layout), len(arenas)
        )
        if len(layout) > 8 or len(arenas) > 6:
            raise ValueError("MOSGPU01 descriptor capacity exceeded")
        producer_commit = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[2]),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".building-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(header)
                sector = 1
                for index, row in enumerate(layout):
                    crc, copied = 0, 0
                    assert stream.tell() == sector * 512
                    with Path(row["path"]).open("rb") as source:
                        while chunk := source.read(4 << 20):
                            stream.write(chunk)
                            copied += len(chunk)
                            crc = zlib.crc32(chunk, crc)
                    if copied != row["bytes"]:
                        raise ValueError(
                            "Input length changed during build: " + row["path"]
                        )
                    stream.write(bytes((-row["bytes"]) % 512))
                    struct.pack_into(
                        "<IIQQQII",
                        header,
                        24 + index * 40,
                        row["kind"],
                        0,
                        row["physical"],
                        row["bytes"],
                        sector,
                        crc,
                        0,
                    )
                    row["sector"] = sector
                    sector += (row["bytes"] + 511) // 512
                for index, (pa, size, kind) in enumerate(arenas):
                    struct.pack_into(
                        "<QQII", header, 344 + index * 24, pa, size, kind, 0
                    )
                struct.pack_into("<I", header, 12, zlib.crc32(header))
                stream.seek(0)
                stream.write(header)
                stream.flush()
                os.fsync(stream.fileno())
                disk = directory / (
                    "image-" + temporary.name.removeprefix(".building-") + ".raw"
                )
                temporary.rename(disk)
            finally:
                temporary.unlink(missing_ok=True)
    data = dict(
        segments=layout, arenas=arenas, disk=str(disk), producer_commit=producer_commit
    )
    next_metadata = output / "image.next.json"
    next_metadata.write_text(json.dumps(data, indent=2) + "\n")
    next_metadata.replace(metadata)
    link = output / "image.next.raw"
    link.unlink(missing_ok=True)
    link.symlink_to(disk)
    link.replace(output / "image.raw")
    return disk
