# SPDX-License-Identifier: MIT
"""Publish one immutable MOSGPU01 disk, with verified reuse and atomic output."""

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import zlib


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(output, directory, segments, arenas, reuse_only=False):
    output, directory = Path(output), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = output / "image.json"
    layout = [
        dict(kind=kind, physical=pa, bytes=path.stat().st_size, path=str(path), sha256=digest(path))
        for kind, pa, path in segments
    ]
    arenas = [list(a) for a in arenas]
    cached = json.loads(metadata.read_text()) if metadata.exists() else None
    old_disk = Path(cached.get("disk", output / "image.raw")) if cached else None
    keys = ["kind", "physical", "bytes", "sha256"]
    reusable = (
        cached
        and cached.get("arenas") == arenas
        and [{k: r[k] for k in keys} for r in cached["segments"]]
        == [{k: r[k] for k in keys} for r in layout]
        and old_disk.is_file()
        and digest(old_disk) == cached["disk_sha256"]
    )
    if reusable:
        sha = cached["disk_sha256"]
        disk = directory / (sha + ".raw")
        if not disk.exists():
            os.link(old_disk.resolve(), disk)
        elif digest(disk) != sha:
            raise ValueError("Immutable disk is corrupt: " + str(disk))
    else:
        if reuse_only:
            raise ValueError(
                "--code-only refused: missing, stale or corrupt disk inputs; run ./modelos build"
            )
        header = bytearray(512)
        struct.pack_into("<8sIIII", header, 0, b"MOSGPU01", 1, 0, len(layout), len(arenas))
        if len(layout) > 8 or len(arenas) > 4:
            raise ValueError("MOSGPU01 descriptor capacity exceeded")
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".building-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(header)
                sector = 1
                for index, row in enumerate(layout):
                    crc, observed = 0, hashlib.sha256()
                    assert stream.tell() == sector * 512
                    with Path(row["path"]).open("rb") as source:
                        while chunk := source.read(4 << 20):
                            stream.write(chunk)
                            observed.update(chunk)
                            crc = zlib.crc32(chunk, crc)
                    if observed.hexdigest() != row["sha256"]:
                        raise ValueError("Input changed during build: " + row["path"])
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
                    struct.pack_into("<QQII", header, 344 + index * 24, pa, size, kind, 0)
                struct.pack_into("<I", header, 12, zlib.crc32(header))
                stream.seek(0)
                stream.write(header)
                stream.flush()
                os.fsync(stream.fileno())
                sha = digest(temporary)
                disk = directory / (sha + ".raw")
                try:
                    os.link(temporary, disk)
                except FileExistsError:
                    if digest(disk) != sha:
                        raise ValueError("Immutable disk is corrupt: " + str(disk))
            finally:
                temporary.unlink(missing_ok=True)
    if reusable:
        for row, old in zip(layout, cached["segments"]):
            row["sector"] = old["sector"]
    data = dict(segments=layout, arenas=arenas, disk=str(disk), disk_sha256=sha)
    next_metadata = output / "image.next.json"
    next_metadata.write_text(json.dumps(data, indent=2) + "\n")
    next_metadata.replace(metadata)
    link = output / "image.next.raw"
    link.unlink(missing_ok=True)
    link.symlink_to(disk)
    link.replace(output / "image.raw")
    return disk, sha
