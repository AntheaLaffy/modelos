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
from serve.offload.catalog import key


def prepare(repo, output, source_catalog=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = Path("/workspaces/build/core-step/role-expert")
    metadata = json.loads((source / "expert-fixture.json").read_text())
    if metadata["dispatch"]["layer"] != 47 or metadata["expected_bytes"] != 102400:
        raise ValueError("Unexpected retained expert oracle")
    if (len(metadata["ram_experts"]) != 2 or len(set(metadata["ram_experts"])) != 2
        or any(type(e) is not int or not 0 <= e < 512 for e in metadata["ram_experts"])):
        raise ValueError("Unexpected retained expert identities")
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
    ple_source = Path("/workspaces/build/core-step/role-ple")
    ple_metadata = json.loads((ple_source / "ple-fixture.json").read_text())
    with (ple_source / "image.raw").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ple_metadata["disk_sha256"]:
            raise ValueError("Corrupt retained PLE Image")
        stream.seek(0)
        ple_header = stream.read(512)
        _, size, sector, crc, kind = struct.unpack_from("<QQQII", ple_header, 96)
        if kind != 3 or size != 12288:
            raise ValueError("Unexpected retained PLE payload")
        stream.seek(sector * 512)
        ple = stream.read(size)
    if len(ple) != size or zlib.crc32(ple) != crc or ple[:8] != b"MOSPLE1\0":
        raise ValueError("Invalid retained PLE payload")
    rows, raw_bytes, decoded_bytes, raw_crc, decoded_crc, raw_at, expected_at = struct.unpack_from(
        "<7I", ple, 8
    )
    if (
        rows != 16
        or raw_bytes != 1440
        or decoded_bytes != 10240
        or raw_at != 512
        or expected_at != 2048
        or zlib.crc32(ple[raw_at : raw_at + raw_bytes]) != raw_crc
        or zlib.crc32(ple[expected_at:]) != decoded_crc
        or hashlib.sha256(ple[expected_at:]).hexdigest() != ple_metadata["decoded_sha256"]
    ):
        raise ValueError("Invalid retained PLE oracle")
    inputs = (ple_source / "ple-input.bin").read_bytes()
    if len(inputs) != 12 or len(ple_metadata["rows"]) != 16:
        raise ValueError("Unexpected PLE routing inputs")
    previous_a, previous_b, token = struct.unpack("<3i", inputs)
    header = f"#define MOS_OFFLOAD_PLE_OFFSET {len(payload)}ULL\n#define MOS_OFFLOAD_PLE_BYTES {len(ple)}ULL\n"
    header += f"static const int mos_offload_ple_previous[2]={{{previous_a},{previous_b}}};\n"
    header += f"static const int mos_offload_ple_tokens[1]={{{token}}};\n"
    header += (
        "static const unsigned mos_offload_ple_rows[16]={"
        + ",".join(map(str, ple_metadata["rows"]))
        + "};\n"
    )
    payload += ple
    catalog_provenance = None
    if source_catalog is not None:
        directory = Path(source_catalog["directory"])
        manifest_bytes = (directory / "catalog.json").read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != source_catalog["manifest_sha256"]:
            raise ValueError("Changed offload source catalog manifest")
        catalog_provenance = json.loads(manifest_bytes)
        if catalog_provenance.get("format") != "modelos-object-source-v1":
            raise ValueError("Unsupported offload source catalog")
        # Do not accept paths chosen by input metadata outside its asset.
        if catalog_provenance["file"] != "catalog.bin":
            raise ValueError("Unsupported catalog payload path")
        catalog = (directory / "catalog.bin").read_bytes()
        if len(catalog) > 1 << 20 or hashlib.sha256(catalog).hexdigest() != catalog_provenance["sha256"]:
            raise ValueError("Changed offload source catalog payload")
        payload += bytes(-len(payload) % 8)
        header += f"#define MOS_OFFLOAD_CATALOG_OFFSET {len(payload)}ULL\n"
        header += f"#define MOS_OFFLOAD_CATALOG_BYTES {len(catalog)}ULL\n"
        header += "static const unsigned char mos_offload_ple_source_key[16]={" + ",".join(map(str, key("tensor/per_layer_token_embd.weight"))) + "};\n"
        payload += catalog
    else:
        header += "#define MOS_OFFLOAD_CATALOG_OFFSET 0ULL\n#define MOS_OFFLOAD_CATALOG_BYTES 0ULL\n"
        header += "static const unsigned char mos_offload_ple_source_key[16]={0};\n"
    header += "static const unsigned char mos_offload_expert_source_keys[3][16]={" + ",".join(
        "{" + ",".join(map(str, key("tensor/blk.47.ffn_" + role + "_exps.weight"))) + "}"
        for role in ("gate", "up", "down")
    ) + "};\n"
    header += "static const unsigned mos_offload_source_experts[]={" + ",".join(map(str, metadata["ram_experts"])) + "};\n"
    (output / "offload-fixtures.h").write_text(header)
    (output / "expert.bin").write_bytes(payload)
    for name in ("strata-tier-data.h", "strata-dispatch-data.h"):
        shutil.copyfile(source / name, output / name)
    subprocess.run(["python3", str(repo / "serve/core/strata-dispatch-build.py")], check=True)
    subprocess.run(["python3", str(repo / "serve/core/strata-ple-build.py")], check=True)
    objects = [
        Path("/workspaces/build/core-strata") / path
        for path in ("cpu-dispatch/dispatch.o", "cpu-production/production.o", "cpu-ple/ple.o")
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
            boundary=metadata["boundary"]
            + "; real PLE hash/cold-row Move/decode component; no full offload token gate",
            ple=dict(
                boundary=ple_metadata["boundary"],
                source_window=ple_metadata["source_window"],
                source_disk_sha256=ple_metadata["disk_sha256"],
                input_sha256=hashlib.sha256(inputs).hexdigest(),
                decoded_sha256=ple_metadata["decoded_sha256"],
                rows=ple_metadata["rows"],
            ),
            source_capture="/workspaces/build/core-strata/runs/20261105T043105Z-matrix",
            source_catalog=None if catalog_provenance is None else dict(
                manifest_sha256=source_catalog["manifest_sha256"],
                sha256=catalog_provenance["sha256"],
                disk_sha256=catalog_provenance["disk_sha256"],
                disk_bytes=catalog_provenance["disk_bytes"],
                objects=len(catalog_provenance["objects"]),
                extents=catalog_provenance["extents"],
                boundary="immutable source geometry; full offload forward not qualified",
            ),
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            source_headers={
                name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in ("strata-tier-data.h", "strata-dispatch-data.h")
            },
            objects={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in objects},
            diagnostic=True,
        ),
    )
