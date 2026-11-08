# SPDX-License-Identifier: MIT
"""Prepare the retained layer-47 production CPU oracle for the one image.

The fixture is immutable handoff evidence, never generated from the candidate's
output. Rebuild production dispatch/math from this checkout and compare its
mailbox execution with these retained Linux-object output bytes at boot.
"""

import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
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
    if (
        len(metadata["ram_experts"]) != 2
        or len(set(metadata["ram_experts"])) != 2
        or any(type(e) is not int or not 0 <= e < 512 for e in metadata["ram_experts"])
    ):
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
    fixture_reference = dict(expert_payload_crc_match=zlib.crc32(payload)==crc)
    weights, expected, expected_offset = struct.unpack_from("<3Q", payload, 8)
    if (
        weights > len(payload) - 512
        or expected != metadata["expected_bytes"]
        or expected_offset < 512 + weights
        or expected_offset + expected != len(payload)
    ):
        raise ValueError("Invalid retained expert output oracle")
    fixture_reference["expert_output_crc_match"] = zlib.crc32(payload[expected_offset:]) == metadata["crc"]
    ple_source = Path("/workspaces/build/core-step/role-ple")
    ple_metadata = json.loads((ple_source / "ple-fixture.json").read_text())
    with (ple_source / "image.raw").open("rb") as stream:
        stream.seek(0)
        ple_header = stream.read(512)
        _, size, sector, crc, kind = struct.unpack_from("<QQQII", ple_header, 96)
        if kind != 3 or size != 12288:
            raise ValueError("Unexpected retained PLE payload")
        stream.seek(sector * 512)
        ple = stream.read(size)
    if len(ple) != size or ple[:8] != b"MOSPLE1\0":
        raise ValueError("Invalid retained PLE payload")
    rows, raw_bytes, decoded_bytes, raw_crc, decoded_crc, raw_at, expected_at = (
        struct.unpack_from("<7I", ple, 8)
    )
    if (
        rows != 16
        or raw_bytes != 1440
        or decoded_bytes != 10240
        or raw_at != 512
        or expected_at != 2048
    ):
        raise ValueError("Invalid retained PLE oracle")
    fixture_reference.update(ple_payload_crc_match=zlib.crc32(ple)==crc,
        ple_raw_crc_match=zlib.crc32(ple[raw_at:raw_at+raw_bytes])==raw_crc,
        ple_output_crc_match=zlib.crc32(ple[expected_at:])==decoded_crc)
    inputs = (ple_source / "ple-input.bin").read_bytes()
    if len(inputs) != 12 or len(ple_metadata["rows"]) != 16:
        raise ValueError("Unexpected PLE routing inputs")
    previous_a, previous_b, token = struct.unpack("<3i", inputs)
    header = f"#define MOS_OFFLOAD_PLE_OFFSET {len(payload)}ULL\n#define MOS_OFFLOAD_PLE_BYTES {len(ple)}ULL\n"
    header += (
        f"static const int mos_offload_ple_previous[2]={{{previous_a},{previous_b}}};\n"
    )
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
        catalog_provenance = json.loads(manifest_bytes)
        if catalog_provenance.get("format") != "modelos-object-source-v2":
            raise ValueError("Unsupported offload source catalog")
        # Do not accept paths chosen by input metadata outside its asset.
        if catalog_provenance["file"] != "catalog.bin":
            raise ValueError("Unsupported catalog payload path")
        catalog = (directory / "catalog.bin").read_bytes()
        if len(catalog) > 1 << 20:
            raise ValueError("Changed offload source catalog payload")
        payload += bytes(-len(payload) % 8)
        header += f"#define MOS_OFFLOAD_CATALOG_OFFSET {len(payload)}ULL\n"
        header += f"#define MOS_OFFLOAD_CATALOG_BYTES {len(catalog)}ULL\n"
        header += (
            "static const unsigned char mos_offload_ple_source_key[16]={"
            + ",".join(
                map(
                    str,
                    key(
                        "tensor/per_layer_token_embd.weight",
                        catalog_provenance["objects"],
                    ),
                )
            )
            + "};\n"
        )
        payload += catalog
    else:
        header += "#define MOS_OFFLOAD_CATALOG_OFFSET 0ULL\n#define MOS_OFFLOAD_CATALOG_BYTES 0ULL\n"
        header += "static const unsigned char mos_offload_ple_source_key[16]={0};\n"
    # The retained production Image has48 mixed-quant expert layers. Keep
    # semantic names in this producer; runtime gets only typed source keys.
    layer_keys = []
    for layer in range(48):
        roles = []
        for role in ("gate", "up", "down"):
            roles.append(key(
                "tensor/blk." + str(layer) + ".ffn_" + role + "_exps.weight",
                catalog_provenance["objects"],
            ) if catalog_provenance else bytes(16))
        layer_keys.append("{" + ",".join("{" + ",".join(map(str, k)) + "}" for k in roles) + "}")
    header += "static const unsigned char mos_offload_expert_source_keys[48][3][16]={" + ",".join(layer_keys) + "};" + chr(10)
    header += (
        "static const unsigned mos_offload_source_experts[]={"
        + ",".join(map(str, metadata["ram_experts"]))
        + "};\n"
    )
    (output / "offload-fixtures.h").write_text(header)
    # This input is small and already resident here. Preserve its timestamp
    # when unchanged so a code-only rebuild can reuse the immutable disk.
    target = output / "expert.bin"
    if not (target.is_file() and target.stat().st_size == len(payload)
            and target.read_bytes() == payload):
        target.write_bytes(payload)
    for name in ("strata-tier-data.h", "strata-dispatch-data.h"):
        shutil.copyfile(source / name, output / name)
    subprocess.run(
        ["python3", str(repo / "tools/offload/build_dispatch.py")], check=True
    )
    subprocess.run(
        ["python3", str(repo / "tools/offload/build_rows.py")], check=True
    )
    objects = [
        paths["offload_build"] / path
        for path in (
            "cpu-dispatch/dispatch.o",
            "cpu-production/production.o",
            "cpu-ple/ple.o",
        )
    ]
    # The same owner-polled GPU/CPU handshake is part of the one Image.
    window = output / "window.o"
    subprocess.run([
        "clang", "-O2", "-ffreestanding", "-fno-pic", "-fno-pie",
        "-mcmodel=kernel", "-mno-red-zone", "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables", "-ffunction-sections", "-fdata-sections",
        "-c", str(repo / "serve/offload/window.c"), "-o", str(window),
    ], check=True)
    instance = output / "instance.o"
    subprocess.run([
        "clang", "-O2", "-ffreestanding", "-fno-pic", "-fno-pie",
        "-mcmodel=kernel", "-mno-red-zone", "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables", "-ffunction-sections", "-fdata-sections",
        "-c", str(repo / "serve/offload/instance.c"), "-o", str(instance),
    ], check=True)
    graph = output / "graph.o"
    subprocess.run([
        "clang", "-O2", "-ffreestanding", "-fno-pic", "-fno-pie",
        "-mcmodel=kernel", "-mno-red-zone", "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables", "-ffunction-sections", "-fdata-sections",
        "-c", str(repo / "serve/offload/graph.c"), "-o", str(graph),
    ], check=True)
    relocate = output / "graph-relocate.o"
    subprocess.run([
        "clang", "-O2", "-ffreestanding", "-fno-pic", "-fno-pie",
        "-mcmodel=kernel", "-mno-red-zone", "-fno-stack-protector",
        "-fno-asynchronous-unwind-tables", "-ffunction-sections", "-fdata-sections",
        "-c", str(repo / "serve/offload/graph-relocate.c"), "-o", str(relocate),
    ], check=True)
    private = [window, instance, graph, relocate]
    for path in objects:
        destination = output / path.name
        shutil.copyfile(path, destination)
        private.append(destination)
    return (
        output / "expert.bin",
        private,
        dict(
            fixture_reference=fixture_reference,
            boundary=metadata["boundary"]
            + "; real PLE hash/cold-row Move/decode component; no full offload token gate",
            ple=dict(
                boundary=ple_metadata["boundary"],
                source_window=ple_metadata["source_window"],
                source_disk=str(ple_source / "image.raw"),
                rows=ple_metadata["rows"],
            ),
            source_capture="/workspaces/build/core-strata/runs/20261105T043105Z-matrix",
            source_catalog=None
            if catalog_provenance is None
            else dict(
                directory=str(directory),
                disk_bytes=catalog_provenance["disk_bytes"],
                objects=len(catalog_provenance["objects"]),
                extents=catalog_provenance["extents"],
                boundary="immutable source geometry; full offload forward not qualified",
            ),
            source_headers=[
                str(source / name)
                for name in ("strata-tier-data.h", "strata-dispatch-data.h")
            ],
            objects=[str(path) for path in objects],
            diagnostic=True,
        ),
    )
