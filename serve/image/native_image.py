"""Source-defined model inputs for the one MOSGPU01 payload.

Only input byte extents and semantic names are fixed here. The live owner
allocates all GPU objects and builds Steps from each round's actual work.
"""

import hashlib
import json
import math
from pathlib import Path
import struct

from serve.image.native_model import digest, groups, read_json
from serve.image.native_programs import PRODUCTION, FLASHINFER
from serve.image.native_rotary import admit as admit_rotary
from serve.image.native_numerics import read as read_numerics, validate as validate_numerics

HEADER = struct.Struct("<8sII7Q32s32s32sIIII32s")
PAGE = 4096


def align(n):
    return (n + PAGE - 1) & -PAGE


def extent(row, size):
    offset, count = row["offset"], row["bytes"]
    if (
        type(offset) is not int
        or type(count) is not int
        or offset < 0
        or count <= 0
        or offset > size
        or count > size - offset
    ):
        raise ValueError("Invalid native input extent")
    return offset, offset + count


def layout(weights, programs):
    if (
        weights.get("format") != "modelos-native-weights-v1"
        or programs.get("format") != "modelos-native-programs-v1"
    ):
        raise ValueError("Unsupported native model input")
    config = weights["configuration"]
    expected = groups(config)
    if config.get("max_position_embeddings") != 40960:
        raise ValueError("Unsupported rotary-cache position bound")
    weight_bytes, program_bytes = weights["payload"]["bytes"], programs["payload"]["bytes"]
    if (
        type(weight_bytes) is not int
        or not 0 < weight_bytes < 2 << 30
        or type(program_bytes) is not int
        or not 0 < program_bytes < 128 << 20
    ):
        raise ValueError("Unsupported native model input capacity")
    objects = weights["objects"]
    if set(objects) != set(expected) | {"lm_head.weight"}:
        raise ValueError("Native tensor schema differs")
    tensors, ranges = [], []
    for name, sources in expected.items():
        row = objects[name]
        shape = [sum(s[0] for _, s in sources), *sources[0][1][1:]]
        size = math.prod(shape) * 2
        if (
            row.get("alias_of")
            or row.get("dtype") != "BF16"
            or row.get("shape") != shape
            or row.get("bytes") != size
            or row["offset"] % PAGE
        ):
            raise ValueError("Invalid semantic native tensor: " + name)
        lo, hi = extent(row, weight_bytes)
        ranges.append((lo, hi))
        tensors.append(dict(name=name, offset=PAGE + lo, bytes=size, shape=shape, dtype="BF16"))
    ranges.sort()
    if (
        ranges[0][0]
        or ranges[-1][1] != weight_bytes
        or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))
    ):
        raise ValueError("Overlapping or trailing native weight inputs")
    alias = objects["lm_head.weight"]
    if alias != dict(alias_of="model.embed_tokens.weight", shape=[151936, 1024], dtype="BF16"):
        raise ValueError("Invalid tied head alias")
    tensors.append(dict(tensors[0], name="lm_head.weight"))
    names = [r["role"] for r in programs["programs"]]
    expected_programs = {role: entry for role, _, entry, _ in PRODUCTION}
    expected_programs.update(metadata="get_num_kv_splits_triton", assertfail="__assertfail")
    # Retained compiler inputs remain readable for diagnostic reproduction.
    # The serving owner selects only its ModelImage numerical configuration.
    if any(name.startswith("fi_") for name in names):
        expected_programs.update({role: entry for role, (entry, _) in FLASHINFER.items()})
    if len(names) != len(expected_programs) or set(names) != set(expected_programs):
        raise ValueError("Missing or duplicate native kernel class")
    rope_offset, rope_bytes = align(PAGE + weight_bytes), 40960 * 128 * 4
    program_offset = align(rope_offset + rope_bytes)
    kernels, ranges, modules = [], [], {}
    for row in programs["programs"]:
        if row["entry"] != expected_programs[row["role"]] or row["offset"] % PAGE:
            raise ValueError("Native program symbol or alignment differs")
        lo, hi = extent(row, program_bytes)
        span = (lo, hi)
        if span in modules:
            if not row.get("sha256") or row["sha256"] != modules[span]:
                raise ValueError("Native program alias has different ELF identity")
        else:
            modules[span] = row.get("sha256")
            ranges.append(span)
        kernels.append(dict(row, offset=program_offset + lo))
    ranges.sort()
    if (
        ranges[0][0]
        or ranges[-1][1] != program_bytes
        or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))
    ):
        raise ValueError("Overlapping or trailing native program inputs")
    tensors.append(
        dict(
            name="rotary.cos_sin",
            offset=rope_offset,
            bytes=rope_bytes,
            shape=[40960, 128],
            dtype="F32",
        )
    )
    return dict(
        weights_offset=PAGE,
        weights_bytes=weight_bytes,
        rope_offset=rope_offset,
        rope_bytes=rope_bytes,
        programs_offset=program_offset,
        programs_bytes=program_bytes,
        bytes=align(program_offset + program_bytes),
        tensors=tensors,
        programs=kernels,
    )


def copy_checked(path, output, expected):
    observed = hashlib.sha256()
    with path.open("rb") as source:
        while data := source.read(1 << 20):
            output.write(data)
            observed.update(data)
    if observed.hexdigest() != expected:
        raise ValueError("Native input changed during image assembly")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def rotary_rows():
    """CPU source math, not captured GPU constants. Exact model gate follows.

    Preserve the source's float32 power/reciprocal/product rounding, then
    round scalar cos/sin back to float32. This is not a claim that host libm
    and CUDA's vector math have identical low bits.
    """
    inverse = [f32(1.0 / f32(math.pow(1000000.0, i / 64))) for i in range(64)]
    for position in range(40960):
        angles = [f32(position * v) for v in inverse]
        yield struct.pack(
            "<128f", *[f32(math.cos(v)) for v in angles], *[f32(math.sin(v)) for v in angles]
        )


def prepare(weights_dir, programs_dir, output, rotary=None, numerical=None):
    weights_dir, programs_dir, output = map(Path, (weights_dir, programs_dir, output))
    weights = read_json((weights_dir / "weights.json").read_bytes())
    programs = read_json((programs_dir / "programs.json").read_bytes())
    numerical = read_numerics(numerical)
    image = layout(weights, programs)
    rotary_input = admit_rotary(rotary) if rotary is not None else None
    inputs = []
    for directory, source in [(weights_dir, weights), (programs_dir, programs)]:
        path = directory / source["payload"]["file"]
        if (
            path.parent != directory
            or path.stat().st_size != source["payload"]["bytes"]
            or digest(path) != source["payload"]["sha256"]
        ):
            raise ValueError("Missing or changed native model input")
        inputs.append(path)
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "image.bin.next"
    try:
        rope_sha = hashlib.sha256()
        with partial.open("w+b") as stream:
            stream.write(bytes(PAGE))
            copy_checked(inputs[0], stream, weights["payload"]["sha256"])
            stream.write(bytes(image["rope_offset"] - stream.tell()))
            if rotary_input is not None:
                path, metadata, _ = rotary_input
                copy_checked(path, stream, metadata["payload"]["sha256"])
                rope_digest = metadata["payload"]["sha256"]
            else:
                for data in rotary_rows():
                    stream.write(data)
                    rope_sha.update(data)
                rope_digest = rope_sha.hexdigest()
            if stream.tell() != image["rope_offset"] + image["rope_bytes"]:
                raise ValueError("Rotary cache extent mismatch")
            stream.write(bytes(image["programs_offset"] - stream.tell()))
            copy_checked(inputs[1], stream, programs["payload"]["sha256"])
            if stream.tell() != image["programs_offset"] + image["programs_bytes"]:
                raise ValueError("Native model program extent mismatch")
            # Own the complete last GPU page rather than mapping bytes beyond
            # the disk/CPU object's admitted extent. Padding is real input.
            stream.write(bytes(image["bytes"] - stream.tell()))
            stream.seek(0)
            stream.write(
                HEADER.pack(
                    b"MOSNAT01",
                    2,
                    PAGE,
                    *[
                        image[k]
                        for k in (
                            "bytes",
                            "weights_offset",
                            "weights_bytes",
                            "rope_offset",
                            "rope_bytes",
                            "programs_offset",
                            "programs_bytes",
                        )
                    ],
                    bytes.fromhex(weights["payload"]["sha256"]),
                    bytes.fromhex(rope_digest),
                    bytes.fromhex(programs["payload"]["sha256"]),
                    len(image["tensors"]),
                    len(image["programs"]),
                    1, # Triton numerical backend
                    numerical["max_kv_splits"],
                    bytes.fromhex(numerical["configuration_sha256"]),
                )
            )
        manifest = dict(
            format="modelos-native-image-v1",
            configuration=weights["configuration"],
            numerical=numerical,
            layout=image,
            checkpoint=weights["checkpoint"],
            rotary_source="original SGLang source construction under CUDA; exact model gate required"
            if rotary_input is not None
            else "CPU float32 source construction; model exact gate unqualified",
            rope_sha256=rope_digest,
            input_sha256=dict(
                weights=digest(weights_dir / "weights.json"),
                programs=digest(programs_dir / "programs.json"),
            ),
            payload=dict(file="image.bin", bytes=image["bytes"], sha256=digest(partial)),
            boundary="semantic model/kernel inputs; no GPU layout, graph, launch or inference qualification",
        )
        if rotary_input is not None:
            _, metadata, pin = rotary_input
            # Recheck source receipt/bytes after streaming; a changed producer
            # input cannot be promoted by a successful preflight alone.
            if admit_rotary(rotary)[2] != pin:
                raise ValueError("CUDA rotary receipt changed during preparation")
            manifest["rotary_producer"] = dict(metadata, manifest_sha256=pin)
        partial.replace(output / "image.bin")
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        partial.unlink(missing_ok=True)
        (output / "image.bin").unlink(missing_ok=True)
        (output / "image.json").unlink(missing_ok=True)
        raise


def emit_header(manifest, output):
    """Emit checked input descriptors, without ELF offsets or device layout."""
    image = manifest["layout"]
    # The CUDA producer records the actual device resource count. Passing a
    # made-up one-unit budget to SGLang's metadata kernel changes KV splitting
    # and therefore the floating-point reduction, not just launch occupancy.
    cores = manifest.get("rotary_producer", {}).get("device_cores", 1)
    if type(cores) is not int or not 1 <= cores <= 65535:
        raise ValueError("Invalid native producer device resource count")
    numerical = validate_numerics(manifest.get("numerical"))
    lines = [
        "#define MOS_NATIVE_ATTENTION_MAXIMUM " + str(numerical["max_kv_splits"]) + "U",
        "/* Native ModelImage input descriptors; owner chooses all GPU storage. */",
        "#define MOS_NATIVE_IMAGE_BYTES " + str(image["bytes"]) + "ULL",
        "#define MOS_NATIVE_DEVICE_CORES " + str(cores) + "U",
        "static const struct mos_native_tensor_source native_tensor_sources[]={",
    ]
    for row in image["tensors"]:
        shape = row["shape"]
        rows, columns = (1, shape[0]) if len(shape) == 1 else shape
        lines.append(
            "{"
            + json.dumps(row["name"])
            + f",{row['offset']}ULL,{row['bytes']}ULL,{rows},{columns},{int(row['dtype'] == 'F32')}"
            + "},"
        )
    lines.append("};\nstatic const struct mos_native_program_source native_program_sources[]={")
    for row in image["programs"]:
        lines.append(
            "{"
            + json.dumps(row["role"])
            + ","
            + json.dumps(row["entry"])
            + f",{row['offset']}ULL,{row['bytes']}ULL,{row.get('max_sequences', 0)},{row.get('dynamic_shared', 0)},{int(row['role'] == 'assertfail')}"
            + "},"
        )
    lines.append("};")
    Path(output).write_text("\n".join(lines) + "\n")


def emit_core(manifest, header, device_bytes, output, *, captured_bytes=0):
    """Bind core identity/accounting to semantic inputs and the owned pool.

    The native provider preallocates its KV/scratch pool on activation, so
    requests do not charge another fictitious fixed VRAM allocation per slot.
    Actual storage and aggregate KV-slot admission remain owner responsibilities.
    """
    numerical = validate_numerics(manifest.get("numerical"))
    values = HEADER.unpack(header)
    if (values[0:3] != (b"MOSNAT01", 2, PAGE) or values[15:17] != (1, numerical["max_kv_splits"])
        or values[17] != bytes.fromhex(numerical["configuration_sha256"])):
        raise ValueError("Different semantic input header")
    minimum = manifest["layout"]["weights_bytes"] + manifest["layout"]["rope_bytes"]
    minimum += 28 * 2 * 16385 * 2048 + (512 + 64 + 16) * (1 << 20)
    if type(device_bytes) is not int or not minimum <= device_bytes <= 32 << 30 or device_bytes % PAGE:
        raise ValueError("Native owned VRAM pool cannot admit model capacities")
    if type(captured_bytes) is not int or captured_bytes < 0 or device_bytes + captured_bytes > 32 << 30:
        raise ValueError("Captured and native reservations exceed device capacity")
    device_bytes += captured_bytes
    host_bytes = 8 << 30 if captured_bytes else 4 << 30
    identity = "const IMAGE_ID:Identity=Identity{weights:" + str(list(values[10]))
    identity += ",code:" + str(list(values[12])) + ",layout:2,platform:120,adapter:3};\n"
    bounds = ("const IMAGE_BOUNDS:Envelope=Envelope{host:24<<30,device:" + str(device_bytes)
              + ",weights_host:" + str(host_bytes) + ",weights_device:" + str(device_bytes)
              + ",request_host:1<<20,request_device:0,max_prompt:1024,max_output:128,"
                "max_sequence:1152,vocab:151936,max_batch:64,prefill_quantum:1024};\n")
    Path(output).write_text(identity + bounds)
