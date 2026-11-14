"""Source-defined model inputs for the one MOSGPU01 payload.

Only input byte extents and semantic names are fixed here. The live owner
allocates all GPU objects and builds Steps from each round's actual work.
"""

import json
import math
from pathlib import Path
import struct

from serve.image.native_model import groups, producer_commit, read_json
from serve.image.native_programs import PRODUCTION, FLASHINFER, module_origin
from serve.image.native_rotary import admit as admit_rotary
from serve.image.native_numerics import (
    read as read_numerics,
    validate as validate_numerics,
)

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
    family = programs.get("family")
    if family is not None:
        from serve.image.vllm_programs import FAMILY, validate_programs
        if family != FAMILY:
            raise ValueError("Unsupported native program family")
        expected_vllm_programs = validate_programs(programs, config)
    expected = groups(config)
    weight_bytes, program_bytes = (
        weights["payload"]["bytes"],
        programs["payload"]["bytes"],
    )
    if (
        type(weight_bytes) is not int
        or weight_bytes <= 0
        or type(program_bytes) is not int
        or program_bytes <= 0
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
        tensors.append(
            dict(name=name, offset=PAGE + lo, bytes=size, shape=shape, dtype="BF16")
        )
    ranges.sort()
    if (
        ranges[0][0]
        or ranges[-1][1] != weight_bytes
        or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))
    ):
        raise ValueError("Overlapping or trailing native weight inputs")
    if config['tie_word_embeddings']:
        alias = objects["lm_head.weight"]
        if alias != dict(alias_of="model.embed_tokens.weight",
                shape=[config['vocab_size'],config['hidden_size']],dtype="BF16"):
            raise ValueError("Invalid tied head alias")
        tensors.append(dict(tensors[0],name="lm_head.weight"))
    names = [r["role"] for r in programs["programs"]]
    if family is not None:
        expected_programs = expected_vllm_programs
    else:
        expected_programs = {role: entry for role, _, entry in PRODUCTION}
        expected_programs.update(
            metadata="get_num_kv_splits_triton", assertfail="__assertfail",
        )
        # NVIDIA's own __assertfail links its syscall table; Images built before
        # that function arrived carry the older single module.
        if "assertfail_asm" in names:
            expected_programs["assertfail_asm"] = "__cuda_syscall_asmFuncs"
        precision = {"gemm_unsplit_output":"unsplit", "gemm_unsplit_down":"unsplit"}
        if set(precision).intersection(names):
            if not set(precision).issubset(names):
                raise ValueError("Unsplit Image requires output and down programs")
            expected_programs.update(precision)
        unsplit_more = {"gemm_unsplit_qkv":"unsplit", "gemm_unsplit_gate_up":"unsplit"}
        if set(unsplit_more).intersection(names):
            if not set(unsplit_more).issubset(names):
                raise ValueError("Unsplit Image requires qkv and gate/up programs")
            expected_programs.update(unsplit_more)
        # A source-compiled Image carries the upstream SGLang norm/QK/rope/KV
        # kernels built at its own dimensions, so their entries are model-shaped
        # rather than the shared catalogue's.
        if "qkv_norm_rope_store" in names:
            expected_programs["qkv_norm_rope_store"] = "qkv_norm_rope_store"
        if any(row["role"] == "qk_norm" and row["entry"].startswith("_ZN6sglang22fused_qknorm")
                for row in programs["programs"]):
            from serve.image.native_compile import upstream_entries
            expected_programs.update(upstream_entries(config))
        lora = {"lora_add_q", "lora_add_v"}
        if lora.intersection(names):
            if not lora.issubset(names):
                raise ValueError("LoRA Image requires both q/v programs")
            expected_programs.update({role: "triton_poi_fused_add_mul_slice_0" for role in lora})
        # Retained compiler inputs remain readable for diagnostic reproduction.
        # The serving owner selects only its ModelImage numerical configuration.
        if any(name.startswith("fi_") for name in names):
            expected_programs.update({role: entry for role, entry in FLASHINFER.items()})
    if len(names) != len(expected_programs) or set(names) != set(expected_programs):
        raise ValueError("Missing or duplicate native kernel class")
    rope_dtype = "BF16" if family is not None else "F32"
    rope_offset, rope_bytes = align(PAGE + weight_bytes), config["max_position_embeddings"] * config["head_dim"] * (2 if family is not None else 4)
    program_offset = align(rope_offset + rope_bytes)
    kernels, ranges, modules = [], [], {}
    for row in programs["programs"]:
        origin = module_origin(row)
        if row["offset"] % PAGE:
            raise ValueError("Native program alignment differs")
        lo, hi = extent(row, program_bytes)
        span = (lo, hi)
        if span not in modules:
            modules[span] = origin
            ranges.append(span)
        elif modules[span] is not None and origin is not None and modules[span] != origin:
            raise ValueError('Shared native module origin differs')
        elif origin is not None:
            modules[span] = origin
        kernels.append(
            dict(
                {
                    k: v
                    for k, v in row.items()
                    if k
                    in (
                        "role",
                        "entry",
                        "bytes",
                        "max_sequences",
                        "dynamic_shared",
                        "occupancy",
                        "origin",
                        "source_group",
                        "source_file",
                        "parameter_bytes",
                        "shared_section_bytes",
                        "local_bytes",
                        "imports",
                        "function_only",
                    )
                },
                offset=program_offset + lo,
            )
        )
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
            shape=[config["max_position_embeddings"], config["head_dim"]],
            dtype=rope_dtype,
        )
    )
    result = dict(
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
    if family is not None:
        result["family"] = family
    return result


def copy_input(path, output, *, offset=0, count=None):
    with path.open("rb") as source:
        source.seek(offset)
        remaining = count
        while remaining is None or remaining:
            data = source.read(1 << 20 if remaining is None else min(remaining,1 << 20))
            if not data:
                if remaining:
                    raise ValueError('Truncated native input range')
                break
            output.write(data)
            if remaining is not None:
                remaining -= len(data)


def input_view(directory, manifest, *, weights=False):
    """A retained model Image can supply its weight extent without repacking.

    Only semantic weight bytes are borrowed. Its old code and rotary data are
    never copied into the new production program bank.
    """
    directory=Path(directory)
    payload=manifest['payload']
    if weights and 'source_image' in payload:
        path=Path(payload['source_image']).resolve(strict=True)
        with path.open('rb') as stream:
            raw=stream.read(HEADER.size)
        if len(raw)!=HEADER.size:
            raise ValueError('Truncated weight source Image header')
        header=HEADER.unpack(raw)
        magic,version,header_bytes,total,offset,count=header[:6]
        if (magic!=b'MOSNAT01' or version!=2 or header_bytes<PAGE or header_bytes>offset
                or total!=path.stat().st_size or offset>total or count>total-offset
                or count!=payload['bytes']):
            raise ValueError('Invalid weight source Image extent')
        return path,offset,count
    path=directory/payload['file']
    if path.parent!=directory or path.stat().st_size!=payload['bytes']:
        raise ValueError('Missing or changed native model input')
    return path,0,payload['bytes']


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def rotary_rows(config):
    """CPU source math with dimensions and base from the model configuration.

    Preserve the source's float32 power/reciprocal/product rounding, then
    round scalar cos/sin back to float32. This is not a claim that host libm
    and CUDA's vector math have identical low bits.
    """
    half = config["head_dim"] // 2
    inverse = [f32(1.0 / f32(math.pow(config["rope_theta"], i / half))) for i in range(half)]
    for position in range(config["max_position_embeddings"]):
        angles = [f32(position * v) for v in inverse]
        yield struct.pack(
            "<" + str(config["head_dim"]) + "f",
            *[f32(math.cos(v)) for v in angles],
            *[f32(math.sin(v)) for v in angles],
        )


def verify_program_payload(stream, rows, total_bytes):
    """Check copied ELF extents; the live loader validates entry/resource ABI."""
    position = stream.tell()
    checked = {}
    try:
        stream.seek(0, 2)
        if stream.tell() < total_bytes:
            raise ValueError('Truncated native module payload')
        for row in rows:
            module_origin(row)
            lo, hi = extent(row, total_bytes)
            key = (lo, hi)
            if key not in checked:
                stream.seek(lo)
                if hi-lo < 4 or stream.read(4) != b'\x7fELF':
                    raise ValueError('Native module payload is not ELF')
                checked[key] = True
    finally:
        stream.seek(position)


def prepare(weights_dir, programs_dir, output, rotary=None, numerical=None, *, runtime_metadata=False, catalog=None):
    weights_dir, programs_dir, output = map(Path, (weights_dir, programs_dir, output))
    weights = read_json((weights_dir / "weights.json").read_bytes())
    programs = read_json((programs_dir / "programs.json").read_bytes())
    image = layout(weights, programs)
    family = image.get("family")
    if family is not None:
        from serve.image.vllm_image import read_numerical, admit_rotary as admit_vllm_rotary
        numerical = read_numerical(numerical)
        rotary_input = admit_vllm_rotary(rotary, weights["configuration"])
    else:
        numerical = read_numerics(numerical)
        rotary_input = admit_rotary(rotary) if rotary is not None else None
    if rotary_input is not None and (rotary_input[1]["shape"] != [weights["configuration"]["max_position_embeddings"], weights["configuration"]["head_dim"]]):
        raise ValueError("Rotary coefficient model shape differs")
    inputs = []
    inputs.append(input_view(weights_dir,weights,weights=True))
    inputs.append(input_view(programs_dir,programs))
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "image.bin.next"
    try:
        with partial.open("w+b") as stream:
            stream.write(bytes(PAGE))
            copy_input(inputs[0][0], stream, offset=inputs[0][1], count=inputs[0][2])
            stream.write(bytes(image["rope_offset"] - stream.tell()))
            if rotary_input is not None:
                path, metadata, _ = rotary_input
                copy_input(path, stream)
            else:
                for data in rotary_rows(weights["configuration"]):
                    stream.write(data)
            if stream.tell() != image["rope_offset"] + image["rope_bytes"]:
                raise ValueError("Rotary cache extent mismatch")
            stream.write(bytes(image["programs_offset"] - stream.tell()))
            copy_input(inputs[1][0], stream, offset=inputs[1][1], count=inputs[1][2])
            if stream.tell() != image["programs_offset"] + image["programs_bytes"]:
                raise ValueError("Native model program extent mismatch")
            # Own the complete last GPU page rather than mapping bytes beyond
            # the disk/CPU object's admitted extent. Padding is real input.
            stream.write(bytes(image["bytes"] - stream.tell()))
            verify_program_payload(stream, image["programs"], image["bytes"])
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
                    bytes(32),
                    bytes(32),
                    bytes(32),
                    len(image["tensors"]),
                    len(image["programs"]),
                    2 if family is not None else 1,  # original FA2 or legacy Triton
                    numerical["max_kv_splits"],
                    bytes(32),
                )
            )
        manifest = dict(
            format="modelos-native-image-v1",
            producer_commit=producer_commit(),
            configuration=weights["configuration"],
            numerical=numerical,
            layout=image,
            checkpoint={
                k: v for k, v in weights["checkpoint"].items() if k in ("path", "bytes")
            },
            rotary_source=("original vLLM source construction under CUDA" if family is not None
                else "original SGLang source construction under CUDA" if rotary_input is not None
                else "CPU float32 source construction; numerical differences are observations"),
            inputs=dict(
                weights=str(weights_dir / "weights.json"),
                programs=str(programs_dir / "programs.json"),
            ),
            payload=dict(file="image.bin", bytes=image["bytes"]),
            boundary="semantic model/kernel inputs; no GPU layout, graph, launch or inference qualification",
        )
        if rotary_input is not None:
            _, metadata, pin = rotary_input
            manifest["rotary_producer"] = dict(
                {
                    k: v
                    for k, v in metadata.items()
                    if k
                    in (
                        "format",
                        "family",
                        "producer",
                        "payload",
                        "pass_",
                        "configuration",
                        "dtype",
                        "shape",
                        "device_cores",
                        "sglang",
                        "torch",
                        "cuda",
                    )
                },
                manifest=pin,
            )
        # Version 3 is explicit during the owner migration: old kernels safely
        # reject it. Publish semantic geometry/tables on the model disk, never
        # rewrite a retained model input or substitute generated kernel data.
        if catalog is not None:
            manifest = apply_catalog(manifest, catalog)
        if runtime_metadata:
            from serve.image.native_descriptor import append_to_unpublished
            with partial.open('r+b') as stream:
                manifest = append_to_unpublished(stream, manifest)
        partial.replace(output / "image.bin")
        (output / "image.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        partial.unlink(missing_ok=True)
        (output / "image.bin").unlink(missing_ok=True)
        (output / "image.json").unlink(missing_ok=True)
        raise


def serving_capacity(manifest):
    """Image admission and storage choices; context does not multiply KV RAM.

    Retain the existing native pool footprint while admitting longer logical
    sequences. The shared captured pool still reports its actual own extent.
    """
    config = manifest["configuration"]
    demand = manifest.get("serving", {})
    sequence = min(demand.get("context",8192), config["max_position_embeddings"])
    batch = demand.get("batch",128)
    tokens = demand.get("kv_tokens",128*1152)
    slots = (tokens+15)//16*16+1
    return dict(sequence=sequence, output=sequence-1, batch=batch,
                rows=demand.get("prefill_rows",8192),
                kv_slots=slots, vocab=config["vocab_size"])


def apply_catalog(manifest, path):
    """A model's registration and admitted demand are data beside its source."""
    import tomllib
    catalog=tomllib.loads(Path(path).read_text())
    manifest=dict(manifest,catalog=catalog,serving=catalog.get("serving",{}))
    return manifest


def emit_header(manifest, output):
    """Emit checked input descriptors, without ELF offsets or device layout."""
    from serve.image.native_admission import reject_retired_programs
    reject_retired_programs(manifest)
    image = manifest["layout"]
    family = image.get("family")
    if family is not None:
        from serve.image.vllm_programs import FAMILY, validate_programs
        from serve.image.vllm_image import validate_numerical
        if family != FAMILY:
            raise ValueError("Unsupported native program family")
        validate_programs(dict(format="modelos-native-programs-v1",family=family,programs=image["programs"]),manifest["configuration"])
        numerical = validate_numerical(manifest.get("numerical"))
        rope = next((t for t in image["tensors"] if t["name"]=="rotary.cos_sin"),None)
        if rope is None or rope["dtype"]!="BF16" or rope["shape"]!=[40960,128] or rope["bytes"]!=40960*128*2:
            raise ValueError("vLLM8B header requires BF16 rotary input")
    else:
        numerical = validate_numerics(manifest.get("numerical"))
    capacity = serving_capacity(manifest)
    geometry=manifest["configuration"]
    lines = [
        "#define MOS_NATIVE_PROGRAM_FAMILY " + ("1U" if family is not None else "0U"),
        "#define MOS_NATIVE_CATALOG_KEY " + str(manifest.get("catalog",{}).get("key",1)) + "ULL",
        "#define MOS_NATIVE_MODEL_NAME " + json.dumps(manifest.get("catalog",{}).get("name",geometry.get("model_type","native"))),
        "#define MOS_NATIVE_BATCH " + str(capacity["batch"]) + "U",
        "#define MOS_NATIVE_ROWS " + str(capacity["rows"]) + "U",
        "#define MOS_NATIVE_LAYERS " + str(geometry["num_hidden_layers"]) + "U",
        "#define MOS_NATIVE_HIDDEN " + str(geometry["hidden_size"]) + "U",
        "#define MOS_NATIVE_INTERMEDIATE " + str(geometry["intermediate_size"]) + "U",
        "#define MOS_NATIVE_QUERY_HEADS " + str(geometry["num_attention_heads"]) + "U",
        "#define MOS_NATIVE_KV_HEADS " + str(geometry["num_key_value_heads"]) + "U",
        "#define MOS_NATIVE_HEAD_DIM " + str(geometry["head_dim"]) + "U",
        "#define MOS_NATIVE_EPSILON_BITS " + str(struct.unpack("<I",struct.pack("<f",geometry.get("rms_norm_eps",1e-6)))[0]) + "U",
        "#define MOS_NATIVE_MAX_SEQUENCE " + str(capacity["sequence"]) + "U",
        "#define MOS_NATIVE_MAX_OUTPUT " + str(capacity["output"]) + "U",
        "#define MOS_NATIVE_KV_SLOTS " + str(capacity["kv_slots"]) + "U",
        "#define MOS_NATIVE_KV_CELL_BYTES " + str(manifest["configuration"]["num_key_value_heads"] * manifest["configuration"]["head_dim"] * 2) + "U",
        "#define MOS_NATIVE_VOCAB " + str(capacity["vocab"]) + "U",
        "#define MOS_NATIVE_ATTENTION_MAXIMUM " + str(numerical["max_kv_splits"]) + "U",
        "/* Native ModelImage input descriptors; owner chooses all GPU storage. */",
        "#define MOS_NATIVE_IMAGE_BYTES " + str(image["bytes"]) + "ULL",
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
    lines.append(
        "};\nstatic const struct mos_native_program_source native_program_sources[]={"
    )
    for row in image["programs"]:
        origin = module_origin(row)
        lines.append(
            "{"
            + json.dumps(row["role"])
            + ","
            + json.dumps(row["entry"])
            + f",{row['offset']}ULL,{row['bytes']}ULL,{row.get('max_sequences', 0)},{row.get('dynamic_shared', 0)},{int(row['role'] in ('assertfail', 'assertfail_asm'))}"
            + "," + (json.dumps(origin) if origin else "0")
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
    family = manifest["layout"].get("family")
    if family is None:
        numerical = validate_numerics(manifest.get("numerical"))
        backend = 1
    else:
        from serve.image.vllm_programs import FAMILY
        from serve.image.vllm_image import validate_numerical
        if family != FAMILY:
            raise ValueError("Unsupported native program family")
        numerical = validate_numerical(manifest.get("numerical"))
        backend = 2
    values = HEADER.unpack(header)
    if (
        (values[0] != b"MOSNAT01" or values[1] not in (2, 3) or values[2] != PAGE)
        or values[15:17] != (backend, numerical["max_kv_splits"])
        or any(values[index] != bytes(32) for index in (10, 11, 12, 17))
    ):
        raise ValueError("Different semantic input header")
    capacity = serving_capacity(manifest)
    config = manifest["configuration"]
    minimum = manifest["layout"]["weights_bytes"] + manifest["layout"]["rope_bytes"]
    if not captured_bytes:
        head = config["head_dim"]
        minimum += config["num_hidden_layers"] * 2 * capacity["kv_slots"] * config["num_key_value_heads"] * head * 2
    minimum += (512 + 64 + 16) * (1 << 20)
    if (
        type(device_bytes) is not int
        or device_bytes < minimum
        or device_bytes % PAGE
    ):
        raise ValueError("Native owned VRAM pool cannot admit model capacities")
    if (
        type(captured_bytes) is not int
        or captured_bytes < 0
    ):
        raise ValueError("Captured and native reservations exceed device capacity")
    device_bytes += captured_bytes
    host_bytes = max(8 << 30 if captured_bytes else 4 << 30,
                     manifest["layout"]["weights_bytes"]+manifest["layout"]["rope_bytes"])
    identity = "const IMAGE_ID:Identity=Identity{weights:" + str(
        list(manifest.get("catalog",{}).get("name",config.get("model_type","native")).encode()[:32].ljust(32,b"\0"))
    )
    identity += (
        ",code:"
        + str(list(bytes.fromhex(producer_commit()).ljust(32, b"\0")))
        + ",layout:2,platform:120,adapter:3};\n"
    )
    bounds = (
        "const IMAGE_BOUNDS:Envelope=Envelope{host:24<<30,device:"
        + str(device_bytes)
        + ",weights_host:"
        + str(host_bytes)
        + ",weights_device:"
        + str(device_bytes)
        + f",request_host:1<<20,request_device:0,max_prompt:{capacity['sequence']-1},max_output:{capacity['output']},"
        + f"max_sequence:{capacity['sequence']},vocab:{capacity['vocab']},max_batch:{capacity['batch']},prefill_quantum:{capacity['sequence']-1}}};\n"
    )
    key="const IMAGE_KEY:u64="+str(manifest.get("catalog",{}).get("key",1))+";\n"
    Path(output).write_text(key + identity + bounds)
