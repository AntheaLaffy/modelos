"""Pack named Qwen BF16 objects from a checkpoint, without a CUDA graph.

Offsets describe immutable input bytes only. The serving owner chooses every
RAM/VRAM/VA placement and KV extent at runtime. No GPU address is in this pack.
"""

import json
import math
from pathlib import Path
import struct
import subprocess


def producer_commit():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate checkpoint/config field: " + name)
        result[name] = value
    return result


def read_json(data):
    def invalid(value):
        raise ValueError("Non-finite JSON number: " + value)

    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid)


def groups(config):
    expected = dict(
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        hidden_act="silu",
        model_type="qwen3",
        attention_bias=False,
        use_sliding_window=False,
    )
    if not isinstance(config, dict):
        raise ValueError("Native model configuration must be an object")
    if any(
        type(config.get(k)) is not type(v) or config[k] != v
        for k, v in expected.items()
    ):
        raise ValueError("Unsupported native Qwen specialization")
    if config.get("torch_dtype") != "bfloat16":
        raise ValueError("Native weight input must be BF16")
    if (
        config.get("rope_scaling") is not None
        or config.get("sliding_window") is not None
    ):
        raise ValueError("Unsupported position/window specialization")
    result = {}

    def add(target, sources):
        result[target] = sources

    add("model.embed_tokens.weight", [("model.embed_tokens.weight", [151936, 1024])])
    for layer in range(28):
        base = f"model.layers.{layer}."
        for name, shape in [
            ("input_layernorm.weight", [1024]),
            ("post_attention_layernorm.weight", [1024]),
            ("self_attn.q_norm.weight", [128]),
            ("self_attn.k_norm.weight", [128]),
            ("self_attn.o_proj.weight", [1024, 2048]),
            ("mlp.down_proj.weight", [1024, 3072]),
        ]:
            add(base + name, [(base + name, shape)])
        add(
            base + "self_attn.qkv_proj.weight",
            [
                (base + f"self_attn.{kind}_proj.weight", [n, 1024])
                for kind, n in [("q", 2048), ("k", 1024), ("v", 1024)]
            ],
        )
        add(
            base + "mlp.gate_up_proj.weight",
            [
                (base + f"mlp.{kind}_proj.weight", [3072, 1024])
                for kind in ("gate", "up")
            ],
        )
    add("model.norm.weight", [("model.norm.weight", [1024])])
    return result


def layout(config, tensors, data_bytes):
    """Validate all storage extents and return named input-object declarations."""
    wanted = groups(config)
    if not isinstance(tensors, dict):
        raise ValueError("Checkpoint tensors must be named objects")
    source_names = {name for sources in wanted.values() for name, _ in sources}
    if set(tensors) - source_names - {"lm_head.weight"} or source_names - set(tensors):
        raise ValueError("Missing or unknown checkpoint tensors")
    extents = []
    for name, tensor in tensors.items():
        if not isinstance(tensor, dict):
            raise ValueError("Invalid checkpoint tensor descriptor")
        if tensor.get("dtype") != "BF16":
            raise ValueError("Non-BF16 tensor: " + name)
        shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int for n in offsets)
        ):
            raise ValueError("Invalid checkpoint tensor declaration")
        lo, hi = offsets
        if lo < 0 or hi > data_bytes or hi - lo != 2 * math.prod(shape) or lo & 1:
            raise ValueError("Checkpoint tensor exceeds its storage: " + name)
        extents.append((lo, hi))
    end = 0
    for lo, hi in sorted(extents):
        if lo != end:
            raise ValueError("Overlapping or missing checkpoint tensor extents")
        end = hi
    if end != data_bytes:
        raise ValueError("Unaccounted checkpoint storage")
    if "lm_head.weight" in tensors and tensors["lm_head.weight"]["shape"] != [
        151936,
        1024,
    ]:
        raise ValueError("Incorrect tied head shape")
    result, cursor = {}, 0
    for target, sources in wanted.items():
        shape = list(sources[0][1])
        shape[0] = sum(s[0] for _, s in sources)
        chunks = []
        for name, expected in sources:
            tensor = tensors[name]
            if tensor["shape"] != expected:
                raise ValueError("Wrong source tensor shape: " + name)
            lo, hi = tensor["data_offsets"]
            chunks.append(dict(name=name, offset=lo, bytes=hi - lo))
        cursor = (cursor + 4095) & ~4095
        size = sum(chunk["bytes"] for chunk in chunks)
        result[target] = dict(
            offset=cursor, bytes=size, shape=shape, dtype="BF16", sources=chunks
        )
        cursor += size
    result["lm_head.weight"] = dict(
        alias_of="model.embed_tokens.weight", shape=[151936, 1024], dtype="BF16"
    )
    return result, cursor


def copy_ranges(source, destination, base, chunks):
    """Stream exact source bytes in semantic concatenation order."""
    for chunk in chunks:
        source.seek(base + chunk["offset"])
        remaining = chunk["bytes"]
        while remaining:
            data = source.read(min(1 << 20, remaining))
            if not data:
                raise ValueError("Checkpoint changed/truncated while packing")
            destination.write(data)
            remaining -= len(data)


def prepare(checkpoint, configuration, output):
    """Create one owned pack; failed partial payloads are removed immediately."""
    checkpoint, configuration, output = map(Path, (checkpoint, configuration, output))
    config_bytes = configuration.read_bytes()
    config = read_json(config_bytes)
    with checkpoint.open("rb") as source:
        raw = source.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensors header")
        header_bytes = struct.unpack("<Q", raw)[0]
        if (
            not 0 < header_bytes <= 16 << 20
            or header_bytes > checkpoint.stat().st_size - 8
        ):
            raise ValueError("Invalid safetensors header length")
        tensors = read_json(source.read(header_bytes))
        if not isinstance(tensors, dict):
            raise ValueError("Checkpoint header must be an object")
        tensors.pop("__metadata__", None)
        objects, size = layout(
            config, tensors, checkpoint.stat().st_size - 8 - header_bytes
        )
        output.mkdir(parents=True, exist_ok=False)
        partial = output / "weights.bin.next"
        try:
            with partial.open("xb") as payload:
                for obj in objects.values():
                    if "alias_of" in obj:
                        continue
                    payload.write(bytes(obj["offset"] - payload.tell()))
                    copy_ranges(source, payload, 8 + header_bytes, obj["sources"])
                if payload.tell() != size:
                    raise ValueError("Native weight pack extent mismatch")
            if "lm_head.weight" in tensors:
                # This exact specialization has tied heads. Reject a checkpoint
                # whose redundant head disagrees, rather than selecting silently.
                head = tensors["lm_head.weight"]
                source.seek(8 + header_bytes + head["data_offsets"][0])
                with partial.open("rb") as packed:
                    packed.seek(objects["model.embed_tokens.weight"]["offset"])
                    remaining = 2 * 151936 * 1024
                    while remaining:
                        count = min(1 << 20, remaining)
                        data = source.read(count)
                        if len(data) != count or data != packed.read(count):
                            raise ValueError(
                                "Tied embedding/head bytes differ or are truncated"
                            )
                        remaining -= count
            if configuration.read_bytes() != config_bytes:
                raise ValueError("Native configuration changed during packing")
            manifest = dict(
                format="modelos-native-weights-v1",
                producer_commit=producer_commit(),
                configuration=config,
                checkpoint=dict(
                    path=str(checkpoint.resolve()),
                    bytes=checkpoint.stat().st_size,
                ),
                payload=dict(file="weights.bin", bytes=size),
                objects=objects,
                boundary="named immutable BF16 input objects; no GPU VA, KV allocation or captured graph",
            )
            partial.replace(output / "weights.bin")
            (output / "weights.json.next").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            (output / "weights.json.next").replace(output / "weights.json")
            return manifest
        except BaseException:
            partial.unlink(missing_ok=True)
            # Once renamed, only a successfully published manifest admits it.
            (output / "weights.bin").unlink(missing_ok=True)
            (output / "weights.json.next").unlink(missing_ok=True)
            raise
