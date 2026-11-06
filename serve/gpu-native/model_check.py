"""Untimed full-forward diagnostic using the production Rust builder in CUDA.

The existing native oracle guest owns execution. Inputs are semantic weights,
original ELF programs and an independent reference; no recorded launch graph
or device address is consumed. This does not qualify execution by ModelOS.
"""

import ctypes as c
import hashlib
import importlib
import json
from pathlib import Path

binding = importlib.import_module("serve.gpu-native.linear_check")
ROWS = 8192
SLOTS = 16385
SEQUENCE = 1152


def align(n):
    return (n + 4095) & -4096


def choose_case(reference, batch=1):
    if batch not in (1, 64):
        raise ValueError("Unsupported diagnostic batch")
    records = reference.get("cases", []) if isinstance(reference, dict) else reference
    for case in records:
        if (case.get("batch"), case.get("input_length"), case.get("outputs")) != (batch, 128, 128):
            continue
        ids, expected = case["input_ids"], case["output_ids"]
        if batch == 1:
            ids = ids[0] if ids and isinstance(ids[0], list) else ids
            expected = expected[0] if expected and isinstance(expected[0], list) else expected
            matrices = ([ids], [expected])
        else:
            matrices = (ids, expected)
        if any(
            len(matrix) != batch
            or any(
                not isinstance(row, list)
                or len(row) != 128
                or any(type(t) is not int or not 0 <= t < 151936 for t in row)
                for row in matrix
            )
            for matrix in matrices
        ):
            raise ValueError("Incomplete diagnostic input/reference")
        return ids, expected
    raise ValueError(f"Missing retained B{batch} 128/128 reference")


def first_difference(observed, expected):
    if len(observed) != len(expected):
        raise ValueError("Reference batch differs")
    differences = [
        (i, b)
        for b, (actual, reference) in enumerate(zip(observed, expected))
        for i, (a, e) in enumerate(zip(actual, reference))
        if a != e
    ]
    return min(differences, default=(None, None))


def stage(library, forward, last):
    records = []

    @binding.CALLBACK
    def emit(_context, pointer):
        records.append(binding.Op.from_buffer_copy(pointer.contents))
        return 0

    builder = library.modelos_fixture_forward
    builder.argtypes = [
        c.POINTER(binding.Forward),
        c.POINTER(c.c_uint32),
        c.c_size_t,
        c.c_void_p,
        binding.CALLBACK,
    ]
    builder.restype = c.c_int
    rows = (c.c_uint32 * len(last))(*last)
    status = builder(c.byref(forward), rows, len(last), None, emit)
    if status:
        raise ValueError(f"Production forward staging failed: {status}")
    return records


def stage_control_attention(library, forward, layer, maximum):
    records = []

    @binding.CALLBACK
    def emit(_context, pointer):
        records.append(binding.Op.from_buffer_copy(pointer.contents))
        return 0

    builder = library.modelos_fixture_triton_attention
    builder.argtypes = [
        c.POINTER(binding.Forward),
        c.c_uint32,
        c.c_uint32,
        c.c_void_p,
        binding.CALLBACK,
    ]
    builder.restype = c.c_int
    status = builder(c.byref(forward), layer, maximum, None, emit)
    if status:
        raise ValueError(f"Original attention component staging failed: {status}")
    return records


def attention_layer(prefill, role, linears):
    if role not in ((14, 30) if prefill else (7, 35)):
        return None
    if not 1 <= linears <= 109 or linears % 4 != 1:
        raise ValueError("Attention is not at its production layer boundary")
    return linears // 4


def run(directory, output, attention="source", batch=1, maximum=None):
    import torch

    directory, output = Path(directory), Path(output)
    output.mkdir(exist_ok=False)
    manifest = json.loads((directory / "model.json").read_text())
    model = directory / "model.bin"
    if binding.digest(model) != manifest["payload"]["sha256"]:
        raise ValueError("Semantic model changed")
    prompt, expected = choose_case(json.loads((directory / "reference.json").read_text()), batch)
    prompts = [prompt] if batch == 1 else prompt
    references = [expected] if batch == 1 else expected
    if batch != 1 and attention not in ("source", "triton-control"):
        raise ValueError("B64 diagnostic requires unmodified production source attention")
    native_path = directory / "native-output.json"
    native = json.loads(native_path.read_text()) if native_path.exists() else None
    if native and (
        native.get("input_length") != 128
        or native.get("batch") != batch
        or native.get("expected_ids") != references
        or len(native.get("output_ids", [])) != batch
        or any(len(row) != 128 for row in native["output_ids"])
    ):
        raise ValueError("Native trajectory is not the same complete reference case")
    torch.cuda.init()
    torch.cuda.set_device(0)
    anchor = torch.empty((1,), device="cuda")
    torch.cuda.synchronize()
    api, functions, keep = binding.load_cuda(directory, set(binding.ROLES))
    original_attention = None
    if attention == "flashinfer":
        original_attention = importlib.import_module(
            "serve.gpu-native.flashinfer_check"
        ).Attention()
        (output / "attention-identity.json").write_text(
            json.dumps(original_attention.identity, indent=2) + "\n"
        )
    library = c.CDLL(str(directory / "forward.so"))
    layout = manifest["layout"]
    # Preserve the actual owner's contiguous weight/rotary offsets. Transfer
    # bounded chunks rather than keeping another CPU copy of the checkpoint.
    weight_begin = layout["weights_offset"]
    weight_bytes = layout["rope_offset"] + layout["rope_bytes"] - weight_begin
    weights = torch.empty((align(weight_bytes),), device="cuda", dtype=torch.uint8)
    with model.open("rb") as stream:
        stream.seek(weight_begin)
        for offset in range(0, weight_bytes, 8 << 20):
            raw = bytearray(stream.read(min(8 << 20, weight_bytes - offset)))
            if not raw:
                raise ValueError("Truncated semantic weight input")
            weights[offset : offset + len(raw)].copy_(torch.frombuffer(raw, dtype=torch.uint8))
    named = {r["name"]: weights.data_ptr() + r["offset"] - weight_begin for r in layout["tensors"]}
    kv = torch.empty((28, 2, SLOTS, 1024), device="cuda", dtype=torch.bfloat16)
    scratch = torch.empty((512 << 20,), device="cuda", dtype=torch.uint8)
    metadata = torch.zeros((ROWS * (SEQUENCE * 8 + 128) + 65536,), device="cuda", dtype=torch.uint8)
    f = binding.Forward()
    f.kv_slots = SLOTS
    f.max_sequences = ROWS
    f.metadata_shared = 16
    f.device_cores = manifest["rotary_producer"]["device_cores"]
    f.flashinfer.decode_blocks_per_sm = 9
    f.flashinfer.merge_blocks_per_sm = 10
    f.down_splits = 8
    f.epsilon_bits = 0x358637BD
    for field, name in [
        ("embedding", "model.embed_tokens.weight"),
        ("head", "lm_head.weight"),
        ("rope", "rotary.cos_sin"),
        ("final_norm", "model.norm.weight"),
    ]:
        setattr(f, field, named[name])
    for i, layer in enumerate(f.layers):
        prefix = f"model.layers.{i}."
        for field, suffix in [
            ("input_norm", "input_layernorm.weight"),
            ("qkv_weight", "self_attn.qkv_proj.weight"),
            ("q_norm", "self_attn.q_norm.weight"),
            ("k_norm", "self_attn.k_norm.weight"),
            ("output_weight", "self_attn.o_proj.weight"),
            ("post_norm", "post_attention_layernorm.weight"),
            ("gate_up_weight", "mlp.gate_up_proj.weight"),
            ("down_weight", "mlp.down_proj.weight"),
        ]:
            setattr(layer, field, named[prefix + suffix])
        layer.k, layer.v = kv[i, 0].data_ptr(), kv[i, 1].data_ptr()
    cursor = 0
    scratch_offsets = {}
    for field, size in [
        ("residual", ROWS * 2048),
        ("hidden", ROWS * 2048),
        ("qkv", ROWS * 8192),
        ("attention", ROWS * 4096),
        ("gate_up", ROWS * 12288),
        ("activation", ROWS * 6144),
        ("mid", 64 * 16 * 8 * 128 * 4),
        ("lse", 64 * 16 * 8 * 4),
        ("partial", ROWS * 1024 * 8 * 2),
        ("selected", 64 * 2048),
        ("logits", 64 * 151936 * 2),
        ("logits_f32", 64 * 151936 * 4),
        ("counters", 4096),
        ("flashinfer.prefix_output", ROWS * 4096),
        ("flashinfer.new_lse", ROWS * 16 * 4),
        ("flashinfer.prefix_lse", ROWS * 16 * 4),
    ]:
        size = align(size)
        if cursor + size > scratch.numel():
            raise ValueError("Diagnostic scratch exceeds production arena")
        scratch_offsets[field] = cursor
        if field.startswith("flashinfer."):
            setattr(f.flashinfer, field.split(".")[1], scratch.data_ptr() + cursor)
        else:
            setattr(f, field, scratch.data_ptr() + cursor)
        cursor += size
    cursor = 0
    meta_views = {}
    for field, count, dtype, size in [
        ("ids", ROWS, torch.int64, 8),
        ("positions", ROWS, torch.int64, 8),
        ("slots", ROWS, torch.int64, 8),
        ("lengths", ROWS, torch.int32, 4),
        ("indptr", ROWS + 1, torch.int32, 4),
        ("indices", ROWS * SEQUENCE, torch.int64, 8),
        ("splits", ROWS, torch.int32, 4),
        ("uneven", 1024, torch.int32, 4),
        ("tokens", 64, torch.int64, 8),
        ("counter_zero", 1024, torch.int32, 4),
        ("qo", 65, torch.int64, 8),
        ("flashinfer.integer", 65536, torch.uint8, 1),
        ("flashinfer.prefix_integer", 65536, torch.uint8, 1),
        ("flashinfer.qo", 65, torch.int32, 4),
        ("flashinfer.indices", 64 * SEQUENCE, torch.int32, 4),
        ("flashinfer.last", 64, torch.int32, 4),
    ]:
        if cursor + count * size > metadata.numel():
            raise ValueError("Diagnostic metadata exceeds production arena")
        meta_views[field] = metadata[cursor : cursor + count * size].view(dtype)
        if field.startswith("flashinfer."):
            setattr(f.flashinfer, field.split(".")[1], metadata.data_ptr() + cursor)
        else:
            setattr(f, field, metadata.data_ptr() + cursor)
        cursor += align(count * size)

    def write(field, values):
        target = meta_views[field]
        target[: len(values)].copy_(torch.tensor(values, dtype=target.dtype))

    def raw(field, row, elements):
        offset = scratch_offsets[field] + row * elements * 2
        return scratch[offset : offset + elements * 2].cpu().numpy().tobytes()

    observed = [[] for _ in range(batch)]
    traces = []
    differences = []
    for step in range(128):
        prefill = step == 0
        position = 0 if prefill else 127 + step
        per_request = 128 if prefill else 1
        rows = per_request * batch
        f.rows, f.outputs, f.phase, f.max_extend = rows, batch, int(not prefill), per_request
        for request in range(batch):
            f.flashinfer.kv_lengths[request] = 0 if prefill else position + 1
        write(
            "ids", [t for row in prompts for t in row] if prefill else [row[-1] for row in observed]
        )
        write("positions", list(range(128)) * batch if prefill else [position] * batch)
        current_slots = [
            b * 256 + p + 1 for b in range(batch) for p in (range(128) if prefill else [position])
        ]
        write("slots", current_slots)
        write("lengths", list(range(1, 129)) * batch if prefill else [position + 1] * batch)
        write("qo", [i * per_request for i in range(batch + 1)])
        write(
            "indptr",
            [0] * (batch + 1) if prefill else [i * (position + 1) for i in range(batch + 1)],
        )
        if not prefill:
            indices = [b * 256 + p + 1 for b in range(batch) for p in range(position + 1)]
            write("indices", indices)
            write("flashinfer.indices", indices)
        meta_views["counter_zero"].zero_()
        torch.cuda.synchronize()
        if original_attention:
            original_attention.plan(prefill, position, rows)
            torch.cuda.synchronize()
        last = [(b + 1) * per_request - 1 for b in range(batch)]
        operations = stage(library, f, last)
        linear = 0
        for ordinal, op in enumerate(operations):
            label = ("write" if op.kind == 2 else "copy") if op.kind else binding.ROLES[op.role]
            (output / "current.json").write_text(
                json.dumps(
                    dict(
                        step=step,
                        ordinal=ordinal,
                        role=label,
                        grid=list(op.grid),
                        block=list(op.block),
                        shared=op.shared,
                    )
                )
                + "\n"
            )
            binding.launch_cuda(api, functions, op)
            if not op.kind and op.role in binding.LINEAR_ROLES:
                linear += 1
            layer = attention_layer(prefill, op.role, linear) if not op.kind else None
            if (original_attention or attention == "triton-control") and layer is not None:
                packed = (
                    scratch[scratch_offsets["qkv"] : scratch_offsets["qkv"] + rows * 8192]
                    .view(torch.bfloat16)
                    .view(rows, 4096)
                )
                actual = (
                    scratch[
                        scratch_offsets["attention"] : scratch_offsets["attention"] + rows * 4096
                    ]
                    .view(torch.bfloat16)
                    .view(rows, 2048)
                )
                target = actual
                if attention == "triton-control":
                    actual = target.clone()
                    for control_op in stage_control_attention(library, f, layer, maximum):
                        binding.launch_cuda(api, functions, control_op)
                    replacement = target.clone()
                else:
                    replacement = original_attention.run(packed, kv[layer])
                torch.cuda.synchronize()
                different = (actual.view(torch.int16) != replacement.view(torch.int16)).sum().item()
                differences.append(
                    dict(
                        step=step,
                        layer=layer,
                        elements=rows * 2048,
                        mismatches=different,
                        max_absolute_difference=(actual.float() - replacement.float())
                        .abs()
                        .max()
                        .item(),
                    )
                )
                if step < 19:
                    for name, value in [("source", actual), ("original", replacement)]:
                        (
                            output / f"step-{step:03}-layer-{layer:02}-attention-{name}.bin"
                        ).write_bytes(value[-1].view(torch.uint8).cpu().numpy().tobytes())
                target.copy_(replacement)
                torch.cuda.synchronize()
            # A parallel split-K linear is complete only after its reduction.
            is_down = (
                linear <= 112
                and linear % 4 == 0
                and (not op.kind and op.role in binding.LINEAR_ROLES | {10})
            )
            follows_reduction = (
                ordinal + 1 < len(operations)
                and operations[ordinal + 1].kind == 0
                and operations[ordinal + 1].role == 10
            )
            if step < 19 and is_down and not follows_reduction:
                layer = linear // 4 - 1
                data = b"".join(
                    raw("hidden", row, 1024)
                    + raw("residual", row, 1024)
                    + kv[layer, :, b * 256 + (128 if prefill else position + 1)]
                    .view(torch.uint8)
                    .cpu()
                    .numpy()
                    .tobytes()
                    for b, row in enumerate(last)
                )
                path = output / f"step-{step:03}-layer-{layer:02}.bin"
                path.write_bytes(data)
                traces.append(
                    dict(
                        step=step,
                        layer=layer,
                        file=path.name,
                        bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
        tokens = meta_views["tokens"][:batch].cpu().tolist()
        if any(not 0 <= t < 151936 for t in tokens):
            raise ValueError("Source CUDA forward returned invalid token")
        for row, token in zip(observed, tokens):
            row.append(token)
        mismatch, stream = first_difference(observed, references)
        (output / "progress.json").write_text(
            json.dumps(
                dict(
                    batch=batch,
                    output_ids=observed[0] if batch == 1 else observed,
                    first_mismatch=mismatch,
                    first_mismatch_stream=stream,
                )
            )
            + "\n"
        )
        if step < 19:
            (output / f"step-{step:03}-logits.bin").write_bytes(raw("logits", 0, batch * 151936))
    mismatch, stream = first_difference(observed, references)
    result = dict(
        pass_=observed == references,
        batch=batch,
        exact_streams=sum(a == e for a, e in zip(observed, references)),
        output_ids=observed[0] if batch == 1 else observed,
        expected_ids=expected,
        first_mismatch=mismatch,
        first_mismatch_stream=stream,
        same_as_native=(observed == native["output_ids"]) if native else None,
        attention_mode=attention,
        triton_maximum=maximum,
        attention_differences=differences,
        traces=traces,
        boundary=f"untimed source forward under stock CUDA; retained B{batch} 128/128 tokens only; no OS/text/performance qualification",
    )
    (output / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    del anchor, keep
    # The diagnostic preserves the complete failed trajectory for comparison.
    # Its mismatch cannot be promoted into a successful original-worker gate.
    if not result["pass_"]:
        raise AssertionError("Source CUDA whole forward differs; complete trajectory retained")
    return result
