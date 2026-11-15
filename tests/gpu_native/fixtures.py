#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare native-kernel inputs, or run their CUDA oracle inside a stock guest.

This helper never launches a VM, acquires the GPU lock, or captures launches.
The unified gpu suite owns guest setup, submission and native comparison.
"""

import argparse
import ctypes as C
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ENTRY = "_fwd_kernel_stage2"
PARAMETERS = [
    (0, 8),
    (8, 8),
    (16, 8),
    (24, 4),
    (32, 8),
    (40, 8),
    (48, 4),
    (52, 4),
    (56, 4),
    (60, 4),
    (64, 4),
    (72, 8),
    (80, 8),
]




def prepare(output, module, schedule, inventory, wmma_module=None):
    """Construct fresh tensors/arguments for an uncaptured production geometry."""
    rows = json.loads(schedule.read_text())["nodes"]
    row = next(x for x in rows if x["entry"] == ENTRY)
    if [(p["offset"], p["size"]) for p in row["parameters"]] != PARAMETERS:
        raise ValueError("Changed CUDA parameter ABI")
    batch, heads, splits, dim = 3, 16, 8, 128
    grid = [batch, heads, 1]
    witnessed = json.loads(inventory.read_text())["launches"]
    if any(x["name"] == ENTRY and x["grid"] == grid for x in witnessed):
        raise ValueError("Test geometry was already captured")
    output.mkdir(parents=True, exist_ok=False)
    (output / "kernel.cubin").write_bytes(module.read_bytes())
    buffers = {}

    def put(name, data, kind):
        path = output / (name + ".bin")
        path.write_bytes(data)
        buffers[name] = dict(file=path.name, bytes=len(data), kind=kind)

    n = batch * heads * splits * dim
    mid = [((i * 17 + i // dim * 3) % 97 - 48) / 32.0 for i in range(n)]
    logits = [((i * 7 + i // splits * 3) % 23 - 11) / 8.0 for i in range(batch * heads * splits)]
    put("mid", struct.pack("<" + "f" * len(mid), *mid), "input")
    put("logits", struct.pack("<" + "f" * len(logits), *logits), "input")
    # Mixed lengths and split counts exercise masking and dynamic split bounds.
    lengths, counts = [65, 137, 257], [1, 3, 8]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    put("indptr", struct.pack("<4i", *offsets), "input")
    put("splits", struct.pack("<3i", *counts), "input")
    guard = 128
    output_bytes = batch * heads * dim * 2
    put("output", bytes([0xA5]) * (guard + output_bytes + guard), "output")
    arguments = [
        dict(buffer="mid"),
        dict(buffer="logits"),
        dict(buffer="output", add=guard),
        dict(f32=1.0),
        dict(buffer="indptr"),
        dict(buffer="splits"),
        *[dict(i32=x) for x in [heads * splits * dim, splits * dim, dim, heads * dim, dim]],
        dict(u64=0),
        dict(u64=0),
    ]
    manifest = dict(format='modelos-native-kernel-fixture-v1', boundary='fresh test tensors; original Qwen production Triton stage-2 cubin', entry=ENTRY, cubin='kernel.cubin', captured_grid=row['grid'], grid=grid, block=row['block'], dynamic_shared=row['shared'], registers=row['registers'], lengths=lengths, split_counts=counts, output_payload=dict(offset=guard, bytes=output_bytes, guard=guard, guard_byte=165), parameters=[dict(offset=o, bytes=n) for o, n in PARAMETERS], arguments=arguments, buffers=buffers)
    if wmma_module is not None:
        manifest["wmma"] = prepare_wmma(output, wmma_module)
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


WMMA_ENTRY = "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8EEvNT_6ParamsE"


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)


def prepare_wmma(root, module):
    """B5 is fresh; integer-scaled inputs have an independent exact dot oracle."""
    rows, columns, inner = 5, 256, 1024
    x = [[(r * 7 + k * 3) % 17 - 8 for k in range(inner)] for r in range(rows)]
    w = [[(c * 5 + k * 11) % 19 - 9 for k in range(inner)] for c in range(columns)]
    data = {
        "input": b"".join(bf16(v / 16) for row in x for v in row),
        "weight": b"".join(bf16(v / 16) for row in w for v in row),
        "output": b"\xa5" * (128 + rows * columns * 2 + 128),
        "reference": b"".join(
            bf16(sum(a * b for a, b in zip(row, col)) / 256) for row in x for col in w
        ),
    }
    buffers = {}
    for name, blob in data.items():
        path = root / ("wmma-" + name + ".bin")
        path.write_bytes(blob)
        buffers[name] = dict(file=path.name, bytes=len(blob), kind='input' if name in ('input', 'weight') else name)
    (root / "wmma.cubin").write_bytes(module.read_bytes())
    return dict(entry=WMMA_ENTRY, cubin='wmma.cubin', shape=[rows, columns, inner], splits=1, grid=[8, 2, 1], block=[32, 1, 1], dynamic_shared=16896, buffers=buffers, output_payload=dict(offset=128, bytes=rows * columns * 2, guard=128, guard_byte=165))


def wmma_arguments(shape, pointers, *, splits=1):
    """Independent CUDA-side ABI construction, checked against exact CPU dots.

    The ModelOS side uses gemm.rs; no binary parameter template is shared.
    """
    m, n, k = shape
    p = bytearray(360)
    k_size = ((k + splits - 1) // splits + 63) & ~63
    tiled_k = (k + k_size - 1) // k_size
    for at, value in [
        (0, m),
        (4, n),
        (8, k),
        (12, (m + 15) // 16),
        (16, n // 16),
        (20, tiled_k),
        (24, 3),
        (28, int(splits > 1)),
        (32, splits),
        (36, k_size),
    ]:
        struct.pack_into("<I", p, at, value)
    struct.pack_into("<Q", p, 40, m*n if splits > 1 else 0)
    for base in (56, 88):
        struct.pack_into("<4q", p, base, k, 4 * k, 256 - 28 * k, 256)
    for base in (120, 184):
        struct.pack_into("<8q", p, base, *[v * n for v in (2, 16, -14, -14, 32, 0, 32, 32)])
    struct.pack_into("<f", p, 248, 1.0)
    struct.pack_into("<II", p, 256, 0x7FC00000, 0x7F80)
    struct.pack_into(
        "<4Q",
        p,
        280,
        pointers["input"],
        pointers["weight"],
        pointers["output"] + 128,
        pointers["output"] + 128,
    )
    return bytes(p)


def prepare_argmax(root, compiled):
    """Fresh B9 full-vocabulary rows with a scalar, independent CPU oracle."""
    import math
    import shutil

    manifest = validate(root)
    receipt = json.loads((compiled / "argmax.json").read_text())
    if (
        not receipt['pass_'] or receipt['entry'] != 'modelos_argmax_bf16'
    ):
        raise ValueError("Changed source argmax compilation")
    rows, columns = 9, 151936
    data, reference = bytearray(), bytearray()
    for r in range(rows):
        values = [((r * 71 + c * 19) % 0x7F00) | (0x8000 if c & 1 else 0) for c in range(columns)]
        if r == 0:
            values = [0xFF80] * columns
        if r == 1:
            values[-1] = 0x7F7F
        if r == 2:
            values[1] = values[257] = 0x7F7F
        if r == 3:
            values[3] = values[1024] = 0x7FC1
        if r == 4:
            values = [0x8000] * columns
            values[1] = 0
        if r == 5:
            values[385] = values[-1] = 0x7F80
        if r == 6:
            values[8193] = 0x7F81
            values[65537] = 0xFFC2
        if r == 8:
            values[-1] = 0x7F7F
        data.extend(struct.pack("<" + str(columns) + "H", *values))
        floats = (struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in values)
        best, index = next(floats), 0
        for i, value in enumerate(floats, 1):
            if math.isnan(best):
                break
            if math.isnan(value) or value > best:
                best, index = value, i
        reference.extend(struct.pack("<q", index))
    buffers = {}
    for name, data in {
        "input": data,
        "output": b"\xa5" * (128 + rows * 8 + 128),
        "reference": reference,
    }.items():
        path = root / ("argmax-" + name + ".bin")
        if path.exists():
            raise ValueError("Argmax fixture output already exists")
        path.write_bytes(data)
        buffers[name] = dict(file=path.name, bytes=len(data), kind=name)
    shutil.copyfile(compiled / "argmax.cubin", root / "argmax.cubin")
    shutil.copyfile((Path(__file__).resolve().parents[2] / "serve/gpu-native/argmax.ptx.S"), root / "argmax.ptx.S")
    manifest["argmax"] = dict(entry=receipt['entry'], cubin='argmax.cubin', shape=[rows, columns], grid=[rows, 1, 1], block=[256, 1, 1], dynamic_shared=0, buffers=buffers, output_payload=dict(offset=128, bytes=rows * 8, guard=128, guard_byte=165))
    temporary = root / "fixture.json.next"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "fixture.json")
    return validate(root)


def cuda_component(root, m, api, parameters, tag, *, compare_reference=None, inplace_buffer=None):
    pointers = {}
    module = None
    try:
        for name, b in m["buffers"].items():
            if b["kind"] not in ("input", "output"):
                continue
            pointer = C.c_uint64()
            api("cuMemAlloc_v2", [C.POINTER(C.c_uint64), C.c_size_t], C.byref(pointer), b["bytes"])
            pointers[name] = pointer.value
            content = C.create_string_buffer((root / b["file"]).read_bytes())
            api(
                "cuMemcpyHtoD_v2",
                [C.c_uint64, C.c_void_p, C.c_size_t],
                pointer,
                content,
                b["bytes"],
            )
        module = C.c_void_p()
        blob = C.create_string_buffer((root / m["cubin"]).read_bytes())
        api("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(module), blob)
        function = C.c_void_p()
        api(
            "cuModuleGetFunction",
            [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
            C.byref(function),
            module,
            m["entry"].encode(),
        )
        params = [C.create_string_buffer(p) for p in parameters(pointers)]
        argv = (C.c_void_p * len(params))(*[C.cast(p, C.c_void_p) for p in params])
        api(
            "cuLaunchKernel",
            [
                C.c_void_p,
                *([C.c_uint] * 7),
                C.c_void_p,
                C.POINTER(C.c_void_p),
                C.POINTER(C.c_void_p),
            ],
            function,
            *m["grid"],
            *m["block"],
            m["dynamic_shared"],
            None,
            argv,
            None,
        )
        api("cuCtxSynchronize", [])
        if inplace_buffer is not None:
            if m["buffers"][inplace_buffer]["bytes"] != m["buffers"]["output"]["bytes"]:
                raise ValueError("In-place output extent differs")
            for name, b in m["buffers"].items():
                if b["kind"] != "input" or name == inplace_buffer:
                    continue
                observed=C.create_string_buffer(b["bytes"])
                api("cuMemcpyDtoH_v2",[C.c_void_p,C.c_uint64,C.c_size_t],observed,pointers[name],len(observed))
                if observed.raw != (root/b["file"]).read_bytes():
                    raise AssertionError("CUDA in-place kernel changed readonly operand")
        out = C.create_string_buffer(m["buffers"]["output"]["bytes"])
        api(
            "cuMemcpyDtoH_v2",
            [C.c_void_p, C.c_uint64, C.c_size_t],
            out,
            pointers[inplace_buffer or "output"],
            len(out),
        )
        guard = m["output_payload"]
        lo, hi = guard["offset"], guard["offset"] + guard["bytes"]
        payload = out.raw[lo:hi]
        sentinel = bytes([guard["guard_byte"]])
        if out.raw[:lo] != sentinel * lo or out.raw[hi:] != sentinel * (len(out.raw) - hi):
            raise AssertionError("CUDA " + tag + " output guard changed")
        # Keep the actual device bytes even when the independent numeric gate
        # fails, so a failed component can be diagnosed without another launch.
        path = root / ("cuda-" + tag + "-output.bin")
        path.write_bytes(payload)
        reference = (root / m["buffers"]["reference"]["file"]).read_bytes()
        comparison = compare_reference(payload, reference) if compare_reference else None
        if compare_reference is None and payload != reference:
            raise AssertionError("CUDA " + tag + " differs from independent CPU reference")
        return dict(pass_=True, guards_exact=True, cpu_exact=compare_reference is None, reference_comparison=comparison, shape=m['shape'], output_bytes=len(payload))
    finally:
        if module is not None and module.value:
            api("cuModuleUnload", [C.c_void_p], module)
        for pointer in pointers.values():
            api("cuMemFree_v2", [C.c_uint64], pointer)


def validate(root):
    manifest = json.loads((root / "fixture.json").read_text())
    if manifest["format"] != "modelos-native-kernel-fixture-v1":
        raise ValueError("Unsupported fixture format")
    if manifest['entry'] != ENTRY:
        raise ValueError("Changed production kernel identity")
    if len(manifest["arguments"]) != len(PARAMETERS):
        raise ValueError("Wrong argument count")
    for name, b in manifest["buffers"].items():
        path = root / b["file"]
        if path.parent != root or path.stat().st_size != b['bytes']:
            raise ValueError("Changed fixture buffer: " + name)
    if "wmma" in manifest:
        w = manifest["wmma"]
        if (
            w['entry'] != WMMA_ENTRY or w['shape'] != [5, 256, 1024] or w['splits'] != 1
        ):
            raise ValueError("Changed WMMA fixture identity or geometry")
        for name, b in w["buffers"].items():
            path = root / b["file"]
            if (
                path.parent != root or path.stat().st_size != b['bytes']
            ):
                raise ValueError("Changed WMMA fixture buffer: " + name)
    if "argmax" in manifest:
        a = manifest["argmax"]
        if (
            a['entry'] != 'modelos_argmax_bf16' or a['shape'] != [9, 151936] or a['grid'] != [9, 1, 1] or (a['block'] != [256, 1, 1]) or (a['dynamic_shared'] != 0)
        ):
            raise ValueError("Changed source argmax identity or geometry")
        for name, b in a["buffers"].items():
            path = root / b["file"]
            if (
                path.parent != root or path.stat().st_size != b['bytes']
            ):
                raise ValueError("Changed argmax fixture buffer: " + name)
    if "training_lora_strided" in manifest:
        from tests.gpu_native.lora_strided import validate as validate_strided
        validate_strided(root,manifest)
    if "training_lora_base" in manifest:
        from tests.gpu_native.lora_base import validate as validate_base
        validate_base(root, manifest)
    if "training_lora_pointwise" in manifest:
        from tests.gpu_native.lora_pointwise import validate as validate_pointwise
        validate_pointwise(root, manifest)
    if "training_lora_forward" in manifest:
        from tests.gpu_native.lora_forward import validate as validate_forward
        validate_forward(root,manifest)
    if "training_optimizer" in manifest:
        from tests.gpu_native.optimizer import validate as validate_optimizer
        validate_optimizer(root, manifest)
    if "training_backward" in manifest:
        from kernels.capture.training.backward import validate as validate_backward
        validate_backward(root, manifest)
    return manifest


def cuda_oracle(root):
    """Execute only inside the accepted stock Linux guest, under the GPU suite."""
    m = validate(root)
    driver = C.CDLL("libcuda.so.1")

    def api(name, types, *args):
        fn = getattr(driver, name)
        fn.argtypes, fn.restype = types, C.c_int
        code = fn(*args)
        if code:
            raise RuntimeError(f"{name}: CUDA status {code}")

    api("cuInit", [C.c_uint], 0)
    device = C.c_int()
    api("cuDeviceGet", [C.POINTER(C.c_int), C.c_int], C.byref(device), 0)
    context = C.c_void_p()
    api("cuDevicePrimaryCtxRetain", [C.POINTER(C.c_void_p), C.c_int], C.byref(context), device)
    api("cuCtxSetCurrent", [C.c_void_p], context)
    pointers = {}
    try:
        for name, b in m["buffers"].items():
            pointer = C.c_uint64()
            api("cuMemAlloc_v2", [C.POINTER(C.c_uint64), C.c_size_t], C.byref(pointer), b["bytes"])
            pointers[name] = pointer.value
            content = C.create_string_buffer((root / b["file"]).read_bytes())
            api(
                "cuMemcpyHtoD_v2",
                [C.c_uint64, C.c_void_p, C.c_size_t],
                pointer,
                content,
                b["bytes"],
            )
        module = C.c_void_p()
        blob = C.create_string_buffer((root / m["cubin"]).read_bytes())
        api("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(module), blob)
        function = C.c_void_p()
        api(
            "cuModuleGetFunction",
            [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
            C.byref(function),
            module,
            ENTRY.encode(),
        )
        args = []
        for actual, layout in zip(m["arguments"], m["parameters"]):
            if "buffer" in actual:
                data = struct.pack("<Q", pointers[actual["buffer"]] + actual.get("add", 0))
            else:
                kind, value = next(iter(actual.items()))
                data = struct.pack({"f32": "<f", "i32": "<i", "u64": "<Q"}[kind], value)
            if len(data) != layout["bytes"]:
                raise ValueError("Argument width differs from CUDA metadata")
            args.append(C.create_string_buffer(data))
        argv = (C.c_void_p * len(args))(*[C.cast(x, C.c_void_p) for x in args])
        api(
            "cuLaunchKernel",
            [
                C.c_void_p,
                *([C.c_uint] * 7),
                C.c_void_p,
                C.POINTER(C.c_void_p),
                C.POINTER(C.c_void_p),
            ],
            function,
            *m["grid"],
            *m["block"],
            m["dynamic_shared"],
            None,
            argv,
            None,
        )
        api("cuCtxSynchronize", [])
        b = m["buffers"]["output"]
        output = C.create_string_buffer(b["bytes"])
        api(
            "cuMemcpyDtoH_v2",
            [C.c_void_p, C.c_uint64, C.c_size_t],
            output,
            pointers["output"],
            b["bytes"],
        )
        data = output.raw
        p = m["output_payload"]
        lo, hi = p["offset"], p["offset"] + p["bytes"]
        sentinel = bytes([p["guard_byte"]])
        if data[:lo] != sentinel * lo or data[hi:] != sentinel * (len(data) - hi):
            raise AssertionError("CUDA kernel overwrote an output guard")
        payload = data[lo:hi]
        if payload == sentinel * len(payload):
            raise AssertionError("CUDA kernel wrote no output")
        (root / "cuda-output.bin").write_bytes(payload)
        version = C.c_int()
        api("cuDriverGetVersion", [C.POINTER(C.c_int)], C.byref(version))
        result = dict(pass_=True, boundary='stock Linux CUDA oracle, same compiled kernel; not ModelOS', output_bytes=len(payload), guards_exact=True, grid=m['grid'], driver_version=version.value)
        if "wmma" in m:
            result["wmma"] = cuda_component(
                root,
                m["wmma"],
                api,
                lambda pointers: [wmma_arguments(m["wmma"]["shape"], pointers)],
                "wmma",
            )
        if "argmax" in m:
            a = m["argmax"]
            result["argmax"] = cuda_component(
                root,
                a,
                api,
                lambda pointers: [
                    struct.pack("<Q", pointers["input"]),
                    struct.pack("<Q", pointers["output"] + 128),
                    struct.pack("<I", a["shape"][0]),
                    struct.pack("<I", a["shape"][1]),
                ],
                "argmax",
            )
        if "training_backward" in m:
            import sys
            from kernels.capture.training import backward
            result["training_backward"] = backward.cuda(root, m, api, sys.modules[__name__])
        if "training_lora_forward" in m:
            from tests.gpu_native import lora_forward
            result["training_lora_forward"]=lora_forward.cuda(root,m,api,sys.modules[__name__])
        if "training_lora_strided" in m:
            from tests.gpu_native import lora_strided as lora_strided_native
            result["training_lora_strided"]=lora_strided_native.cuda(root,m,api,sys.modules[__name__])
        if "training_lora_base" in m:
            from tests.gpu_native import lora_base
            result["training_lora_base"]=lora_base.cuda(root,m,api,sys.modules[__name__])
        if "training_lora_pointwise" in m:
            from tests.gpu_native import lora_pointwise as lora_pointwise_native
            result["training_lora_pointwise"] = lora_pointwise_native.cuda(root,m,api,sys.modules[__name__])
        if "training_optimizer" in m:
            from tests.gpu_native import optimizer as optimizer_native
            result["training_optimizer"] = optimizer_native.cuda(root, m, api, sys.modules[__name__])
    finally:
        for pointer in pointers.values():
            api("cuMemFree_v2", [C.c_uint64], pointer)
        api("cuDevicePrimaryCtxRelease_v2", [C.c_int], device)
    receipt = root / "cuda-oracle.json.next"
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    receipt.replace(root / "cuda-oracle.json")
    return result


def emit_header(root, affine, output):
    """One build's immutable test inputs; no recorded launch/QMD enters this header."""
    m = validate(root)
    lines = ["/* Generated native-kernel input assets; no captured command stream. */"]

    def array(name, data):
        lines.append("static const u8 " + name + "[] __attribute__((aligned(8)))={")
        for at in range(0, len(data), 32):
            lines.append(",".join("0x%02x" % x for x in data[at : at + 32]) + ",")
        lines.append("};")
        return name

    open_data = affine.read_bytes()
    array("m6_affine_cubin", open_data)
    array("m6_attention_cubin", (root / m["cubin"]).read_bytes())
    inputs = [name for name, b in m["buffers"].items() if b["kind"] == "input"]
    for i, name in enumerate(inputs):
        array("m6_input_" + str(i), (root / m["buffers"][name]["file"]).read_bytes())
    lines.append("static const struct native_input m6_attention_inputs[]={")
    for i, name in enumerate(inputs):
        lines.append("{m6_input_%d,sizeof(m6_input_%d)}," % (i, i))
    lines.append("};")
    # Buffer indices refer to inputs followed by the fresh output object.
    lines.append("static const struct native_argument m6_attention_args[]={")
    for arg, layout in zip(m["arguments"], m["parameters"]):
        if "buffer" in arg:
            index = len(inputs) if arg["buffer"] == "output" else inputs.index(arg["buffer"])
            lines.append("{%d,%d,0,%d}," % (index, arg.get("add", 0), layout["bytes"]))
        else:
            kind, value = next(iter(arg.items()))
            raw = struct.pack({"f32": "<f", "i32": "<i", "u64": "<Q"}[kind], value)
            lines.append("{-1,0,%dULL,%d}," % (int.from_bytes(raw, "little"), len(raw)))
    lines.append("};")
    lines.append(
        "static const struct native_argument m6_affine_args[]={{0,128,0,8},{-1,0,1739,4},{-1,0,37,4},{-1,0,11,4}};"
    )
    if "wmma" in m:
        w = m["wmma"]
        array("m6_wmma_cubin", (root / w["cubin"]).read_bytes())
        for name in ("input", "weight"):
            array("m6_wmma_" + name, (root / w["buffers"][name]["file"]).read_bytes())
        lines.append(
            "static const struct native_input m6_wmma_inputs[]={"
            "{m6_wmma_input,sizeof(m6_wmma_input)},"
            "{m6_wmma_weight,sizeof(m6_wmma_weight)}};"
        )
        lines.append("static const u32 m6_wmma_shape[]={5,256,1024,1};")
    if "argmax" in m:
        a = m["argmax"]
        array("m6_argmax_cubin", (root / a["cubin"]).read_bytes())
        array("m6_argmax_input", (root / a["buffers"]["input"]["file"]).read_bytes())
        lines.append(
            "static const struct native_input m6_argmax_inputs[]={{m6_argmax_input,sizeof(m6_argmax_input)}};"
        )
        lines.append("static const u32 m6_argmax_shape[]={9,151936};")
    training_cases = []
    if "training_backward" in m:
        from kernels.capture.training.backward import emit_header as emit_backward
        training_cases = emit_backward(root, m, lines)
    from tests.gpu_native import optimizer as optimizer_native
    optimizer_cases = optimizer_native.emit_header(root, m, lines)
    from tests.gpu_native import lora_forward
    forward_cases=lora_forward.validate(root,m)
    if forward_cases:
        emit_backward(root,m,lines,cases=forward_cases,include_reduction=False)
    from tests.gpu_native import lora_pointwise as lora_pointwise_native
    pointwise_cases=lora_pointwise_native.emit_header(root,m,lines)
    from tests.gpu_native import lora_base
    base_cases=lora_base.emit_header(root,m,lines)
    from tests.gpu_native import lora_strided as lora_strided_native
    strided_cases=lora_strided_native.emit_header(root,m,lines)
    lines.append("#define M6_FIXTURE_RESULT_SLOTS " + str(5 + len(training_cases) + len(optimizer_cases) + len(forward_cases) + len(pointwise_cases) + len(base_cases) + len(strided_cases)))
    lines.append("#define M6_FIXTURE_MAX_OBJECTS " + str(max(7,6 + len(inputs))))
    lines.append("#define M6_FIXTURE_MAX_ARGS " + str(max(21 if training_cases else 4, len(m["arguments"]))))
    lines.append("static const struct native_case native_cases[]={")
    lines.append(
        '{m6_affine_cubin,sizeof(m6_affine_cubin),"native_affine",'
        + json.dumps(str(affine))
        + ",{19,1,1},{96,1,1},0,NULL,0,m6_affine_args,4,128,1739*4,0,NULL},"
    )
    p = m["output_payload"]
    lines.append(
        "{m6_attention_cubin,sizeof(m6_attention_cubin),"
        + json.dumps(m["entry"])
        + ","
        + json.dumps(str(root / m["cubin"]))
        + ",{"
        + ",".join(map(str, m["grid"]))
        + "},{"
        + ",".join(map(str, m["block"]))
        + "},"
        + str(m["dynamic_shared"])
        + ",m6_attention_inputs,"
        + str(len(inputs))
        + ",m6_attention_args,"
        + str(len(m["arguments"]))
        + ","
        + str(p["guard"])
        + ","
        + str(p["bytes"])
        + ",1,NULL},"
    )
    if "wmma" in m:
        w = m["wmma"]
        lines.append(
            "{m6_wmma_cubin,sizeof(m6_wmma_cubin),"
            + json.dumps(w["entry"])
            + ","
            + json.dumps(str(root / w["cubin"]))
            + ",{8,2,1},{32,1,1},16896,m6_wmma_inputs,2,NULL,1,128,2560,2,m6_wmma_shape},"
        )
    if "argmax" in m:
        a = m["argmax"]
        lines.append(
            "{m6_argmax_cubin,sizeof(m6_argmax_cubin),"
            + json.dumps(a["entry"])
            + ","
            + json.dumps(str(root / a["cubin"]))
            + ",{9,1,1},{256,1,1},0,m6_argmax_inputs,1,NULL,4,128,72,4,m6_argmax_shape},"
        )
    for case in training_cases + forward_cases + base_cases:
        slot = case["slot"]
        forward=case.get("lora_forward",False)
        reducing = case["reducing"] if forward else bool(case["prior_slot"])
        symbol = "m7_splitk_cubin" if reducing else "m6_wmma_cubin"
        lines.append("{" + symbol + ",sizeof(" + symbol + ")," + json.dumps(case["entry"]) + "," +
                     json.dumps(str(root / case["cubin"])) + ",{" + ",".join(map(str,case["grid"])) +
                     "},{" + ",".join(map(str,case["block"])) + "}," + str(case["dynamic_shared"]) +
                     ",m7_inputs_" + str(slot) + "," + str(1 if reducing else 2) + ",NULL," + str(21 if reducing else 1) + ",128," +
                     str(case["output_payload"]["bytes"]) + "," + str(10 if case.get("native_base") else (8 if reducing else 7) if forward else (5 if reducing else 2)) + ",m7_shape_" + str(slot) + "," + str(slot) + "," + str(case["prior_slot"]) + "},")
    lines.extend(optimizer_native.case_lines(root, optimizer_cases))
    lines.extend(optimizer_native.case_lines(root, pointwise_cases))
    lines.extend(lora_strided_native.case_lines(root,strided_cases))
    lines.append("};")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


def compile_metadata(directory, source, max_sequences):
    """Build the unmodified engine's metadata kernel; no CUDA driver or launch."""
    import importlib.util
    import sys

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if max_sequences <= 0 or max_sequences & (max_sequences - 1):
        raise ValueError("MAX_NUM_SEQ must be a positive power of two")
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "metadata.json"
    receipt.unlink(missing_ok=True)
    source = source.resolve()
    spec = importlib.util.spec_from_file_location("m6_engine_metadata", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    signature = dict(
        num_kv_splits_ptr="*i32",
        seq_lens_ptr="*i32",
        num_seq="i32",
        num_group="constexpr",
        num_head="i32",
        num_kv_head="i32",
        max_kv_splits="i32",
        device_core_count="i32",
        MAX_NUM_SEQ="constexpr",
        uneven_batch_ptr="*i32",
    )
    constants = dict(num_group=1, MAX_NUM_SEQ=max_sequences)
    compiled = triton.compile(
        ASTSource(module.get_num_kv_splits_triton, signature=signature, constexprs=constants),
        target=GPUTarget("cuda", 120, 32),
        options=dict(num_warps=4, num_stages=1),
    )
    binary = compiled.asm["cubin"]
    (directory / "metadata.cubin").write_bytes(binary)
    result = dict(pass_=True, boundary='offline engine-source compilation; no CUDA context, launch or capture', source=str(source), entry='get_num_kv_splits_triton', signature=signature, constants=constants, grid=[1, 1, 1], block=[128, 1, 1], dynamic_shared=compiled.metadata.shared, metadata=compiled.metadata._asdict(), triton=triton.__version__)
    receipt.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def extract_fault(directory, device=120):
    """ModelOS's __assertfail: NVIDIA's own, out of the stock root's libcuda.

    fault.cubin is the driver's device module that defines __assertfail (and
    vprintf); fault-asm.cubin the small one that defines the syscall table it
    calls. Extraction only, no compiler and no device code of ours."""
    from kernels.capture.image.nvidia_device import LIBCUDA, extract
    from tools.paths import paths

    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "fault.json"
    receipt.unlink(missing_ok=True)
    main, asm = extract(device)
    (directory / "fault.cubin").write_bytes(main)
    (directory / "fault-asm.cubin").write_bytes(asm)
    result = dict(pass_=True, boundary='offline extraction from libcuda; no GPU execution or recovery gate',
                  source=str(paths['stock_root'] / LIBCUDA), symbol='__assertfail',
                  asm_symbol='__cuda_syscall_asmFuncs', device=device)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def compile_argmax(directory, ptxas):
    """Compile the source-defined BF16 reduction without a device/context."""
    import subprocess
    import shutil

    source = (Path(__file__).resolve().parents[2] / "serve/gpu-native/argmax.ptx.S").resolve()
    compiler = Path(shutil.which("cc")).resolve(strict=True)
    ptxas = ptxas.resolve(strict=True)
    directory.mkdir(parents=True, exist_ok=True)
    receipt, expanded, binary = (
        directory / n for n in ("argmax.json", "argmax.ptx", "argmax.cubin")
    )
    receipt.unlink(missing_ok=True)
    binary.unlink(missing_ok=True)
    commands = [
        [str(compiler), "-E", "-P", "-x", "c", str(source), "-o", str(expanded)],
        [str(ptxas), "--gpu-name", "sm_120", str(expanded), "-o", str(binary)],
    ]
    try:
        for command in commands:
            subprocess.run(command, check=True)
        result = dict(pass_=True, diagnostic=True, boundary='offline source compilation; no GPU sampling/inference pass', source=str(source), entry='modelos_argmax_bf16', commands=commands)
        receipt.write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException:
        binary.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "cuda-oracle",
            "header",
            "compile-metadata",
            "extract-fault",
            "compile-argmax",
        ],
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--module", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--affine", type=Path)
    parser.add_argument("--wmma-module", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--max-sequences", type=int, default=64)
    parser.add_argument("--ptxas", type=Path)
    args = parser.parse_args()
    if args.action == "compile-argmax":
        if not args.ptxas:
            parser.error("compile-argmax requires an explicit --ptxas")
        print(json.dumps(compile_argmax(args.directory, args.ptxas)))
    elif args.action == "extract-fault":
        print(json.dumps(extract_fault(args.directory)))
    elif args.action == "compile-metadata":
        if not args.source:
            parser.error("compile-metadata requires the engine metadata.py --source")
        print(
            json.dumps(
                compile_metadata(args.directory, args.source, args.max_sequences), default=str
            )
        )
    elif args.action == "prepare":
        if not all([args.module, args.schedule, args.inventory]):
            parser.error("prepare requires --module, --schedule and --inventory")
        prepare(args.directory, args.module, args.schedule, args.inventory, args.wmma_module)
    elif args.action == "header":
        if not args.affine or not args.output:
            parser.error("header requires --affine and --output")
        emit_header(args.directory, args.affine, args.output)
    else:
        print(json.dumps(cuda_oracle(args.directory)))


if __name__ == "__main__":
    main()
