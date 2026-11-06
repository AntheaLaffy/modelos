#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare native-kernel inputs, or run their CUDA oracle inside a stock guest.

This helper never launches a VM, acquires the GPU lock, or captures launches.
The unified gpu suite owns guest setup, submission and native comparison.
"""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct

ENTRY = "_fwd_kernel_stage2"
MODULE_SHA256 = "49903a4167aed40a380ed9a4d06ff9472e5ce8389e96aa2c763283f5df49c84f"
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


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(output, module, schedule, inventory):
    """Construct fresh tensors/arguments for an uncaptured production geometry."""
    rows = json.loads(schedule.read_text())["nodes"]
    row = next(x for x in rows if x["entry"] == ENTRY)
    if digest(module) != MODULE_SHA256 or row["module"]["sha256"] != MODULE_SHA256:
        raise ValueError("Changed production cubin")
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
        buffers[name] = dict(file=path.name, bytes=len(data), sha256=digest(path), kind=kind)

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
    manifest = dict(
        format="modelos-native-kernel-fixture-v1",
        boundary="fresh test tensors; original Qwen production Triton stage-2 cubin",
        entry=ENTRY,
        cubin="kernel.cubin",
        cubin_sha256=MODULE_SHA256,
        source_schedule_sha256=digest(schedule),
        source_inventory_sha256=digest(inventory),
        captured_grid=row["grid"],
        grid=grid,
        block=row["block"],
        dynamic_shared=row["shared"],
        registers=row["registers"],
        lengths=lengths,
        split_counts=counts,
        output_payload=dict(offset=guard, bytes=output_bytes, guard=guard, guard_byte=0xA5),
        parameters=[dict(offset=o, bytes=n) for o, n in PARAMETERS],
        arguments=arguments,
        buffers=buffers,
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate(root):
    manifest = json.loads((root / "fixture.json").read_text())
    if manifest["format"] != "modelos-native-kernel-fixture-v1":
        raise ValueError("Unsupported fixture format")
    if manifest["entry"] != ENTRY or manifest["cubin_sha256"] != MODULE_SHA256:
        raise ValueError("Changed production kernel identity")
    if digest(root / manifest["cubin"]) != manifest["cubin_sha256"]:
        raise ValueError("Changed cubin bytes")
    if len(manifest["arguments"]) != len(PARAMETERS):
        raise ValueError("Wrong argument count")
    for name, b in manifest["buffers"].items():
        path = root / b["file"]
        if path.parent != root or path.stat().st_size != b["bytes"] or digest(path) != b["sha256"]:
            raise ValueError("Changed fixture buffer: " + name)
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
        result = dict(
            pass_=True,
            boundary="stock Linux CUDA oracle, same compiled kernel; not ModelOS",
            cubin_sha256=m["cubin_sha256"],
            fixture_sha256=digest(root / "fixture.json"),
            output_sha256=digest(root / "cuda-output.bin"),
            output_bytes=len(payload),
            guards_exact=True,
            grid=m["grid"],
            driver_version=version.value,
        )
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
    lines.append("#define M6_FIXTURE_MAX_OBJECTS " + str(6 + len(inputs)))
    lines.append("#define M6_FIXTURE_MAX_ARGS " + str(max(4, len(m["arguments"]))))
    lines.append("static const struct native_case native_cases[]={")
    lines.append(
        '{m6_affine_cubin,sizeof(m6_affine_cubin),"native_affine",'
        + json.dumps(hashlib.sha256(open_data).hexdigest())
        + ",{19,1,1},{96,1,1},0,NULL,0,m6_affine_args,4,128,1739*4,0},"
    )
    p = m["output_payload"]
    lines.append(
        "{m6_attention_cubin,sizeof(m6_attention_cubin),"
        + json.dumps(m["entry"])
        + ","
        + json.dumps(m["cubin_sha256"])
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
        + ",1},"
    )
    lines.append("};")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "cuda-oracle", "header"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--module", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--affine", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if not all([args.module, args.schedule, args.inventory]):
            parser.error("prepare requires --module, --schedule and --inventory")
        prepare(args.directory, args.module, args.schedule, args.inventory)
    elif args.action == "header":
        if not args.affine or not args.output:
            parser.error("header requires --affine and --output")
        emit_header(args.directory, args.affine, args.output)
    else:
        print(json.dumps(cuda_oracle(args.directory)))


if __name__ == "__main__":
    main()
