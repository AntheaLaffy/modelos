"""Actual production forward factories versus ordinary Torch BF16 linears.

This is a component diagnostic inside the existing stock CUDA oracle guest.
It creates no VM, baseline, inference graph or serving launch templates.
"""

import argparse
import ctypes as c
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
# The stock guest executes this file directly from its init directory, rather
# than importing it with `python -m` from the checkout. Resolve sibling modules
# only through this job's frozen source root.
sys.path.insert(0, str(ROOT))
ROLES = (
    "embedding",
    "rms_norm",
    "gemm",
    "qk_norm",
    "rope",
    "kv_store",
    "attention1",
    "attention2",
    "add_rms_norm",
    "silu",
    "splitk",
    "metadata",
    "argmax",
    "cast",
    "prefill_attention",
    "prefill_qkv_gemm",
    "prefill_output_gemm",
    "prefill_gate_up_gemm",
    "prefill_down_gemm",
    "gemv",
    "gemm_w32_k128",
    "gemm_w32_k64",
    "gemm_w16_stage1",
    "gemm_t64_k32_s6",
    "gemm_t128x64_k64",
    "gemm_t128x64_k32",
    "gemm_t64x128_k64",
    "gemm_t128x256_k32",
    "lora_add_q",
    "lora_add_v",
    "gemm_t64x256_k32",
    "gemm_unsplit_output",
    "gemm_unsplit_down",
    "loss_partial",
    "loss_reduce",
    "loss_gradient",
    "gemm_unsplit_qkv",
    "gemm_unsplit_gate_up",
    "fi_ragged16",
    "fi_ragged64",
    "fi_ragged128",
    "fi_paged16",
    "fi_paged64",
    "fi_paged128",
    "fi_decode",
    "fi_reduce",
    "fi_merge",
)
LINEAR_ROLES = {2, *range(15, 28), 30, 31, 32, 36, 37}
REDUCTION_ROLES = {10}
STAGING_BYTES = 12*1024*1024 + 16*(1024+2048+3072+4096+6144)*2
ROWS = (1, 3, 4, 5, 16, 32, 64, 65, 128, 129, 325, 387, 513, 1024, 2048, 4096, 8192)
LINEARS = (
    ("qkv", 4096, 1024),
    ("output", 1024, 2048),
    ("gate_up", 6144, 1024),
    ("down", 1024, 3072),
    ("head", 151936, 1024),
)




def sources():
    base = ROOT / "serve/gpu-native"
    paths = [
        base / "Cargo.toml",
        base / "Cargo.lock",
        base / "examples/forward-fixture.rs",
        base / "linear_check.py",
        base / "splitk.py",
        base / "qkv_fusion.py",
        base / "qkv_fusion.cu",
        base / "model_check.py",
        base / "flashinfer_check.py",
        ROOT / "serve/image/native_numerics.py",
        *sorted((base / "src").glob("*.rs")),
    ]
    return {str(p.relative_to(ROOT)): str(p) for p in paths}


def control_maximum(command):
    from serve.image.native_numerics import from_command
    return from_command(command)["max_kv_splits"]


def prepare(
    output,
    programs,
    model=None,
    reference=None,
    native=None,
    attention="source",
    batch=1,
    attention_config=None,
):
    if (
        batch not in (1, 64)
        or batch != 1
        and (model is None or attention not in ("source", "triton-control"))
    ):
        raise ValueError("Invalid diagnostic batch/mode")
    control_command = (
        Path(attention_config).read_text()
        if attention == "triton-control" and attention_config is not None
        else None
    )
    if attention == "triton-control":
        control_maximum(control_command)
    output, programs = Path(output), Path(programs)
    output.mkdir(exist_ok=False)
    pins = sources()
    cache = output / "cargo"
    try:
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--release",
                "--manifest-path",
                str(ROOT / "serve/gpu-native/Cargo.toml"),
                "--example",
                "forward-fixture",
            ],
            env=dict(os.environ, CARGO_TARGET_DIR=str(cache)),
            check=True,
        )
        shutil.copyfile(cache / "release/examples/libforward_fixture.so", output / "forward.so")
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    if sources() != pins:
        raise ValueError("Source forward changed during fixture build")
    meta = json.loads((programs / "programs.json").read_text())
    payload = programs / meta["payload"]["file"]
    os.link(payload, output / "programs.bin")
    (output / "programs.json").write_bytes((programs / "programs.json").read_bytes())
    files = ["forward.so", "programs.json", "programs.bin"]
    if model is not None:
        model = Path(model)
        info = json.loads((model / "image.json").read_text())
        blob = model / info["payload"]["file"]
        if (
            blob.parent != model or blob.stat().st_size != info['payload']['bytes']
        ):
            raise ValueError("Changed semantic model input")
        os.link(blob, output / "model.bin")
        (output / "model.json").write_bytes((model / "image.json").read_bytes())
        (output / "reference.json").write_bytes(Path(reference).read_bytes())
        files += ["model.bin", "model.json", "reference.json"]
        if native is not None:
            (output / "native-output.json").write_bytes(Path(native).read_bytes())
            files.append("native-output.json")
    result = dict(format='modelos-source-linear-check-v1', sources=pins, files={name: str(output / name) for name in files}, boundary='host compilation of production forward; no CUDA execution or model pass', attention=attention, model_batch=batch)
    if control_command is not None:
        result["control_command"] = control_command
    (output / "check.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def admit(config):
    manifest = Path(config["manifest"])
    meta = json.loads(manifest.read_text())
    meta["sources"] = list(meta.get("sources", ()))
    meta["files"] = list(meta.get("files", ()))
    if (
        meta.get("format") != "modelos-source-linear-check-v1"
                or meta.get("attention", "source") not in ("source", "flashinfer", "triton-control")
        or type(meta.get("model_batch", 1)) is not int
        or meta.get("model_batch", 1) not in (1, 64)
        or meta.get("model_batch", 1) != 1
        and meta.get("attention") not in ("source", "triton-control")
        or set(meta.get("files", {}))
        not in (
            {"forward.so", "programs.json", "programs.bin"},
            {
                "forward.so",
                "programs.json",
                "programs.bin",
                "model.bin",
                "model.json",
                "reference.json",
            },
            {
                "forward.so",
                "programs.json",
                "programs.bin",
                "model.bin",
                "model.json",
                "reference.json",
                "native-output.json",
            },
        )
    ):
        raise ValueError("Different production forward source")
    if meta.get("attention") == "triton-control":
        command = meta.get("control_command")
        control_maximum(command)
    for name in meta["files"]:
        path = manifest.parent / name
        if path.parent != manifest.parent or not path.is_file() or path.is_symlink():
            raise ValueError("Missing linear-check input: " + name)
    return manifest.parent, meta


def freeze(config, storage):
    directory, meta = admit(config)
    target = Path(storage) / "linear-check"
    target.mkdir()
    for name in meta["files"]:
        os.link(directory / name, target / name)
    (target / "check.json").write_text(json.dumps(meta, indent=2) + "\n")
    result = dict(manifest=str(target / 'check.json'))
    admit(result)
    return result


class Layer(c.Structure):
    _fields_ = [
        (name, c.c_uint64)
        for name in (
            "input_norm",
            "qkv_weight",
            "q_norm",
            "k_norm",
            "k",
            "v",
            "output_weight",
            "post_norm",
            "gate_up_weight",
            "down_weight",
        )
    ]


class Forward(c.Structure):
    _fields_ = (
        [
            (name, c.c_uint32)
            for name in (
                "rows",
                "outputs",
                "down_splits",
                "device_cores",
                "max_sequences",
                "metadata_shared",
                "epsilon_bits",
                "attention_maximum",
                "phase",
                "max_extend",
            )
        ]
        + [("kv_slots", c.c_uint64)]
        + [
            (name, c.c_uint64)
            for name in (
                "ids",
                "positions",
                "slots",
                "lengths",
                "indptr",
                "indices",
                "splits",
                "uneven",
                "residual",
                "hidden",
                "qkv",
                "attention",
                "gate_up",
                "activation",
                "mid",
                "lse",
                "partial",
                "selected",
                "logits",
                "tokens",
                "embedding",
                "rope",
                "final_norm",
                "head",
                "logits_f32",
                "counters",
                "counter_zero",
                "qo",
            )
        ]
        + [("layers", Layer * 28)]
    )


class Op(c.Structure):
    _fields_ = [
        ("kind", c.c_uint32),
        ("role", c.c_uint32),
        ("grid", c.c_uint32 * 3),
        ("block", c.c_uint32 * 3),
        ("shared", c.c_uint32),
        ("parameter_bytes", c.c_uint32),
        ("source", c.c_uint64),
        ("destination", c.c_uint64),
        ("copy_bytes", c.c_uint32),
        ("reserved", c.c_uint32),
        ("parameters", c.c_uint8 * 1064),
    ]


CALLBACK = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(Op))


def linear_ops(library, kind, m, x, weight, output, partial, counters, zero):
    """Select a linear's Ops from the real 28-layer source builder.

    Unselected Ops are never launched. All addresses are live owned CUDA
    objects; no captured arguments or implementation clone is used.
    """
    f = Forward()
    for name, t in Forward._fields_:
        if t is c.c_uint64:
            setattr(f, name, zero)
    f.rows = m
    f.outputs = m if kind == 4 else (m + 1023) // 1024
    f.phase = int(f.rows == f.outputs)
    f.max_extend = m
    f.down_splits = 8
    f.device_cores = 170
    f.max_sequences = 8192
    f.metadata_shared = 16
    f.epsilon_bits = 0x358637BD
    f.kv_slots = 32769
    f.attention_maximum = 2
    f.partial = partial
    f.counters = counters
    f.counter_zero = zero
    f.hidden = partial
    f.selected = zero
    # The full production builder validates even unselected linears. Give its
    # unsplit output/down operands real disjoint extents rather than aliasing
    # the tiny zero placeholder; none of those unselected Ops is executed.
    if m in (4,16):
        staging_weight = zero
        f.hidden = staging_weight + 12*1024*1024
        f.attention = f.hidden + m*1024*2
        f.activation = f.attention + m*2048*2
        f.qkv = f.activation + m*3072*2
        f.gate_up = f.qkv + m*4096*2
    for layer in f.layers:
        for name, _ in Layer._fields_:
            setattr(layer, name, weight)
        if m in (4,16):
            layer.qkv = weight if kind == 0 else staging_weight
            layer.gate_up = weight if kind == 2 else staging_weight
            layer.output = weight if kind == 1 else staging_weight
            layer.down = weight if kind == 3 else staging_weight
    if kind == 0:
        f.hidden = x
        f.qkv = output
    elif kind == 1:
        f.attention = x
        f.hidden = output
    elif kind == 2:
        f.hidden = x
        f.gate_up = output
    elif kind == 3:
        f.activation = x
        f.hidden = output
    else:
        f.selected = x
        f.logits = output
        f.head = weight
    target = 113 if kind == 4 else kind + 1
    records = []
    pending = []
    index = 0
    selected = False

    @CALLBACK
    def emit(_context, pointer):
        nonlocal index, selected, pending
        op = Op.from_buffer_copy(pointer.contents)
        if op.kind == 1:
            pending.append(op)
        elif op.role in LINEAR_ROLES:
            index += 1
            selected = index == target
            if selected:
                records.extend(pending)
                records.append(op)
            pending = []
        elif op.role in REDUCTION_ROLES and selected:
            records.append(op)
        else:
            pending = []
        return 0

    last = (c.c_uint32 * f.outputs)(*[(i + 1) * m // f.outputs - 1 for i in range(f.outputs)])
    build = library.modelos_fixture_forward
    build.argtypes = [c.POINTER(Forward), c.POINTER(c.c_uint32), c.c_size_t, c.c_void_p, CALLBACK]
    build.restype = c.c_int
    status = build(c.byref(f), last, f.outputs, None, emit)
    if status or index != 113 or not records:
        raise ValueError(f"Source linear staging failed: status={status},linears={index}")
    # Final row-selection copies aren't part of a linear; the actual input
    # already occupies f.selected in the isolated head check.
    return [op for op in records if not (
        op.kind == 1 and f.selected <= op.destination < f.selected + f.outputs * 2048
        and f.hidden <= op.source < f.hidden + f.rows * 2048
    )]


def load_cuda(directory, roles):
    meta = json.loads((directory / "programs.json").read_text())
    driver = c.CDLL("libcuda.so.1")

    def api(name, types, *args):
        fn = getattr(driver, name)
        fn.argtypes = types
        fn.restype = c.c_int
        code = fn(*args)
        if code:
            raise RuntimeError(f"{name}: CUDA status {code}")

    functions = {}
    modules = {}
    buffers = []
    for row in meta["programs"]:
        if row["role"] not in roles:
            continue
        key = (row["offset"], row["bytes"])
        if key not in modules:
            with (directory / "programs.bin").open("rb") as payload:
                payload.seek(key[0])
                blob = payload.read(key[1])
            if len(blob) != key[1]:
                raise ValueError("Truncated production module")
            buffer = c.create_string_buffer(blob)
            module = c.c_void_p()
            api("cuModuleLoadData", [c.POINTER(c.c_void_p), c.c_void_p], c.byref(module), buffer)
            buffers.append(buffer)
            modules[key] = module
        function = c.c_void_p()
        api(
            "cuModuleGetFunction",
            [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p],
            c.byref(function),
            modules[key],
            row["entry"].encode(),
        )
        ranges = []
        for i in range(256):
            at, n = c.c_size_t(), c.c_size_t()
            fn = driver.cuFuncGetParamInfo
            fn.argtypes = [c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]
            fn.restype = c.c_int
            code = fn(function, i, c.byref(at), c.byref(n))
            if code == 1 and ranges:
                break
            if code or not n.value:
                raise ValueError(f"CUDA parameter layout: {code}")
            ranges.append((at.value, n.value))
        functions[row["role"]] = (function, ranges)
    return api, functions, (modules, buffers)


def launch_cuda(api, functions, op, *, stream=None, synchronize=True, configure=True):
    if op.kind == 2:
        if not 0 < op.copy_bytes <= len(op.parameters):
            raise ValueError("Invalid source metadata write")
        api(
            "cuMemcpyHtoD_v2",
            [c.c_uint64, c.c_void_p, c.c_size_t],
            op.destination,
            c.cast(op.parameters, c.c_void_p),
            op.copy_bytes,
        )
        return
    if op.kind == 1:
        api(
            "cuMemcpyDtoD_v2",
            [c.c_uint64, c.c_uint64, c.c_size_t],
            op.destination,
            op.source,
            op.copy_bytes,
        )
        return
    function, ranges = functions[ROLES[op.role]]
    if max(a + b for a, b in ranges) != op.parameter_bytes:
        raise ValueError("Source ABI extent differs")
    if op.shared and configure:
        api("cuFuncSetAttribute", [c.c_void_p, c.c_int, c.c_int], function, 8, op.shared)
    packed = bytes(op.parameters)
    args = [c.create_string_buffer(packed[a : a + b]) for a, b in ranges]
    argv = (c.c_void_p * len(args))(*[c.cast(a, c.c_void_p) for a in args])
    api(
        "cuLaunchKernel",
        [
            c.c_void_p,
            *([c.c_uint] * 7),
            c.c_void_p,
            c.POINTER(c.c_void_p),
            c.POINTER(c.c_void_p),
        ],
        function,
        *op.grid,
        *op.block,
        op.shared,
        stream,
        argv,
        None,
    )
    if synchronize:
        api("cuCtxSynchronize", [])


class Matrix(c.Structure):
    _fields_ = [(name, c.c_uint32) for name in ("rows", "columns", "inner", "splits")] + [
        (name, c.c_uint64) for name in ("input", "weight", "source", "output")]


def matrix_candidates(directory, library, api, functions, output):
    """Compare actual existing factories, without a serving policy switch.

    Rotate28 distinct layer weights (one vocabulary weight) to exceed L2.
    CUDA graphs remove host launch gaps only for this isolated device check.
    Every candidate compares all elements with its original Torch call. Finite
    candidates are timed even when intermediate rounding differs; the later
    full-model token/text gate decides serving admissibility. These component
    comparisons are not model-token gates or native-OS latency measurements.
    """
    import statistics
    import torch
    import torch.nn.functional as functional

    build = library.modelos_fixture_matrix
    build.argtypes = [c.POINTER(Matrix), c.c_uint32, c.c_void_p, CALLBACK]
    build.restype = c.c_int
    results = []
    for m in (4, 16):
        for kind, (name, n, k) in enumerate(LINEARS):
            count = 1 if kind == 4 else 28
            weights = torch.randn((count, n, k), device="cuda", dtype=torch.bfloat16)
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            expected = [functional.linear(x, w) for w in weights]
            actual = torch.empty_like(expected[0])
            partial = torch.empty((16 * m * n,), device="cuda", dtype=torch.bfloat16)
            counters = torch.zeros((1024,), device="cuda", dtype=torch.int32)
            zero = torch.zeros((STAGING_BYTES,), device="cuda", dtype=torch.uint8)
            candidates = [(None,None)] + [
                (role, splits) for role in (2,20,21,23,16,18,24)
                for splits in ((1,) if kind == 4 else (1,4,8,16) if kind == 3 else (1,4,8))]
            if kind == 4:
                candidates.append((22,1))
            for role, splits in candidates:
                all_ops = []
                mismatches = 0
                finite = True
                for i, w in enumerate(weights):
                    ops = []

                    @CALLBACK
                    def emit(_context, pointer):
                        ops.append(Op.from_buffer_copy(pointer.contents))
                        return 0

                    if role is None:
                        ops = linear_ops(library,kind,m,x.data_ptr(),w.data_ptr(),
                                         actual.data_ptr(),partial.data_ptr(),
                                         counters.data_ptr(),zero.data_ptr())
                    else:
                        matrix = Matrix(m,n,k,splits,x.data_ptr(),w.data_ptr(),actual.data_ptr(),
                                        partial.data_ptr() if splits > 1 else actual.data_ptr())
                        status = build(c.byref(matrix),role,None,emit)
                        if status or not ops:
                            raise ValueError(f"Matrix alternative rejected: {role},{splits},{status}")
                    for op in ops:
                        launch_cuda(api,functions,op)
                    mismatches += int((actual.view(torch.int16) != expected[i].view(torch.int16)).sum().item())
                    finite = finite and bool(torch.isfinite(actual).all().item())
                    all_ops.extend(ops)
                item = dict(kind=name, shape=[m,n,k], role="canonical_forward" if role is None else ROLES[role], splits=splits,
                            actual_roles=[ROLES[op.role] for op in ops if op.kind == 0],
                            weight_rotations=count, elements=count*m*n, mismatches=mismatches,
                            exact_bf16=mismatches == 0, finite=finite, device_ms_median=None,
                            device_ms_min=None, device_ms_max=None)
                if finite:
                    stream = torch.cuda.Stream()
                    graph = torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        for op in all_ops:
                            launch_cuda(api,functions,op,stream=stream.cuda_stream,
                                        synchronize=False,configure=False)
                    graph.replay()
                    graph.replay()
                    torch.cuda.synchronize()
                    times = []
                    for _ in range(5):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        times.append(start.elapsed_time(end) / count)
                    item.update(device_ms_median=statistics.median(times),
                                device_ms_min=min(times),device_ms_max=max(times),
                                device_ms_samples=times)
                    del graph, stream
                results.append(item)
                print("SOURCE_MATRIX_CANDIDATE",json.dumps(item),flush=True)
                (output / "matrix-candidates-progress.json").write_text(json.dumps(results,indent=2)+"\n")
            del weights, x, expected, actual, partial, counters, zero
    result = dict(pass_=True,cases=results,
                  boundary="Existing Rust matrix factories through stock CUDA; BF16 element comparison before five finite-candidate graph-device samples; intermediate rounding differences retained for later full-model token/text gates;28 distinct layer weights or one vocabulary weight exceed L2; no full-model/token/native-OS gate or serving speedup claim")
    (output / "matrix-candidates.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def unsplit_candidates(directory, library, api, functions, output):
    """Test remaining fixed-N/K QKV, gate/up and head; no serving change."""
    import importlib
    import statistics
    import torch
    import torch.nn.functional as functional
    import triton

    kernels = importlib.import_module("serve.gpu-native.splitk")
    layout = importlib.import_module("serve.gpu-native.matmul_inventory").driver_layout
    driver = c.CDLL("libcuda.so.1")
    binaries = output / "unsplit-programs"
    binaries.mkdir()
    results = []

    def export(compiled, name):
        path = binaries / (name + ".cubin")
        binary = compiled.asm["cubin"]
        path.write_bytes(binary)
        params, registers, shared, handle_api = layout(driver, compiled.function)
        return dict(file=str(path), entry=compiled.name, bytes=len(binary),
                    parameters=params, registers=registers, static_shared=shared,
                    dynamic_shared=compiled.metadata.shared,
                    num_warps=compiled.metadata.num_warps, handle_api=handle_api)

    def measure(body, count):
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            body(stream)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / count)
        del graph, stream
        return dict(device_ms_median=statistics.median(samples),
                    device_ms_min=min(samples),device_ms_max=max(samples),
                    device_ms_samples=samples)

    for m in (4,16):
        for kind, name, n, k in ((0,"qkv",4096,1024),(2,"gate_up",6144,1024),(4,"head",151936,1024)):
            count = 1 if kind == 4 else 28
            weights = torch.randn((count,n,k),device="cuda",dtype=torch.bfloat16)
            x = torch.randn((m,k),device="cuda",dtype=torch.bfloat16)
            expected = [functional.linear(x,w) for w in weights]
            actual = torch.empty_like(expected[0])
            baseline_workspace = torch.empty((16*m*n,),device="cuda",dtype=torch.bfloat16)
            counters = torch.zeros((1024,),device="cuda",dtype=torch.int32)
            zero = torch.zeros((STAGING_BYTES,),device="cuda",dtype=torch.uint8)
            baseline = []
            for w in weights:
                baseline.extend(linear_ops(library,kind,m,x.data_ptr(),w.data_ptr(),
                                           actual.data_ptr(),baseline_workspace.data_ptr(),
                                           counters.data_ptr(),zero.data_ptr()))
            # Configure attributes and validate the ordinary production ABI
            # before recording its graph; host gaps are excluded from timing.
            for op in baseline:
                launch_cuda(api,functions,op)

            def ordinary(stream):
                for op in baseline:
                    launch_cuda(api,functions,op,stream=stream.cuda_stream,
                                synchronize=False,configure=False)

            reference_time = measure(ordinary,count)
            for bn in (32,64,128):
                for bk in (64,128):
                    for stages in (2,3):
                        mismatches = 0
                        finite = True
                        maximum = 0.0
                        for i,w in enumerate(weights):
                            kernel = kernels.unsplit[(triton.cdiv(n,bn),)](
                                x,w,actual,m,n,k,bn,bk,num_warps=4,num_stages=stages)
                            torch.cuda.synchronize()
                            mismatches += int((actual.view(torch.int16)!=expected[i].view(torch.int16)).sum().item())
                            finite = finite and bool(torch.isfinite(actual).all().item())
                            maximum = max(maximum,float((actual.float()-expected[i].float()).abs().max().item()))
                        item = dict(kind=name,shape=[m,n,k],parts=1,tile_columns=bn,
                                    tile_inner=bk,stages=stages,static_dimensions=["N","K"],accumulator_dtype="float32",
                                    weight_rotations=count,elements=count*m*n,
                                    mismatches=mismatches,finite=finite,exact_bf16=mismatches==0,
                                    max_absolute_difference=maximum,canonical_device=reference_time,
                                    device_ms_median=None,device_ms_min=None,device_ms_max=None)
                        tag = f"B{m}-{name}-N{bn}-K{bk}-S{stages}"
                        item["programs"] = [export(kernel,tag)]
                        if finite:
                            def sequential(_stream):
                                for w in weights:
                                    kernels.unsplit[(triton.cdiv(n,bn),)](
                                        x,w,actual,m,n,k,bn,bk,num_warps=4,num_stages=stages)
                            item.update(measure(sequential,count))
                        results.append(item)
                        print("SOURCE_UNSPLIT_MATRIX",json.dumps(item),flush=True)
                        (output / "unsplit-progress.json").write_text(json.dumps(results,indent=2)+"\n")
            del weights,x,expected,actual,baseline_workspace,counters,zero
    result = dict(pass_=all(v["finite"] for v in results),cases=results,
                  boundary="Source-compiled unsplit FP32 accumulation kernels on random BF16 inputs through stock CUDA;28 rotating layer weights or one vocabulary weight, five graph device samples; intermediate mismatches retained. No native-OS serving recipe or full-model token/text qualification.")
    (output / "unsplit-candidates.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def run(config, output):
    import torch
    import torch.nn.functional as functional

    directory, tool = admit(config)
    if (directory / "model.bin").exists():
        import importlib

        result = importlib.import_module("serve.gpu-native.model_check").run(
            directory,
            output,
            attention=tool.get("attention", "source"),
            batch=tool.get("model_batch", 1),
            maximum=control_maximum(tool["control_command"])
            if tool.get("attention") == "triton-control"
            else None,
        )
        admit(config)
        return result
    output = Path(output)
    output.mkdir(exist_ok=False)
    torch.manual_seed(41)
    torch.cuda.init()
    torch.cuda.set_device(0)
    anchor = torch.empty((1,), device="cuda")
    torch.cuda.synchronize()
    library = c.CDLL(str(directory / "forward.so"))
    api, functions, keep = load_cuda(directory, {ROLES[i] for i in LINEAR_ROLES | REDUCTION_ROLES} | {"qk_norm","rope","kv_store"})
    results = []
    for kind, (name, n, k) in enumerate(LINEARS):
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        for m in (1, 3, 4, 5, 16, 32, 64) if kind == 4 else ROWS:
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            expected = functional.linear(x, weight)
            actual = torch.empty_like(expected)
            partial = torch.empty((16 * m * n,), device="cuda", dtype=torch.bfloat16)
            counters = torch.zeros((1024,), device="cuda", dtype=torch.int32)
            zero = torch.zeros((STAGING_BYTES,), device="cuda", dtype=torch.uint8)
            torch.cuda.synchronize()
            ops = linear_ops(
                library,
                kind,
                m,
                x.data_ptr(),
                weight.data_ptr(),
                actual.data_ptr(),
                partial.data_ptr(),
                counters.data_ptr(),
                zero.data_ptr(),
            )
            for op in ops:
                (output / "current.json").write_text(
                    json.dumps(
                        dict(
                            kind=name,
                            shape=[m, n, k],
                            role="copy" if op.kind else ROLES[op.role],
                            grid=list(op.grid),
                            block=list(op.block),
                            shared=op.shared,
                        )
                    )
                    + "\n"
                )
                launch_cuda(api, functions, op)
            different = actual.view(torch.int16) != expected.view(torch.int16)
            mismatches = different.sum().item()
            item = dict(
                kind=name,
                shape=[m, n, k],
                elements=m * n,
                mismatches=mismatches,
                roles=[ROLES[op.role] for op in ops if op.kind == 0],
            )
            if mismatches:
                where = different.nonzero()[:8]
                item["first"] = [
                    dict(
                        index=[i, j],
                        actual=int(actual.view(torch.int16)[i, j]),
                        expected=int(expected.view(torch.int16)[i, j]),
                    )
                    for i, j in where.tolist()
                ]
                item["max_absolute_difference"] = (
                    (actual.float() - expected.float()).abs().max().item()
                )
            results.append(item)
            print("SOURCE_LINEAR", json.dumps(item), flush=True)
            (output / "progress.json").write_text(json.dumps(results, indent=2) + "\n")
            del x, expected, actual, partial, counters, zero
        del weight
    import importlib
    alternatives = importlib.import_module("serve.gpu-native.qkv_fusion").run(
        directory,library,api,functions,output)
    admit(config)
    del anchor, keep
    result = dict(
        pass_=len(results) == 4 * len(ROWS) + 7 and all(r["mismatches"] == 0 for r in results),
        qkv_fusion=alternatives,
        cases=results,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        boundary="production forward factories under stock CUDA vs ordinary Torch linear; no native OS/model pass",
    )
    (output / "done.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["pass_"]:
        raise AssertionError("Source linear arithmetic differs; all cases retained")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["prepare", "run"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--programs", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--batch", type=int, choices=[1, 64], default=1)
    parser.add_argument("--attention-config", type=Path)
    parser.add_argument(
        "--attention", choices=["source", "flashinfer", "triton-control"], default="source"
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(
            args.output,
            args.programs,
            args.model,
            args.reference,
            args.native,
            args.attention,
            args.batch,
            args.attention_config,
        )
    else:
        run(dict(manifest=str(args.manifest)), args.output)
