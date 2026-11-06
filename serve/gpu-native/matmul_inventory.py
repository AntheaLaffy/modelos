"""Bounded offline cuBLAS kernel/ABI inventory, inside the existing CUDA guest.

The tool records ordinary Torch BF16 linears at new row extents. It creates no
model state, whole-graph image, VM or baseline. Captured device addresses are
learning evidence and never enter the semantic ModelImage or serving factory.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ROWS = (1, 3, 5, 16, 64, 65, 128, 129, 325, 387, 513, 1024, 8192)
LINEARS = (("qkv", 4096, 1024), ("output", 1024, 2048),
           ("gate_up", 6144, 1024), ("down", 1024, 3072), ("head", 151936, 1024))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(output, cuda, cc="cc"):
    """Build only the committed CUPTI hook; no CUDA context or GPU claim."""
    output, cuda = Path(output), Path(cuda)
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "serve/kernels/capture.c"
    sources = {str(p.relative_to(ROOT)): digest(p)
               for p in (source, source.with_name("capture-elf.h"))}
    command = [cc, "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
               "-I" + str(cuda / "include"), str(source), "-L" + str(cuda / "lib"),
               "-Wl,-rpath," + str(cuda / "lib"), "-l:libcupti.so.13", "-lpthread",
               "-o", str(output / "capture.so")]
    subprocess.run(command, check=True)
    if any(digest(ROOT / p) != pin for p, pin in sources.items()):
        raise ValueError("CUPTI producer source changed during build")
    result = dict(format="modelos-matmul-capture-tool-v1", pass_=True, sources=sources,
                  library=dict(file="capture.so", sha256=digest(output / "capture.so")),
                  command=command, boundary="offline hook compilation; no CUDA context or launch")
    (output / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def admit(config):
    manifest = Path(config["manifest"])
    if digest(manifest) != config["sha256"]:
        raise ValueError("Matmul capture tool receipt changed")
    meta = json.loads(manifest.read_text())
    if (meta.get("format") != "modelos-matmul-capture-tool-v1" or meta.get("pass_") is not True
        or meta.get("library", {}).get("file") != "capture.so"
        or meta.get("sources") != {str(p.relative_to(ROOT)): digest(p) for p in
                                  (ROOT / "serve/kernels/capture.c", ROOT / "serve/kernels/capture-elf.h")}):
        raise ValueError("Matmul capture tool has different source")
    library = manifest.parent / "capture.so"
    if not library.is_file() or library.is_symlink() or digest(library) != meta["library"]["sha256"]:
        raise ValueError("Matmul capture library changed")
    return library, meta


def freeze(config, storage):
    library, _ = admit(config)
    target = storage / "matmul-capture"
    target.mkdir()
    os.link(library, target / "capture.so")
    (target / "capture.json").write_bytes(Path(config["manifest"]).read_bytes())
    result = dict(manifest=str(target / "capture.json"), sha256=config["sha256"])
    admit(result)
    return result


def driver_layout(driver, function, device=0):
    """CUDA13 launch APIs accept either CUfunction or CUkernel handles.

    Select the matching metadata API from its real result; never treat an
    invalid handle as the end of a valid compiler parameter list.
    """
    import ctypes as c
    params = None
    errors = []
    for prefix in ("cuFunc", "cuKernel"):
        query = getattr(driver, prefix + "GetParamInfo")
        query.argtypes = [c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)]
        query.restype = c.c_int
        offset, size = c.c_size_t(), c.c_size_t()
        status = query(function, 0, c.byref(offset), c.byref(size))
        if status != 0:
            errors.append((prefix, status))
            continue
        params = [offset.value, size.value]
        for ordinal in range(1, 257):
            offset, size = c.c_size_t(), c.c_size_t()
            status = query(function, ordinal, c.byref(offset), c.byref(size))
            if status == 1:  # CUDA_ERROR_INVALID_VALUE ends a valid list.
                break
            if status != 0 or ordinal == 256:
                raise ValueError(f"{prefix} parameter {ordinal}: CUDA status {status}")
            params.extend([offset.value, size.value])
        attr = getattr(driver, prefix + "GetAttribute")
        attr.argtypes = [c.POINTER(c.c_int), c.c_int, c.c_void_p]
        if prefix == "cuKernel":
            attr.argtypes.append(c.c_int)
        attr.restype = c.c_int
        registers, shared = c.c_int(), c.c_int()
        extra = [device] if prefix == "cuKernel" else []
        statuses = [attr(c.byref(registers), 4, function, *extra),
                    attr(c.byref(shared), 1, function, *extra)]
        if any(statuses):
            raise ValueError(f"{prefix} attributes: CUDA statuses {statuses}")
        return params, registers.value, shared.value, prefix
    raise ValueError(f"Driver handle {function:#x} parameter APIs failed: {errors}")


def bind_observed_functions(output, bound, name_contains=None, occupancy=False):
    """Query the real driver only after a warm CUDA call/synchronize returned.

    CUDA APIs must never run from CUPTI callbacks. The actual launch handle
    disambiguates identical entry names in different modules.
    """
    import ctypes as c

    driver = c.CDLL("libcuda.so.1")
    hook = c.CDLL(os.environ["LD_PRELOAD"])
    bind = hook.modelos_bind_function_layout
    bind.argtypes = [c.c_void_p, c.c_char_p, c.c_int, c.c_int, c.POINTER(c.c_uint), c.c_uint]
    bind.restype = c.c_int
    for file in Path(output).glob("cupti-*.jsonl"):
        for line in file.read_text().splitlines():
            record = json.loads(line)
            if (
                record["event"] != "launch"
                or record["phase"] != "warm"
                or record["function"] in bound
            ):
                continue
            if name_contains is not None and name_contains not in record["name"]:
                continue
            function = record["function"]
            layout, registers, shared, api = driver_layout(driver, function)
            resource = {}
            if occupancy:
                actual = c.c_void_p(function)
                if api == "cuKernel":
                    actual = c.c_void_p()
                    resolve = driver.cuKernelGetFunction
                    resolve.argtypes = [c.POINTER(c.c_void_p), c.c_void_p]
                    resolve.restype = c.c_int
                    status = resolve(c.byref(actual), function)
                    if status:
                        raise ValueError(f"Kernel function resolution: CUDA status {status}")
                blocks = c.c_int()
                query = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
                query.argtypes = [c.POINTER(c.c_int), c.c_void_p, c.c_int, c.c_size_t]
                query.restype = c.c_int
                threads = record["block"][0] * record["block"][1] * record["block"][2]
                status = query(c.byref(blocks), actual, threads, record["dynamic_shared"])
                if status or blocks.value < 1:
                    raise ValueError(
                        f"Kernel occupancy: CUDA status {status},blocks={blocks.value}"
                    )
                resource = dict(
                    max_active_blocks_per_sm=blocks.value,
                    threads=threads,
                    dynamic_shared=record["dynamic_shared"],
                )
                local = c.c_int()
                attribute = driver.cuFuncGetAttribute
                attribute.argtypes = [c.POINTER(c.c_int), c.c_int, c.c_void_p]
                attribute.restype = c.c_int
                status = attribute(c.byref(local), 3, actual)
                if status:
                    raise ValueError(f"Kernel local bytes: CUDA status {status}")
                resource["local_bytes"] = local.value
            if bind(
                function,
                record["name"].encode(),
                registers,
                shared,
                (c.c_uint * len(layout))(*layout),
                len(layout) // 2,
            ):
                raise ValueError("Actual driver parameter binding rejected")
            with (Path(output) / "driver-layouts.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            function=function,
                            name=record["name"],
                            layout=layout,
                            registers=registers,
                            shared=shared,
                            api=api,
                            **resource,
                        )
                    )
                    + "\n"
                )
            bound.add(function)


def workload(output):
    """Run original Torch linear calls. CUPTI is enabled only for this process."""
    import torch
    import torch.nn.functional as functional

    output = Path(output)
    if os.environ.get("MODELOS_KERNEL_CAPTURE") != str(output):
        raise ValueError("Missing isolated CUPTI capture destination")
    torch.manual_seed(1)
    bound=set()
    for kind, n, k in LINEARS:
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        # The head only receives the current Request count; never generate an
        # 8192x151936 unused vocabulary tensor during this bounded inventory.
        rows = (1, 3, 5, 16, 64) if kind == "head" else ROWS
        for m in rows:
            (output / "phase").write_text("input\n")
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            (output / "phase").write_text("warm\n")
            warm=functional.linear(x,weight)
            torch.cuda.synchronize()
            bind_observed_functions(output,bound)
            del warm
            (output / "phase").write_text(f"{kind}:m{m}:n{n}:k{k}\n")
            y = functional.linear(x, weight)
            torch.cuda.synchronize()
            (output / "phase").write_text("check\n")
            if tuple(y.shape) != (m, n) or y.dtype != torch.bfloat16 or not torch.isfinite(y).all().item():
                raise ValueError("Original Torch linear failed")
            del x, y
        del weight
    (output / "workload.json").write_text(json.dumps(dict(
        pass_=True, torch=torch.__version__, cuda=torch.version.cuda,
        device_cores=torch.cuda.get_device_properties(0).multi_processor_count,
        shapes=4 * len(ROWS) + 5,
        boundary="ordinary Torch BF16 linear calls; no model request or native arithmetic gate"), indent=2) + "\n")


def summarize(output):
    output = Path(output)
    total = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    if total > 3 << 30:
        raise ValueError("Matmul inventory exceeded its bounded output budget")
    records = []
    for path in output.glob("cupti-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["event"] == "gap" or row["event"] == "module" and not row["saved"]:
                raise ValueError("Incomplete CUPTI inventory")
            if row["event"] == "launch" and row["phase"].split(":")[0] in {x[0] for x in LINEARS}:
                records.append(row)
    expected = {f"{kind}:m{m}:n{n}:k{k}" for kind,n,k in LINEARS
                for m in ((1,3,5,16,64) if kind=="head" else ROWS)}
    if not records or {r["phase"] for r in records} != expected:
        raise ValueError("Missing original linear shapes")
    for row in records:
        params=row.get("parameters",[])
        if (not params or any(len(bytes.fromhex(p["hex"]))!=p["size"] or p["offset"]<0
                              or p["size"]<1 or p["offset"]+p["size"]>4096 for p in params)
            or len({p["index"] for p in params})!=len(params)):
            raise ValueError("Incomplete linear argument metadata")
    workload_result = json.loads((output / "workload.json").read_text())
    if workload_result.get("pass_") is not True or workload_result.get("shapes") != len(expected):
        raise ValueError("Original Torch workload failed")
    result = dict(format="modelos-source-matmul-inventory-v1", pass_=True,
                  boundary="offline kernel/argument inventory; no native arithmetic or model gate",
                  workload=workload_result, launches=records, bytes=total,
                  files={p.name: digest(p) for p in output.iterdir() if p.is_file()})
    (output / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def produce(config, output):
    library, _ = admit(config)
    output = Path(output)
    output.mkdir(exist_ok=False)
    env = dict(os.environ, LD_PRELOAD=str(library), MODELOS_KERNEL_CAPTURE=str(output))
    subprocess.run(["/workspaces/venvs/perf-sglang/bin/python", str(Path(__file__)),
                    "workload", str(output)], env=env, check=True, timeout=180)
    admit(config)
    return summarize(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["workload", "produce"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.operation == "workload":
        workload(args.output)
    else:
        produce(dict(manifest=str(args.manifest), sha256=args.sha256), args.output)
