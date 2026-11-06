"""Bounded original FlashInfer kernel/plan producer in the existing CUDA guest.

Only compiler images, calling conventions and semantic CPU scheduling metadata
are learning inputs. This produces no serving graph or model inference image.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
capture = importlib.import_module("serve.gpu-native.matmul_inventory")
CASES = [
    ("ragged", 1, 1, 0),
    ("ragged", 1, 16, 0),
    ("ragged", 5, 65, 0),
    ("ragged", 1, 128, 0),
    ("ragged", 64, 128, 0),
    ("ragged", 1, 513, 0),
    ("prefix", 1, 1, 128),
    ("prefix", 1, 16, 128),
    ("prefix", 5, 65, 128),
    ("prefix", 3, 129, 129),
    ("decode", 1, 1, 129),
    ("decode", 1, 1, 255),
    ("decode", 1, 1, 1151),
    ("decode", 5, 1, 513),
    ("decode", 64, 1, 129),
    ("decode", 64, 1, 1151),
]


def label(case):
    kind, batch, rows, prefix = case
    return f"{kind}:b{batch}:q{rows}:p{prefix}"


def freeze(config, storage):
    target = Path(storage) / "attention-capture"
    directory, meta = capture.admit(config)
    target.mkdir()
    os.link(directory, target / "capture.so")
    (target / "capture.json").write_bytes(Path(config["manifest"]).read_bytes())
    result = dict(manifest=str(target / "capture.json"), sha256=config["sha256"])
    capture.admit(result)
    return result


def plan_snapshot(output, name, wrapper, batch, rows):
    plan = [int(x) for x in wrapper._plan_info]
    if len(plan) not in (10, 15):
        raise ValueError("Unknown original FlashInfer plan schema")
    offsets = (
        [plan[i] for i in (3, 4, 5, 6, 7)]
        if len(plan) == 10
        else [plan[i] for i in (2, 4, 5, 6, 7, 8, 9, 12)]
    )
    count = max(plan[0], rows + 1, batch + 1)
    extent = (max(offsets) + count * 4 + 4095) & -4096
    source = wrapper._int_workspace_buffer
    if extent > source.numel() or extent > 1 << 20:
        raise ValueError("Plan metadata exceeds bounded learning extent")
    path = output / (name + "-plan.bin")
    path.write_bytes(source[:extent].cpu().numpy().tobytes())
    return dict(
        plan=plan,
        int_buffer=source.data_ptr(),
        int_extent=extent,
        int_file=path.name,
        int_sha256=capture.digest(path),
        float_buffer=wrapper._float_workspace_buffer.data_ptr(),
        float_bytes=wrapper._float_workspace_buffer.numel(),
    )


def workload(output):
    import flashinfer
    import torch
    from flashinfer.cascade import merge_state

    output = Path(output)
    if os.environ.get("MODELOS_KERNEL_CAPTURE") != str(output):
        raise ValueError("Missing isolated attention capture destination")
    torch.manual_seed(7)
    workspace = torch.empty((512 << 20,), device="cuda", dtype=torch.uint8)
    ragged = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="auto")
    paged = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    decode = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", backend="fa2", use_tensor_cores=False
    )
    bound = set()
    records = []
    for case in CASES:
        kind, batch, rows, prefix = case
        key = label(case)
        (output / "phase").write_text("input\n")
        packed = torch.randn((batch * rows, 4096), device="cuda", dtype=torch.bfloat16)
        q = packed[:, :2048].view(batch * rows, 16, 128)
        k = packed[:, 2048:3072].view(batch * rows, 8, 128)
        v = packed[:, 3072:].view(batch * rows, 8, 128)
        qo = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * rows
        spans = prefix if prefix else rows
        kvptr = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * spans
        indices = torch.arange(1, batch * spans + 1, device="cuda", dtype=torch.int32)
        last = torch.ones((batch,), device="cuda", dtype=torch.int32)
        kv = torch.randn((2, batch * spans + 1, 1, 8, 128), device="cuda", dtype=torch.bfloat16)
        if kind == "decode":
            decode.plan(
                kvptr,
                indices,
                last,
                16,
                8,
                128,
                1,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
            )
        else:
            ragged.plan(
                qo,
                qo,
                16,
                8,
                128,
                causal=True,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
            )
            if kind == "prefix":
                paged.plan(
                    qo,
                    kvptr,
                    indices,
                    last,
                    16,
                    8,
                    128,
                    1,
                    causal=False,
                    q_data_type=torch.bfloat16,
                    kv_data_type=torch.bfloat16,
                )

        def call(q=q, k=k, v=v, kv=kv, kind=kind):
            if kind == "decode":
                return decode.forward(q.contiguous(), (kv[0], kv[1]), sm_scale=128**-0.5)
            if kind == "prefix":
                a, sa = ragged.forward_return_lse(q, k, v, causal=True, sm_scale=128**-0.5)
                b, sb = paged.forward_return_lse(
                    q, (kv[0], kv[1]), causal=False, sm_scale=128**-0.5
                )
                return merge_state(a, sa, b, sb)[0]
            return ragged.forward(q, k, v, causal=True, sm_scale=128**-0.5)

        torch.cuda.synchronize()
        (output / "phase").write_text("warm\n")
        warm = call()
        torch.cuda.synchronize()
        capture.bind_observed_functions(output, bound, name_contains="flashinfer", occupancy=True)
        del warm
        plans = {}
        if kind == "decode":
            plans["decode"] = plan_snapshot(output, key + "-decode", decode, batch, batch)
        else:
            plans["ragged"] = plan_snapshot(output, key + "-ragged", ragged, batch, batch * rows)
            if kind == "prefix":
                plans["paged"] = plan_snapshot(output, key + "-paged", paged, batch, batch * rows)
        bindings = {
            "q": q.data_ptr(),
            "k": k.data_ptr(),
            "v": v.data_ptr(),
            "qo": qo.data_ptr(),
            "kv_indptr": kvptr.data_ptr(),
            "indices": indices.data_ptr(),
            "last": last.data_ptr(),
            "cache_k": kv[0].data_ptr(),
            "cache_v": kv[1].data_ptr(),
        }
        (output / "phase").write_text(key + "\n")
        value = call()
        torch.cuda.synchronize()
        (output / "phase").write_text("check\n")
        if tuple(value.shape) != (batch * rows, 16, 128) or not torch.isfinite(value).all().item():
            raise ValueError("Original attention component failed")
        records.append(
            dict(
                case=case,
                label=key,
                plans=plans,
                bindings=bindings,
                output=value.data_ptr(),
                bytes=value.numel() * value.element_size(),
            )
        )
        (output / "progress.json").write_text(json.dumps(records, indent=2) + "\n")
        del packed, q, k, v, qo, kvptr, indices, last, kv, value, call
    result = dict(
        pass_=True,
        records=records,
        flashinfer=flashinfer.__version__,
        torch=torch.__version__,
        device_cores=torch.cuda.get_device_properties(0).multi_processor_count,
        boundary="original FlashInfer calls and CPU plan metadata; no model/native gate",
    )
    (output / "workload.json").write_text(json.dumps(result, indent=2) + "\n")


def summarize(output):
    output = Path(output)
    total = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    if total > 3 << 30:
        raise ValueError("Attention producer exceeded bounded output budget")
    launches = []
    for file in output.glob("cupti-*.jsonl"):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row["event"] == "gap" or row["event"] == "module" and not row["saved"]:
                raise ValueError("Incomplete attention module inventory")
            if (
                row["event"] == "launch"
                and row["phase"] in {label(c) for c in CASES}
                and "flashinfer" in row["name"]
            ):
                if not row.get("parameters") or any(
                    len(bytes.fromhex(p["hex"])) != p["size"] for p in row["parameters"]
                ):
                    raise ValueError("Incomplete attention argument schema")
                launches.append(row)
    if {r["phase"] for r in launches} != {label(c) for c in CASES}:
        raise ValueError("Missing original attention case")
    workload = json.loads((output / "workload.json").read_text())
    if (
        workload.get("pass_") is not True
        or {row.get("label") for row in workload.get("records", [])} != {label(c) for c in CASES}
        or len(workload["records"]) != len(CASES)
    ):
        raise ValueError("Original attention workload failed")
    for row in workload["records"]:
        for plan in row.get("plans", {}).values():
            path = output / plan["int_file"]
            if (
                path.parent != output
                or path.is_symlink()
                or path.stat().st_size != plan["int_extent"]
                or capture.digest(path) != plan["int_sha256"]
            ):
                raise ValueError("Changed original integer plan input")
    result = dict(
        format="modelos-source-attention-inventory-v1",
        pass_=True,
        workload=workload,
        launches=launches,
        bytes=total,
        files={p.name: capture.digest(p) for p in output.iterdir() if p.is_file()},
        boundary="offline attention kernel/ABI and integer-plan learning only; no native model gate",
    )
    (output / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def produce(config, output):
    library, _ = capture.admit(config)
    output = Path(output)
    output.mkdir(exist_ok=False)
    env = dict(os.environ, LD_PRELOAD=str(library), MODELOS_KERNEL_CAPTURE=str(output))
    subprocess.run(
        ["/workspaces/venvs/perf-sglang/bin/python", str(Path(__file__)), "workload", str(output)],
        env=env,
        check=True,
        timeout=300,
    )
    capture.admit(config)
    return summarize(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["produce", "workload"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.operation == "workload":
        workload(args.output)
    else:
        produce(dict(manifest=str(args.manifest), sha256=args.sha256), args.output)
