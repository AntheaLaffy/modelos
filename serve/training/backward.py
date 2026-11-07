"""Real LoRA backward tensors through the existing native WMMA kernel.

Preparation and layout changes are CPU-only. The unchanged cuBLAS binary is
launched only by the existing GPU fixture/queue. This is an adapter component,
not the frozen-transformer backward graph or a ModelOS loss curve.
"""

import json
import math
import re
from pathlib import Path
import shutil
import struct

TOLERANCE = dict(absolute=1e-6, relative=0.02)
ROLES = ("a_gradient", "b_gradient_transposed", "z_gradient_transposed")


def prepare(base, snapshot, output, reference_commit):
    import torch
    from safetensors import safe_open
    from serve.eval.result import source_identity

    base, snapshot, output = Path(base), Path(snapshot), Path(output)
    if not re.fullmatch(r"[0-9a-f]{40}", reference_commit):
        raise ValueError("Require the reference producer Git commit")
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    wmma = manifest["wmma"]
    cases = []
    adapters = [
        f"model.layers.{layer}.self_attn.{target}_proj"
        for layer in range(28)
        for target in ("q", "v")
    ]
    with safe_open(snapshot, framework="pt", device="cpu") as data:
        for adapter in adapters:

            def tensor(suffix):
                value = data.get_tensor(adapter + suffix)
                if value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                    raise ValueError("Non-BF16/nonfinite training snapshot: " + adapter + suffix)
                return value.reshape(-1, value.shape[-1])

            x, z = tensor(".x"), tensor(".z")
            gz, gd = tensor(".z_grad"), tensor(".delta_grad")
            b = tensor(".b.before")
            if x.shape != (64, 1024) or z.shape != (64, 8) or gz.shape != (64, 8):
                raise ValueError("Changed reference LoRA input geometry")
            width = 2048 if adapter.endswith("q_proj") else 1024
            if gd.shape != (64, width) or b.shape != (width, 8):
                raise ValueError("Changed reference LoRA projection geometry")
            padded_gd = torch.cat((gd, torch.zeros((32, width), dtype=gd.dtype)), dim=0)
            padded_gz = torch.cat((gz.T, torch.zeros((8, 32), dtype=gz.dtype)), dim=1)
            matrices = [
                (gz.T, x.T, tensor(".a.gradient"), 1024),
                (z.T, gd.T, tensor(".b.gradient").T, width),
                (b.T, padded_gd, padded_gz, 64),
            ]
            for role, (left, weight, expected, valid_columns) in zip(ROLES, matrices):
                slot = 5 + len(cases)
                shape = [left.shape[0], weight.shape[0], left.shape[1]]
                if expected.shape != (shape[0], shape[1]) or weight.shape[1] != shape[2]:
                    raise ValueError("Changed backward matrix relation")
                buffers = {}
                for name, value in [("input", left), ("weight", weight), ("reference", expected)]:
                    raw = value.contiguous().view(torch.uint16).numpy().tobytes()
                    file = f"training-{slot}-{name}.bin"
                    (output / file).write_bytes(raw)
                    buffers[name] = dict(
                        file=file,
                        bytes=len(raw),
                        kind="reference" if name == "reference" else "input",
                    )
                size = shape[0] * shape[1] * 2
                file = f"training-{slot}-output.bin"
                (output / file).write_bytes(b"\xa5" * (256 + size))
                buffers["output"] = dict(file=file, bytes=256 + size, kind="output")
                cases.append(
                    dict(
                        slot=slot,
                        adapter=adapter,
                        role=role,
                        shape=shape,
                        valid_columns=valid_columns,
                        entry=wmma["entry"],
                        cubin=wmma["cubin"],
                        splits=1,
                        grid=[8, (shape[1] // 16 + 7) // 8, 1],
                        block=[32, 1, 1],
                        dynamic_shared=16896,
                        buffers=buffers,
                        output_payload=dict(offset=128, bytes=size, guard=128, guard_byte=165),
                    )
                )
    manifest["training_backward"] = dict(
        format="modelos-lora-backward-fixture-v1",
        reference_snapshot=str(snapshot.resolve()),
        reference_producer_commit=reference_commit,
        source_base_bundle=str(base.resolve()),
        producer_commit=source_identity()["commit"],
        tolerance=TOLERANCE,
        cases=cases,
        boundary="PyTorch second-step activations and gradients, all56q/v adapters; layout-only CPU preparation; no full transformer backward/optimizer",
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)
    return manifest["training_backward"]


def validate(root, manifest):
    training = manifest.get("training_backward")
    if training is None:
        return []
    if (
        training["format"] != "modelos-lora-backward-fixture-v1"
        or training["tolerance"] != TOLERANCE
    ):
        raise ValueError("Changed predeclared backward comparison")
    cases = training["cases"]
    expected = {
        (f"model.layers.{layer}.self_attn.{target}_proj", role)
        for layer in range(28)
        for target in ("q", "v")
        for role in ROLES
    }
    if len(cases) != len(expected) or {(c["adapter"], c["role"]) for c in cases} != expected:
        raise ValueError("Incomplete or duplicate real LoRA backward cases")
    for index, case in enumerate(cases):
        width = 2048 if case["adapter"].endswith("q_proj") else 1024
        shapes = dict(
            a_gradient=[8, 1024, 64],
            b_gradient_transposed=[8, width, 64],
            z_gradient_transposed=[8, 96, width],
        )
        shape = shapes[case["role"]]
        if (
            case["slot"] != 5 + index
            or case["shape"] != shape
            or case["entry"] != manifest["wmma"]["entry"]
            or case["cubin"] != manifest["wmma"]["cubin"]
            or case["splits"] != 1
            or case["grid"] != [8, (shape[1] // 16 + 7) // 8, 1]
            or case["block"] != [32, 1, 1]
            or case["dynamic_shared"] != 16896
            or case["valid_columns"]
            != (64 if case["role"] == "z_gradient_transposed" else shape[1])
        ):
            raise ValueError("Changed LoRA backward launch geometry")
        sizes = dict(
            input=shape[0] * shape[2] * 2,
            weight=shape[1] * shape[2] * 2,
            reference=shape[0] * shape[1] * 2,
            output=256 + shape[0] * shape[1] * 2,
        )
        if set(case["buffers"]) != set(sizes) or case["output_payload"] != dict(
            offset=128, bytes=sizes["reference"], guard=128, guard_byte=165
        ):
            raise ValueError("Changed backward output/guard bounds")
        for name, size in sizes.items():
            item = case["buffers"][name]
            path = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or path.is_symlink()
                or item["bytes"] != size
                or path.stat().st_size != size
            ):
                raise ValueError("Changed backward input extent")
    return cases


def metrics(actual, reference, case):
    if len(actual) != len(reference) or len(actual) != case["output_payload"]["bytes"]:
        raise AssertionError("Backward output length differs")
    maximum, failures, elements = 0.0, 0, 0
    for index, (a, b) in enumerate(
        zip(struct.iter_unpack("<H", actual), struct.iter_unpack("<H", reference))
    ):
        left = struct.unpack("<f", struct.pack("<I", a[0] << 16))[0]
        right = struct.unpack("<f", struct.pack("<I", b[0] << 16))[0]
        difference = abs(left - right)
        valid = math.isfinite(left) and math.isfinite(right)
        if index % case["shape"][1] >= case["valid_columns"]:
            valid = valid and left == right == 0
        else:
            valid = valid and difference <= TOLERANCE["absolute"] + TOLERANCE["relative"] * abs(
                right
            )
        failures += not valid
        maximum = max(maximum, difference)
        elements += 1
    if failures:
        raise AssertionError(
            f"Backward differs from PyTorch: {case['adapter']} {case['role']}: {failures}/{elements}, max_abs={maximum}"
        )
    return dict(pass_=True, elements=elements, max_absolute=maximum, tolerance=TOLERANCE)


def cuda(root, manifest, api, fixtures):
    cases = validate(root, manifest)
    results = {}
    for case in cases:
        tag = "training-" + str(case["slot"])
        result = fixtures.cuda_component(
            root,
            case,
            api,
            lambda pointers: [fixtures.wmma_arguments(case["shape"], pointers)],
            tag,
            compare_reference=lambda actual, reference: metrics(actual, reference, case),
        )
        result["output"] = str(Path(root) / ("cuda-" + tag + "-output.bin"))
        results[str(case["slot"])] = result
    return dict(
        pass_=True,
        cases=results,
        count=len(cases),
        boundary="unchanged cuBLAS WMMA binary on real PyTorch backward tensors; not full training",
    )


def emit_header(root, manifest, lines):
    cases = validate(root, manifest)
    declarations = []
    for case in cases:
        slot = case["slot"]
        for name in ("input", "weight"):
            symbol = f"m7_input_{slot}_{name}"
            path = str((Path(root) / case["buffers"][name]["file"]).resolve())
            asm = f".pushsection .rodata\n.balign 8\n.global {symbol}\n{symbol}:\n.incbin {json.dumps(path)}\n.popsection\n"
            declarations += [f"extern const u8 {symbol}[];", "__asm__(" + json.dumps(asm) + ");"]
        declarations.append(
            f"static const struct native_input m7_inputs_{slot}[]={{"
            + ",".join(
                f"{{m7_input_{slot}_{name},{case['buffers'][name]['bytes']}}}"
                for name in ("input", "weight")
            )
            + "};"
        )
        declarations.append(
            f"static const u32 m7_shape_{slot}[]={{"
            + ",".join(map(str, [*case["shape"], 1]))
            + "};"
        )
    lines.extend(declarations)
    return cases


def compare(root, manifest, oracle, output_dir):
    cases = validate(root, manifest)
    if not oracle.get("pass_") or oracle.get("count") != len(cases):
        raise AssertionError("Incomplete CUDA backward oracle")
    directory = Path(output_dir)
    log = (directory / "eval-boot.log").read_text(errors="replace")
    retired = re.findall(
        r"M7_GRADIENT_RETIRED slot=(\d+) kind=3 release=([1-9][0-9]*) compute_fenced=1 mmu_fenced=1",
        log,
    )
    if len(retired) != len(cases) or {int(slot) for slot, _ in retired} != {
        c["slot"] for c in cases
    }:
        raise AssertionError("Backward gradient retirement lacks its real compute/MMU fences")
    outputs = json.loads((directory / "native-output.json").read_text())["outputs"]
    results = []
    for case in cases:
        slot = str(case["slot"])
        record = outputs[slot]
        expected_size = case["buffers"]["output"]["bytes"]
        if record["file"] != f"native-output-{slot}.bin" or record["bytes"] != expected_size:
            raise AssertionError("Changed native backward receipt")
        raw = (directory / record["file"]).read_bytes()
        if len(raw) != expected_size or raw[:128] != b"\xa5" * 128 or raw[-128:] != b"\xa5" * 128:
            raise AssertionError("Native backward output guard differs")
        actual = raw[128:-128]
        cuda_result = oracle["cases"][slot]
        if not cuda_result.get("pass_") or actual != Path(cuda_result["output"]).read_bytes():
            raise AssertionError("Native backward bytes differ from identical CUDA kernel")
        comparison = metrics(
            actual, (Path(root) / case["buffers"]["reference"]["file"]).read_bytes(), case
        )
        results.append(
            dict(
                slot=int(slot),
                adapter=case["adapter"],
                role=case["role"],
                shape=case["shape"],
                exact_native_cuda=True,
                **comparison,
            )
        )
    return dict(
        pass_=True,
        cases=results,
        count=len(cases),
        boundary="native vs identical CUDA kernel exact bytes and PyTorch gradient tolerance; adapter backward only",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-commit", required=True)
    args = parser.parse_args()
    result = prepare(args.base, args.snapshot, args.output, args.reference_commit)
    print(
        json.dumps(
            dict(
                cases=len(result["cases"]),
                tolerance=result["tolerance"],
                producer_commit=result["producer_commit"],
            )
        )
    )
