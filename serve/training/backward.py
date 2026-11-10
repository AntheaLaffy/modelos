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
ROLES = ("a_gradient", "b_gradient_transposed", "z_gradient_partials", "z_gradient_transposed")


def prepare(base, snapshot, output, reference_commit, native_model):
    import torch
    from safetensors import safe_open
    from serve.eval.result import source_identity

    base, snapshot, output = Path(base), Path(snapshot), Path(output)
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    wmma = manifest["wmma"]
    model = Path(native_model)
    model_meta = json.loads((model / "image.json").read_text())
    geometry = model_meta["configuration"]
    layers = geometry["num_hidden_layers"]
    hidden = geometry["hidden_size"]
    widths = dict(q_proj=geometry["num_attention_heads"] * geometry["head_dim"],
                  v_proj=geometry["num_key_value_heads"] * geometry["head_dim"])
    reduction = next(x for x in model_meta["layout"]["programs"] if x["role"] == "splitk")
    with (model / model_meta["payload"]["file"]).open("rb") as source:
        source.seek(reduction["offset"])
        blob = source.read(reduction["bytes"])
    if len(blob) != reduction["bytes"]:
        raise ValueError("Truncated production split-K binary")
    (output / "training-splitk.cubin").write_bytes(blob)
    cases = []
    adapters = [
        f"model.layers.{layer}.self_attn.{target}_proj"
        for layer in range(layers)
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
            if x.shape != (64, hidden) or z.shape != (64, 8) or gz.shape != (64, 8):
                raise ValueError("Changed reference LoRA input geometry")
            width = widths[adapter.rsplit(".", 1)[-1]]
            if gd.shape != (64, width) or b.shape != (width, 8):
                raise ValueError("Changed reference LoRA projection geometry")
            padded_gd = torch.cat((gd, torch.zeros((32, width), dtype=gd.dtype)), dim=0)
            padded_gz = torch.cat((gz.T, torch.zeros((8, 32), dtype=gz.dtype)), dim=1)
            # The original PyTorch z backward uses eight BF16 split-K
            # partials, then the existing cuBLAS reduction. A single GEMM has
            # a different rounding path near cancellation. This CPU oracle
            # computes each partial with FP64 then rounds once to BF16.
            chunk = width // 8
            partials = torch.stack(
                [
                    (
                        b.T[:, start : start + chunk].double()
                        @ padded_gd[:, start : start + chunk].double().T
                    ).to(torch.bfloat16)
                    for start in range(0, width, chunk)
                ]
            )
            matrices = [
                (gz.T, x.T, tensor(".a.gradient"), hidden),
                (z.T, gd.T, tensor(".b.gradient").T, width),
                (b.T, padded_gd, partials, 64),
                (partials.reshape(64, 96), None, padded_gz, 64),
            ]
            for role, (left, weight, expected, valid_columns) in zip(ROLES, matrices):
                slot = 5 + len(cases)
                reducing = role == "z_gradient_transposed"
                splitting = role == "z_gradient_partials"
                shape = (
                    [8, 96, width] if reducing else [left.shape[0], weight.shape[0], left.shape[1]]
                )
                if not reducing and weight.shape[1] != shape[2]:
                    raise ValueError("Changed backward matrix relation")
                buffers = {}
                operands = [("input", left), ("reference", expected)]
                if weight is not None:
                    operands.append(("weight", weight))
                for name, value in operands:
                    raw = value.contiguous().view(torch.uint16).numpy().tobytes()
                    file = f"training-{slot}-{name}.bin"
                    (output / file).write_bytes(raw)
                    buffers[name] = dict(
                        file=file,
                        bytes=len(raw),
                        kind="reference" if name == "reference" else "input",
                    )
                size = expected.numel() * 2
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
                        entry=reduction["entry"] if reducing else wmma["entry"],
                        cubin="training-splitk.cubin" if reducing else wmma["cubin"],
                        splits=8 if splitting or reducing else 1,
                        prior_slot=slot - 1 if reducing else 0,
                        grid=[3, 1, 1]
                        if reducing
                        else [8, (shape[1] // 16 + 7) // 8, 8 if splitting else 1],
                        block=[32, 16, 1] if reducing else [32, 1, 1],
                        dynamic_shared=0 if reducing else 16896,
                        buffers=buffers,
                        output_payload=dict(offset=128, bytes=size, guard=128, guard_byte=165),
                    )
                )
    manifest["training_backward"] = dict(
        format="modelos-lora-backward-fixture-v2",
        reference_snapshot=str(snapshot.resolve()),
        configuration=geometry,
        reference_producer_commit=reference_commit,
        source_base_bundle=str(base.resolve()),
        native_program_source=str(model.resolve()),
        native_program_producer_commit=model_meta["producer_commit"],
        reduction_entry=reduction["entry"],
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
        training["format"] != "modelos-lora-backward-fixture-v2"
        or training["tolerance"] != TOLERANCE
    ):
        raise ValueError("Changed predeclared backward comparison")
    geometry = training["configuration"]
    hidden = geometry["hidden_size"]
    widths = dict(q_proj=geometry["num_attention_heads"] * geometry["head_dim"],
                  v_proj=geometry["num_key_value_heads"] * geometry["head_dim"])
    cases = training["cases"]
    expected = {
        (f"model.layers.{layer}.self_attn.{target}_proj", role)
        for layer in range(geometry["num_hidden_layers"])
        for target in ("q", "v")
        for role in ROLES
    }
    if len(cases) != len(expected) or {(c["adapter"], c["role"]) for c in cases} != expected:
        raise ValueError("Incomplete or duplicate real LoRA backward cases")
    for index, case in enumerate(cases):
        width = widths[case["adapter"].rsplit(".", 1)[-1]]
        shapes = dict(
            a_gradient=[8, hidden, 64],
            b_gradient_transposed=[8, width, 64],
            z_gradient_partials=[8, 96, width],
            z_gradient_transposed=[8, 96, width],
        )
        shape = shapes[case["role"]]
        reducing = case["role"] == "z_gradient_transposed"
        splitting = case["role"] == "z_gradient_partials"
        if (
            case["slot"] != 5 + index
            or case["shape"] != shape
            or case["entry"]
            != (training["reduction_entry"] if reducing else manifest["wmma"]["entry"])
            or case["cubin"] != ("training-splitk.cubin" if reducing else manifest["wmma"]["cubin"])
            or case["splits"] != (8 if reducing or splitting else 1)
            or case["prior_slot"] != (case["slot"] - 1 if reducing else 0)
            or case["grid"]
            != ([3, 1, 1] if reducing else [8, (shape[1] // 16 + 7) // 8, 8 if splitting else 1])
            or case["block"] != ([32, 16, 1] if reducing else [32, 1, 1])
            or case["dynamic_shared"] != (0 if reducing else 16896)
            or case["valid_columns"] != (64 if reducing or splitting else shape[1])
        ):
            raise ValueError("Changed LoRA backward launch geometry")
        sizes = dict(
            input=8 * shape[0] * shape[1] * 2 if reducing else shape[0] * shape[2] * 2,
            reference=shape[0] * shape[1] * 2 * (8 if splitting else 1),
            output=256 + shape[0] * shape[1] * 2 * (8 if splitting else 1),
        )
        if not reducing:
            sizes["weight"] = shape[1] * shape[2] * 2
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
    lengths_match = len(actual) == len(reference) == case["output_payload"]["bytes"]
    tolerance=case.get("tolerance",TOLERANCE)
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
            valid = valid and difference <= tolerance["absolute"] + tolerance["relative"] * abs(
                right
            )
        failures += not valid
        maximum = max(maximum, difference)
        elements += 1
    return dict(pass_=True, numerical_match=failures == 0 and lengths_match,
        lengths_match=lengths_match, failures=failures, elements=elements,
        mismatch_rate=failures / elements if elements else None,
        max_absolute=maximum, tolerance=tolerance)


def metrics_files(actual_path,reference_path,tolerance):
    """Compare BF16 outputs in bounded chunks, preserving the full files."""
    actual_path,reference_path=Path(actual_path),Path(reference_path)
    total=failures=different=nonfinite=0;maximum=0.0
    with actual_path.open('rb') as actual,reference_path.open('rb') as reference:
        while block:=actual.read(1<<20):
            expected=reference.read(len(block));width=len(block)//2
            observed=metrics(block,expected,dict(shape=[1,width],valid_columns=width,output_payload=dict(bytes=len(block)),tolerance=tolerance))
            total+=observed['elements'];failures+=observed['failures'];maximum=max(maximum,observed['max_absolute'])
            for left,right in zip(struct.iter_unpack('<H',block),struct.iter_unpack('<H',expected)):
                different+=left!=right
                nonfinite+=(left[0]&0x7f80)==0x7f80 or (right[0]&0x7f80)==0x7f80
    return dict(lengths_match=actual_path.stat().st_size==reference_path.stat().st_size,elements=total,failures=failures,
        bit_mismatches=different,mismatch_rate=different/total if total else None,nonfinite=nonfinite,
        max_absolute=maximum if not nonfinite else None,tolerance=tolerance)


def reduction_arguments(shape, pointers):
    rows, columns, _ = shape
    p = bytearray(224)
    values = [
        0x3F800000,
        0,
        columns,
        rows,
        columns,
        columns,
        columns,
        columns,
        1,
        rows * columns,
        8,
        0,
        0,
        0,
        1,
    ]
    for i, value in enumerate(values):
        struct.pack_into("<I", p, 4 * i, value)
    for at, value in [
        (64, pointers["input"]),
        (72, pointers["output"] + 128),
        (80, pointers["output"] + 128),
        (88, pointers["output"] + 128),
    ]:
        struct.pack_into("<Q", p, at, value)
    return [bytes(p[:60]), *[bytes(p[56 + 8 * i : 64 + 8 * i]) for i in range(1, 21)]]


def cuda(root, manifest, api, fixtures):
    cases = validate(root, manifest)
    results = {}
    for case in cases:
        tag = "training-" + str(case["slot"])
        reducing = bool(case["prior_slot"])
        if reducing:
            # Transfer the preceding real CUDA output; never substitute the
            # independently calculated partial reference for device data.
            previous = Path(root) / f"cuda-training-{case['prior_slot']}-output.bin"
            (Path(root) / case["buffers"]["input"]["file"]).write_bytes(previous.read_bytes())
        result = fixtures.cuda_component(
            root,
            case,
            api,
            lambda pointers: reduction_arguments(case["shape"], pointers)
            if reducing
            else [fixtures.wmma_arguments(case["shape"], pointers, splits=case["splits"])],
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


def emit_header(root, manifest, lines, cases=None, include_reduction=True):
    cases = validate(root, manifest) if cases is None else cases
    declarations = []
    for case in cases:
        slot = case["slot"]
        operands = [name for name in ("input", "weight") if name in case["buffers"]]
        for name in operands:
            symbol = f"m7_input_{slot}_{name}"
            path = str((Path(root) / case["buffers"][name]["file"]).resolve())
            asm = f".pushsection .rodata\n.balign 8\n.global {symbol}\n{symbol}:\n.incbin {json.dumps(path)}\n.popsection\n"
            declarations += [f"extern const u8 {symbol}[];", "__asm__(" + json.dumps(asm) + ");"]
        declarations.append(
            f"static const struct native_input m7_inputs_{slot}[]={{"
            + ",".join(
                f"{{m7_input_{slot}_{name},{case['buffers'][name]['bytes']}}}" for name in operands
            )
            + "};"
        )
        declarations.append(
            f"static const u32 m7_shape_{slot}[]={{"
            + ",".join(map(str, [*case["shape"], case["splits"]]))
            + "};"
        )
    if cases and include_reduction:
        path = str((Path(root) / "training-splitk.cubin").resolve())
        size = (Path(root) / "training-splitk.cubin").stat().st_size
        asm = f".pushsection .rodata\n.balign 8\n.global m7_splitk_cubin\nm7_splitk_cubin:\n.incbin {json.dumps(path)}\n.popsection\n"
        declarations += [
            f"extern const u8 m7_splitk_cubin[{size}];",
            "__asm__(" + json.dumps(asm) + ");",
        ]
    lines.extend(declarations)
    return cases


def compare(
    root, manifest, oracle, output_dir, *, cases=None, retirement="M7_GRADIENT_RETIRED", kind=3
):
    cases = validate(root, manifest) if cases is None else cases
    oracle_complete = bool(oracle.get("pass_") and oracle.get("count") == len(cases))
    directory = Path(output_dir)
    log = (directory / "eval-boot.log").read_text(errors="replace")
    retired = re.findall(
        rf"{retirement} slot=(\d+) kind={kind} release=([1-9][0-9]*) compute_fenced=1 mmu_fenced=1",
        log,
    )
    retirement_observed = len(retired) == len(cases) and {int(slot) for slot, _ in retired} == {c["slot"] for c in cases}
    outputs = json.loads((directory / "native-output.json").read_text())["outputs"]
    results = []
    for case in cases:
        slot = str(case["slot"])
        record = outputs[slot]
        expected_size = case["buffers"]["output"]["bytes"]
        if record["file"] != f"native-output-{slot}.bin" or record["bytes"] != expected_size:
            raise AssertionError("Changed native backward receipt")
        raw = (directory / record["file"]).read_bytes()
        guard_match = len(raw) == expected_size and raw[:128] == b"\xa5" * 128 and raw[-128:] == b"\xa5" * 128
        actual = raw[128:-128]
        cuda_result = oracle["cases"][slot]
        exact_native_cuda = actual == Path(cuda_result["output"]).read_bytes()
        comparison = metrics(
            actual, (Path(root) / case["buffers"]["reference"]["file"]).read_bytes(), case
        )
        results.append(
            dict(
                slot=int(slot),
                adapter=case["adapter"],
                role=case["role"],
                shape=case["shape"],
                exact_native_cuda=exact_native_cuda, guard_match=guard_match,
                **comparison,
            )
        )
    return dict(
        pass_=True,
        cases=results,
        count=len(cases),
        oracle_complete=oracle_complete, retirement_observed=retirement_observed,
        boundary="native/CUDA byte equality and PyTorch gradient differences reported; adapter backward only",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-commit", required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(
        args.base, args.snapshot, args.output, args.reference_commit, args.native_model
    )
    print(
        json.dumps(
            dict(
                cases=len(result["cases"]),
                tolerance=result["tolerance"],
                producer_commit=result["producer_commit"],
            )
        )
    )
