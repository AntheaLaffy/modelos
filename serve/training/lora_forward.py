"""LoRA forward matrix components using the qualified native WMMA binaries."""

import json
from pathlib import Path
import shutil
from serve.training import backward


def prepare(base, snapshot, output, reference_commit):
    import torch
    from serve.eval.result import source_identity

    torch.set_num_threads(4)
    from safetensors import safe_open

    base, snapshot, output = map(Path, (base, snapshot, output))
    shutil.copytree(base, output)
    manifest = json.loads((output / "fixture.json").read_text())
    first = (
        5
        + len(manifest["training_backward"]["cases"])
        + len(manifest["training_optimizer"]["cases"])
    )
    cases = []
    with safe_open(snapshot, framework="pt", device="cpu") as data:
        for layer in range(28):
            for target in ("q", "v"):
                adapter = f"model.layers.{layer}.self_attn.{target}_proj"

                def get(suffix):
                    return data.get_tensor(adapter + suffix).reshape(
                        -1, data.get_tensor(adapter + suffix).shape[-1]
                    )

                x, a, b, z = get(".x"), get(".a.before"), get(".b.before"), get(".z")
                if x.shape != (64, 1024) or a.shape != (8, 1024) or z.shape != (64, 8):
                    raise ValueError("Changed LoRA forward input")
                width = b.shape[0]
                if width != (2048 if target == "q" else 1024):
                    raise ValueError("Changed LoRA projection")
                ap = torch.cat((a, torch.zeros((120, 1024), dtype=a.dtype)))
                zp = torch.cat((z, torch.zeros((64, 120), dtype=z.dtype)), dim=1)
                bp = torch.cat((b, torch.zeros((width, 120), dtype=b.dtype)), dim=1)
                partial = torch.stack(
                    [
                        (x[:, k : k + 128].double() @ ap[:, k : k + 128].double().T).to(
                            torch.bfloat16
                        )
                        for k in range(0, 1024, 128)
                    ]
                )
                delta = (z.float() @ b.float().T).to(torch.bfloat16)
                stages = [
                    ("a_partials", x, ap, partial, [64, 128, 1024], 8, 0),
                    ("z", partial.reshape(512, 128), None, zp, [64, 128, 1024], 8, 1),
                    ("delta", zp, bp, delta, [64, width, 128], 1, 1),
                ]
                for role, left, weight, expected, shape, splits, prior in stages:
                    slot = first + len(cases)
                    reducing = role == "z"
                    size = expected.numel() * 2
                    case = dict(
                        slot=slot,
                        adapter=adapter,
                        role=role,
                        lora_forward=True,
                        reducing=reducing,
                        shape=shape,
                        splits=splits,
                        prior_slot=slot - 1 if prior else 0,
                        valid_columns=8 if role != "delta" else width,
                        entry=manifest["training_backward"]["reduction_entry"]
                        if reducing
                        else manifest["wmma"]["entry"],
                        cubin="training-splitk.cubin" if reducing else manifest["wmma"]["cubin"],
                        grid=[4, 4, 1] if reducing else [32, (shape[1] // 16 + 7) // 8, splits],
                        block=[32, 16, 1] if reducing else [32, 1, 1],
                        dynamic_shared=0 if reducing else 16896,
                        buffers={},
                        output_payload=dict(offset=128, bytes=size, guard=128, guard_byte=165),
                    )
                    for name, value in [
                        ("input", left),
                        ("weight", weight),
                        ("reference", expected),
                    ]:
                        if value is None:
                            continue
                        file = f"lora-forward-{slot}-{name}.bin"
                        raw = value.contiguous().view(torch.uint16).numpy().tobytes()
                        (output / file).write_bytes(raw)
                        case["buffers"][name] = dict(
                            file=file,
                            bytes=len(raw),
                            kind="reference" if name == "reference" else "input",
                        )
                    file = f"lora-forward-{slot}-output.bin"
                    (output / file).write_bytes(b"\xa5" * (size + 256))
                    case["buffers"]["output"] = dict(file=file, bytes=size + 256, kind="output")
                    cases.append(case)
    manifest["training_lora_forward"] = dict(
        format="modelos-lora-forward-v1",
        producer_commit=source_identity()["commit"],
        source_base_bundle=str(base.resolve()),
        cases=cases,
        reference_snapshot=str(snapshot),
        reference_producer_commit=reference_commit,
        tolerance=backward.TOLERANCE,
    )
    (output / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate(output, manifest)


def validate(root, manifest):
    f = manifest.get("training_lora_forward")
    if f is None:
        return []
    cases = f["cases"]
    first = (
        5
        + len(manifest["training_backward"]["cases"])
        + len(manifest["training_optimizer"]["cases"])
    )
    if (
        f["format"] != "modelos-lora-forward-v1"
        or f["tolerance"] != backward.TOLERANCE
        or len(cases) != 168
    ):
        raise ValueError("Changed LoRA forward coverage")
    for i, c in enumerate(cases):
        layer = i // 6
        target = "q" if i % 6 < 3 else "v"
        role = ("a_partials", "z", "delta")[i % 3]
        width = 2048 if target == "q" else 1024
        reducing = role == "z"
        shape = [64, width, 128] if role == "delta" else [64, 128, 1024]
        size = 64 * shape[1] * 2 * (8 if role == "a_partials" else 1)
        if (
            c["slot"] != first + i
            or c["adapter"] != f"model.layers.{layer}.self_attn.{target}_proj"
            or c["role"] != role
            or c["shape"] != shape
            or c["reducing"] != reducing
            or c["prior_slot"] != (first + i - 1 if i % 3 else 0)
            or c["output_payload"]["bytes"] != size
            or c["grid"]
            != (
                [4, 4, 1]
                if reducing
                else [32, (shape[1] // 16 + 7) // 8, 8 if role == "a_partials" else 1]
            )
        ):
            raise ValueError("Changed LoRA forward geometry/causality")
        for item in c["buffers"].values():
            path = Path(root) / item["file"]
            if (
                Path(item["file"]).name != item["file"]
                or path.is_symlink()
                or path.stat().st_size != item["bytes"]
            ):
                raise ValueError("Changed LoRA forward extent")
    return cases


def cuda(root, manifest, api, fixtures):
    results = {}
    for c in validate(root, manifest):
        slot = c["slot"]
        if c["prior_slot"]:
            (Path(root) / c["buffers"]["input"]["file"]).write_bytes(
                (Path(root) / f"cuda-lora-forward-{c['prior_slot']}-output.bin").read_bytes()
            )

        def params(pointers):
            return (
                backward.reduction_arguments(c["shape"], pointers)
                if c["reducing"]
                else [fixtures.wmma_arguments(c["shape"], pointers, splits=c["splits"])]
            )

        result = fixtures.cuda_component(
            root,
            c,
            api,
            params,
            f"lora-forward-{slot}",
            compare_reference=lambda actual, expected: backward.metrics(actual, expected, c),
        )
        results[str(slot)] = dict(
            result, output=str(Path(root) / f"cuda-lora-forward-{slot}-output.bin")
        )
    return dict(pass_=True, count=len(results), cases=results)


def compare(root, manifest, oracle, directory):
    return backward.compare(
        root,
        manifest,
        oracle,
        directory,
        cases=validate(root, manifest),
        retirement="M7_FORWARD_RETIRED",
        kind=0,
    )
