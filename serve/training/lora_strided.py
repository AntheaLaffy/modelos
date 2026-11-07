"""Learn stock-compiled in-place q/v slice update ABIs, never a launch replay."""

import json
from pathlib import Path

TOLERANCE = dict(absolute=1e-6, relative=0.02)


def mutate(qkv, delta, start, width):
    qkv[:, start : start + width].add_(delta * 2)
    return qkv


def run(config, output, packed_source):
    from serve.eval.result import source_identity
    from serve.training.reference import recipe, write
    from serve.training.optimizer import extract, validate_config
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache, config as compiler_config

    producer = source_identity()["commit"]
    mode = validate_config(dict(config, optimizer=config["lora_scale_add"]))
    output, packed_source = Path(output), Path(packed_source)
    output.mkdir()
    compiled = {
        "q": torch.compile(lambda x, d: mutate(x, d, 0, 2048), fullgraph=True, dynamic=False),
        "v": torch.compile(lambda x, d: mutate(x, d, 3072, 1024), fullgraph=True, dynamic=False),
    }
    kernels, cases = {}, []
    model = Path(config["manifest"]).parent / "model" / "model.safetensors"
    with (
        compiler_config.patch(
            emulate_precision_casts=True,
            compile_threads=1,
            use_static_cuda_launcher=False,
            use_fast_triton_launcher=False,
        ),
        safe_open(mode["snapshot"], framework="pt", device="cpu") as snapshot,
        safe_open(model, framework="pt", device="cpu") as weights,
        torch.no_grad(),
    ):
        for layer in range(28):
            packed = []
            for i, width in ((layer * 2, 2048), (layer * 2 + 1, 1024)):
                raw = bytearray((packed_source / f"lora-pointwise-{i}-input.bin").read_bytes())
                tensor = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(4, 131072)
                packed.append(
                    (
                        tensor[0, : 64 * width].reshape(64, width).clone().cuda(),
                        tensor[1, : 64 * width].reshape(64, width).clone().cuda(),
                    )
                )
            adapter = f"model.layers.{layer}.self_attn"
            x = snapshot.get_tensor(adapter + ".q_proj.x").reshape(64, 1024).cuda()
            k = torch.nn.functional.linear(x, weights.get_tensor(adapter + ".k_proj.weight").cuda())
            actual = torch.cat((packed[0][0], k, packed[1][0]), dim=1)
            expected = actual.clone()
            for target, (_, delta), start, width in (
                ("q", packed[0], 0, 2048),
                ("v", packed[1], 3072, 1024),
            ):
                before = actual.clone()
                mutate(expected, delta, start, width)
                previous = set(codecache.PyCodeCache.modules)
                actual = compiled[target](actual, delta)
                torch.cuda.synchronize()
                if target not in kernels:
                    # Export runs a separate clone: mutation must not change the
                    # result of the numerical call or its following v operand.
                    inputs = (before.clone(), delta.clone())
                    kernels[target] = extract(
                        codecache,
                        compiled[target],
                        inputs,
                        output,
                        "strided_" + target,
                        previous,
                        elements=64 * width,
                        input_views=dict(qkv=inputs[0], delta=inputs[1]),
                        allowed_extents=(64 * width, 64 * 4096),
                    )
                difference = (actual.float() - expected.float()).abs()
                valid = torch.isfinite(actual) & torch.isfinite(expected)
                valid &= (
                    difference
                    <= TOLERANCE["absolute"] + TOLERANCE["relative"] * expected.float().abs()
                )
                untouched = torch.cat(
                    (
                        torch.arange(0, start, device="cuda"),
                        torch.arange(start + width, 4096, device="cuda"),
                    )
                )
                preserved = bool(torch.equal(actual[:, untouched], before[:, untouched]))
                index = len(cases)
                for name, value in (
                    ("qkv", before),
                    ("delta", delta),
                    ("reference", expected),
                    ("cuda", actual),
                ):
                    (output / f"strided-{index}-{name}.bin").write_bytes(
                        value.cpu().contiguous().view(torch.uint16).numpy().tobytes()
                    )
                cases.append(
                    dict(
                        index=index,
                        layer=layer,
                        target=target,
                        start=start,
                        width=width,
                        prior_index=index - 1 if target == "v" else None,
                        pass_=bool(valid.all()) and preserved,
                        untouched_columns_exact=preserved,
                        max_absolute=float(difference.max()),
                        exact=bool(torch.equal(actual, expected)),
                    )
                )
    manifest = dict(
        format="modelos-lora-strided-v1",
        producer_commit=producer,
        reference_producer_commit=mode["producer_commit"],
        settings=recipe(),
        tolerance=TOLERANCE,
        kernels=kernels,
        cases=cases,
        boundary="stock compiled in-place LoRA slice updates; native combined forward pending",
    )
    write(output / "strided.json", manifest)
    names = ["strided.json"]
    for target in ("q", "v"):
        names += [
            f"optimizer-strided_{target}{suffix}"
            for suffix in (".cubin", "-abi.json", "-triton.py")
        ]
    done = dict(
        pass_=all(c["pass_"] for c in cases),
        cases=len(cases),
        kernel_count=2,
        max_absolute=max(c["max_absolute"] for c in cases),
        tolerance=TOLERANCE,
        artifacts={name: None for name in names},
        boundary=manifest["boundary"],
    )
    write(output / "done.json", done)
    if not done["pass_"]:
        raise AssertionError("Compiled in-place LoRA slice differs from eager PyTorch")
    return done
