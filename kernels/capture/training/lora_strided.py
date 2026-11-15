"""Learn stock-compiled in-place q/v slice update ABIs, never a launch replay."""

from pathlib import Path

TOLERANCE = dict(absolute=1e-6, relative=0.02)


def mutate(qkv, delta, start, width, scale):
    qkv[:, start : start + width].add_(delta * scale)
    return qkv


def run(config, output, packed_source):
    from eval.result import source_identity
    from kernels.capture.training.reference import verify, write
    from kernels.capture.training.optimizer import extract, validate_config
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache, config as compiler_config

    producer = source_identity()["commit"]
    settings = verify(config)["settings"]
    scale = settings["alpha"] / settings["rank"]
    mode = validate_config(dict(config, optimizer=config["lora_scale_add"]))
    output, packed_source = Path(output), Path(packed_source)
    output.mkdir()
    kernels, cases = {}, []
    model = Path(config["manifest"]).parent / "model" / "model.safetensors"
    # One packed q|k|v row of the model's own geometry: q then k then v.
    with safe_open(model, framework="pt", device="cpu") as geometry:
        shapes = {kind: geometry.get_slice(f"model.layers.0.self_attn.{kind}_proj.weight").get_shape()
                  for kind in ("q", "k", "v")}
    starts = {"q": 0, "k": shapes["q"][0], "v": shapes["q"][0] + shapes["k"][0]}
    widths = {kind: shapes[kind][0] for kind in shapes}
    packed_width = sum(widths.values())
    compiled = {
        target: torch.compile(
            lambda x, d, start=starts[target], width=widths[target]:
            mutate(x, d, start, width, scale),
            fullgraph=True, dynamic=False)
        for target in ("q", "v")
    }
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
        layers = len({name.split(".")[2] for name in snapshot.keys()
                      if name.startswith("model.layers.")})
        for layer in range(layers):
            packed = []
            for i, width in ((layer * 2, widths["q"]), (layer * 2 + 1, widths["v"])):
                raw = bytearray((packed_source / f"lora-pointwise-{i}-input.bin").read_bytes())
                tensor = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(4, -1)
                packed.append(
                    (
                        tensor[0, : 64 * width].reshape(64, width).clone().cuda(),
                        tensor[1, : 64 * width].reshape(64, width).clone().cuda(),
                    )
                )
            adapter = f"model.layers.{layer}.self_attn"
            x = snapshot.get_tensor(adapter + ".q_proj.x").reshape(64, -1).cuda()
            k = torch.nn.functional.linear(x, weights.get_tensor(adapter + ".k_proj.weight").cuda())
            actual = torch.cat((packed[0][0], k, packed[1][0]), dim=1)
            expected = actual.clone()
            for target, (_, delta), start, width in (
                ("q", packed[0], starts["q"], widths["q"]),
                ("v", packed[1], starts["v"], widths["v"]),
            ):
                before = actual.clone()
                mutate(expected, delta, start, width, scale)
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
                        torch.arange(start + width, packed_width, device="cuda"),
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
        settings=settings,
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
        pass_=True,
        comparison_pass=all(c["pass_"] for c in cases),
        cases=len(cases),
        kernel_count=2,
        max_absolute=max(c["max_absolute"] for c in cases),
        tolerance=TOLERANCE,
        artifacts={name: None for name in names},
        boundary=manifest["boundary"],
    )
    write(output / "done.json", done)
    return done
