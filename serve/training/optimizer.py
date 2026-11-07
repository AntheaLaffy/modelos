"""Compile the pinned PyTorch AdamW pointwise graph for the native interface.

Runs only in the canonical stock CUDA guest. Operations follow torch.optim's
noncapturable, unfused, non-foreach AdamW, preserving each BF16 cast. No GPU
kernel source is authored here; TorchInductor generates the Triton program.
"""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BLOCK = 8192
TOLERANCE = dict(absolute=1e-8, relative=0.01)


def validate_config(config):
    from serve.training.reference import verify

    verify(config)
    mode = config["optimizer"]
    path = Path(mode["snapshot"])
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise ValueError("Require the fixed retained optimizer tensor snapshot")
    if not re.fullmatch(r"[0-9a-f]{40}", mode["producer_commit"]):
        raise ValueError("Require the reference producer Git commit")
    return mode


def pointwise_moments(packed, settings, step):
    import torch

    _, g, m, v = packed.unbind(0)
    beta1, beta2 = settings["betas"]
    m = torch.lerp(m, g, 1 - beta1)
    v = torch.addcmul(v * beta2, g, g, value=1 - beta2)
    denominator = v.sqrt() / ((1 - beta2**step) ** 0.5)
    denominator = denominator + settings["eps"]
    return torch.stack((m, v, denominator))


def pointwise_update(packed, settings, step):
    import torch

    p, m, v, denominator = packed.unbind(0)
    # m is a real BF16 output of the preceding kernel. A fused lerp/addcdiv
    # can otherwise elide this eager rounding even with precision emulation.
    p = p * (1 - settings["lr"] * settings["weight_decay"])
    p = torch.addcdiv(p, m, denominator, value=-settings["lr"] / (1 - settings["betas"][0] ** step))
    return p.unsqueeze(0)


def comparison(actual, expected):
    import torch

    a, b = actual.float(), expected.float()
    difference = (a - b).abs()
    valid = torch.isfinite(a) & torch.isfinite(b)
    valid &= difference <= TOLERANCE["absolute"] + TOLERANCE["relative"] * b.abs()
    valid &= (b != 0) | (a == 0)
    result = dict(
        pass_=bool(valid.all()),
        failures=int((~valid).sum()),
        elements=actual.numel(),
        max_absolute=float(difference.max()),
        exact=bool(torch.equal(actual, expected)),
        tolerance=TOLERANCE,
    )
    return result


def run(config, output):
    from serve.training.reference import recipe, versions, write

    from serve.eval.result import source_identity

    producer = source_identity()["commit"]  # Fail before GPU work if missing.
    mode = validate_config(config)
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    if versions() != recipe()["packages"] or not torch.cuda.is_available():
        raise ValueError("Pinned stock training CUDA environment unavailable")
    output = Path(output)
    output.mkdir()
    settings = recipe()["optimizer"]
    cases = []
    torch.set_num_threads(4)
    compiled_stages = {
        "moments": torch.compile(
            lambda packed: pointwise_moments(packed, settings, 2), fullgraph=True, dynamic=False
        ),
        "update": torch.compile(
            lambda packed: pointwise_update(packed, settings, 2), fullgraph=True, dynamic=False
        ),
    }
    artifacts = {}
    # Export needs Triton's CompiledKernel, not host static/fast wrappers.
    with compiler_config.patch(
        emulate_precision_casts=True,
        compile_threads=1,
        use_static_cuda_launcher=False,
        use_fast_triton_launcher=False,
    ):
        with safe_open(mode["snapshot"], framework="pt", device="cpu") as snapshot:
            for layer in range(28):
                for target in ("q", "v"):
                    adapter = f"model.layers.{layer}.self_attn.{target}_proj"
                    for parameter in ("a", "b"):
                        prefix = adapter + "." + parameter
                        tensors = [
                            snapshot.get_tensor(prefix + suffix).flatten()
                            for suffix in (
                                ".before",
                                ".gradient",
                                ".optimizer_before.exp_avg",
                                ".optimizer_before.exp_avg_sq",
                                ".after",
                                ".optimizer_after.exp_avg",
                                ".optimizer_after.exp_avg_sq",
                            )
                        ]
                        before = snapshot.get_tensor(prefix + ".optimizer_before.step").item()
                        after = snapshot.get_tensor(prefix + ".optimizer_after.step").item()
                        if (
                            before != 1
                            or after != 2
                            or any(t.dtype != torch.bfloat16 for t in tensors)
                        ):
                            raise ValueError("Changed second-Step AdamW snapshot")
                        count = tensors[0].numel()
                        if count % BLOCK or any(t.numel() != count for t in tensors):
                            raise ValueError("Changed adapter optimizer extent")
                        for start in range(0, count, BLOCK):
                            packed = torch.stack([t[start : start + BLOCK] for t in tensors[:4]])
                            expected = torch.stack([t[start : start + BLOCK] for t in tensors[4:]])
                            denominator = expected[2].sqrt() / (
                                (1 - settings["betas"][1] ** 2) ** 0.5
                            )
                            denominator = denominator + settings["eps"]
                            first_expected = torch.stack((expected[1], expected[2], denominator))
                            for stage in ("moments", "update"):
                                index = len(cases)
                                device_input = packed.cuda()
                                previous_modules = set(codecache.PyCodeCache.modules)
                                actual = compiled_stages[stage](device_input)
                                torch.cuda.synchronize()
                                if stage not in artifacts:
                                    artifacts[stage] = extract(
                                        codecache,
                                        compiled_stages[stage],
                                        device_input,
                                        output,
                                        stage,
                                        previous_modules,
                                    )
                                actual = actual.cpu()
                                for name, tensor in [
                                    ("input", packed),
                                    (
                                        "reference",
                                        first_expected if stage == "moments" else expected[:1],
                                    ),
                                    ("cuda", actual),
                                ]:
                                    (output / f"optimizer-{index}-{name}.bin").write_bytes(
                                        tensor.contiguous().view(torch.uint16).numpy().tobytes()
                                    )
                                cases.append(
                                    dict(
                                        index=index,
                                        adapter=adapter,
                                        parameter=parameter,
                                        offset=start,
                                        stage=stage,
                                        prior_index=index - 1 if stage == "update" else None,
                                        prior_prefix=BLOCK * 2 if stage == "update" else 0,
                                        elements=BLOCK,
                                        comparison=comparison(
                                            actual,
                                            first_expected if stage == "moments" else expected[:1],
                                        ),
                                    )
                                )
                                if stage == "moments":
                                    # CPU transport of actual device bytes only. Native
                                    # execution must make this same causal connection.
                                    packed = torch.cat((packed[:1], actual), dim=0)
    passed = all(c["comparison"]["pass_"] for c in cases)
    manifest = dict(
        format="modelos-adamw-compiled-v2",
        producer_commit=producer,
        reference_snapshot=mode["snapshot"],
        reference_producer_commit=mode["producer_commit"],
        torch_source=str(Path(torch.__file__).parent / "optim/adam.py"),
        settings=settings,
        step=2,
        tolerance=TOLERANCE,
        kernels=artifacts,
        cases=cases,
        boundary="TorchInductor AdamW component on actual second-Step tensors; no native optimizer or training loss curve",
    )
    write(output / "optimizer.json", manifest)
    done = dict(
        pass_=passed,
        cases=len(cases),
        kernel_count=2,
        tolerance=TOLERANCE,
        max_absolute=max(c["comparison"]["max_absolute"] for c in cases),
        exact_cases=sum(c["comparison"]["exact"] for c in cases),
        artifacts={
            name: None
            for name in [
                "optimizer.json",
                "optimizer-moments.cubin",
                "optimizer-update.cubin",
                "optimizer-moments-triton.py",
                "optimizer-update-triton.py",
            ]
        },
        boundary=manifest["boundary"],
    )
    write(output / "done.json", done)
    if not passed:
        failed = next(c for c in cases if not c["comparison"]["pass_"])
        raise AssertionError("Compiled AdamW differs from PyTorch: " + json.dumps(failed))
    return done


def extract(
    codecache,
    compiled,
    device_input,
    output,
    stage,
    previous_modules,
    *,
    elements=BLOCK,
    input_views=None,
    allowed_extents=None,
):
    candidates = []
    for module in codecache.PyCodeCache.modules:
        if module in previous_modules:
            continue
        for value in vars(module).values():
            if getattr(value, "compile_results", None) and getattr(value, "fn", None):
                if all(value is not other for other in candidates):
                    candidates.append(value)
    if len(candidates) != 1 or len(candidates[0].compile_results) != 1:
        descriptions = [
            dict(entry=x.fn.__name__, configurations=len(x.compile_results)) for x in candidates
        ]
        write_abi(
            output,
            stage,
            dict(
                error="Expected one generated pointwise optimizer kernel", candidates=descriptions
            ),
        )
        (output / f"optimizer-{stage}-triton.py").write_text(
            "\n\n".join(x.fn.src for x in candidates)
        )
        raise ValueError(
            f"Optimizer stage {stage}: expected one kernel/configuration, got {descriptions}"
        )
    runner = candidates[0]
    result = runner.compile_results[0]
    kernel = result.kernel
    (output / f"optimizer-{stage}.cubin").write_bytes(kernel.asm["cubin"])
    # Retain generated source before ABI/numeric checks, including failures.
    (output / f"optimizer-{stage}-triton.py").write_text(runner.fn.src + "\n")
    captured = []
    original = runner.run

    def inspect_arguments(*args, **kwargs):
        captured.append(args)
        return original(*args, **kwargs)

    runner.run = inspect_arguments
    try:
        second = compiled(*device_input) if input_views is not None else compiled(device_input)
        import torch

        torch.cuda.synchronize()
    finally:
        runner.run = original
    if len(captured) != 1:
        raise ValueError("Expected one optimizer call in the compiled wrapper")
    parameters = []
    descriptions = []
    extent = None
    for arg in captured[0]:
        if isinstance(arg, torch.Tensor):
            descriptor = None
            views = (
                [(name, tensor, 0) for name, tensor in input_views.items()]
                if input_views is not None
                else [("input", device_input, 0)]
            )
            for name, tensor, guard in [*views, ("output", second, 128)]:
                offset = arg.data_ptr() - tensor.data_ptr()
                if (
                    arg.dtype == torch.bfloat16
                    and 0 <= offset
                    and offset + arg.numel() * arg.element_size()
                    <= tensor.numel() * tensor.element_size()
                    and arg.is_contiguous()
                ):
                    descriptor = dict(buffer=name, add=guard + offset, bytes=8)
                    break
            descriptions.append(
                dict(
                    shape=list(arg.shape),
                    stride=list(arg.stride()),
                    dtype=str(arg.dtype),
                    semantic=descriptor,
                )
            )
            if descriptor is None:
                write_abi(output, stage, descriptions)
                raise ValueError("Unexpected hidden optimizer tensor operand")
            parameters.append(descriptor)
        elif type(arg) is int:
            if arg not in (allowed_extents or (elements, 3 * elements)):
                raise ValueError("Unexpected optimizer pointwise extent")
            parameters.append(dict(i32=arg, bytes=4))
            descriptions.append(dict(i32=arg))
            extent = arg
        else:
            raise ValueError("Unexpected optimizer ABI argument")
    write_abi(output, stage, descriptions)
    buffers = {x["buffer"] for x in parameters if "buffer" in x}
    required = set(input_views) if input_views is not None else {"input", "output"}
    if extent is None or buffers != required:
        raise ValueError("Optimizer ABI must cover declared input and output views")
    if kernel.metadata.global_scratch_size or kernel.metadata.profile_scratch_size:
        raise ValueError("Optimizer scratch storage requires explicit model objects")
    parameters += [dict(u64=0, bytes=8), dict(u64=0, bytes=8)]
    block = result.config.kwargs["XBLOCK"]
    artifact = dict(
        entry=kernel.metadata.name,
        cubin=f"optimizer-{stage}.cubin",
        parameters=parameters,
        grid=[(extent + block - 1) // block, 1, 1],
        block=[kernel.metadata.num_warps * 32, 1, 1],
        dynamic_shared=kernel.metadata.shared,
        elements=elements,
        input_bytes=sum(t.numel() * t.element_size() for t in input_views.values())
        if input_views is not None
        else device_input.numel() * device_input.element_size(),
        output_bytes=second.numel() * second.element_size(),
        bf16_intermediate_casts=True,
    )
    write_abi(output, stage, dict(operands=descriptions, kernel=artifact))
    return artifact


def write_abi(output, stage, descriptions):
    # Shape/semantic offsets only; do not retain CUDA addresses or cache keys.
    (output / f"optimizer-{stage}-abi.json").write_text(json.dumps(descriptions, indent=2) + "\n")


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(run(config, Path(sys.argv[2]))))
