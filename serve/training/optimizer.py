"""Compile the pinned PyTorch AdamW pointwise graph for the native interface.

Runs only in the canonical stock CUDA guest. Operations follow torch.optim's
noncapturable, unfused, non-foreach AdamW, preserving each BF16 cast. No GPU
kernel source is authored here; TorchInductor generates the Triton program.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BLOCK = 8192
TOLERANCE = dict(absolute=1e-8, relative=0.01)


def validate_config(config):
    from serve.training.reference import verify

    verify(config)
    return config["optimizer"]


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
    from serve.training.reference import verify, versions, write

    from serve.eval.result import source_identity

    producer = source_identity()["commit"]
    reference = verify(config)
    mode = validate_config(config)
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    output = Path(output)
    output.mkdir()
    settings = reference["settings"]["optimizer"]
    cases = []
    torch.set_num_threads(4)
    compiled_stages = {}
    artifacts = {}
    artifact_names = {}
    # Export needs Triton's CompiledKernel, not host static/fast wrappers.
    with compiler_config.patch(
        emulate_precision_casts=True,
        compile_threads=1,
        use_static_cuda_launcher=False,
        use_fast_triton_launcher=False,
    ):
        with safe_open(mode["snapshot"], framework="pt", device="cpu") as snapshot:
            # Tensor names, extents and step scalars belong to the retained
            # reference. Different adapter shapes reuse a compiled size/step
            # variant; the final partial chunk has its own observed ABI.
            names = sorted(name[:-len(".before")] for name in snapshot.keys()
                           if name.endswith(".before"))
            observed_steps = {}
            for prefix in names:
                adapter, _, parameter = prefix.rpartition(".")
                tensors = [snapshot.get_tensor(prefix + suffix).flatten()
                    for suffix in (".before", ".gradient", ".optimizer_before.exp_avg",
                        ".optimizer_before.exp_avg_sq", ".after",
                        ".optimizer_after.exp_avg", ".optimizer_after.exp_avg_sq")]
                before = snapshot.get_tensor(prefix + ".optimizer_before.step").item()
                after = snapshot.get_tensor(prefix + ".optimizer_after.step").item()
                observed_steps[prefix] = dict(before=before, after=after)
                count = tensors[0].numel()
                if any(t.numel() != count for t in tensors):
                    raise ValueError("Optimizer parameter/moment extents differ: " + prefix)
                for start in range(0, count, BLOCK):
                    elements = min(BLOCK, count-start)
                    packed = torch.stack([t[start:start+elements] for t in tensors[:4]])
                    expected = torch.stack([t[start:start+elements] for t in tensors[4:]])
                    denominator = expected[2].sqrt() / ((1-settings["betas"][1]**after)**0.5)
                    denominator = denominator + settings["eps"]
                    first_expected = torch.stack((expected[1],expected[2],denominator))
                    for stage, function in (("moments",pointwise_moments),("update",pointwise_update)):
                        key = (stage, after, elements)
                        if key not in compiled_stages:
                            compiled_stages[key] = torch.compile(
                                lambda value, function=function, step=after: function(value,settings,step),
                                fullgraph=True,dynamic=False)
                        compiled = compiled_stages[key]
                        index = len(cases)
                        device_input = packed.cuda()
                        previous_modules = set(codecache.PyCodeCache.modules)
                        actual = compiled(device_input)
                        torch.cuda.synchronize()
                        if key not in artifact_names:
                            artifact_names[key] = stage if stage not in artifacts else f"{stage}-step{after:g}-elements{elements}"
                        artifact = artifact_names[key]
                        if artifact not in artifacts:
                            artifacts[artifact] = extract(codecache,compiled,device_input,
                                output,artifact,previous_modules,elements=elements)
                        actual = actual.cpu()
                        for name,tensor in (("input",packed),("reference",first_expected if stage=="moments" else expected[:1]),("cuda",actual)):
                            (output/f"optimizer-{index}-{name}.bin").write_bytes(
                                tensor.contiguous().view(torch.uint16).numpy().tobytes())
                        cases.append(dict(index=index,adapter=adapter,parameter=parameter,offset=start,
                            stage=stage,kernel=artifact,step=after,prior_index=index-1 if stage=="update" else None,
                            prior_prefix=elements*2 if stage=="update" else 0,elements=elements,
                            comparison=comparison(actual,first_expected if stage=="moments" else expected[:1])))
                        if stage=="moments":
                            # Transport actual device bytes into the update,
                            # preserving the eager BF16 moment rounding.
                            packed = torch.cat((packed[:1],actual),dim=0)
    passed = all(c["comparison"]["pass_"] for c in cases)
    manifest = dict(
        format="modelos-adamw-compiled-v2",
        producer_commit=producer,
        reference_snapshot=mode["snapshot"],
        reference_producer_commit=mode["producer_commit"],
        torch_source=str(Path(torch.__file__).parent / "optim/adam.py"),
        settings=settings,
        optimizer_steps=observed_steps,
        step=next(iter(observed_steps.values()))["after"] if len({s["after"] for s in observed_steps.values()})==1 else None,
        packages=versions(), expected_packages=reference["packages"],
        tolerance=TOLERANCE,
        kernels=artifacts,
        cases=cases,
        boundary="TorchInductor AdamW component on retained parameter, gradient and moment tensors at their recorded optimizer steps; no native optimizer or training loss curve",
    )
    write(output / "optimizer.json", manifest)
    done = dict(
        pass_=True,
        comparison_pass=passed,
        cases=len(cases),
        kernel_count=len(artifacts),
        tolerance=TOLERANCE,
        max_absolute=max(c["comparison"]["max_absolute"] for c in cases),
        exact_cases=sum(c["comparison"]["exact"] for c in cases),
        artifacts={path.name:None for path in output.iterdir() if path.is_file()},
        boundary=manifest["boundary"],
    )
    write(output / "done.json", done)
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
