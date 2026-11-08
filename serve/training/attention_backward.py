"""Compile grouped causal attention backward on actual native forward values."""

from functools import partial
import json
import math
from pathlib import Path
import re


def collect_inputs(vm, probe, log):
    """Retain leased native operands after ordered GPU-to-RAM readback."""
    mode = probe["attention_inputs"]
    files = {}
    records = re.findall(r"M7_TRAINING_INPUT name=(\w+) physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1", log)
    for name, address, size, rows, width in records:
        path = vm.run_dir / f"training-attention-{name}.bf16"
        reply = vm.qmp("human-monitor-command", {"command-line":
            f"pmemsave 0x{int(address, 16):x} {size} {json.dumps(str(path))}"})
        files[name] = dict(file=path.name, bytes=int(size), shape=[int(rows), int(width)],
            observed_bytes=path.stat().st_size if path.exists() else None, qmp_reply=reply)
    result = dict(mode, files=files, compute_fenced=True, readback_fenced=True,
        completed=all(view["name"] in files and files[view["name"]]["observed_bytes"] == view["bytes"] for view in mode["views"]),
        boundary="Actual final-layer normalized/rotated QKV and attention output, copied from the current owner scratch after compute. Original scratch stays owned for serving; immutable RAM receipt survives its reuse. No reference activations substituted.")
    (vm.run_dir / "training-attention-inputs.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def attention(qkv, *, query_heads, key_value_heads, head_dim):
    import torch

    rows = qkv.shape[0]
    q_width, kv_width = query_heads * head_dim, key_value_heads * head_dim
    q = qkv[:, :q_width].reshape(rows, query_heads, head_dim).transpose(0, 1)
    k = qkv[:, q_width:q_width+kv_width].reshape(rows, key_value_heads, head_dim).transpose(0, 1)
    v = qkv[:, q_width+kv_width:].reshape(rows, key_value_heads, head_dim).transpose(0, 1)
    groups = query_heads // key_value_heads
    k = k.repeat_interleave(groups, dim=0)
    v = v.repeat_interleave(groups, dim=0)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (head_dim ** -0.5)
    positions = torch.arange(rows, device=qkv.device)
    scores = scores.masked_fill(positions[None, :] > positions[:, None], -float("inf"))
    # Match the native causal kernel's unnormalized BF16 probability operand
    # and FP32 accumulator/divisor, rather than a BF16 materialized score.
    weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    numerator = torch.matmul(weights.to(qkv.dtype).float(), v.float())
    output = (numerator / weights.sum(dim=-1, keepdim=True)).to(qkv.dtype)
    return output.transpose(0, 1).reshape(rows, q_width)


def derivative(qkv, upstream, *, query_heads, key_value_heads, head_dim):
    import torch

    function = partial(attention, query_heads=query_heads, key_value_heads=key_value_heads, head_dim=head_dim)
    _, pullback = torch.func.vjp(function, qkv)
    return pullback(upstream)[0]


def comparison(actual, expected, tolerance):
    import torch

    error = (actual.float() - expected.float()).abs()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    valid = finite & (error <= tolerance["absolute"] + tolerance["relative"] * expected.float().abs())
    maximum = float(error.max())
    return dict(elements=actual.numel(), failures=int((~valid).sum()),
        nonfinite=int((~finite).sum()), max_absolute=maximum if math.isfinite(maximum) else None,
        mismatch_rate=float((actual != expected).float().mean()),
        exact=bool(torch.equal(actual, expected)), tolerance=tolerance)


def run(config, output):
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config
    from serve.eval.result import source_identity
    from serve.training.head_backward import validate_config, TOLERANCE
    from serve.training.loss_backward import export, save_tensor
    from serve.training.reference import recipe, versions, write

    mode = validate_config(config)
    geometry = mode["configuration"]
    dimensions = dict(query_heads=geometry["num_attention_heads"],
        key_value_heads=geometry["num_key_value_heads"], head_dim=geometry["head_dim"])
    q_width = dimensions["query_heads"] * dimensions["head_dim"]
    packed_width = q_width + 2 * dimensions["key_value_heads"] * dimensions["head_dim"]
    rows = Path(mode["gradient"]).stat().st_size // (q_width * 2)
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, packages=versions(), expected_packages=recipe()["packages"],
        boundary="Stock eager/autograd and source-compiled grouped causal attention derivative on actual native rotated QKV and native output-projection Gradient. Attention native execution, norm/RoPE backward, full backbone, optimizer and eight-step curve pending.")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        qkv = torch.from_file(mode["inputs"], shared=False, size=rows * packed_width,
            dtype=torch.bfloat16).reshape(rows, packed_width).cuda()
        upstream = torch.from_file(mode["gradient"], shared=False, size=rows * q_width,
            dtype=torch.bfloat16).reshape(rows, q_width).cuda()
        native_forward = torch.from_file(mode["attention_output"], shared=False, size=rows * q_width,
            dtype=torch.bfloat16).reshape(rows, q_width).cuda()
        function = partial(attention, **dimensions)
        leaf = qkv.detach().requires_grad_(True)
        eager_forward = function(leaf)
        torch.autograd.backward(eager_forward, upstream)
        expected = leaf.grad.detach()
        compiled = torch.compile(partial(derivative, **dimensions), fullgraph=True, dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True, compile_threads=1,
                use_static_cuda_launcher=False, use_fast_triton_launcher=False,
                max_autotune=True, max_autotune_gemm_backends="TRITON",
                **{"triton.enable_persistent_tma_matmul": False, "triton.enable_host_side_tma": False,
                   "triton.use_block_ptr": False, "triton.num_decompose_k_splits": 0}):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(qkv, upstream)
            torch.cuda.synchronize()
            save_tensor(output / "attention-reference.bf16", expected)
            save_tensor(output / "attention-cuda.bf16", actual)
            save_tensor(output / "native-qkv.bf16", qkv)
            save_tensor(output / "native-upstream.bf16", upstream)
            save_tensor(output / "attention-forward.bf16", eager_forward.detach())
            description, repeated = export(codecache, previous, compiled, (qkv, upstream), output,
                input_names=("qkv", "attention_gradient"), output_name="qkv_gradient")
            numeric = comparison(actual, expected, TOLERANCE)
        manifest = dict(format="modelos-attention-gradient-compiled-v1",
            producer_commit=source_identity()["commit"], geometry=dimensions,
            input_producer_commit=source_identity()["commit"] if config.get("after_modelos") else mode["producer_commit"],
            image_producer_commit=mode["image_producer_commit"],
            arithmetic="FP32 QK; unnormalized BF16 exponential weights; FP32 PV/divisor; BF16 output",
            input_source={key: mode[key] for key in ("inputs", "gradient", "attention_output")},
            input_shape=[rows, packed_width], output_shape=[rows, packed_width],
            input_dtype="BF16", output_dtype="BF16", comparison=numeric,
            repeated_exact=bool(torch.equal(actual, repeated)),
            native_forward_comparison=comparison(eager_forward.detach(), native_forward, TOLERANCE),
            **description)
        write(output / "attention.json", manifest)
        result.update(pass_=True, comparison=numeric, repeated_exact=manifest["repeated_exact"],
            native_forward_comparison=manifest["native_forward_comparison"], programs=description["programs"],
            artifacts={path.name: None for path in output.iterdir() if path.is_file()})
        write(output / "done.json", result)
        return result
    except BaseException as error:
        result.update(error=repr(error), artifacts={path.name: None for path in output.iterdir() if path.is_file()})
        write(output / "done.json", result)
        raise
