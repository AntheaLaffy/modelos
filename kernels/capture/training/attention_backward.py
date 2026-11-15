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
        boundary="Actual final-layer forward operands, including normalized/rotated QKV and attention output from owned scratch, and raw QKV from the owner training activation tape. Immutable CPU receipt survives scratch reuse and tape retirement; no reference activations substituted.")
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


def qk_norm_rope(raw, query_weight, key_weight, rope, *, query_heads, key_value_heads, head_dim, epsilon):
    """Differentiate the native BF16 RMSNorm store and split-half rotation."""
    import torch

    rows=raw.shape[0]
    query_width=query_heads*head_dim
    key_width=key_value_heads*head_dim
    def transform(values, weight, heads):
        values=values.reshape(rows,heads,head_dim).float()
        normalized=(values*torch.rsqrt(values.square().mean(-1,keepdim=True)+epsilon)*weight.float()).to(raw.dtype).float()
        low,high=normalized.chunk(2,dim=-1)
        cosine,sine=rope.chunk(2,dim=-1)
        cosine,sine=cosine[:,None,:],sine[:,None,:]
        return torch.cat((low*cosine-high*sine,high*cosine+low*sine),dim=-1).to(raw.dtype).reshape(rows,heads*head_dim)
    return torch.cat((transform(raw[:,:query_width],query_weight,query_heads),
        transform(raw[:,query_width:query_width+key_width],key_weight,key_value_heads),
        raw[:,query_width+key_width:]),dim=-1)


def qk_norm_rope_derivative(raw, upstream, query_weight, key_weight, rope, **dimensions):
    import torch
    _,pullback=torch.func.vjp(lambda x:qk_norm_rope(x,query_weight,key_weight,rope,**dimensions),raw)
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
    from eval.result import source_identity
    from kernels.capture.training.head_backward import validate_config, TOLERANCE
    from kernels.capture.training.loss_backward import export, save_tensor
    from kernels.capture.training.reference import recipe, versions, write

    mode = validate_config(config)
    geometry = mode["configuration"]
    normalization=mode["operation"]=="qk_norm_rope"
    prefix="qk_norm_rope" if normalization else "attention"
    dimensions = dict(query_heads=geometry["num_attention_heads"],
        key_value_heads=geometry["num_key_value_heads"], head_dim=geometry["head_dim"])
    q_width = dimensions["query_heads"] * dimensions["head_dim"]
    packed_width = q_width + 2 * dimensions["key_value_heads"] * dimensions["head_dim"]
    rows = Path(mode["gradient"]).stat().st_size // ((packed_width if normalization else q_width) * 2)
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, packages=versions(), expected_packages=recipe()["packages"],
        boundary=f"Stock eager/autograd and source-compiled {prefix} derivative on actual native forward operands and native upstream Gradient. Native full backbone, optimizer and eight-step curve pending.")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        qkv = torch.from_file(mode["inputs"], shared=False, size=rows * packed_width,
            dtype=torch.bfloat16).reshape(rows, packed_width).cuda()
        upstream = torch.from_file(mode["gradient"], shared=False, size=rows * (packed_width if normalization else q_width),
            dtype=torch.bfloat16).reshape(rows, packed_width if normalization else q_width).cuda()
        native_forward = torch.from_file(mode["attention_output"], shared=False, size=rows * (packed_width if normalization else q_width),
            dtype=torch.bfloat16).reshape(rows, packed_width if normalization else q_width).cuda()
        arguments=(qkv,upstream)
        names=("qkv","attention_gradient")
        metadata={}
        function=partial(attention,**dimensions)
        backward=partial(derivative,**dimensions)
        if normalization:
            image=json.loads(Path(mode["image"]).read_text())
            layer=geometry["num_hidden_layers"]-1
            weights=[next(t for t in image["layout"]["tensors"] if t["name"]==f"model.layers.{layer}.self_attn.{kind}_norm.weight") for kind in ("q","k")]
            def read_weight(tensor):
                mapped=torch.from_file(mode["payload"],shared=False,size=(tensor["offset"]+tensor["bytes"])//2,dtype=torch.bfloat16)
                return mapped[tensor["offset"]//2:].cuda()
            query_weight,key_weight=map(read_weight,weights)
            offset=image["layout"]["rope_offset"]
            mapped=torch.from_file(mode["payload"],shared=False,size=offset//4+rows*dimensions["head_dim"],dtype=torch.float32)
            rope=mapped[offset//4:].reshape(rows,dimensions["head_dim"]).cuda()
            dimensions=dict(dimensions,epsilon=geometry["rms_norm_eps"])
            function=lambda x:qk_norm_rope(x,query_weight,key_weight,rope,**dimensions)
            backward=partial(qk_norm_rope_derivative,**dimensions)
            arguments=(qkv,upstream,query_weight,key_weight,rope)
            names=("raw_qkv","qkv_gradient","query_weight","key_weight","rope")
            receipt=json.loads(Path(mode["inputs_receipt"]).read_text())
            raw_view=next(view for view in receipt["views"] if view["name"]=="raw_qkv")
            metadata=dict(weights=weights,rope=dict(offset=offset,bytes=rows*dimensions["head_dim"]*4),raw_tape_offset=raw_view["offset"])
        leaf = qkv.detach().requires_grad_(True)
        eager_forward = function(leaf)
        torch.autograd.backward(eager_forward, upstream)
        expected = leaf.grad.detach()
        compiled = torch.compile(backward, fullgraph=True, dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True, compile_threads=1,
                use_static_cuda_launcher=False, use_fast_triton_launcher=False,
                max_autotune=True, max_autotune_gemm_backends="TRITON",
                **{"triton.enable_persistent_tma_matmul": False, "triton.enable_host_side_tma": False,
                   "triton.use_block_ptr": False, "triton.num_decompose_k_splits": 0}):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(*arguments)
            torch.cuda.synchronize()
            save_tensor(output / f"{prefix}-reference.bf16", expected)
            save_tensor(output / f"{prefix}-cuda.bf16", actual)
            save_tensor(output / "native-qkv.bf16", qkv)
            save_tensor(output / "native-upstream.bf16", upstream)
            save_tensor(output / f"{prefix}-forward.bf16", eager_forward.detach())
            description, repeated = export(codecache, previous, compiled, arguments, output,
                input_names=names, output_name="raw_qkv_gradient" if normalization else "qkv_gradient")
            numeric = comparison(actual, expected, TOLERANCE)
        manifest = dict(format=f"modelos-{prefix}-gradient-compiled-v1",
            producer_commit=source_identity()["commit"], geometry=dimensions,
            input_producer_commit=source_identity()["commit"] if config.get("after_modelos") else mode["producer_commit"],
            image_producer_commit=mode["image_producer_commit"],
            arithmetic="FP32 RMSNorm; BF16 intermediate; FP32 split-half rotation; BF16 output" if normalization else "FP32 QK; unnormalized BF16 exponential weights; FP32 PV/divisor; BF16 output",
            input_source={key: mode[key] for key in ("inputs", "gradient", "attention_output")},
            input_shape=[rows, packed_width], output_shape=[rows, packed_width],
            input_dtype="BF16", output_dtype="BF16", comparison=numeric,
            repeated_exact=bool(torch.equal(actual, repeated)),
            native_forward_comparison=comparison(eager_forward.detach(), native_forward, TOLERANCE),
            **metadata, **description)
        write(output / f"{prefix}.json", manifest)
        result.update(pass_=True, comparison=numeric, repeated_exact=manifest["repeated_exact"],
            native_forward_comparison=manifest["native_forward_comparison"], programs=description["programs"],
            artifacts={path.name: None for path in output.iterdir() if path.is_file()})
        write(output / "done.json", result)
        return result
    except BaseException as error:
        result.update(error=repr(error), artifacts={path.name: None for path in output.iterdir() if path.is_file()})
        write(output / "done.json", result)
        raise
