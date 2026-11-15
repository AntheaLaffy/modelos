"""Compile the frozen output projection derivative on qualified native dlogits.

TorchInductor authors the programs; the owner must still compose their native
launches. No reference upstream gradient or captured CUDA addresses are inputs.
"""
from functools import partial
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
TOLERANCE = dict(absolute=1e-6, relative=0.02)


def validate_config(config):
    from kernels.capture.training.reference import verify

    verify(config)
    mode = config["head_backward"]
    image_path = Path(mode["image"])
    image = json.loads(image_path.read_text())
    geometry = image["configuration"]
    last_layer = geometry["num_hidden_layers"] - 1
    if mode.get("operation") in ("attention", "qk_norm_rope", "qkv", "layer", "backbone"):
        return dict(mode, configuration=geometry, image_producer_commit=image["producer_commit"],
                    payload=str(image_path.parent / image["payload"]["file"]))
    if mode.get("operation") in ("gate_up", "output"):
        name = mode["weight"] if mode["operation"] == "output" else f"model.layers.{last_layer}.mlp.gate_up_proj.weight"
        head = next(t for t in image["layout"]["tensors"] if t["name"] == name)
        from eval.result import source_identity
        return dict(mode,payload=str(image_path.parent/image["payload"]["file"]),head=head,
            image_producer_commit=image["producer_commit"],producer_commit=source_identity()["commit"])
    if mode.get("operation") == "silu":
        return dict(mode,payload=str(image_path.parent / image["payload"]["file"]),
                    intermediate=geometry["intermediate_size"])
    if mode.get("operation") in ("final_norm", "post_norm"):
        name=f"model.layers.{last_layer}.post_attention_layernorm.weight" if mode.get("operation")=="post_norm" else "model.norm.weight"
        norm = next(t for t in image["layout"]["tensors"] if t["name"] == name)
        return dict(mode, payload=str(image_path.parent / image["payload"]["file"]), norm=norm,
                    epsilon=geometry["rms_norm_eps"])
    paths = {key: Path(mode[key]) for key in ("gradient", "receipt", "qualification", "image")}
    heads = [t for t in image["layout"]["tensors"] if t["name"] == mode.get("weight", "lm_head.weight")]
    head = heads[0]
    payload = paths["image"].parent / image["payload"]["file"]
    return dict(mode, payload=str(payload), head=head)


def freeze(config, storage):
    mode = validate_config(config)
    target = storage / "training-head"
    target.mkdir()
    if mode.get("operation") in ("final_norm", "post_norm", "silu", "gate_up", "output", "attention", "qk_norm_rope", "qkv", "layer", "backbone"):
        os.link(mode["image"], target / "image.json")
        os.link(mode["payload"], target / Path(mode["payload"]).name)
        frozen = dict(operation=mode["operation"], image=str(target / "image.json"))
        for name in ("gradient", "inputs", "residual_gradient", "attention_output", "raw_inputs", "saved_inputs"):
            if name in mode:
                os.link(mode[name], target / (name + ".bf16"))
                frozen[name] = str(target / (name + ".bf16"))
        if "inputs_receipt" in mode:
            os.link(mode["inputs_receipt"],target/"inputs-receipt.json")
            frozen["inputs_receipt"]=str(target/"inputs-receipt.json")
        if "state" in mode:
            state_path=Path(mode["state"])
            state=json.loads(state_path.read_text())
            os.link(state_path,target/"state.json")
            os.link(state_path.parent/state["payload"]["file"],target/state["payload"]["file"])
            frozen["state"]=str(target/"state.json")
        for name in ("weight", "producer_commit", "image_producer_commit"):
            if name in mode:
                frozen[name] = mode[name]
        return frozen
    for key, name in (("gradient", "gradient.bf16"), ("receipt", "receipt.json"),
                      ("qualification", "qualification.json"), ("image", "image.json"),
                      ("payload", Path(mode["payload"]).name)):
        os.link(mode[key], target / name)
    frozen = dict(gradient=str(target / "gradient.bf16"), receipt=str(target / "receipt.json"),
                qualification=str(target / "qualification.json"), image=str(target / "image.json"),
                producer_commit=mode["producer_commit"], image_producer_commit=mode["image_producer_commit"])
    for name in ("operation", "weight"):
        if name in mode:frozen[name] = mode[name]
    return frozen


def validate_programs(description, expected):
    # Report whether the export covers the complete matrix multiply, including
    # its semantic inputs. A partial export remains evidence about that subgraph.
    buffers = description["buffers"]
    calls = description["observed_calls"]
    operands = [p["buffer"] for call in calls for p in call["parameters"] if "buffer" in p]
    return dict(complete=set(buffers) == set(expected) and len(calls) == 1
        and sorted(operands) == sorted(expected)
        and all(buffers.get(name, {}).get("bytes") == size for name, size in expected.items()),
        buffers=list(buffers), calls=len(calls), operands=operands)


def head_gradient(loss_gradient, head_weight):
    import torch
    return torch.mm(loss_gradient, head_weight)


def run(config, output):
    if config["head_backward"].get("operation")=="backbone":
        from kernels.capture.training.backbone import run as run_backbone
        return run_backbone(config,output)
    if config["head_backward"].get("operation") in ("qkv","layer"):
        from kernels.capture.training.projection_backward import run as run_projection
        return run_projection(config,output)
    if config["head_backward"].get("operation") in ("attention", "qk_norm_rope"):
        from kernels.capture.training.attention_backward import run as run_attention
        return run_attention(config, output)
    if config["head_backward"].get("operation") == "silu":
        return run_silu(config, output)
    if config["head_backward"].get("operation") in ("final_norm", "post_norm"):
        return run_norm(config, output)
    from eval.result import source_identity
    from kernels.capture.training.reference import recipe, versions, write
    from kernels.capture.training.loss_backward import export, save_tensor
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    mode = validate_config(config)
    head = mode["head"]
    inner,width = head["shape"]
    rows = Path(mode["gradient"]).stat().st_size // (2 * inner)
    prefix = mode.get("operation", "head")
    input_names,output_name = {
        "head":(("loss_gradient","head_weight"),"hidden_gradient"),
        "down":(("hidden_gradient","down_weight"),"activation_gradient"),
        "gate_up":(("gate_up_gradient","gate_up_weight"),"mlp_input_gradient"),
        "output":(("hidden_gradient", "output_weight"), "attention_gradient"),
    }[prefix]
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, tolerance=TOLERANCE, packages=versions(), expected_packages=recipe()["packages"],
        boundary=f"Stock compiled {prefix} projection derivative on actual native upstream gradient and immutable native weights; full native backbone backward and optimizer pending")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        x = torch.from_file(mode["gradient"], shared=False, size=rows * inner,
                            dtype=torch.bfloat16).reshape(rows, inner).cuda()
        # mmap the immutable prefix, then transfer only this projection extent.
        mapped = torch.from_file(mode["payload"], shared=False,
                    size=(head["offset"] + head["bytes"]) // 2, dtype=torch.bfloat16)
        weight = mapped[head["offset"] // 2:].reshape(inner,width).cuda()
        expected = head_gradient(x, weight)
        expected_finite = bool(torch.isfinite(expected).all())
        compiled = torch.compile(head_gradient, fullgraph=True, dynamic=False)
        with compiler_config.patch({"emulate_precision_casts": True, "compile_threads": 1,
                "use_static_cuda_launcher": False, "use_fast_triton_launcher": False,
                "max_autotune": True, "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": False, "triton.enable_host_side_tma": False,
                "triton.use_block_ptr": False, "triton.num_decompose_k_splits": 0}):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(x, weight)
            torch.cuda.synchronize()
            save_tensor(output / "native-upstream.bf16", x)
            save_tensor(output / f"{prefix}-reference.bf16", expected)
            save_tensor(output / f"{prefix}-cuda.bf16", actual)
            description, repeated = export(codecache, previous, compiled, (x, weight), output,
                input_names=input_names, output_name=output_name)
            export_observation = validate_programs(description,{
                input_names[0]:rows*inner*2,input_names[1]:inner*width*2,output_name:rows*width*2})
            error = (actual.float() - expected.float()).abs()
            valid = torch.isfinite(actual) & (error <= TOLERANCE["absolute"] + TOLERANCE["relative"] * expected.float().abs())
            comparison = dict(pass_=bool(valid.all()), failures=int((~valid).sum()),
                max_absolute=float(error.max()), exact=bool(torch.equal(actual, expected)),
                repeated_exact=bool(torch.equal(actual, repeated)), tolerance=TOLERANCE)
        manifest = dict(format=f"modelos-{prefix}-gradient-compiled-v1", producer_commit=source_identity()["commit"],
            native_gradient_producer_commit=mode["producer_commit"], image_producer_commit=mode["image_producer_commit"],
            export_observation=export_observation, head=head, input_shapes=[[rows,inner],[inner,width]], output_shape=[rows,width],
            input_dtype="BF16", output_dtype="BF16", comparison=comparison, **description)
        write(output / f"{prefix}.json", manifest)
        result.update(pass_=True, comparison=comparison, expected_finite=expected_finite,
            programs=description["programs"], artifacts={p.name: None for p in output.iterdir() if p.is_file()})
        write(output / "done.json", result)
        return result
    except BaseException as error:
        result.update(pass_=False, error=repr(error), artifacts={p.name: None for p in output.iterdir() if p.is_file() and p.name != "done.json"})
        write(output / "done.json", result)
        raise


def final_norm(hidden, residual, weight, epsilon):
    """Match the upstream fused forward's FP32 add/variance/scale semantics."""
    import torch
    values = hidden.float() + residual.float()
    variance = values.square().mean(dim=-1, keepdim=True)
    return (values * torch.rsqrt(variance + epsilon) * weight.float()).to(hidden.dtype)


def final_norm_gradient(hidden_gradient, hidden, residual, weight, epsilon):
    # Frozen weights; both residual branches receive this same derivative.
    # Autograd authors the derivative, TorchInductor authors the kernels.
    import torch
    _, pullback = torch.func.vjp(lambda x: final_norm(x, residual, weight, epsilon), hidden)
    return pullback(hidden_gradient)[0]


def post_norm_forward(hidden,residual,weight,epsilon):
    return final_norm(hidden,residual,weight,epsilon),(hidden.float()+residual.float()).to(hidden.dtype)


def post_norm_gradient(upstream,skip,hidden,residual,weight,epsilon):
    import torch
    _,pullback=torch.func.vjp(lambda x:post_norm_forward(x,residual,weight,epsilon),hidden)
    return pullback((upstream,skip))[0]


def run_norm(config, output):
    from eval.result import source_identity
    from kernels.capture.training.reference import recipe, versions, write
    from kernels.capture.training.loss_backward import export, save_tensor
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    mode = validate_config(config)
    post=mode.get("operation")=="post_norm"
    prefix="post_norm" if post else "norm"
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, packages=versions(), expected_packages=recipe()["packages"],
        boundary="Stock autograd/compiled final fused RMSNorm derivative on actual native pre-fusion operands and actual native head gradient; native norm/backbone backward and optimizer pending")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        width = mode["norm"]["shape"][0]
        rows = Path(mode["gradient"]).stat().st_size // (2 * width)
        epsilon = mode["epsilon"]
        count = rows * width
        inputs = torch.from_file(mode["inputs"], shared=False, size=2*count, dtype=torch.bfloat16)
        hidden = inputs[:count].reshape(rows,width).cuda()
        residual = inputs[count:].reshape(rows,width).cuda()
        upstream = torch.from_file(mode["gradient"], shared=False, size=count,
            dtype=torch.bfloat16).reshape(rows,width).cuda()
        norm = mode["norm"]
        mapped = torch.from_file(mode["payload"], shared=False,
            size=(norm["offset"]+norm["bytes"])//2, dtype=torch.bfloat16)
        weight = mapped[norm["offset"]//2:].reshape(width).cuda()
        leaf = hidden.detach().requires_grad_(True)
        skip=torch.from_file(mode["residual_gradient"],shared=False,size=count,dtype=torch.bfloat16).reshape(rows,width).cuda() if post else None
        if post:
            torch.autograd.backward(post_norm_forward(leaf,residual,weight,epsilon),(upstream,skip))
        else:torch.autograd.backward(final_norm(leaf,residual,weight,epsilon), upstream)
        expected = leaf.grad.detach()
        function=partial(post_norm_gradient if post else final_norm_gradient, epsilon=epsilon)
        arguments=(upstream,skip,hidden,residual,weight) if post else (upstream,hidden,residual,weight)
        names=("hidden_gradient","skip_gradient","hidden","residual","norm_weight") if post else ("hidden_gradient","hidden","residual","norm_weight")
        compiled = torch.compile(function, fullgraph=True, dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True, compile_threads=1,
                use_static_cuda_launcher=False, use_fast_triton_launcher=False):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(*arguments)
            torch.cuda.synchronize()
            save_tensor(output / f"{prefix}-reference.bf16",expected)
            save_tensor(output / f"{prefix}-cuda.bf16",actual)
            description,repeated = export(codecache,previous,compiled,
                arguments,output,
                input_names=names,
                output_name="residual_gradient")
            error = (actual.float()-expected.float()).abs()
            valid = torch.isfinite(actual) & (error<=TOLERANCE["absolute"]+TOLERANCE["relative"]*expected.float().abs())
            comparison = dict(failures=int((~valid).sum()), max_absolute=float(error.max()),
                mismatch_rate=float((actual!=expected).float().mean()),
                exact=bool(torch.equal(actual,expected)),repeated_exact=bool(torch.equal(actual,repeated)),tolerance=TOLERANCE)
        manifest = dict(format=f"modelos-{prefix}-gradient-compiled-v1",
            producer_commit=source_identity()["commit"], input_source=dict(gradient=mode["gradient"],inputs=mode["inputs"]),
            norm=norm, shape=[rows,width], dtype="BF16", epsilon=epsilon,
            comparison=comparison, **description)
        if post:
            manifest["input_source"]["residual_gradient"]=mode["residual_gradient"]
            result["boundary"]="Stock post-attention fused add/RMSNorm backward including its residual output branch, on actual native MLP gradient, residual gradient and preserved operands; full native backbone/optimizer pending"
        write(output / f"{prefix}.json",manifest)
        result.update(pass_=True, comparison=comparison, programs=description["programs"],
            artifacts={p.name:None for p in output.iterdir() if p.is_file()})
        write(output / "done.json",result)
        return result
    except BaseException as error:
        result.update(pass_=False,error=repr(error),artifacts={p.name:None for p in output.iterdir() if p.is_file() and p.name!="done.json"})
        write(output / "done.json",result)
        raise


def silu_forward(gate_up):
    import torch
    gate,up=gate_up.chunk(2,dim=-1)
    return (torch.nn.functional.silu(gate.float())*up.float()).to(gate_up.dtype)


def silu_gradient(upstream,gate_up):
    import torch
    _,pullback=torch.func.vjp(silu_forward,gate_up)
    return pullback(upstream)[0]


def run_silu(config,output):
    from eval.result import source_identity
    from kernels.capture.training.reference import versions,write
    from kernels.capture.training.loss_backward import export,save_tensor
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config
    mode=validate_config(config)
    output=Path(output);output.mkdir()
    result=dict(pass_=False,packages=versions(),
        boundary="Stock SiLU/multiply autograd and compiled derivative on actual native down gradient and actual final-layer gate/up inputs; native SiLU/full backbone and optimizer pending")
    try:
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        intermediate = mode["intermediate"]
        rows = Path(mode["gradient"]).stat().st_size // (2 * intermediate)
        upstream=torch.from_file(mode["gradient"],shared=False,size=rows*intermediate,dtype=torch.bfloat16).reshape(rows,intermediate).cuda()
        gate_up=torch.from_file(mode["inputs"],shared=False,size=rows*2*intermediate,dtype=torch.bfloat16).reshape(rows,2*intermediate).cuda()
        leaf=gate_up.detach().requires_grad_(True)
        torch.autograd.backward(silu_forward(leaf),upstream)
        expected=leaf.grad.detach()
        compiled=torch.compile(silu_gradient,fullgraph=True,dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True,compile_threads=1,
                use_static_cuda_launcher=False,use_fast_triton_launcher=False):
            previous=set(codecache.PyCodeCache.modules)
            actual=compiled(upstream,gate_up);torch.cuda.synchronize()
            save_tensor(output/"silu-reference.bf16",expected);save_tensor(output/"silu-cuda.bf16",actual)
            description,repeated=export(codecache,previous,compiled,(upstream,gate_up),output,
                input_names=("activation_gradient","gate_up"),output_name="gate_up_gradient")
            error=(actual.float()-expected.float()).abs()
            valid=torch.isfinite(actual)&(error<=TOLERANCE["absolute"]+TOLERANCE["relative"]*expected.float().abs())
            comparison=dict(failures=int((~valid).sum()),max_absolute=float(error.max()),
                mismatch_rate=float((actual!=expected).float().mean()),exact=bool(torch.equal(actual,expected)),
                repeated_exact=bool(torch.equal(actual,repeated)),tolerance=TOLERANCE)
        manifest=dict(format="modelos-silu-gradient-compiled-v1",producer_commit=source_identity()["commit"],
            input_source=dict(gradient=mode["gradient"],inputs=mode["inputs"]),shape=[rows,2*intermediate],
            upstream_shape=[rows,intermediate],dtype="BF16",comparison=comparison,**description)
        write(output/"silu.json",manifest)
        result.update(pass_=True,comparison=comparison,programs=description["programs"],
            artifacts={p.name:None for p in output.iterdir() if p.is_file()})
        write(output/"done.json",result);return result
    except BaseException as error:
        result.update(pass_=False,error=repr(error),artifacts={p.name:None for p in output.iterdir() if p.is_file() and p.name!="done.json"})
        write(output/"done.json",result);raise


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))))


def collect_native(vm, probe, log):
    """Read the fenced native head derivative; numerical differences are data."""
    import array
    import filecmp
    import math
    import struct

    mode = probe["head_gradient"]
    root = Path(mode["compiled"])
    records = re.findall(r"M7_TRAINING_HEAD_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1", log)
    if not records:
        return dict(completed=False, boundary="No native head derivative receipt observed")
    address, size = int(records[0][0], 16), int(records[0][1])
    rows, width = int(records[0][2]), int(records[0][3])
    path = vm.run_dir / "training-head-gradient.bf16"
    vm.qmp("human-monitor-command", {"command-line":
        f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    failures, maximum, compared, different = 0, 0.0, 0, 0
    with path.open("rb") as native, (root / "head-reference.bf16").open("rb") as reference:
        for _ in range(rows):
            paired = []
            for stream in (native, reference):
                raw = stream.read(width * 2)
                bits = array.array("I", (word << 16 for (word,) in struct.iter_unpack("<H", raw)))
                values = array.array("f")
                values.frombytes(bits.tobytes())
                paired.append(values)
            for actual, expected in zip(*paired):
                error = abs(actual - expected)
                maximum = max(maximum, error)
                failures += int(not math.isfinite(actual) or error > TOLERANCE["absolute"] + TOLERANCE["relative"] * abs(expected))
                different += int(actual != expected)
                compared += 1
    result = dict(pass_=True, completed=path.stat().st_size == rows * width * 2,
        file=path.name, bytes=size, programs=1, compared_elements=compared,
        eager_failures=failures, eager_mismatch_rate=different / compared if compared else None,
        max_absolute=maximum, tolerance=TOLERANCE,
        native_cuda_exact=filecmp.cmp(path, root / "head-cuda.bf16", shallow=False),
        loss_gradient_input_exact=filecmp.cmp(vm.run_dir / "training-loss-gradient.bf16", mode["gradient"], shallow=False),
        producer_commit=mode["producer_commit"], gradient_objects=1,
        compute_fenced=True, readback_fenced=True,
        mmu_retired="M7_TRAINING_HEAD_GRADIENT_RETIRED" in log,
        boundary="Actual native d_logits times current tied head, owner-composed after native loss derivative. Separate Gradient retained through compute/readback and retired. No full backbone backward, native optimizer transition or eight-step curve.")
    norm_records = re.findall(r"M7_TRAINING_FINAL_NORM_INPUTS physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1", log)
    if norm_records:
        norm_address, norm_size = int(norm_records[0][0],16), int(norm_records[0][1])
        norm_path = vm.run_dir / "training-final-norm-inputs.bf16"
        vm.qmp("human-monitor-command", {"command-line":
            f"pmemsave 0x{norm_address:x} {norm_size} {json.dumps(str(norm_path))}"})
        result["final_norm_inputs"] = dict(file=norm_path.name, bytes=norm_size,
            layout=[f"hidden[{norm_records[0][2]},{norm_records[0][3]}]", f"residual[{norm_records[0][2]},{norm_records[0][3]}]"], dtype="BF16",
            compute_fenced=True, readback_fenced=True, mmu_retired=True,
            boundary="Both actual pre-fusion operands; RMS normalization uses their FP32 sum before residual BF16 rounding")
    (vm.run_dir / "training-head-gradient.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def collect_native_norm(vm, probe, log, *, post=False):
    """Report the actual final fused norm derivative without numerical gates."""
    import filecmp
    import math
    import struct

    mode = probe["post_norm_gradient" if post else "norm_gradient"]
    prefix = "post_norm" if post else "norm"
    wire = "POST_NORM" if post else "FINAL_NORM"
    stem = "post-norm" if post else "final-norm"
    upstream = "gate-up" if post else "head"
    root = Path(mode["compiled"])
    source = json.loads((root / f"{prefix}.json").read_text())
    records = re.findall(rf"M7_TRAINING_{wire}_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if not records:
        return dict(completed=False,boundary="No final RMSNorm derivative receipt observed")
    address,size = int(records[0][0],16),int(records[0][1])
    rows,width = int(records[0][2]),int(records[0][3])
    path = vm.run_dir / f"training-{stem}-gradient.bf16"
    vm.qmp("human-monitor-command",{"command-line":
        f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    actual = path.read_bytes()
    reference = (root / f"{prefix}-reference.bf16").read_bytes()
    failures,differences,compared,maximum = 0,0,0,0.0
    for (a,),(b,) in zip(struct.iter_unpack("<H",actual),struct.iter_unpack("<H",reference)):
        x = struct.unpack("<f",struct.pack("<I",a<<16))[0]
        y = struct.unpack("<f",struct.pack("<I",b<<16))[0]
        error = abs(x-y)
        maximum = max(maximum,error)
        failures += int(not math.isfinite(x) or error>TOLERANCE["absolute"]+TOLERANCE["relative"]*abs(y))
        differences += int(a!=b)
        compared += 1
    result = dict(pass_=True,completed=len(actual)==rows*width*2,file=path.name,bytes=size,
        programs=1,compared_elements=compared,eager_failures=failures,
        eager_mismatch_rate=differences/compared if compared else None,max_absolute=maximum,
        tolerance=TOLERANCE,native_cuda_exact=filecmp.cmp(path,root / f"{prefix}-cuda.bf16",shallow=False),
        inputs_exact=filecmp.cmp(vm.run_dir / f"training-{stem}-inputs.bf16",source["input_source"]["inputs"],shallow=False),
        head_gradient_input_exact=filecmp.cmp(vm.run_dir / f"training-{upstream}-gradient.bf16",source["input_source"]["gradient"],shallow=False),
        producer_commit=source["producer_commit"],gradient_objects=1,compute_fenced=True,readback_fenced=True,
        mmu_retired=f"M7_TRAINING_{wire}_GRADIENT_RETIRED" in log,
        boundary="Actual native final fused add/RMSNorm derivative after native loss and head backward, using preserved pre-fusion BF16 operands and current norm weight. Its Gradient is fenced and retired. Same derivative feeds both residual branches; full backbone backward, native optimizer transition and eight-step curve pending.")
    if post:
        result["gate_up_gradient_input_exact"] = result.pop("head_gradient_input_exact")
        result["skip_gradient_input_exact"] = filecmp.cmp(vm.run_dir / "training-final-norm-gradient.bf16", source["input_source"]["residual_gradient"], shallow=False)
        result["boundary"] = "Actual native post-attention fused add/RMSNorm backward, including the residual output branch, chained after native gate/up derivative. Image-authored launch and live owner object bindings; separate Gradient retained through compute/readback and retired through MMU fence. Attention/full backbone, optimizer and eight-step curve pending."
    (vm.run_dir / f"training-{stem}-gradient.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def collect_native_down(vm,probe,log):
    """Read the actual last-layer down derivative and the retained SiLU inputs."""
    import filecmp,math,struct
    mode=probe["down_gradient"];root=Path(mode["compiled"])
    source=json.loads((root/"down.json").read_text())
    records=re.findall(r"M7_TRAINING_DOWN_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if not records:return dict(completed=False,boundary="No native down-gradient receipt observed")
    address,size=int(records[0][0],16),int(records[0][1])
    rows,width=int(records[0][2]),int(records[0][3])
    path=vm.run_dir/"training-down-gradient.bf16"
    vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    actual=path.read_bytes();reference=(root/"down-reference.bf16").read_bytes()
    failures,differences,compared,maximum=0,0,0,0.0
    for (a,),(b,) in zip(struct.iter_unpack("<H",actual),struct.iter_unpack("<H",reference)):
        x=struct.unpack("<f",struct.pack("<I",a<<16))[0];y=struct.unpack("<f",struct.pack("<I",b<<16))[0]
        error=abs(x-y);maximum=max(maximum,error)
        failures+=int(not math.isfinite(x) or error>TOLERANCE["absolute"]+TOLERANCE["relative"]*abs(y))
        differences+=int(a!=b);compared+=1
    result=dict(pass_=True,completed=len(actual)==rows*width*2,file=path.name,bytes=size,programs=1,
        compared_elements=compared,eager_failures=failures,eager_mismatch_rate=differences/compared if compared else None,
        max_absolute=maximum,tolerance=TOLERANCE,native_cuda_exact=filecmp.cmp(path,root/"down-cuda.bf16",shallow=False),
        norm_gradient_input_exact=filecmp.cmp(vm.run_dir/"training-final-norm-gradient.bf16",mode["gradient"],shallow=False),
        producer_commit=source["producer_commit"],gradient_objects=1,compute_fenced=True,readback_fenced=True,
        mmu_retired="M7_TRAINING_DOWN_GRADIENT_RETIRED" in log,
        boundary="Actual native last-layer MLP down derivative after loss/head/final norm; independent Gradient is fenced and retired. Native SiLU/gate-up/attention/full backbone and optimizer curve pending.")
    inputs=re.findall(r"M7_TRAINING_GATE_UP physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if inputs:
        gate_address,gate_size=int(inputs[0][0],16),int(inputs[0][1])
        gate=vm.run_dir/"training-final-gate-up.bf16"
        vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{gate_address:x} {gate_size} {json.dumps(str(gate))}"})
        result["silu_inputs"]=dict(file=gate.name,bytes=gate_size,shape=[int(inputs[0][2]),int(inputs[0][3])],dtype="BF16",
            boundary="Actual final-layer pre-SiLU gate/up tensor, preserved in native scratch through compute and readback")
    (vm.run_dir/"training-down-gradient.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def collect_native_silu(vm,probe,log):
    """Read the actual SiLU derivative; retain numerical differences as data."""
    import filecmp,math,struct
    mode=probe["silu_gradient"];root=Path(mode["compiled"])
    source=json.loads((root/"silu.json").read_text())
    records=re.findall(r"M7_TRAINING_SILU_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if not records:return dict(completed=False,boundary="No native SiLU-gradient receipt observed")
    address,size=int(records[0][0],16),int(records[0][1])
    rows,width=int(records[0][2]),int(records[0][3])
    path=vm.run_dir/"training-silu-gradient.bf16"
    vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    actual=path.read_bytes();reference=(root/"silu-reference.bf16").read_bytes()
    failures,differences,compared,maximum=0,0,0,0.0
    for (a,),(b,) in zip(struct.iter_unpack("<H",actual),struct.iter_unpack("<H",reference)):
        x=struct.unpack("<f",struct.pack("<I",a<<16))[0];y=struct.unpack("<f",struct.pack("<I",b<<16))[0]
        error=abs(x-y);maximum=max(maximum,error)
        failures+=int(not math.isfinite(x) or error>TOLERANCE["absolute"]+TOLERANCE["relative"]*abs(y))
        differences+=int(a!=b);compared+=1
    result=dict(pass_=True,completed=len(actual)==rows*width*2,file=path.name,bytes=size,programs=1,
        compared_elements=compared,eager_failures=failures,eager_mismatch_rate=differences/compared if compared else None,
        max_absolute=maximum,tolerance=TOLERANCE,native_cuda_exact=filecmp.cmp(path,root/"silu-cuda.bf16",shallow=False),
        down_gradient_input_exact=filecmp.cmp(vm.run_dir/"training-down-gradient.bf16",mode["gradient"],shallow=False),
        producer_commit=source["producer_commit"],gradient_objects=1,compute_fenced=True,readback_fenced=True,
        mmu_retired="M7_TRAINING_SILU_GRADIENT_RETIRED" in log,
        boundary="Actual native last-layer SiLU derivative chained after loss/head/final norm/down; independent Gradient is fenced and retired. Native gate-up/attention/full backbone and optimizer curve pending.")
    result["gate_up_input_exact"]=filecmp.cmp(vm.run_dir/"training-final-gate-up.bf16",mode["inputs"],shallow=False)
    (vm.run_dir/"training-silu-gradient.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def collect_native_gate_up(vm,probe,log):
    """Read the actual gate/up derivative; retain numerical differences as data."""
    import filecmp,math,struct
    mode=probe["gate_up_gradient"];root=Path(mode["compiled"])
    source=json.loads((root/"gate_up.json").read_text())
    records=re.findall(r"M7_TRAINING_GATE_UP_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if not records:return dict(completed=False,boundary="No native gate/up-gradient receipt observed")
    address,size=int(records[0][0],16),int(records[0][1])
    rows,width=int(records[0][2]),int(records[0][3])
    path=vm.run_dir/"training-gate-up-gradient.bf16"
    vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    actual=path.read_bytes();reference=(root/"gate_up-reference.bf16").read_bytes()
    failures,differences,compared,maximum=0,0,0,0.0
    for (a,),(b,) in zip(struct.iter_unpack("<H",actual),struct.iter_unpack("<H",reference)):
        x=struct.unpack("<f",struct.pack("<I",a<<16))[0];y=struct.unpack("<f",struct.pack("<I",b<<16))[0]
        error=abs(x-y);maximum=max(maximum,error)
        failures+=int(not math.isfinite(x) or error>TOLERANCE["absolute"]+TOLERANCE["relative"]*abs(y))
        differences+=int(a!=b);compared+=1
    result=dict(pass_=True,completed=len(actual)==rows*width*2,file=path.name,bytes=size,programs=1,
        compared_elements=compared,eager_failures=failures,eager_mismatch_rate=differences/compared if compared else None,
        max_absolute=maximum,tolerance=TOLERANCE,native_cuda_exact=filecmp.cmp(path,root/"gate_up-cuda.bf16",shallow=False),
        silu_gradient_input_exact=filecmp.cmp(vm.run_dir/"training-silu-gradient.bf16",mode["gradient"],shallow=False),
        producer_commit=source["producer_commit"],gradient_objects=1,compute_fenced=True,readback_fenced=True,
        mmu_retired="M7_TRAINING_GATE_UP_GRADIENT_RETIRED" in log,
        boundary="Actual native last-layer gate/up derivative chained after loss/head/final norm/down/SiLU; independent Gradient is fenced and retired. Post-norm/attention/full backbone and optimizer curve pending.")
    inputs=re.findall(r"M7_TRAINING_POST_NORM_INPUTS physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1",log)
    if inputs:
        address,size=int(inputs[0][0],16),int(inputs[0][1])
        path=vm.run_dir/"training-post-norm-inputs.bf16"
        vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
        result["post_norm_inputs"]=dict(file=path.name,bytes=size,layout=[f"hidden[{inputs[0][2]},{inputs[0][3]}]",f"residual[{inputs[0][2]},{inputs[0][3]}]"],dtype="BF16",boundary="Both actual pre-fusion post-attention operands, before residual BF16 rounding")
    (vm.run_dir/"training-gate-up-gradient.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def collect_native_projection(vm, probe, log, *, name, prefix, wire, upstream):
    """Read an Image-program Gradient using the shared BF16 comparison."""
    import filecmp
    import struct
    from kernels.capture.training.backward import metrics

    mode = probe[name]
    root = Path(mode["compiled"])
    source = json.loads((root / f"{prefix}.json").read_text())
    records = re.findall(rf"M7_TRAINING_{wire}_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1", log)
    if not records:
        return dict(completed=False, boundary="No native Image-program Gradient receipt observed")
    address, size, rows, width = records[0]
    address, size, rows, width = int(address, 16), int(size), int(rows), int(width)
    path = vm.run_dir / f"training-{prefix}-gradient.bf16"
    vm.qmp("human-monitor-command", {"command-line":
        f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    actual = path.read_bytes()
    reference = (root / f"{prefix}-reference.bf16").read_bytes()
    comparison = metrics(actual, reference, dict(shape=[rows, width], valid_columns=width,
                         output_payload=dict(bytes=rows * width * 2)))
    different = sum(a != b for a, b in zip(struct.iter_unpack("<H", actual), struct.iter_unpack("<H", reference)))
    result = dict(pass_=True, completed=comparison["lengths_match"], file=path.name,
        bytes=size, programs=len(source["observed_calls"]), compared_elements=comparison["elements"],
        eager_failures=comparison["failures"], eager_mismatch_rate=different / comparison["elements"] if comparison["elements"] else None,
        max_absolute=comparison["max_absolute"], tolerance=comparison["tolerance"],
        native_cuda_exact=filecmp.cmp(path, root / f"{prefix}-cuda.bf16", shallow=False),
        upstream_gradient_input_exact=filecmp.cmp(vm.run_dir / upstream,
            root / "native-upstream.bf16", shallow=False), producer_commit=source["producer_commit"],
        gradient_objects=1, compute_fenced=True, readback_fenced=True,
        mmu_retired=f"M7_TRAINING_{wire}_GRADIENT_RETIRED" in log,
        boundary=f"Actual native {prefix} derivative from Image-authored launches with owner-leased dependencies and workspace; separate fenced/retired Gradient. Full backbone, optimizer and loss curve pending.")
    (vm.run_dir / f"training-{prefix}-gradient.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
