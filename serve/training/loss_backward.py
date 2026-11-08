"""Compile cross-entropy gradients from real native logits in the stock guest.

TorchInductor authors every kernel. Exported modules and semantic argument
observations are calling-convention evidence, not a native graph or captured
address replay. The owner must still compose and execute the backward Step.
"""

import inspect
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ROWS, VOCAB = 64, 151936
TOLERANCE = dict(absolute=1e-8, relative=0.02)


def validate_config(config):
    from serve.training.reference import verify

    verify(config)
    mode = config["loss_backward"]
    logits, receipt = Path(mode["logits"]), Path(mode["receipt"])
    if (not logits.is_absolute() or not logits.is_file() or logits.is_symlink()
            or logits.stat().st_size != ROWS * VOCAB * 2 or not receipt.is_absolute()
            or not receipt.is_file() or receipt.is_symlink()
            or not re.fullmatch(r"[0-9a-f]{40}", mode["producer_commit"])):
        raise ValueError("Require fixed native BF16 logits, receipt and producing Git commit")
    observed = json.loads(receipt.read_text())
    if observed.get("pass_") is not True or observed.get("reference_step") != 1:
        raise ValueError("Require the qualified nonzero native forward receipt")
    return mode


def gradient(logits, labels):
    import torch

    probabilities = torch.softmax(logits.float(), dim=-1)
    targets = torch.arange(VOCAB, device=logits.device)[None, :] == labels[:, None]
    return ((probabilities - targets.to(torch.float32)) / ROWS).to(torch.bfloat16)


def save_tensor(path, tensor):
    import torch

    # Stream one row; never materialize a second full host payload.
    with path.open("wb") as stream:
        for row in tensor.detach():
            stream.write(row.contiguous().view(torch.uint16).cpu().numpy().tobytes())


def interpret_launch(runner, args, kwargs, result):
    """Separate Inductor's fixed-grid launcher scalars from CUDA arguments."""
    grid = kwargs.get("grid")
    launcher = None
    if grid is None:
        interpreted, grid = runner._interpret_args_grid(args, result.config)
        if len(interpreted) != len(args):
            names = runner.inductor_meta.get("extra_launcher_args")
            count = len(args) - len(interpreted)
            values = args[len(interpreted):]
            if (names != ["_grid_0", "_grid_1", "_grid_2"] or count != 3
                    or any(a is not b for a, b in zip(interpreted, args))
                    or any(type(n) is not int or n <= 0 for n in values)
                    or tuple(grid) != tuple(values)):
                raise ValueError("Unsupported extra gradient launcher arguments")
            launcher = dict(names=names, values=list(values),
                boundary="Inductor launcher-only fixed grid; not CUDA parameters")
        elif any(a is not b for a, b in zip(interpreted, args)):
            raise ValueError("Gradient launcher changed CUDA operand identity")
        args = interpreted
    elif callable(grid):
        grid = grid(result.config.kwargs)
    if not isinstance(grid, (tuple, list)) or len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid):
        raise ValueError("Gradient launch grid requires explicit interpretation")
    return args, list(grid), launcher


def export(codecache, previous, compiled, inputs, output,
           input_names=("logits", "labels"), output_name="gradient"):
    from serve.training.optimizer_native import parameter_sizes
    import torch

    modules = [m for m in codecache.PyCodeCache.modules if m not in previous]
    runners = []
    for module in modules:
        for value in vars(module).values():
            if getattr(value, "compile_results", None) and getattr(value, "fn", None):
                if all(value is not old for old in runners):
                    runners.append(value)
    if not runners:
        raise ValueError("No generated gradient programs")
    for index, module in enumerate(modules):
        if callable(getattr(module, "call", None)):
            (output / f"gradient-wrapper-{index}.py").write_text(inspect.getsource(module.call))
            # Generated subgraph launchers can be sibling functions, absent
            # from inspect.getsource(call). Retain every live sibling body.
            pending = [module.call]
            seen = set()
            while pending:
                function = pending.pop()
                code = getattr(function, "__code__", None)
                for name in (() if code is None else code.co_names):
                    child = vars(module).get(name)
                    if (inspect.isfunction(child) and child.__globals__ is vars(module)
                            and id(child) not in seen):
                        seen.add(id(child))
                        (output / f"gradient-subgraph-{index}-{len(seen)}.py").write_text(inspect.getsource(child))
                        pending.append(child)
    for index, runner in enumerate(runners):
        (output / f"gradient-{index}-triton.py").write_text(runner.fn.src + "\n")
        if len(runner.compile_results) != 1:
            raise ValueError("Gradient program has multiple unqualified configurations")
        kernel = runner.compile_results[0].kernel
        (output / f"gradient-{index}.cubin").write_bytes(kernel.asm["cubin"])
        if kernel.metadata.global_scratch_size or kernel.metadata.profile_scratch_size:
            raise ValueError("Gradient scratch needs explicit owner allocation")
    calls, originals = [], []
    try:
        for index, runner in enumerate(runners):
            original = runner.run
            originals.append((runner, original))

            def observed(*args, _index=index, _run=original, **kwargs):
                calls.append((_index, args, kwargs))
                return _run(*args, **kwargs)

            runner.run = observed
        actual = compiled(*inputs)
        torch.cuda.synchronize()
    finally:
        for runner, original in originals:
            runner.run = original
    if not calls:
        raise ValueError("Compiled wrapper exposed no gradient calls")
    if len(input_names) != len(inputs) or len(set((*input_names,output_name))) != len(inputs)+1:
        raise ValueError("Ambiguous gradient semantic operand names")
    named = dict(zip(input_names, inputs))
    named[output_name] = actual
    storage_names = {}
    buffers = {}
    for name, tensor in named.items():
        storage_names[tensor.untyped_storage().data_ptr()] = name
        buffers[name] = dict(bytes=tensor.untyped_storage().nbytes(), dtype=str(tensor.dtype),
                             shape=list(tensor.shape), stride=list(tensor.stride()))
    observed_calls = []
    for ordinal, (index, args, kwargs) in enumerate(calls):
        runner = runners[index]
        result = runner.compile_results[0]
        kernel = result.kernel
        args, grid, launcher_grid = interpret_launch(runner, args, kwargs, result)
        widths = parameter_sizes(output / f"gradient-{index}.cubin", kernel.metadata.name)
        scratch = len(widths) == len(args) + 2 and widths[-2:] == [8, 8]
        if len(widths) != len(args) + 2 * scratch:
            raise ValueError("Gradient CUDA parameter count differs from observed signature")
        parameters = []
        for arg, width in zip(args, widths):
            if isinstance(arg, torch.Tensor):
                if width != 8:
                    raise ValueError("Gradient tensor argument is not a pointer")
                storage = arg.untyped_storage()
                key = storage.data_ptr()
                if key not in storage_names:
                    name = f"temporary-{len(storage_names) - len(named)}"
                    storage_names[key] = name
                    buffers[name] = dict(bytes=storage.nbytes(), dtype=str(arg.dtype),
                        shape=list(arg.shape), stride=list(arg.stride()))
                offset = arg.data_ptr() - key
                if offset < 0 or offset + arg.numel() * arg.element_size() > storage.nbytes():
                    raise ValueError("Gradient operand exceeds its storage")
                parameters.append(dict(buffer=storage_names[key], add=offset, bytes=8,
                    shape=list(arg.shape), stride=list(arg.stride()), dtype=str(arg.dtype)))
            elif type(arg) is int and width in (4, 8) and 0 <= arg < 1 << (width * 8):
                parameters.append({"i32" if width == 4 else "u64": arg, "bytes": width})
            else:
                raise ValueError("Unsupported gradient semantic argument")
        if scratch:
            parameters += [dict(u64=0, bytes=8), dict(u64=0, bytes=8)]
        observed_calls.append(dict(ordinal=ordinal, program=index, entry=kernel.metadata.name,
            cubin=f"gradient-{index}.cubin", parameters=parameters, grid=list(grid),
            block=[kernel.metadata.num_warps * 32, 1, 1], dynamic_shared=kernel.metadata.shared,
            launcher_grid=launcher_grid))
    return dict(buffers=buffers, programs=len(runners), observed_calls=observed_calls,
        boundary="Symbolic operand/ABI observations only; no CUDA addresses or native launch graph"), actual


def run(config, output):
    from serve.training.reference import recipe, versions, write
    from serve.eval.result import source_identity
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    mode = validate_config(config)
    if versions() != recipe()["packages"] or not torch.cuda.is_available():
        raise ValueError("Pinned CUDA training environment unavailable")
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, boundary="Stock compiled loss-gradient preparation on actual native logits; no native backward or optimizer execution")
    try:
        inputs = json.loads((Path(config["manifest"]).parent / "inputs.json").read_text())
        x = torch.from_file(mode["logits"], shared=False, size=ROWS * VOCAB,
                            dtype=torch.bfloat16).reshape(ROWS, VOCAB).cuda()
        labels = torch.tensor(inputs["labels"][0], dtype=torch.int64, device="cuda")
        leaf = x.detach().requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(leaf.float(), labels)
        loss.backward()
        expected = leaf.grad.detach()
        reference_loss = json.loads(Path(mode["receipt"]).read_text())["native_loss"]
        if not torch.isfinite(expected).all() or abs(loss.item() - reference_loss) > 1e-5:
            raise ValueError("Native logits/labels do not reproduce their qualified forward loss")
        torch.set_num_threads(4)
        compiled = torch.compile(gradient, fullgraph=True, dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True, compile_threads=1,
                use_static_cuda_launcher=False, use_fast_triton_launcher=False):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(x, labels)
            torch.cuda.synchronize()
            save_tensor(output / "gradient-reference.bf16", expected)
            save_tensor(output / "gradient-cuda.bf16", actual)
            description, second = export(codecache, previous, compiled, (x, labels), output)
            difference = (actual.float() - expected.float()).abs()
            valid = torch.isfinite(actual) & (difference <= TOLERANCE["absolute"] + TOLERANCE["relative"] * expected.float().abs())
            valid &= (expected != 0) | (actual == 0)
            comparison = dict(pass_=bool(valid.all()), failures=int((~valid).sum()),
                max_absolute=float(difference.max()), exact=bool(torch.equal(actual, expected)),
                repeated_exact=bool(torch.equal(actual, second)), tolerance=TOLERANCE)
        manifest = dict(format="modelos-loss-gradient-compiled-v1", producer_commit=source_identity()["commit"],
            logits_source=dict(path=mode["logits"], producer_commit=mode["producer_commit"], receipt=mode["receipt"]),
            shape=[ROWS,VOCAB], input_dtype="BF16", output_dtype="BF16", label_dtype="I64",
            labels=inputs["labels"][0], eager_loss=loss.item(), comparison=comparison, **description)
        write(output / "gradient.json", manifest)
        result.update(pass_=comparison["pass_"] and comparison["repeated_exact"],
            comparison=comparison, eager_loss=loss.item(), programs=description["programs"],
            artifacts={p.name: None for p in output.iterdir() if p.is_file()})
        write(output / "done.json", result)
        if not result["pass_"]:
            raise AssertionError("Compiled loss gradient differs from eager PyTorch")
        return result
    except BaseException as error:
        result.update(pass_=False, error=repr(error), artifacts={p.name: None for p in output.iterdir() if p.is_file() and p.name != "done.json"})
        write(output / "done.json", result)
        raise


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))))


def collect_native(vm, probe, logits, physical, log):
    """Compare a fenced real native loss derivative with retained CUDA/eager bytes."""
    import array
    import filecmp
    import math
    import struct

    mode = probe["loss_gradient"]
    root = Path(mode["compiled"])
    source = json.loads((root / "gradient.json").read_text())
    records = re.findall(r"M7_TRAINING_LOSS_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=64 vocabulary=151936 dtype=BF16 retained_ram=1 compute_fenced=1",log)
    marker = "M7_TRAINING_LOSS_GRADIENT_RETIRED programs=3 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0"
    if (len(records) != 1 or marker not in log or source["producer_commit"] != mode["producer_commit"]
            or source["comparison"]["tolerance"] != TOLERANCE or mode["tolerance"] != TOLERANCE
            or not filecmp.cmp(logits,mode["logits"],shallow=False)):
        raise AssertionError("Native loss-gradient identity, retirement or exact logits input differs")
    address,size = int(records[0][0],16),int(records[0][1])
    expected_size=ROWS*VOCAB*2
    if address != physical+expected_size+28*163840 or size != expected_size or address+size > 24<<30:
        raise AssertionError("Invalid native loss-gradient receipt extent")
    path=vm.run_dir/"training-loss-gradient.bf16"
    if path.exists():
        raise AssertionError("Duplicate native loss-gradient receipt")
    reply=vm.qmp("human-monitor-command",{"command-line":f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    if reply or not path.is_file() or path.stat().st_size != size:
        raise AssertionError("Incomplete native loss-gradient receipt")
    failures,max_absolute=0,0.0
    with path.open("rb") as actual, (root/"gradient-reference.bf16").open("rb") as eager:
        for _ in range(ROWS):
            values=[]
            for stream in (actual,eager):
                raw=stream.read(VOCAB*2)
                if len(raw) != VOCAB*2:
                    raise AssertionError("Incomplete loss-gradient row")
                bits=array.array("I",(w<<16 for (w,) in struct.iter_unpack("<H",raw)))
                row=array.array("f")
                row.frombytes(bits.tobytes())
                values.append(row)
            for a,b in zip(*values):
                error=abs(a-b)
                max_absolute=max(max_absolute,error)
                failures += int(not math.isfinite(a) or error > TOLERANCE["absolute"]+TOLERANCE["relative"]*abs(b) or (b==0 and a!=0))
    exact=filecmp.cmp(path,root/"gradient-cuda.bf16",shallow=False)
    result=dict(pass_=failures==0 and exact,file=path.name,bytes=size,programs=3,
        native_cuda_exact=exact,eager_failures=failures,max_absolute=max_absolute,tolerance=TOLERANCE,
        producer_commit=mode["producer_commit"],gradient_objects=1,compute_fenced=True,
        readback_fenced=True,mmu_retired=True,
        boundary="Actual native loss derivative from current native logits; one Step-lived Gradient object. No full backbone backward, optimizer transition or eight-loss curve.")
    (vm.run_dir/"training-loss-gradient.json").write_text(json.dumps(result,indent=2)+"\n")
    if not result["pass_"]:
        raise AssertionError("Native loss derivative differs from qualified CUDA/eager gates")
    return result
