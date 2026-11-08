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


def export(codecache, previous, compiled, inputs, output):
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
    named = {"logits": inputs[0], "labels": inputs[1], "gradient": actual}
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
                    name = f"temporary-{len(storage_names) - 3}"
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
        grid = kwargs.get("grid")
        if grid is None:
            # Pinned Inductor launchers derive GridExpr from runtime scalars;
            # use their own signature/constexpr filtering and grid evaluation.
            interpreted, grid = runner._interpret_args_grid(args, result.config)
            if len(interpreted) != len(args) or any(a is not b for a, b in zip(interpreted, args)):
                raise ValueError("Gradient grid consumes extra launcher arguments")
        elif callable(grid):
            grid = grid(result.config.kwargs)
        if not isinstance(grid, (tuple, list)) or len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid):
            raise ValueError("Gradient launch grid requires explicit interpretation")
        observed_calls.append(dict(ordinal=ordinal, program=index, entry=kernel.metadata.name,
            cubin=f"gradient-{index}.cubin", parameters=parameters, grid=list(grid),
            block=[kernel.metadata.num_warps * 32, 1, 1], dynamic_shared=kernel.metadata.shared))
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
