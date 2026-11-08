"""Pinned stock-CUDA LoRA reference; executed only by the unified GPU queue."""

import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def versions():
    return {name: importlib.metadata.version(name) for name in recipe()["packages"]}


def recipe():
    return json.loads(Path(__file__).with_name("recipe.json").read_text())


def runtime_files():
    site = Path(importlib.metadata.distribution("torch").locate_file(""))
    names = [
        "torch/lib/libtorch_cuda.so", "torch/lib/libtorch_cpu.so", "torch/lib/libtorch_python.so",
        "torch/optim/adamw.py", "torch/nn/functional.py",
        "transformers/models/qwen3/modeling_qwen3.py", "transformers/modeling_utils.py",
        "transformers/masking_utils.py", "nvidia/cu13/lib/libcublas.so.13",
        "nvidia/cu13/lib/libcublasLt.so.13", "nvidia/cu13/lib/libcudart.so.13",
    ]
    return [str(site / name) for name in names]


def prepare(output, model):
    """Bootstrap pins exact model, text, token IDs and training configuration."""
    from tokenizers import Tokenizer

    settings = recipe()
    if versions() != settings["packages"]:
        raise ValueError("Training reference package versions differ from recipe")
    output, model = Path(output).resolve(), Path(model).resolve()
    output.mkdir(exist_ok=False, parents=True)
    text = Path(__file__).with_name("text.txt").read_bytes()
    (output / "text.txt").write_bytes(text)
    ids = Tokenizer.from_file(str(model / "tokenizer.json")).encode(
        text.decode(), add_special_tokens=False
    ).ids[: settings["sequence"] + 1]
    if len(ids) != settings["sequence"] + 1:
        raise ValueError("Public training text too short")
    write(output / "inputs.json", dict(input_ids=[ids[:-1]], labels=[ids[1:]]))
    pins = {}
    (output / "model").mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        os.link(model / name, output / "model" / name)
        pins[name] = str(output / "model" / name)
    from serve.eval.result import source_identity

    meta = dict(
        producer_commit=source_identity()["commit"],
        settings=settings,
        model_files=pins,
        runtime_files=runtime_files(),
        files=["text.txt", "inputs.json"],
    )
    write(output / "reference.json", meta)
    return dict(manifest=str(output / "reference.json"))


def verify(config):
    path = Path(config["manifest"])
    meta = json.loads(path.read_text())
    if meta["settings"] != recipe():
        raise ValueError("Training settings differ from the fixed recipe")
    expected = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
    if set(meta["model_files"]) != expected or set(meta["files"]) != {"text.txt", "inputs.json"}:
        raise ValueError("Incomplete training input pins")
    for name in meta["files"]:
        if not (path.parent / name).is_file():
            raise ValueError("Missing training input: " + name)
    for name in meta["model_files"]:
        if not (path.parent / "model" / name).is_file():
            raise ValueError("Missing training model: " + name)
    for name in meta["runtime_files"]:
        if not Path(name).is_file():
            raise ValueError("Missing training runtime: " + name)
    # Older manifests may map these paths to retired digest values. Only the
    # named files participate in this recipe; never copy those values forward.
    for name in ("files", "model_files", "runtime_files"):
        meta[name] = list(meta[name])
    inputs = json.loads((path.parent / "inputs.json").read_text())
    for name in ("input_ids", "labels"):
        rows = inputs[name]
        if (len(rows) != 1 or len(rows[0]) != recipe()["sequence"]
            or any(type(x) is not int or not 0 <= x < 151936 for x in rows[0])):
            raise ValueError("Invalid training input shape/tokens")
    if inputs["labels"][0][:-1] != inputs["input_ids"][0][1:]:
        raise ValueError("Training labels must be the next token")
    return meta


def freeze(config, storage):
    meta = verify(config)
    source = Path(config["manifest"]).parent
    target = storage / "training-input"
    target.mkdir()
    (target / "model").mkdir()
    for name in [*meta["files"], "reference.json"]:
        os.link(source / name, target / name)
    for name in meta["model_files"]:
        os.link(source / "model" / name, target / "model" / name)
    frozen = dict(manifest=str(target / "reference.json"))
    if config.get("after_modelos"):
        frozen["after_modelos"] = True
    if sum(key in config for key in ("optimizer", "lora_scale_add", "loss_backward", "head_backward")) > 1:
        raise ValueError("Choose one stock training component")
    for component in ("optimizer", "lora_scale_add"):
        if component not in config:
            continue
        from serve.training.optimizer import validate_config
        mode = validate_config(dict(config, optimizer=config[component]))
        snapshot = storage / "training-step.safetensors"
        os.link(mode["snapshot"], snapshot)
        frozen[component] = dict(snapshot=str(snapshot), producer_commit=mode["producer_commit"])
    if "loss_backward" in config:
        from serve.training.loss_backward import validate_config
        mode = validate_config(config)
        logits, receipt = storage / "training-loss-logits.bf16", storage / "training-loss-receipt.json"
        os.link(mode["logits"], logits)
        os.link(mode["receipt"], receipt)
        frozen["loss_backward"] = dict(logits=str(logits), receipt=str(receipt), producer_commit=mode["producer_commit"])
    if "head_backward" in config:
        from serve.training.head_backward import freeze as freeze_head
        frozen["head_backward"] = freeze_head(config, storage)
    verify(frozen)
    return frozen


def inventory(trace):
    """Correlate actual CUDA kernels with profiler operator shapes, no replay."""
    events = trace["traceEvents"]
    operators = {
        str(e["args"]["External id"]): e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }
    launches = []
    for event in events:
        if event.get("cat") != "kernel":
            continue
        args = event.get("args", {})
        parent = operators.get(str(args.get("External id")), {})
        launches.append(dict(
            name=event["name"], duration_us=event.get("dur"),
            grid=args.get("grid"), block=args.get("block"),
            shared_bytes=args.get("shared memory"),
            operator=parent.get("name"),
            input_shapes=parent.get("args", {}).get("Input Dims"),
            input_types=parent.get("args", {}).get("Input type"),
        ))
    if not launches or any(not x["grid"] or not x["block"] for x in launches):
        raise ValueError("CUDA profiler did not record kernel launch geometry")
    return launches


def run(config, output):
    meta = verify(config)
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    settings = meta["settings"]
    if versions() != settings["packages"] or not torch.cuda.is_available():
        raise ValueError("Pinned CUDA training environment unavailable")
    output = Path(output)
    output.mkdir()
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # BF16 CUDA GEMMs use cuBLAS's deterministic workspace policy (set by guest).
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(8)
    model_dir = Path(config["manifest"]).parent / "model"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=settings["attention"],
    ).to("cuda")
    model.requires_grad_(False)
    model.train()
    snapshots = {}
    capture = False

    def keep(name, tensor):
        snapshots[name] = tensor.detach().cpu().contiguous().clone()

    class LoRA(torch.nn.Module):
        def __init__(self, base, name):
            super().__init__()
            self.base, self.name = base, name
            self.a = torch.nn.Parameter(torch.empty(settings["rank"], base.in_features,
                                                   device="cuda", dtype=torch.bfloat16))
            self.b = torch.nn.Parameter(torch.zeros(base.out_features, settings["rank"],
                                                   device="cuda", dtype=torch.bfloat16))
            torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

        def forward(self, x):
            z = torch.nn.functional.linear(x, self.a)
            delta = torch.nn.functional.linear(z, self.b)
            if capture:
                keep(self.name + ".x", x)
                keep(self.name + ".z", z)
                delta.register_hook(lambda grad: keep(self.name + ".delta_grad", grad))
                z.register_hook(lambda grad: keep(self.name + ".z_grad", grad))
            return self.base(x) + delta * (settings["alpha"] / settings["rank"])

    adapters = []
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in settings["targets"]:
            parent, attr = name.rsplit(".", 1)
            adapter = LoRA(module, name)
            setattr(model.get_submodule(parent), attr, adapter)
            adapters.append(adapter)
    if len(adapters) != 56:
        raise ValueError("Expected Qwen3-0.6B q/v adapters in all 28 layers")
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(list(params.values()), **settings["optimizer"])
    inputs = json.loads((model_dir.parent / "inputs.json").read_text())
    x = torch.tensor(inputs["input_ids"], device="cuda")
    labels = torch.tensor(inputs["labels"], device="cuda")
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()},
              str(output / "initial.safetensors"))
    losses = []

    def step(index):
        nonlocal capture
        optimizer.zero_grad(set_to_none=True)
        capture = index == settings["inventory_step"]
        if capture:
            for name, param in params.items():
                keep(name + ".before", param)
                for key, value in optimizer.state[param].items():
                    keep(name + ".optimizer_before." + key, value)
        with torch.profiler.record_function("training.forward"):
            logits = model(input_ids=x, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                      labels.reshape(-1))
        with torch.profiler.record_function("training.backward"):
            loss.backward()
        if capture:
            for name, param in params.items():
                if param.grad is None or not torch.isfinite(param.grad).all():
                    raise ValueError("Missing/nonfinite LoRA gradient: " + name)
                keep(name + ".gradient", param.grad)
        with torch.profiler.record_function("training.optimizer"):
            optimizer.step()
        if capture:
            for name, param in params.items():
                keep(name + ".after", param)
                for key, value in optimizer.state[param].items():
                    keep(name + ".optimizer_after." + key, value)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Nonfinite loss")
        losses.append(value)
        write(output / "progress.json", dict(completed_steps=len(losses), losses=losses))
        print("TRAINING_STEP", index, value, flush=True)

    for index in range(settings["steps"]):
        if index == settings["inventory_step"]:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            ) as profile:
                step(index)
            profile.export_chrome_trace(str(output / "step-trace.json"))
        else:
            step(index)
    launches = inventory(json.loads((output / "step-trace.json").read_text()))
    write(output / "kernels.json", dict(launches=launches, count=len(launches),
                                       classes=len({x["name"] for x in launches})))
    save_file(snapshots, str(output / "step.safetensors"))
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()},
              str(output / "final.safetensors"))
    verify(config)
    result = dict(
        pass_=True, boundary="stock CUDA PyTorch reference only; no ModelOS training executed",
        losses=losses, settings=settings, packages=versions(), torch_version=torch.__version__,
        torch_git=torch.version.git_version,
        runtime_files=meta["runtime_files"],
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        adapter_modules=[m.name for m in adapters], trainable_parameters=sum(p.numel() for p in params.values()),
        kernel_launches=len(launches), kernel_classes=len({x["name"] for x in launches}),
        input_manifest=config["manifest"], input_producer_commit=meta.get("producer_commit"),
        model_files=meta["model_files"],
        artifacts={name: str(output / name) for name in
                   ("initial.safetensors", "final.safetensors", "step.safetensors", "step-trace.json", "kernels.json")},
    )
    write(output / "done.json", result)
    return result


if __name__ == "__main__":
    run(dict(manifest=sys.argv[1]), sys.argv[2])
