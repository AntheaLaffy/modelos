"""Pinned stock-CUDA LoRA reference; executed only by the unified GPU queue."""

import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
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
        "transformers/modeling_utils.py",
        "transformers/masking_utils.py", "nvidia/cu13/lib/libcublas.so.13",
        "nvidia/cu13/lib/libcublasLt.so.13", "nvidia/cu13/lib/libcudart.so.13",
    ]
    return [str(site / name) for name in names]


def prepare(output, model):
    """Bootstrap pins exact model, text, token IDs and training configuration."""
    from tokenizers import Tokenizer

    settings = recipe()
    output, model = Path(output).resolve(), Path(model).resolve()
    output.mkdir(exist_ok=False, parents=True)
    text = Path(__file__).with_name("text.txt").read_bytes()
    (output / "text.txt").write_bytes(text)
    ids = Tokenizer.from_file(str(model / "tokenizer.json")).encode(
        text.decode(), add_special_tokens=False
    ).ids[: settings["sequence"] + 1]
    write(output / "inputs.json", dict(input_ids=[ids[:-1]], labels=[ids[1:]]))
    pins = {}
    (output / "model").mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        os.link(model / name, output / "model" / name)
        pins[name] = str(output / "model" / name)
    from eval.result import source_identity

    meta = dict(
        producer_commit=source_identity()["commit"],
        settings=settings,
        packages=versions(),
        prepared_tokens=len(ids),
        model_files=pins,
        runtime_files=runtime_files(),
        files=["text.txt", "inputs.json"],
    )
    write(output / "reference.json", meta)
    return dict(manifest=str(output / "reference.json"))


def verify(config):
    path = Path(config["manifest"])
    meta = json.loads(path.read_text())
    # Older manifests may map these paths to retired digest values. Only the
    # named files participate in this recipe; never copy those values forward.
    for name in ("files", "model_files", "runtime_files"):
        meta[name] = list(meta[name])
    inputs = json.loads((path.parent / "inputs.json").read_text())
    meta["input_observations"] = dict(
        settings_match=meta["settings"] == recipe(),
        missing_files=[str(path.parent / name) for name in meta["files"] if not (path.parent / name).is_file()],
        missing_model_files=[str(path.parent / "model" / name) for name in meta["model_files"] if not (path.parent / "model" / name).is_file()],
        missing_runtime_files=[name for name in meta["runtime_files"] if not Path(name).is_file()],
        input_row_lengths={name: [len(row) for row in inputs[name]] for name in ("input_ids", "labels")},
        next_token_labels=(len(inputs["labels"]) == len(inputs["input_ids"]) and
            all(label[:-1] == tokens[1:] for tokens,label in zip(inputs["input_ids"],inputs["labels"]))),
    )
    return meta


def freeze(config, storage):
    meta = verify(config)
    source = Path(config["manifest"]).parent
    target = storage / "training-input"
    target.mkdir()
    (target / "model").mkdir()
    for name in meta["files"]:
        os.link(source / name, target / name)
    # Keep producer metadata intact and retain only named inputs in new manifests.
    meta["source_manifest"] = str(source / "reference.json")
    write(target / "reference.json", meta)
    for name in meta["model_files"]:
        os.link(source / "model" / name, target / "model" / name)
    frozen = dict(manifest=str(target / "reference.json"))
    if config.get("after_modelos"):
        frozen["after_modelos"] = True
    for component in ("optimizer", "lora_scale_add"):
        if component not in config:
            continue
        from kernels.capture.training.optimizer import validate_config
        mode = validate_config(dict(config, optimizer=config[component]))
        if mode.get("native_gradient"):
            source=mode["native_gradient"];directory=storage/"training-native-gradient";directory.mkdir()
            native={}
            for name,file in [("state","state.json"),("backbone","backbone.json"),("receipt","receipt.json"),("gradient","gradient.bf16")]:
                target_path=directory/file;os.link(source[name],target_path);native[name]=str(target_path)
            state=json.loads(Path(source["state"]).read_text())
            for key in ["payload","optimizer_payload"]:
                file=state[key]["file"];os.link(Path(source["state"]).parent/file,directory/file)
            frozen[component]=dict(native_gradient=native,producer_commit=mode["producer_commit"])
        else:
            snapshot = storage / "training-step.safetensors"
            os.link(mode["snapshot"], snapshot)
            frozen[component] = dict(snapshot=str(snapshot), producer_commit=mode["producer_commit"])
            if mode.get("native_layout"):
                layout=storage/"training-parameter-layout.json";os.link(mode["native_layout"],layout)
                frozen[component]["native_layout"]=str(layout)
    if "loss_backward" in config:
        from kernels.capture.training.loss_backward import validate_config
        mode = validate_config(config)
        logits, receipt = storage / "training-loss-logits.bf16", storage / "training-loss-receipt.json"
        os.link(mode["logits"], logits)
        os.link(mode["receipt"], receipt)
        frozen["loss_backward"] = dict(logits=str(logits), receipt=str(receipt), producer_commit=mode["producer_commit"])
    if "head_backward" in config:
        from kernels.capture.training.head_backward import freeze as freeze_head
        frozen["head_backward"] = freeze_head(config, storage)
    if config.get('performance'):
        performance=dict(config['performance'])
        target=storage/'training-performance-state.safetensors'
        os.link(performance['state'],target);performance['state']=str(target)
        frozen['performance']=performance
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
    return launches


def run(config, output):
    meta = verify(config)
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    settings = meta["settings"]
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
    gradient_observations = []
    nonfinite_losses = []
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
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(list(params.values()), **settings["optimizer"])
    inputs = json.loads((model_dir.parent / "inputs.json").read_text())
    x = torch.tensor(inputs["input_ids"], device="cuda")
    labels = torch.tensor(inputs["labels"], device="cuda")
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()},
              str(output / "initial.safetensors"))
    losses = []
    performance=config.get('performance');step_times=[];restored=None
    if performance:
        from safetensors.torch import load_file
        restored=load_file(performance['state'],device='cpu')
        save_file({name:restored[name+'.before'] for name in params},str(output/'initial.safetensors'))

    def step(index):
        nonlocal capture
        optimizer.zero_grad(set_to_none=True)
        capture = not performance and index == settings["inventory_step"]
        if performance:
            import time
            with torch.no_grad():
                for name,param in params.items():
                    param.copy_(restored[name+'.before'].to(param.device))
                    optimizer.state[param]=dict(step=restored[name+'.optimizer_before.step'].clone(),
                        exp_avg=restored[name+'.optimizer_before.exp_avg'].to(param.device),
                        exp_avg_sq=restored[name+'.optimizer_before.exp_avg_sq'].to(param.device))
            torch.cuda.synchronize();started=time.perf_counter_ns()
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
                gradient_observations.append(dict(name=name, missing=param.grad is None,
                    finite=bool(torch.isfinite(param.grad).all()) if param.grad is not None else None))
                if param.grad is not None:
                    keep(name + ".gradient", param.grad)
        with torch.profiler.record_function("training.optimizer"):
            optimizer.step()
        if performance:
            torch.cuda.synchronize();step_times.append(time.perf_counter_ns()-started)
        if capture:
            for name, param in params.items():
                keep(name + ".after", param)
                for key, value in optimizer.state[param].items():
                    keep(name + ".optimizer_after." + key, value)
        value = loss.item()
        if not math.isfinite(value):
            nonfinite_losses.append(dict(step=index, value=repr(value)))
        losses.append(value if math.isfinite(value) else None)
        write(output / "progress.json", dict(completed_steps=len(losses), losses=losses,
            step_times_ns=step_times, nonfinite_losses=nonfinite_losses))
        print("TRAINING_STEP", index, value, flush=True)

    for index in range(performance['samples'] if performance else settings["steps"]):
        if not performance and index == settings["inventory_step"]:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            ) as profile:
                step(index)
            profile.export_chrome_trace(str(output / "step-trace.json"))
        else:
            step(index)
    launches = inventory(json.loads((output / "step-trace.json").read_text())) if not performance else []
    write(output / "kernels.json", dict(launches=launches, count=len(launches),
                                       classes=len({x["name"] for x in launches})))
    if not performance:save_file(snapshots, str(output / "step.safetensors"))
    save_file({name: p.detach().cpu().contiguous() for name, p in params.items()},
              str(output / "final.safetensors"))
    verify(config)
    result = dict(
        pass_=True, boundary="stock CUDA PyTorch reference only; no ModelOS training executed",
        losses=losses, settings=settings, packages=versions(), torch_version=torch.__version__,
        step_times_ns=step_times,performance_state=performance['state'] if performance else None,
        timing_boundary='Original PyTorch forward/cross-entropy/backward/AdamW through CUDA synchronization; same restored state before each trial; excludes restoration and zero_grad' if performance else None,
        torch_git=torch.version.git_version,
        runtime_files=list(dict.fromkeys([*meta["runtime_files"], inspect.getfile(type(model))])),
        input_observations=meta["input_observations"], gradient_observations=gradient_observations,
        nonfinite_losses=nonfinite_losses,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        adapter_modules=[m.name for m in adapters], trainable_parameters=sum(p.numel() for p in params.values()),
        kernel_launches=len(launches), kernel_classes=len({x["name"] for x in launches}),
        input_manifest=config["manifest"], input_producer_commit=meta.get("producer_commit"),
        model_files=meta["model_files"],
        artifacts={name: str(output / name) for name in
                   ("initial.safetensors", "final.safetensors", "step.safetensors", "step-trace.json", "kernels.json") if (output/name).exists()},
    )
    write(output / "done.json", result)
    return result


def main(argv=None):
    config_path, output = sys.argv[1:] if argv is None else argv
    return run(json.loads(Path(config_path).read_text()), output)


if __name__ == "__main__":
    main()
