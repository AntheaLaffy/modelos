"""Stock training component in the existing GPU queue and accepted guest."""

import fcntl
import json
from pathlib import Path
from tools.paths import paths
import shlex
import shutil
import time

from serve.eval import stock
from serve.eval.baselines import command
from serve.eval.guest import STOP, launch, vendor
from serve.eval.result import save, source_identity
from serve.training.reference import verify


def execute(job, config):
    verify(config)
    optimizer = config.get("optimizer") is not None
    lora = config.get("lora_scale_add") is not None
    loss_backward = config.get("loss_backward") is not None
    head_backward = config.get("head_backward") is not None
    if head_backward:
        from serve.training.head_backward import validate_config as validate_head
        validate_head(config)
    if loss_backward:
        from serve.training.loss_backward import validate_config as validate_loss
        validate_loss(config)
    if optimizer or lora:
        from serve.training.optimizer import validate_config
        validate_config(dict(config, optimizer=config["lora_scale_add"]) if lora else config)
    if config.get("after_modelos") and head_backward:
        operation=config["head_backward"].get("operation")
        gradient,inputs={
            "silu":("training-down-gradient.bf16","training-final-gate-up.bf16"),
            "gate_up":("training-silu-gradient.bf16",None),
            "output":("training-post-norm-gradient.bf16", None),
            "attention":("training-output-gradient.bf16", "training-attention-qkv.bf16"),
            "qk_norm_rope":("training-attention-gradient.bf16", "training-attention-raw_qkv.bf16"),
            "qkv":("training-qk_norm_rope-gradient.bf16","training-activations.bf16"),
            "layer":("training-final-norm-gradient.bf16","training-activations.bf16"),
            "backbone":("training-final-norm-gradient.bf16","training-activations.bf16"),
            "final_norm":("training-head-gradient.bf16","training-final-norm-inputs.bf16"),
            "post_norm":("training-gate-up-gradient.bf16","training-post-norm-inputs.bf16"),
        }[operation]
        mode=dict(config["head_backward"],gradient=str(job/"modelos"/gradient))
        if inputs:mode["inputs"]=str(job/"modelos"/inputs)
        if operation in ("qkv","layer","backbone"):mode["attention_output"]=str(job/"modelos/training-attention-raw_qkv.bf16")
        if operation in ("attention","qk_norm_rope"):mode["attention_output"]=str(job/"modelos"/("training-attention-qkv.bf16" if operation=="qk_norm_rope" else "training-attention-attention.bf16"))
        if operation in ("layer","backbone"):
            mode["raw_inputs"]=str(job/"modelos/training-attention-raw_qkv_layers.bf16")
            mode["saved_inputs"]=str(job/"modelos/training-attention-saved_layers.bf16")
        if operation in ("qk_norm_rope","layer","backbone"):mode["inputs_receipt"]=str(job/"modelos/training-attention-inputs.json")
        if operation=="post_norm":mode["residual_gradient"]=str(job/"modelos/training-final-norm-gradient.bf16")
        config=dict(config,head_backward=mode)
    root = job / "training-reference"
    root.mkdir()
    result = dict(pass_=False, boundary="stock PyTorch LoRA reference; native training pending")
    try:
        cache = root / "cache"
        _, env = command("sglang-stock", Path(config["manifest"]).parent / "model", cache,
                         Path(__file__).resolve().parents[2])
        for name in ("home", "tmp", "triton", "inductor"):
            (cache / name).mkdir(parents=True, exist_ok=True)
        env.update(MODELOS_SOURCE_COMMIT=source_identity()["commit"],
                   TORCHINDUCTOR_COMPILE_THREADS="1", OMP_NUM_THREADS="4",
                   TMPDIR=str(cache / "tmp"), PYTHONDONTWRITEBYTECODE="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        worker = "head_backward.py" if head_backward else "loss_backward.py" if loss_backward else "lora_pointwise.py" if lora else "optimizer.py" if optimizer else "reference.py"
        argument = config["manifest"]
        if optimizer or lora or loss_backward or head_backward:
            manifest = root / "component-input.json"
            manifest.write_text(json.dumps(config, indent=2) + "\n")
            argument = str(manifest)
        argv = [str(paths["venvs"] / "perf-sglang/bin/python"),
                str(Path(__file__).with_name(worker)), argument,
                str(root / "data")]
        (root / "guest.sh").write_text("set -eu\nexec env " + shlex.join(
            [key + "=" + value for key, value in env.items()] + argv) + "\n")
        stock.prepare(root)
        with paths["gpu_lock"].open("a") as reservation:
            fcntl.flock(reservation, fcntl.LOCK_EX)
            with launch(stock.payload(root), root, profile="small", lock_held=True) as vm:
                deadline = time.monotonic() + 600
                while True:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    if "PERF_JOB_EXIT=0" in log:
                        break
                    if "PERF_JOB_EXIT=" in log or vm.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Training reference failed: " + log[-4000:])
                    time.sleep(0.05)
        data = root / "data"
        actual = json.loads((data / "done.json").read_text())
        if actual.get("pass_") is not True:
            raise ValueError("Incomplete training reference")
        for name, pin in actual["artifacts"].items():
            if not (data / name).is_file():
                raise ValueError("Training output changed: " + name)
        verify(config)
        result.update(pass_=True, reference=actual)
        if optimizer:
            result["boundary"] = "stock compiled AdamW component; native optimizer and loss curve pending"
        if lora:
            result["boundary"] = "stock compiled LoRA scale/add component; native integration and loss curve pending"
        if loss_backward:
            result["boundary"] = "stock compiled cross-entropy gradient from real native logits; native full backward/optimizer pending"
        if head_backward:
            result["boundary"] = actual["boundary"]
        return result
    except BaseException as error:
        result["error"] = repr(error)
        if vendor() == 0xFFFF:
            STOP.write_text("Training reference real vendor ffff: " + str(root) + "\n")
        else:
            from serve.eval.health import health, HealthSetupError, HealthFailure
            try:
                result["health"] = health(job)
            except HealthSetupError as setup:
                result["health_not_run"] = str(setup)
            except HealthFailure as fault:
                result["health_error"] = repr(fault)
                STOP.write_text("Stock CUDA health failed after training reference: " + str(root) + "\n")
            except Exception as fault:
                result["health_error"] = repr(fault)
        raise
    finally:
        save(root / "done.json", result)
        shutil.rmtree(cache, ignore_errors=True)
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root", ignore_errors=True)
