"""Stock training component in the existing GPU queue and accepted guest."""

import fcntl
import json
from pathlib import Path
import shlex
import shutil
import time

from serve.eval import stock
from serve.eval.baselines import command
from serve.eval.guest import STOP, launch, vendor
from serve.eval.result import save
from serve.training.reference import digest, verify


def execute(job, config):
    verify(config)
    root = job / "training-reference"
    root.mkdir()
    result = dict(pass_=False, boundary="stock PyTorch LoRA reference; native training pending")
    try:
        cache = root / "cache"
        _, env = command("sglang-stock", Path(config["manifest"]).parent / "model", cache,
                         Path(__file__).resolve().parents[2])
        for name in ("home", "tmp", "triton", "inductor"):
            (cache / name).mkdir(parents=True, exist_ok=True)
        env.update(TMPDIR=str(cache / "tmp"), PYTHONDONTWRITEBYTECODE="1",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
        argv = ["/workspaces/venvs/perf-sglang/bin/python",
                str(Path(__file__).with_name("reference.py")), config["manifest"], config["sha256"],
                str(root / "data")]
        (root / "guest.sh").write_text("set -eu\nexec env " + shlex.join(
            [key + "=" + value for key, value in env.items()] + argv) + "\n")
        stock.prepare(root)
        with Path("/workspaces/gpu.lock").open("a") as reservation:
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
            if digest(data / name) != pin:
                raise ValueError("Training output changed: " + name)
        verify(config)
        result.update(pass_=True, reference=actual)
        return result
    except BaseException as error:
        result["error"] = repr(error)
        if vendor() == 0xFFFF:
            STOP.write_text("Training reference real vendor ffff: " + str(root) + "\n")
        else:
            from serve.eval.health import health, HealthSetupError
            try:
                result["health"] = health(job)
            except HealthSetupError as setup:
                result["health_not_run"] = str(setup)
            except Exception as fault:
                result["health_error"] = repr(fault)
                STOP.write_text("Stock CUDA health failed after training reference: " + str(root) + "\n")
        raise
    finally:
        save(root / "done.json", result)
        shutil.rmtree(cache, ignore_errors=True)
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root", ignore_errors=True)
