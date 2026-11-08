"""Packaged Qwen3.8 IQ3_S HTTP baseline, admitted by the one GPU job queue.

This adapter reuses the accepted immutable Strata runtime and HTTP client.
It does not prepare another engine, model pack, VM launcher or queue.
"""

import fcntl
import json
from pathlib import Path
from tools.paths import paths
import shlex
import shutil
import subprocess
import time
import urllib.request

from serve.eval.artifacts import freeze_perf, snapshot_file
from serve.eval.guest import launch, client_affinity, vendor, STOP
from serve.eval.process import client_group
from serve.eval.result import save
from serve.offload.oracle import freeze as freeze_runtime, PYTHON, ENGINE


SHAPES = ((128, 128, 1), (128, 128, 4), (2048, 16, 4))


def freeze(config, storage, job):
    runtime = freeze_runtime(config, storage)
    model = json.loads((Path(runtime["bundle"]) / "model-config.json").read_text())
    client = freeze_perf(config["client"], storage, job, require_corpus=False)
    result = dict(runtime, client=client, producer_commit=config["producer_commit"],
                  model_source=model["repo"], precision=model["precision"])
    if config.get("quality"):
        quality = config["quality"]
        references = {}
        for name in ("quality.json", "generation-quality.json"):
            path = Path(quality["directory"]) / name
            references[name] = snapshot_file(path, storage / name, immutable=True)
        result["quality"] = dict(quality, references=references)
    return result


def execute(job, config):
    bundle, disk = Path(config["bundle"]), Path(config["disk"])
    root = job / "strata-baseline"
    root.mkdir()
    source = Path(__file__).resolve().parents[1] / "core"
    for name in ("strata-bench.py", "strata-http-hook.py", "strata-http-client.py"):
        shutil.copy2(source / name, root / ("bench.py" if name == "strata-bench.py" else name))
    quality = config.get("quality")
    if quality:
        references = root / "reference"
        references.mkdir()
        for name, path in quality["references"].items():
            shutil.copy2(path, references / name)
    command = [
        str(paths["workspace"] / PYTHON), "/out/bench.py",
        "--source", str(paths["offload_source"]),
        "--engine", str(paths["guest_state"] / "image/opt/strata/components/engine" / ENGINE / "strata"),
        "--out", "/out",
        "--model-config", str(paths["guest_model_config"]), "--mode", "http-quality" if quality else "http",
        "--resident-required", "--headroom-gib", "0.5", "--prefill", "512",
        "--slots", "4", "--slot-context", "8192", "--context", "8192",
    ]
    if quality:
        command += ["--reference-dir", "/out/reference"]
    else:
        for shape in SHAPES:
            command += ["--shape", ":".join(map(str, shape))]
    (root / "guest.sh").write_text(
        "set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n"
        "export HOME=/tmp/baseline-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\n"
        'mkdir -p "$HOME"\nexec ' + shlex.join(command) + "\n"
    )
    payload = [
        "qemu-system-x86_64", "-kernel", str(bundle / "kernel"),
        "-initrd", str(bundle / "init.cpio.gz"),
        "-append", "console=ttyS0 panic=-1 efi=noruntime",
        "-virtfs", f"local,path={bundle / 'root'},mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs", f"local,path={bundle},mount_tag=workspace,security_model=none,readonly=on",
        "-virtfs", f"local,path={root},mount_tag=offloadout,security_model=none",
    ]
    result = dict(
        pass_=False, diagnostic=True, plan_eligible=False,
        model=config["model_source"], precision=config["precision"], engine=ENGINE,
        boundary="Packaged Strata production chat HTTP/SSE, server tokenizer/detokenizer, upstream SGLang serving client, canonical tap/vhost; independent B1 original-worker IDs and final text; observer native token counts; no response-token-ID or per-token SSE gate, observer timing overhead retained; diagnostic only",
    )
    try:
        with paths["gpu_lock"].open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with launch(payload, root, profile="offload", timing_disk=disk, lock_held=True) as vm:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                ready = time.monotonic() + 1200
                readiness_error = None
                while True:
                    try:
                        request = urllib.request.Request(f"http://{vm.host}:8095/health",
                            headers={"Authorization": "Bearer modelos-local-benchmark"})
                        with opener.open(request, timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError as error:
                        readiness_error = repr(error)
                    if vm.poll() is not None or time.monotonic() > ready:
                        raise RuntimeError("Strata HTTP readiness failed: " + str(readiness_error) + "; see eval-boot.log")
                    time.sleep(.2)
                # Verify the shared launcher before any measured request. The
                # client asks the production server to exit after its last gate.
                vm.verify()
                with (root / "client.log").open("w") as log, client_affinity():
                    client = [config["client"]["python"], str(root / "strata-http-client.py"),
                              "--out", str(root), "--url", f"http://{vm.host}:8095",
                              "--repeats", "1" if quality else "3", "--reference-comparison"]
                    with client_group(client, stdout=log, stderr=subprocess.STDOUT) as child:
                        deadline = time.monotonic() + 1800
                        while child.poll() is None:
                            if vm.poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError("Strata HTTP guest/client failed; see baseline logs")
                            time.sleep(.1)
                        if child.returncode:
                            raise RuntimeError("Strata HTTP client gate failed; see client.log")
                result.update(launcher=str(root / "launcher.json"), source_runtime=str(bundle),
                              model_pack=str(disk), producer_commit=config["producer_commit"])
                if quality:
                    checked = {}
                    for name in ("quality.json", "generation-quality.json"):
                        data = json.loads((root / name).read_text())
                        records = data["records"]
                        checked[name] = dict(cases=len(records), exact_bf16=sum(r["exact"] for r in records),
                            integer_correct=sum(r["correct"] for r in records),
                            reference_request_mismatch_rate=sum(not r["exact_original_worker"] for r in records)/len(records) if records else None,
                            reference=str(root / "reference" / name), result=str(root / name))
                    result.update(pass_=True, quality=checked, reference_provenance=quality,
                        boundary="Strata production chat HTTP/SSE over canonical tap/vhost; C1 with batch disabled for EOG logit bans and public --prompt-cache0 (full fresh prompt each request), same BF16 prompt IDs; requested QA and generation cases completed. Own original-worker IDs/final HTTP text and BF16 agreement are observations; native IDs from observer, not response; no numeric equality gate.")
                else:
                    rows = json.loads((root / "http-matrix.json").read_text())
                    if len(rows) != len(SHAPES) * 3:
                        raise ValueError("Incomplete Q4 three-repeat matrix")
                    for shape in SHAPES:
                        cells = [r for r in rows if (r["prompt_tokens"], r["output_tokens_each"], r["clients"]) == shape]
                        if len(cells) != 3:
                            raise ValueError("Incomplete requested Strata matrix repeats: " + repr(shape))
                    result.update(pass_=True, rows=rows,
                                  quality="not_run; separate BF16/integer observations")
    except BaseException as error:
        result["error"] = repr(error)
        if quality:
            # Preserve complete or partial quality observations after execution errors.
            result["quality"] = {}
            for name in ("quality.json", "generation-quality.json"):
                path = root / name
                if path.is_file():
                    rows = json.loads(path.read_text())["records"]
                    result["quality"][name] = dict(cases=len(rows),
                        exact_bf16=sum(r["exact"] for r in rows),
                        integer_correct=sum(r["correct"] for r in rows),
                        original_worker_failures=sum(not r["exact_original_worker"] for r in rows),
                        result=str(path), complete=len(rows) == len(json.loads((root / "reference" / name).read_text())["records"]))
        raise
    finally:
        result["vendor_after"] = hex(vendor())
        if result["vendor_after"] == "0xffff":
            STOP.write_text("Real GPU vendor ffff after Strata HTTP baseline " + str(root) + "\n")
            result["pass_"] = False
        save(root / "done.json", result)
    return result
