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

from eval.artifacts import freeze_perf, snapshot_file
from eval.guest import launch, client_affinity, vendor, STOP
from eval.process import client_group
from eval.result import save
from eval.strata.oracle import freeze as freeze_runtime, PYTHON, ENGINE


SHAPES = ((128, 128, 1), (128, 128, 4), (2048, 16, 4))


def freeze(config, storage, job):
    runtime = freeze_runtime(config, storage)
    model = json.loads((Path(runtime["bundle"]) / "model-config.json").read_text())
    client = freeze_perf(config["client"], storage, job, require_corpus=False)
    result = dict(runtime, client=client, producer_commit=config["producer_commit"],
                  model_source=model["repo"], precision=model["precision"],
                  shapes=config.get("shapes", SHAPES), repeats=config.get("repeats", 3),
                  fresh_prompts=config.get("fresh_prompts", False))
    if config.get("prompt_text"):
        # One user message timed in every repeat (prompt cache off).
        result["prompt_text"] = snapshot_file(config["prompt_text"], storage / "prompt.txt")
    if config.get("agent_corpus"):
        # Recorded agent turns, each with its session's messages (eval/traces/agent_swesmith.py).
        result["agent_corpus"] = snapshot_file(config["agent_corpus"], storage / "agent.jsonl")
    if config.get("prompt_corpus"):
        # Different prompts per request (distinct-prompt scenes), the warmup from outside the set.
        result["prompt_corpus"] = snapshot_file(config["prompt_corpus"], storage / "corpus.jsonl")
        if config.get("warmup_text"):
            result["warmup_text"] = snapshot_file(config["warmup_text"], storage / "warmup.json")
    # Strata's own diagnostic switches (STRATA_VERIFY_PROFILE, STRATA_DECODE_TIMING)
    # and nvidia-smi clock samples, for a profile next to ModelOS on the same prompt.
    result["environment"] = config.get("environment", {})
    result["gpu_clocks"] = config.get("gpu_clocks", False)
    # An instrumented capture needs two files inside the guest: a hook that the engine loads (LD_PRELOAD) and
    # any small collector it preloads. Both are frozen like every other input, so a results line names the exact
    # bytes that produced it. The token observer stays the client's, unchanged.
    for key, name in (("capture_hook", "capture-hook.so"), ("capture_preload", "capture-preload.so")):
        if config.get(key):
            result[key] = snapshot_file(config[key], storage / name, immutable=True)
    if config.get("quality"):
        quality = config["quality"]
        references = {}
        for name in ("quality.json", "generation-quality.json"):
            path = Path(quality["directory"]) / name
            references[name] = snapshot_file(path, storage / name, immutable=True)
        result["quality"] = dict(quality, references=references)
    return result


def cold_first_token(root):
    """Each prompt's first token time the first time that prompt was sent, in seconds.

    The frozen client's reference pass ran BEFORE its timed cohort, so every timed request found its
    prompt's prefix already resident and the matrix's `ttft_p50_s` is a warm number. The retained
    `original-worker-*.json` holds those first, untimed-but-timed requests; the queue properly waited for
    the first one, so its latency is the cold one. Both are kept: a reader needs to see which is which
    rather than one number pretending to be the other.
    """
    found = []
    for path in sorted(root.glob("original-worker-*.json")):
        try:
            requests = json.loads(path.read_text())
        except ValueError:
            continue
        for request in requests:
            if isinstance(request.get("ttft_s"), (int, float)):
                found.append(dict(case=path.stem, ttft_s=request["ttft_s"]))
                break
    if not found:
        return dict(samples=[], median_s=None, count=0)
    values = sorted(sample["ttft_s"] for sample in found)
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    # A list of samples is its median; keep both so a reader can see the spread it came from.
    return dict(samples=found, median_s=median, count=len(values))


def agent_summary(rows):
    """An agent replay's turns, one cell each: the first token and the time a
    token as medians over the turns, and the prompt tokens Strata's
    conversation cache reused."""
    import statistics
    def q(values, f):
        values = sorted(values)
        return values[min(len(values) - 1, int(f * len(values)))] if values else None
    requests = [x for r in rows for x in r["requests"]]
    ttft = [r["ttft_p50_s"] * 1000 for r in rows if r.get("ttft_p50_s") is not None]
    tpot = [1000 / r["decode_cohort_output_tok_s"] for r in rows if r.get("decode_cohort_output_tok_s")]
    prompt = sum(x["native"].get("prompt_tokens", 0) for x in requests)
    reused = sum(x["native"].get("reused", 0) for x in requests)
    return dict(turns=len(rows), requests=len(requests),
                ttft_p50_ms=statistics.median(ttft) if ttft else None, ttft_p99_ms=q(ttft, 0.99),
                tpot_p50_ms=statistics.median(tpot) if tpot else None, tpot_p99_ms=q(tpot, 0.99),
                prompt_tokens=prompt, reused_tokens=reused, reused_fraction=reused / prompt if prompt else None,
                output_tokens=sum(len(x["output_ids"]) for x in requests),
                boundary="first token from the engine's first output ID after the request reached it; "
                         "time a token from its decode rate; each turn once, in session order")


def execute(job, config):
    bundle, disk = Path(config["bundle"]), Path(config["disk"])
    root = job / "strata-baseline"
    root.mkdir()
    source = Path(__file__).resolve().parents[1] / "eval/strata"
    for name in ("bench.py", "observe.py", "http_client.py"):
        shutil.copy2(source / name, root / name)
    quality = config.get("quality")
    if quality:
        references = root / "reference"
        references.mkdir()
        for name, path in quality["references"].items():
            shutil.copy2(path, references / name)
    command = [
        str(paths["workspace"] / PYTHON), "/out/bench.py",
        "--source", str(paths["guest_offload_source"]),
        "--engine", str(paths["guest_state"] / "image/opt/strata/components/engine" / ENGINE / "strata"),
        "--out", "/out",
        "--model-config", str(paths["guest_model_config"]), "--mode", "http-quality" if quality else "http",
        "--resident-required", "--headroom-gib", "0.5", "--context", "8192",
    ]
    if config.get("agent_corpus"):
        # Recorded agent sessions at Strata's serve defaults (--prefill auto, no slots).
        shutil.copy2(config["agent_corpus"], root / "agent.jsonl")
        command += ["--agent-corpus", "/out/agent.jsonl"]
    else:
        command += ["--prefill", "512", "--slots", "4", "--slot-context", "8192"]
    if quality:
        command += ["--reference-dir", "/out/reference"]
    elif config.get("agent_corpus"):
        pass
    else:
        for shape in config["shapes"]:
            command += ["--shape", ":".join(map(str, shape))]
        if config["fresh_prompts"]:
            command += ["--fresh-prompts", "--samples", str(config["repeats"]) ]
        if config.get("prompt_text"):
            shutil.copy2(config["prompt_text"], root / "prompt.txt")
            command += ["--prompt-text", "/out/prompt.txt"]
        if config.get("prompt_corpus"):
            shutil.copy2(config["prompt_corpus"], root / "corpus.jsonl")
            command += ["--prompt-corpus", "/out/corpus.jsonl", "--samples", str(config["repeats"])]
            if config.get("warmup_text"):
                shutil.copy2(config["warmup_text"], root / "warmup.json")
                command += ["--warmup-text", "/out/warmup.json"]
    hook = None
    if config.get("capture_hook"):
        shutil.copy2(config["capture_hook"], root / "capture-hook.so")
        hook = "/out/capture-hook.so"
        if config.get("capture_preload"):
            shutil.copy2(config["capture_preload"], root / "capture-preload.so")
            hook = "/out/capture-preload.so:/out/capture-hook.so"
    exports = ("export LD_PRELOAD=%s\n" % hook if hook else "")
    exports += "".join("export %s=%s\n" % (k, shlex.quote(str(v))) for k, v in config["environment"].items())
    clocks = ("nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.sm,clocks.mem,pstate,power.draw,utilization.gpu "
              "--format=csv -lms 100 > /out/gpu-clocks.csv 2>&1 &\n") if config["gpu_clocks"] else ""
    (root / "guest.sh").write_text(
        "set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n"
        "export HOME=/tmp/baseline-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\n" + exports +
        'mkdir -p "$HOME"\n' + clocks + "exec " + shlex.join(command) + "\n"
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
                    client = [config["client"]["python"], str(root / "http_client.py"),
                              "--out", str(root), "--url", f"http://{vm.host}:8095",
                              "--repeats", "1" if quality or config["fresh_prompts"] or config.get("prompt_corpus") else str(config["repeats"]), "--reference-comparison"]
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
                    result.update(pass_=True, rows=rows,
                                  agent=agent_summary(rows) if config.get("agent_corpus") else None,
                                  first_occurrence_s=cold_first_token(root),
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
