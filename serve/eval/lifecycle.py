"""Q3 baseline adapter inside the canonical perf guest/client; never a VM runner."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def validate_models(mode):
    models = mode["models"]
    if {m["name"] for m in models} != {"Qwen3-0.6B", "Qwen3.8-Flash-Next"} or len(models) != 2:
        raise ValueError("Q3 requires Qwen3-0.6B and Qwen3.8-Flash-Next (operator150)")
    for model in models:
        required = "strata" if model["name"] == "Qwen3.8-Flash-Next" else "vllm"
        if model.get("engine") != required:
            raise ValueError("Q3 model requires its qualified engine: " + model["name"])
    return models


def control(base, path):
    request = urllib.request.Request(base + path, data=b"", method="POST")
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=120
    ) as r:
        if r.status != 200:
            raise ValueError("Lifecycle HTTP control failed")
        r.read()


def servers(job):
    """Start only baseline engines in the existing stock guest."""
    from serve.eval.baselines import command
    from serve.eval.result import save

    inputs = json.loads((job / "inputs.json").read_text())
    cfg = (inputs.get("perf") or inputs["lifecycle"])["lifecycle"]
    validate_models(cfg)
    import importlib.metadata

    if importlib.metadata.version("vllm") != "0.32.0":
        raise ValueError("Lifecycle requires the plan's vLLM0.32.0")
    if cfg["engine"] != "vllm" or cfg["level"] != 1 or len(cfg["models"]) != 2:
        raise ValueError("This adapter currently covers vLLM level1 RAM activation")
    root = job / "lifecycle"
    root.mkdir(exist_ok=True)
    children = []
    try:
        for i, model in enumerate(cfg["models"]):
            cache = root / f"cache-{i}"
            for name in ("home", "tmp", "triton", "inductor"):
                (cache / name).mkdir(parents=True, exist_ok=True)
            argv, env = command("vllm", model["path"], cache, ROOT)
            argv[argv.index("--port") + 1] = str(8000 + i)
            argv += ["--enable-sleep-mode"]
            with (root / f"server-{i}.log").open("w") as log:
                process = subprocess.Popen(
                    argv,
                    env=dict(os.environ, **env),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            children.append(process)
            base = f"http://127.0.0.1:{8000 + i}"
            deadline = time.monotonic() + 600
            while True:
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=2) as r:
                        json.load(r)
                    break
                except (OSError, ValueError):
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Baseline engine failed readiness")
                    time.sleep(0.1)
            control(base, "/sleep?level=1")
        control("http://127.0.0.1:8000", "/wake_up")
        save(root / "ready.json", dict(pass_=True, ports=[8000, 8001]))
        while not (job / "client-done.json").exists():
            if any(p.poll() is not None for p in children):
                raise RuntimeError("Lifecycle engine exited")
            time.sleep(0.1)
    finally:
        for p in reversed(children):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def run(job, cfg, activation):
    """Time activation for completed requests; token/text differences are data."""
    from serve.eval.boundary import measure, original_worker
    from urllib.parse import urlsplit

    mode = cfg["lifecycle"]
    validate_models(mode)
    if mode["engine"] != "vllm" or mode["level"] != 1 or len(mode["models"]) != 2:
        raise ValueError("This adapter currently covers vLLM level1 RAM activation")
    root = job / "lifecycle"
    root.mkdir(exist_ok=True)
    host = urlsplit(activation["base"]).hostname
    bases = [f"http://{host}:{8000 + i}" for i in range(2)]
    expected = []
    for i, model in enumerate(mode["models"]):
        if i:
            control(bases[0], "/sleep?level=1")
            control(bases[1], "/wake_up")
        cases = []
        for line in Path(model["corpus"]).read_text().splitlines():
            case = json.loads(line)
            if len(case["input_ids"]) != 128:
                continue
            cases.append(dict(case, output_tokens=1))
        if len(cases) < 20 or len({c["text"] for c in cases[:20]}) != 20:
            raise ValueError("Need20distinct128-token text prompts per model")
        cases = cases[:20]
        expected.append(
            [
                dict(c, **original_worker(bases[i], c, backend="vllm", model_name="perf"))
                for c in cases
            ]
        )
    control(bases[1], "/sleep?level=1")
    control(bases[0], "/wake_up")
    rows = []
    active = 0
    for repeat in range(20):
        for target in (1, 0):
            # Verify A is serving immediately before the activation trigger.
            c = expected[active][repeat]
            check = original_worker(bases[active], c, backend="vllm", model_name="perf")
            active_tokens_exact=check["output_ids"] == c["output_ids"]
            active_text_exact=check["output_text"] == c["output_text"]
            first = []
            begin = time.monotonic_ns()
            control(bases[active], "/sleep?level=1")
            parked = time.monotonic_ns()
            control(bases[target], "/wake_up")
            awake = time.monotonic_ns()
            result, ids = measure(
                bases[target],
                [expected[target][repeat]],
                128,
                1,
                root / "harness.jsonl",
                f"activation-{target}-{repeat}",
                backend="vllm",
                model_name="perf",
                token_ids=True,
                on_first_token=first.append,
            )
            complete = time.monotonic_ns()
            if not result["protocol_completed"]:
                raise AssertionError("Incomplete lifecycle output token count")
            token_mismatches=None
            wanted=expected[target][repeat]["output_ids"]
            if ids[0] is not None:
                token_mismatches=abs(len(ids[0])-len(wanted))+sum(a!=b for a,b in zip(ids[0],wanted))
            rows.append(
                dict(
                    model=mode["models"][target]["name"],
                    repeat=repeat,
                    tier="ram-level1",
                    activation_ns=first[0] - begin if first else None,
                    park_a_ns=parked - begin,
                    wake_b_ns=awake - parked,
                    wake_to_first_ns=first[0] - awake if first else None,
                    complete_ns=complete - begin,
                    exact=result["exact_streams"] == 1,
                    token_mismatches=token_mismatches,
                    token_mismatch_rate=token_mismatches/max(len(wanted),len(ids[0])) if token_mismatches is not None and max(len(wanted),len(ids[0])) else None,
                    text_mismatch=result["output_texts"][0] != expected[target][repeat]["output_text"],
                    active_tokens_exact=active_tokens_exact,
                    active_text_exact=active_text_exact,
                    first_token_observations=len(first),
                    output_ids=ids[0],
                    output_text=result["output_texts"][0],
                )
            )
            active = target
            with (root / "activation.jsonl").open("a") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    return dict(
        pass_=True,
        diagnostic=True,
        closed_loops=[],
        open_loops=[],
        lifecycle=rows,
        boundary="Already booted guest; A completed HTTP request before activation; A park+B wake to B first observed128/1 HTTP/SSE token over canonical tap/vhost TCP; server tokenization/detokenization; expected output count required, token/text differences reported;20samples per model; no concurrent-serving SLO claim",
    )



if __name__ == "__main__":
    servers(Path(sys.argv[1]))
