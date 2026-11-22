"""Recorded-arrival adapter for the existing compiled HTTP load generator."""

import json
from pathlib import Path
import subprocess

from eval.boundary import original_worker
from eval.gates import policy
from eval.result import save


def paths(config):
    if config.get("replay") and config.get("replays"):
        raise ValueError("Choose replay or replays")
    result = [config["replay"]] if config.get("replay") else config.get("replays", [])
    if not isinstance(result, list) or not all(isinstance(x, str) for x in result):
        raise ValueError("replays must be a list of pinned JSONL paths")
    return result


def routes(cases, config, base, served_model):
    """Every logical identity must resolve to an explicit distinct worker."""
    native = config["engine"].startswith("sglang") or config["engine"] == "modelos"
    suffix = "/generate" if native else "/v1/completions"
    identities = {row.get("model_id", "") for row in cases}
    mapping = config.get("model_map", {})
    if len(identities) > 1 and not identities <= mapping.keys():
        raise ValueError("Multiple model_id values require explicit model_map to activated workers")
    result = {}
    targets = set()
    for identity in identities:
        target = mapping.get(identity, dict(url=base + suffix, model=served_model))
        url, model = target.get("url", ""), target.get("model", "")
        if not url.startswith("http://") or not url.endswith(suffix) or not model:
            raise ValueError("Each model_map route needs a direct HTTP generation URL and model")
        key = (url, "" if native else model)
        if key in targets:
            raise ValueError("Distinct model_id values cannot collapse onto the same worker")
        targets.add(key)
        result[identity] = dict(url=url, model=model)
    return result


def run(job, config, activation, *, harness):
    from tokenizers import Tokenizer

    engine = config["engine"]
    token_ids = engine != "trtllm"
    native = engine.startswith("sglang") or engine == "modelos"
    backend = "sglang" if native else "vllm"
    smoke = config.get("replay_smoke", False)
    if smoke is not False and (type(smoke) is not int or not 1 <= smoke <= 8):
        raise ValueError("replay_smoke must be an integer from 1 to 8")
    tokenizer = Tokenizer.from_file(config["tokenizer_file"])
    result = dict(pass_=False, diagnostic=True, replay_smoke=smoke, replays=[])
    for trace_index, source in enumerate(paths(config)):
        with Path(source).open() as stream:
            cases = [json.loads(line) for line in stream if line.strip()]
        if smoke:
            cases = cases[:smoke]
        if not cases:
            raise ValueError("Empty replay")
        mapping = routes(cases, config, activation["base"], activation["served_model"])
        for case in cases:
            case["input_ids"] = tokenizer.encode(case["text"], add_special_tokens=False).ids
            if len(case["input_ids"]) != case["input_tokens"]:
                raise ValueError("Replay text/tokenizer length mismatch: " + case["case_id"])

        def flush():
            if token_ids:
                for target in mapping.values():
                    harness._flush_cache_with_retry(
                        target["url"].rsplit("/", 1)[0],
                        "/flush_cache" if native else "/reset_prefix_cache",
                    )

        # Independent untimed original-worker calls; no timed outputs are reused
        # as references and no response-dependent row selection is performed.
        reference = job / f"replay-{trace_index}-references.jsonl"
        with reference.open("w") as out:
            for case in cases:
                target = mapping[case.get("model_id", "")]
                if engine == "modelos":
                    ref = case.get("references", {}).get(engine)
                else:
                    flush()
                    ref = original_worker(
                        target["url"].rsplit("/", 1)[0],
                        case,
                        backend=backend,
                        model_name=target["model"],
                        token_ids=token_ids,
                        timeout=config.get("request_timeout_ms", 120000) / 1000,
                    )
                recorded = dict(case, references={engine: ref} if ref else {})
                recorded.pop("input_ids")
                out.write(json.dumps(recorded, separators=(",", ":")) + "\n")
        load = dict(
            engine=engine,
            protocol="sglang" if native else "openai",
            model=activation["served_model"],
            url=activation["base"] + ("/generate" if native else "/v1/completions"),
            replay=str(reference),
            model_map=mapping,
            replay_time_scale=config.get("replay_time_scale", 1),
            # Recorded agents: each client's next turn waits for its last answer.
            closed_clients=bool(config.get("closed_clients", False)),
            think_s=float(config.get("think_s", 0)),
            replay_smoke=bool(smoke),
            diagnostic=True,
            capture_reference=True,
            launcher_manifest=activation["launcher"],
            qemu_pids=activation["qemu_pids"],
            timeout_ms=config.get("request_timeout_ms", 120000),
        )

        def trace(name):
            local = dict(
                load, output=str(job / (name + ".json")), raw_output=str(job / (name + ".jsonl"))
            )
            path = job / (name + "-config.json")
            save(path, local)
            subprocess.run([str(job / "loadgen"), str(path)], check=True)
            return json.loads(Path(local["output"]).read_text())

        for repeat in range(1 if smoke else config.get("open_repeats", 1)):
            flush()  # Prefix cache remains enabled within the entire replay.
            row = trace(f"replay-{trace_index}-{repeat}")
            row.update(repeat=repeat, gate_policy=policy(row, engine, open_loop=True))
            row["smoke_pass"] = (
                row["complete"] == len(cases)
                and row["gate_policy"]["pass_"]
            )
            row["qualified"] = (
                not smoke
                and row["gate_policy"]["pass_"]
            )
            result["replays"].append(row)
            save(job / "client-progress.json", result)
    result["execution_completed"] = True
    result["qualified"] = not smoke and all(row["qualified"] for row in result["replays"])
    result["pass_"] = all(
        row["smoke_pass"] if smoke else row["qualified"] for row in result["replays"]
    )
    if not result["pass_"]:
        result["error"] = "Replay requests did not complete with expected output counts"
    return result
