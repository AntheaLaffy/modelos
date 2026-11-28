#!/usr/bin/env python3
"""One benchmark framework: list, run and report every experiment behind a number.

    ./modelos bench list                       every experiment and the claim it backs
    ./modelos bench run <experiment> --wait  run and write a results line at completion
    ./modelos bench report <table>             regenerate a paper table from results/index.jsonl

Layout (operator quote 232: one framework, reproducible by an artifact reviewer):

    bench/experiments/<claim>/<scene>.json   one scene file per number
    bench/corpora/                            small corpora, in Git
    bench/data.toml                           every large input (models, packs, traces): source, revision, size
    bench/manifest.toml                       experiments -> claim, kind, results line case, runtime, tolerance
    bench/tables/<table>.toml                 paper table -> the results lines that fill it
    ARTIFACT.md                               hardware, setup, the claim-to-experiment table, one command per table

Nothing carries an absolute data path: a scene names a `bench/data.toml` key and
the framework substitutes it. A results line written by `bench run` records the
repository path of its scene file, so any number can be traced to the scene that
produced it.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tomllib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # eval/bench/bench.py -> the repository root
BENCH = ROOT / "eval" / "bench"
sys.path.insert(0, str(ROOT))


def load(name):
    with (BENCH / name).open("rb") as stream:
        return tomllib.load(stream)


def manifest():
    return load("manifest.toml")["experiment"]


def data():
    return load("data.toml")["data"]


def substitute(value, table):
    """Replace `{data:key}` with the path that key names."""
    if isinstance(value, str):
        # `{data:key}` alone resolves to the path; inside a longer string it
        # resolves to the same path, so `{data:venv}/bin/python` works.
        out = value
        while "{data:" in out:
            start = out.index("{data:")
            end = out.index("}", start)
            key = out[start + len("{data:"):end]
            if key not in table:
                raise KeyError("bench/data.toml has no " + key)
            out = out[:start] + table[key]["path"] + out[end + 1:]
        return out
    if isinstance(value, list):
        return [substitute(v, table) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, table) for k, v in value.items()}
    return value


def scene_path(name):
    matches = list((BENCH / "experiments").glob(f"*/{name}.json"))
    if not matches:
        raise SystemExit(f"no bench/experiments/*/{name}.json")
    if len(matches) > 1:
        raise SystemExit(f"ambiguous experiment {name}: " + ", ".join(str(m) for m in matches))
    return matches[0]


def build_command(scene, build):
    """Forward this scene's existing builder CLI options to the one build."""
    inputs = scene.get("inputs")
    if not inputs:
        return None
    return [str(ROOT / "modelos"), "build", "--inputs", str(ROOT / inputs),
            "--out", str(build), *scene.get("build_options", [])]


def reference_self_agreement(path):
    """A reference corpus's two sources scored against each other, or None.

    `flash-sharegpt-5-128-reference.json` carries `output_ids` (cold Strata)
    and `original_worker_ids` (the separate original worker, identical inputs),
    which is two runs of the same engine on the same prompts. That pair is the
    bar a ModelOS ratio has to be read against: demanding token equality would
    fail an engine that agrees with itself on 352 of 640 tokens.

    Returned as counts, not fractions, so the line can print them the way the
    per-model totals print theirs. None when the corpus holds no second source.
    """
    try:
        corpus = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    agreement = prefix = tokens = 0
    for case in corpus.get("cases") or []:
        left, right = case.get("output_ids"), case.get("original_worker_ids")
        if not isinstance(left, list) or not isinstance(right, list) or not left:
            continue
        n = min(len(left), len(right))
        agreement += sum(1 for a, b in zip(left, right) if a == b)
        for a, b in zip(left, right):
            if a != b:
                break
            prefix += 1
        tokens += len(left)
    if not tokens:
        return None
    return dict(agreement=agreement, prefix=prefix, tokens=tokens)


def report_witness(receipt, output):
    """Print saved replay completion/SLO rows or a witness's stream ratios."""
    verdict = "PASS" if (receipt or {}).get("pass_") else "FAIL"
    measured = (receipt or {}).get("measurements")
    if not isinstance(measured, dict) or "requests" not in measured:
        path = Path(output) / "perf-done.json"
        if path.is_file():
            measured = json.loads(path.read_text()).get("measurements")
    if isinstance(measured, dict) and "requests" in measured:
        print(f"\nreplay {output.name}: {verdict}  "
              f"{measured.get('complete', 0)}/{measured['requests']} requests completed", flush=True)
        for row in measured.get("models") or []:
            fraction = row.get("fraction_slo")
            percent = "unavailable" if fraction is None else f"{100 * fraction:.2f}%"
            print(f"  {row['model_id']}: completed {row.get('complete', 0)}/{row['requests']}; "
                  f"SLO {row.get('slo_requests', 0)}/{row['requests']} ({percent})", flush=True)
        mismatch = measured.get("mismatch_rate_complete")
        print("  mismatch rate: " + ("unavailable" if mismatch is None else str(mismatch)), flush=True)
        return
    if not receipt.get("segments"):
        # The run faulted before it closed a segment. The witness saved what
        # finished, so print that; saying nothing is what hid the 0.6B result.
        receipt = (witness_progress(output) or [receipt])[-1]
        if not receipt.get("segments"):
            print(f"\nfunction check {output.name}: no segment finished; nothing to score", flush=True)
            return
    segments = receipt["segments"]
    finished = sum(1 for segment in segments
                   if (segment.get("shapes") or []) and segment.get("error") is None)
    # "9/9 completed" is a count, and a reader needs it beside the ratios:
    # nine streams that ran and nine that ran and answered are different facts.
    print(f"\nfunction check {output.name}: {verdict}"
          f"  {finished}/{len(segments)} segments answered", flush=True)
    for segment in segments:
        label = segment.get("label") or segment.get("model")
        policy = (segment.get("policy") or {}).get("policy")
        print(f"\n{label}  reference {Path(segment.get('reference') or '?').name}"
              + (f"  policy {policy}" if policy else ""), flush=True)
        print(f"  {'case':44s} {'agreement':>10s} {'prefix':>8s}  exact", flush=True)
        lengths = agreement = prefix = exact = 0
        for shape in segment.get("shapes") or []:
            for index, stream in enumerate(shape.get("streams") or []):
                case = stream.get("case_id") or stream.get("case") or "case " + str(index)
                # The witness records the reference's length as
                # `completion_tokens`; `common_prefix` is the shared id list, so
                # taking its length would count the prefix, not the case.
                n = stream.get("completion_tokens") or 0
                lengths += n
                agreement += round((stream.get("agreement_rate") or 0) * n)
                prefix += round((stream.get("common_prefix_fraction") or 0) * n)
                exact += bool(stream.get("exact"))
                print(f"  {str(case):44s} "
                      f"{str(stream.get('agreement')):>10s} "
                      f"{str(stream.get('common_prefix')):>8s}  {stream.get('exact')}", flush=True)
        if lengths:
            streams = sum(len(shape.get("streams") or [])
                          for shape in segment.get("shapes") or [])
            print(f"  {'model total':44s} {agreement:5d}/{lengths:<5d}"
                  f"{prefix:5d}/{lengths:<5d}  {exact}/{streams}", flush=True)
        # The reference engine's own two runs, where its corpus carries a
        # second source. Shown beside the ratio because a reader deciding
        # "is 439 of 640 good" needs the bar the engine itself clears: Strata
        # against its own independent worker is 352 of 640 on this corpus, so
        # Flash's 439/640 agreement is closer to Strata than Strata is to
        # itself. A number without that bar reads as a failure.
        self_agreement = reference_self_agreement(segment.get("reference"))
        if self_agreement:
            print(f"  {'reference engine against its own second run':44s}"
                  f" {self_agreement['agreement']:5d}/{self_agreement['tokens']:<5d}"
                  f"{self_agreement['prefix']:5d}/{self_agreement['tokens']:<5d}", flush=True)
    if receipt.get("error"):
        print(f"\nerror: {receipt['error']}", flush=True)


def cmd_list(a):
    experiments = manifest()
    claim = getattr(a, "claim", None)
    if claim:
        experiments = {k: v for k, v in experiments.items() if v["claim"] == claim}
        if not experiments:
            raise SystemExit("no experiment for claim " + claim)
    print(f"{'experiment':34s} {'claim':22s} {'kind':7s} {'results line':30s} runtime")
    for name, e in sorted(experiments.items()):
        print(f"{name:34s} {e['claim']:22s} {e['kind']:7s} {e['case']:30s} {e['runtime']}")
    claims = sorted({e["claim"] for e in experiments.values()})
    print(f"\n{len(experiments)} experiments over {len(claims)} claims: " + ", ".join(claims))


def run_one(a, name, e):
    """Run one experiment; the caller has already resolved the manifest entry."""
    class One: pass
    one = One(); one.__dict__.update(a.__dict__); one.experiment = name
    one.claim = None            # already dispatched; a copied claim would re-run the whole claim
    return cmd_run(one, e)


def cmd_run(a, entry=None):
    experiments = manifest()
    claim = getattr(a, "claim", None)
    if claim:
        # One command for a whole paper table's experiments, in manifest order.
        names = [n for n, v in experiments.items() if v["claim"] == claim]
        if not names:
            raise SystemExit("no experiment for claim " + claim)
        failed = 0
        for n in names:
            print(f"\n=== {n} ({claim})", flush=True)
            if run_one(a, n, experiments[n]):
                failed += 1
        print(f"\n{claim}: {len(names) - failed}/{len(names)} experiments completed")
        return 1 if failed else 0
    if getattr(a, "all", False):
        failed = 0
        names = list(experiments)
        for n in names:
            print(f"\n=== {n} ({experiments[n]['claim']})", flush=True)
            if run_one(a, n, experiments[n]):
                failed += 1
        print(f"\nall: {len(names) - failed}/{len(names)} experiments completed")
        return 1 if failed else 0
    if entry is None:
        if a.experiment not in experiments:
            raise SystemExit(f"unknown experiment {a.experiment}; try `./modelos bench list`")
        entry = experiments[a.experiment]
    e = entry
    path = scene_path(a.experiment)
    table = data()
    scene = substitute(json.loads(path.read_text()), table)
    # Repository-relative corpora become absolute: the job's launcher, not the
    # repository root, is the working directory at run time. A scene names the
    # bench package as `bench/...`, which is `eval/bench/...` on disk.
    def absolute(value):
        if isinstance(value, str):
            if not value.startswith("bench/"):
                return value
            return str(ROOT / "eval" / value)
        if isinstance(value, list):
            return [absolute(v) for v in value]
        if isinstance(value, dict):
            return {k: absolute(v) for k, v in value.items()}
        return value
    scene = absolute(scene)
    from tools.bench_identity import validate_expected_model, validate_closed_references
    if getattr(a, "dry_run", False):
        # The run builds the scene's own input set first; the dry run checks that set.
        validate_expected_model(scene, a.build, planned=True)
    validate_closed_references(scene)
    if scene.get("timeline_capture"):
        # The observer is a host build dependency, not another guest/kernel.
        # A fresh artifact checkout can reproduce capture with this command.
        observer = scene["timeline_capture"]
        library = Path(observer["library"])
        if not library.is_file():
            raise FileNotFoundError("Selected timeline observer is not published: "+str(library))

    # The scene is frozen into the job with its repository path recorded, so a
    # results line always names the file that produced it.
    bench_block = dict(experiment=a.experiment, scene=str(path.relative_to(ROOT)),
                       manifest=str((BENCH / "manifest.toml").relative_to(ROOT)),
                       claim=e["claim"])
    # A gpu-suite scene is a capabilities file whose keys ARE the capabilities:
    # every top-level key is popped as one, and anything left is frozen as the
    # capability client, which demands a client_environment. A record there must
    # therefore go inside the block that runs -- or, for a producer config that
    # is a lone block (`strata_baseline`), inside that block.
    if list(scene) == ["lifecycle"]:
        scene["lifecycle"]["bench"] = bench_block
    elif "strata_baseline" in scene:
        scene["strata_baseline"]["bench"] = bench_block
    else:
        scene["bench"] = bench_block
    from tools.paths import paths
    output = a.output or paths["jobs"] / ("bench-" + a.experiment + "-" + str(time.time_ns()))
    # A distinct submission keeps its resolved scene even when another run of
    # this experiment starts before the first worker has frozen its inputs.
    resolved = BENCH / "scenes" / (output.name + ".json")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(scene, indent=1) + "\n")

    # Fail before a guest boots: a scene without its corpus would otherwise
    # spend a full boot to raise "Missing perf corpus" inside the job.
    #
    # A lifecycle scene may keep its corpus at the top level (next to the
    # nested `lifecycle` block) or inside that block; accept either.
    effective = scene if scene.get("corpus") else (scene.get("lifecycle") or scene)
    # A Strata baseline scene names its prompts inside its own block.
    if e["kind"] == "perf" and not effective.get("corpus") and "strata_baseline" not in scene:
        raise SystemExit(f"{a.experiment}: a perf scene needs a corpus")
    # A repository corpus must exist; a path under /data is supplied by the
    # guest mount and is checked there.
    corpus = effective.get("corpus", "")
    if corpus.startswith(str(ROOT)) and not Path(corpus).exists():
        raise SystemExit(f"{a.experiment}: corpus does not exist: {corpus}")

    build_argv = build_command(scene, a.build)
    if getattr(a, "dry_run", False):
        if build_argv:
            print("dry-run build: " + " ".join(build_argv), flush=True)
        # --dry-run: everything a run does before a guest boots -- the manifest entry, the scene, its
        # substitutions, the model and closed-reference checks, the frozen copy under bench/scenes --
        # and then stops. A lane checks a scene on the seconds a check costs, not on a 32 GiB guest.
        print(f"dry-run {a.experiment}: scene {path.relative_to(ROOT)} frozen to "
              f"{resolved.relative_to(ROOT)}, {e['kind']} job would run test {e['kind']} "
              f"--build {a.build}", flush=True)
        print(f"dry-run {a.experiment}: ok", flush=True)
        return 0

    # A scene may name the boot input set it runs: which model Images the
    # guest carries. A single-model number boots that model alone, as
    # plan.md section 1 and the baselines do; without the key the build's
    # own input file stands. `./modelos build` reuses its receipt only for
    # the same input file, so naming a different set is a real rebuild.
    from tools.paths import build_submission
    # Both lanes use this outer resource lock for build -> submit. The child
    # builder/readers keep their own artifact leases; holding those EX here
    # would deadlock a child. --wait retains the transaction through teardown;
    # without it, test returns after freezing its recorded submission inputs.
    with build_submission(a.build):
        if build_argv:
            built = subprocess.call(build_argv, cwd=ROOT)
            if built:
                raise SystemExit(f"{a.experiment}: build with {scene['inputs']} failed")
        validate_expected_model(scene, a.build)
        argv = [str(ROOT / "modelos"), "test", e["kind"], "--build", str(a.build),
                "--config", str(resolved), "--output", str(output)]
        if a.wait:
            argv.append("--wait")
        print(" ".join(argv), flush=True)
        code = subprocess.call(argv, cwd=ROOT)
    if a.wait and (output / "done.json").is_file():
        from eval.result import index_row
        receipt = json.loads((output / "done.json").read_text())
        row = index_row(output / "done.json", e["claim"])
        # `case` is the key a table reports by, so it names the experiment
        # (stable across runs) rather than the job's per-submission name.
        row.update(case=a.experiment, run=e["case"], bench=bench_block)
        values_of(row, receipt, output, scene)
        with (ROOT / "results/index.jsonl").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        report_witness(receipt, output)
    return code


def session_replay_values(scene, job):
    """One stable results field, including startup failures and censored runs."""
    def asset(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / 'eval' / path
    manifest = json.loads(asset(scene['session_sample_manifest']).read_text())
    plan = [json.loads(line) for line in asset(scene['corpus']).read_text().splitlines() if line.strip()]
    actual = Path(job) / 'requests.json'
    if actual.is_file():
        measured = json.loads(actual.read_text())
        return dict(planned_sessions=manifest['selected']['sessions'],
            planned_requests=len(plan), selected_recorded_output_tokens=manifest['selected']['recorded_output_tokens'],
            observed_requests=measured.get('requests', 0), complete_requests=measured.get('complete', 0),
            unfinished_requests=measured.get('unfinished_requests', 0), partial=bool(measured.get('partial')),
            request_timings=measured.get('request_timings', []), jobs=measured.get('jobs'),
            source='requests.json', boundary='All planned sessions remain offered; a partial session is a miss. '
                'Successful TTFT/TPOT null on failures; coalesced token timing is not per-token ITL.')
    sessions = {}
    for row in plan:
        sessions.setdefault(row['prefix_group'], []).append(row)
    return dict(planned_sessions=len(sessions), planned_requests=len(plan),
        selected_recorded_output_tokens=manifest['selected']['recorded_output_tokens'],
        observed_requests=0, complete_requests=0, unfinished_requests=len(plan), partial=True,
        request_timings=[dict(case_id=r['case_id'],session=r['prefix_group'],
            input_tokens=r['input_tokens'],recorded_output_tokens=r['output_tokens'],
            observed_output_tokens=0,submitted=False,finished=False,complete=False,
            ttft_ms=None,first_response_ms=None,tpot_ms=None,per_token_sse_qualified=False,
            error='Client produced no terminal receipt; inspect startup/run failure') for r in plan],
        jobs=dict(offered=len(sessions),complete=0,misses=len(sessions),turns=len(plan),
            sessions=[dict(session=k,planned_turns=len(v),complete_turns=0,finished_turns=0,
                complete=False,miss=True,completion_time_s=None,observed_elapsed_s=None)
                for k,v in sessions.items()],jobs_per_hour_per_user=None,jobs_per_hour_per_gpu=None,
            measured_span_s=None,gpus=1),
        source=None,boundary='No client receipt: all planned requests/sessions are misses; '
            'no fabricated replay duration or throughput from a startup failure.')


def values_of(row, receipt, job, scene):
    """Everything a results row carries from its job, for both writers.

    `cmd_run` writes a row for the run it just waited on, and `cmd_index`
    recovers one for a job whose row a checkout or a crash lost. They must
    write the same row, or a recovered job is numberless in every table: a
    gpu job's numbers live in `done.json`'s own keys (`strata_baseline`,
    `lifecycle`, `offload_oracle`, `capabilities`) and in the receipt files
    beside it, not under `measurements`.

    A latency is only a latency if the tokens behind it are the ones the
    model should produce: 47 Flash jobs between 11-12 23:16 and 11-13 05:24
    reported timings for garbled text. Every line carries its output
    agreement with the reference engine, pooled over the cases both answered.
    A recovered row is a row, so it carries that agreement too; for a faulted
    run it is the segments the witness saved before the fault.
    """
    output = Path(job)
    if scene.get("session_sample_manifest"):
        row["values"]["session_replay"] = session_replay_values(scene, output)
    if receipt.get("measurements") is not None:
        row["values"]["measurements"] = receipt["measurements"]
    for name, path in (("measurements", "perf-done.json"),
                       ("activation", "lifecycle/activation.json"),
                       ("parking", "lifecycle/idle-cost.json"),
                       ("together", "lifecycle/together.json")):
        candidate = output / path
        if candidate.is_file():
            row["values"].setdefault(name, json.loads(candidate.read_text()))
    # A gpu job's receipt lives in done.json itself, one key per producer
    # (strata_baseline among them); a table names that key directly.
    for key in ("strata_baseline", "lifecycle", "offload_oracle"):
        if receipt.get(key) is not None:
            row["values"].setdefault(key, receipt[key])
    row["values"]["pass"] = bool(receipt.get("pass_"))
    capability = receipt.get("capabilities", {})
    if "distinct_instances" in capability:
        row["values"]["multi_image"] = {key: capability.get(key) for key in
            ("distinct_instances", "checkpoint_types", "requests", "complete", "pass_", "diagnostic")}
        row["boundary"] += "; " + capability["boundary"]
    row["values"]["agreement"] = output_agreement(scene, output, receipt)
    # The compiled Image can predate the checkout that submits the job.
    row["image_source_identity"] = receipt.get("configuration", {}).get("build", {}).get("source_identity")


def cmd_index(a):
    """Append a results row for every finished job that has none, so a row lost from the working tree
    (a `git checkout`, a rebase, a crash between the run and the append) is recoverable from the job
    directory, which is raw data and never rewritten. Prints one line per job it adds."""
    import glob
    from eval.result import index_row
    from tools.paths import paths
    stream_path = ROOT / "results/index.jsonl"
    seen = set()
    if stream_path.exists():
        for line in stream_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                # A row names its job twice: `job` is the absolute directory when the writer had it,
                # `id` is always that directory's name (`index_row`). Seeding from `job` alone misses
                # every row written by `index_row` and re-adds all of them.
                for one in (row.get("job"), row.get("id")):
                    for name in (one if isinstance(one, list) else [one]):
                        if isinstance(name, str):
                            seen.add(Path(name).name if "/" in name else name)
    experiments = manifest()
    added = 0
    for job in sorted(glob.glob(str(paths["jobs"] / "bench-*"))):
        job = Path(job)
        done = job / "done.json"
        if not done.is_file() or job.name in seen:
            continue
        name = job.name[len("bench-"):].rsplit("-", 1)[0]
        e = experiments.get(name)
        if e is None:
            print(f"skip {job.name}: no manifest entry for {name}")
            continue
        try:
            receipt = json.loads(done.read_text())
            row = index_row(done, e["claim"])
        except Exception as error:
            print(f"skip {job.name}: {error}")
            continue
        row.update(case=name, run=e["case"], bench=dict(experiment=name, claim=e["claim"], job=str(job)))
        values_of(row, receipt, job, {})
        with stream_path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        print(f"added {name} from {job.name}")
        added += 1
    print(f"index: {added} row(s) recovered")
    return 0


def cmd_fetch(a):
    """Check every large input `bench/data.toml` lists, and name its source."""
    table = data()
    missing = 0
    for key, item in sorted(table.items()):
        path = Path(item["path"])
        if not path.is_absolute():
            path = ROOT / path
        present = path.exists()
        if not present:
            missing += 1
        print(f"{'ok ' if present else 'MISSING'} {key:24s} {item['source']:52s} {item['revision'][:40]:40s} {item['size_gib']:>8.2f} GiB  {path}")
    print(f"\n{len(table) - missing}/{len(table)} inputs present. A missing one is a `huggingface:` or trace download named above; "
          f"nothing else in bench/ carries an absolute path.")
    return 1 if missing and a.strict else 0


def at(block, path):
    """Follow a dotted path; a list in the path maps over its elements."""
    node = block
    for part in path.split("."):
        if isinstance(node, list):
            node = [at(item, part) if isinstance(item, dict) else None for item in node]
        else:
            node = node.get(part) if isinstance(node, dict) else None
    return node


def find_summary(row, name):
    """A sweep's traces: the line, then its values, under `name`."""
    for block in (row, row.get("values") or {}):
        found = at(block, name)
        if isinstance(found, list) and found:
            return found
        nested = at(block, "measurements." + name)
        if isinstance(nested, list) and nested:
            return nested
    return None


def middle(numbers):
    """The median of a list of samples.

    A list here is one measurement per prompt, per shape or per sample. Its minimum is the
    single luckiest sample -- Strata's five prompts read 0.186, 0.201, 0.213, 0.237, 0.251 s,
    and `min` reported 186.47 ms for a run whose median first token is 213.08 ms. A table
    comparing two systems must not give one side its best prompt and the other its median, so
    a list resolves to its median unless the table asks otherwise (a sweep takes the minimum
    of a metric over its configurations, which `aggregate = "min"` still selects).
    """
    ordered = sorted(numbers)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def agreement_cell(line):
    """One table cell for a ModelOS line's agreement with the reference engine."""
    if line is None:
        return "not measured"
    found = (line.get("values") or {}).get("agreement")
    if not isinstance(found, dict):
        return "not recorded"
    if not found.get("measured"):
        return "not measured: " + str(found.get("reason") or "unstated")
    return "%.1f%% of %d tokens (prefix %.0f%%)" % (100 * found["agreement_rate"],
                                                    found["tokens"],
                                                    100 * found["common_prefix_median"])


def witness_progress(output):
    """A witness's last saved ratios when the run faulted before writing `done.json`.

    The witness saves `progress.json` after each segment so a fault in a later
    model keeps the earlier answers. That file is the only record when a guest
    panics, so it is read here rather than reconstructed from the job by hand.
    A job may hold several runs (`modelos/`, `cpu/`, `native/`), so every
    `capabilities` directory below the output is read, not one guessed path.
    """
    found = []
    for path in sorted(Path(output).glob("*/capabilities/progress.json")):
        try:
            found.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return found


def witness_agreement(receipt):
    """The ratios a witness recorded, or None when this receipt holds none.

    None rather than a "not measured" dict, so the caller can fall through to
    the next place a number might be.
    """
    if not (receipt or {}).get("segments"):
        return None
    rows = [dict(model=segment.get("model"), reference=segment.get("reference"),
                  label=segment.get("label"), policy=segment.get("policy"),
                  cases=segment.get("cases"),
                  shapes=[dict(shape=s["shape"], exact_streams=s["exact_streams"],
                               expected_streams=s["expected_streams"],
                               streams=[dict(case=st.get("case_id") or i,
                                             agreement=st.get("agreement"),
                                             common_prefix=st.get("common_prefix"),
                                             agreement_rate=st.get("agreement_rate"),
                                             common_prefix_fraction=st.get("common_prefix_fraction"),
                                             exact=st.get("exact"))
                                        for i, st in enumerate(s["streams"])])
                          for s in segment.get("shapes") or []])
            for segment in receipt["segments"]]
    streams = [stream for row in rows for shape in row["shapes"] for stream in shape["streams"]]
    rates = [s["agreement_rate"] for s in streams if s["agreement_rate"] is not None]
    prefixes = sorted(s["common_prefix_fraction"] for s in streams
                      if s["common_prefix_fraction"] is not None)
    if not rates:
        return None
    return dict(measured=True, segments=rows, cases=len(rates),
                agreement_rate=sum(rates) / len(rates),
                common_prefix_median=prefixes[len(prefixes) // 2],
                # A faulting run stops at the first bad segment, so the models
                # after it have no number. Saying so is the difference between
                # "two exact answers" and "two exact answers out of three".
                boundary="per-stream ratios, one case per stream, over the segments that "
                         "finished; a model the run never reached has no line")

def output_agreement(scene, output, receipt):
    """This run's output agreement with the reference engine, or why it has none.

    The reference is the engine's own receipt for the same corpus: a ModelOS run is checked against the
    Strata baseline named by the scene (`strata_baseline_reference`), and a baseline run against itself
    is not a comparison, so a baseline reports `none`.

    Returned as a dict so a table can show the number AND the reason it is missing. Silence is what let
    47 garbled jobs stand: a timing with no agreement beside it reads exactly like a good one.
    """
    try:
        from eval.bench import agreement
    except ImportError:
        sys.path.insert(0, str(ROOT))
        from eval.bench import agreement
    # A witness scores itself: it holds the reference ids and the answer
    # side by side, so it reports the ratios directly rather than leaving a
    # `requests-observed.jsonl` for this function to align afterwards.
    #
    # A run that faults in its third model never writes `done.json`, and the
    # only surviving numbers are the ones the witness saved after each
    # segment into the client's `progress.json`. Reading the receipt alone
    # would report "no agreement" for a run whose first model answered
    # exactly, which is the shape of loss this whole line exists to stop.
    for candidate in (receipt, *witness_progress(output)):
        measured = witness_agreement(candidate)
        if measured is not None:
            return measured
    observed = output / "requests-observed.jsonl"
    if not observed.is_file():
        # A witness scene keeps its answers in `progress.json`, so its absence
        # means the run never reached a segment. The recovered-row path has no
        # scene to ask, so the job's own frozen inputs are the source.
        witness = bool((scene.get("capabilities") or {}).get("witness") or scene.get("witness"))
        if not witness:
            try:
                inputs = json.loads((Path(output) / "inputs.json").read_text())
                witness = bool((inputs.get("capabilities") or {}).get("witness"))
            except (OSError, ValueError):
                witness = False
        return dict(measured=False, reason=(
            "the witness saved no segment: the run failed before its first answer"
            if witness else
            "no requests-observed.jsonl: the run's rows were not retained"))
    reference = (scene.get("scene") or {}).get("strata_baseline_reference") or scene.get("strata_baseline_reference")
    if not reference:
        return dict(measured=False, reason="no reference named: scene.strata_baseline_reference is unset")
    reference = Path(reference)
    if not reference.is_absolute():
        reference = ROOT / reference
    # A Strata job keeps its receipt in `strata-baseline/` beside its `done.json`, with the matrix,
    # the prompts it sent and the events in separate files, so the reference may name that directory
    # as well as a single file.
    if not reference.exists():
        return dict(measured=False, reason=f"reference receipt is missing: {reference}")
    left = agreement.from_observed(observed)
    # The job's own corpus, so a receipt that snapshots prompts rather than `corpus.jsonl` rows
    # (`http-prompts.json`) still aligns by the text both sides sent.
    corpus = (scene.get("scene") or {}).get("corpus") or scene.get("corpus")
    if corpus is None:
        try:
            corpus = (json.loads((Path(output) / "inputs.json").read_text()).get("perf") or {}).get("corpus")
        except (OSError, ValueError):
            corpus = None
    if corpus and not Path(corpus).is_absolute():
        corpus = ROOT / corpus
    right = agreement.from_strata_receipt(reference, corpus=corpus)
    if not left or not right:
        return dict(measured=False, reason=f"no comparable token IDs (this run {len(left)} cases, reference {len(right)})")
    result = agreement.rate(left, right)
    if result is None:
        return dict(measured=False, reason="the two sides share no case_id or text")
    return dict(measured=True, reference=str(reference), cases=result["cases"], tokens=result["tokens"],
                agreement_rate=result["agreement_rate"],
                common_prefix_median=result["common_prefix_median"])


def value_of(row, path):
    """A number from a results line: a path, or a list of samples' median.

    A table names one quantity, and the line may hold it as a plain field, a
    nested receipt, a list of samples (take the median), a list of traces
    (take the median of the named metric), or a summary written by `bench run`.
    """
    if row is None:
        return None
    for prefix in ("", "values.", "values.measurements.", "values.measurements.measurements.",
                   "measurements.", "measurements.measurements."):
        found = at(row, prefix + path if prefix else path)
        if isinstance(found, (int, float)):
            return found
        if isinstance(found, list) and found:
            numbers = [v for v in found if isinstance(v, (int, float))]
            if len(numbers) == len(found) and numbers:
                return middle(numbers)
    return None


def value_any(row, paths, select=None):
    """The first of several alternative paths that resolves to a number.

    `select` is {"where": path, "equals": value}: when the path arrives at a
    list of traces, take the one whose `where` field equals that value instead
    of the minimum (three shapes in one run are three answers, not one).
    """
    for path in paths:
        found = None
        # A `bench run` line wraps a receipt: values holds the job's own
        # measurements, and a perf job's numbers sit in another `measurements`.
        for prefix in ("", "values.", "values.measurements.", "values.measurements.measurements.",
                       "measurements.", "measurements.measurements."):
            found = at(row, prefix + path if prefix else path)
            if found is not None:
                break
        if select:
            # `at` maps over a list and keeps only the leaf, so a select on a leaf path has nothing left
            # to compare. Walk to the list itself: the parent path is the leaf's path without it.
            leaf = path.split(".")[-1]
            parent = path.rsplit(".", 1)[0]
            traces = None
            for prefix in ("", "values.", "values.measurements.", "values.measurements.measurements.",
                           "measurements.", "measurements.measurements."):
                traces = at(row, prefix + parent if prefix else parent)
                if traces is not None:
                    break
            picked = [item for item in (traces or [])
                      if isinstance(item, dict) and at(item, select["where"]) == select["equals"]] if isinstance(traces, list) else []
            found = picked[0].get(leaf) if picked and isinstance(picked[0].get(leaf), (int, float)) else found
        if isinstance(found, (int, float)):
            return found
        if isinstance(found, list) and found:
            numbers = [v for v in found if isinstance(v, (int, float))]
            if len(numbers) == len(found) and numbers:
                return middle(numbers)
    return None


def invalid_jobs():
    """The job names whose output `results/dispositions.json` marks invalid.

    A marked job's latency is not a measurement of the engine -- 47 Flash jobs measured garbled text and
    their numbers drove decisions for two days. A table must not read them, and the mark must live in one
    file that a table reads rather than in each table's prose.
    """
    path = ROOT / "results/dispositions.json"
    if not path.is_file():
        return set()
    document = json.loads(path.read_text())
    names = set()
    for rule in document.get("rules") or []:
        if rule.get("status") in ("invalid output", "void"):
            names.update(row.get("job") for row in (rule.get("jobs") or []) if row.get("job"))
    return names


def cmd_report(a):
    tables = load("tables/%s.toml" % a.table)
    rows = [json.loads(line) for line in (ROOT / "results/index.jsonl").read_text().split("\n") if line.strip()]
    marked = invalid_jobs()
    if marked:
        rows = [row for row in rows
                if not any(str(path).split("/jobs/")[-1].split("/")[0] in marked
                           for path in (row.get("raw_data") or []))]
    # The file is append-ordered, not time-ordered: `bench index` recovers a lost row by appending it, so
    # an 11-12 measurement can sit after an 11-14 one. "The newest line wins" must mean the newest by the
    # row's own date, or a recovered line silently outranks a later measurement.
    # Append order is not time order, and two rows can share a timestamp (one case indexed twice from
    # one job). Sort by date, then let a row that carries a requested field outrank one that does not:
    # backfilling a receipt field into one duplicate leaves the other without it, and without this the
    # unbackfilled twin can displace the row a table means to read.
    wanted = set()
    for row in tables.get("rows") or []:
        for key in ("field", "right_field"):
            value = row.get(key) or []
            wanted.update(value if isinstance(value, list) else [value])
    def carries_wanted(row):
        for path in wanted:
            # The full dotted path, tried under each prefix `value_any` itself tries, so "carries" means
            # the field the table will actually resolve rather than a same-named leaf somewhere.
            parts = str(path).split(".")
            for prefix in ([], ["values"], ["values", "measurements"], ["values", "measurements", "measurements"],
                           ["measurements"], ["measurements", "measurements"]):
                node = row
                for part in list(prefix) + parts:
                    node = node.get(part) if isinstance(node, dict) else None
                if node is not None:
                    return True
        return False
    rows.sort(key=lambda row: (str(row.get("date") or ""), carries_wanted(row)))
    # The newest line wins: a case can be run more than once, and every result
    # is appended, so the table must read the latest measurement. But a line can
    # be appended with no measurement (a recovered row from a job whose receipt
    # carries none), and such a line must not blank a column that an older line
    # still measures: the newest line that *carries* the quantity wins, and the
    # newest line of any kind is the fallback.
    # What a receipt says about the run rather than about the model. A job killed before its
    # first sample still writes these (bench-headline-qwen4-parkwake-1795317038439136457:
    # `error` "terminated by signal 15", `end`, `vendor_after`, no samples), and a dict of
    # them is not a measurement: before this, such a row was "the newest line that carries"
    # and blanked the table over the passing receipt beneath it (number 3's park/wake).
    meta = frozenset(("pass_", "diagnostic", "error", "vendor_after", "end", "begin"))

    def measures(value):
        """True when this value holds a measurement rather than a run's own bookkeeping."""
        if isinstance(value, dict):
            return any(key not in meta and measures(item) for key, item in value.items())
        if isinstance(value, list):
            return any(measures(item) for item in value)
        return value is not None

    def carries(row):
        """True when this line actually measures something a table reads.
        A recovered row, or one from a job killed before its first sample, can be newer than
        the measurement and carry no numbers; it must not blank a column."""
        values = row.get("values") or {}
        if any(measures(values.get(k)) for k in ("measurements", "together", "activation",
                                                 "parking", "cold_start")):
            return True
        strata = values.get("strata_baseline")
        return bool(isinstance(strata, dict) and strata.get("rows"))
    # A pair row reads one quantity from each side, and a case can be measured again and
    # again while a given receipt field stops being written: the newest 4-client receipt
    # (2026-11-21) carries per-request numbers but not `whole_span_output_tok_s`, which
    # only 45 rows have, so picking one row per case printed "-" for a throughput a
    # receipt measured. Resolve each side from the newest row that carries the field the
    # row names, and fall back to the case's newest measuring line when none does.
    by_case_rows = {}
    for row in rows:
        key = row.get("case") or row.get("id")
        if key:
            by_case_rows.setdefault(key, []).append(row)
        experiment = (row.get("bench") or {}).get("experiment")
        if experiment:
            by_case_rows.setdefault(experiment, []).append(row)

    def latest_carrying(key, paths, select=None):
        for candidate in reversed(by_case_rows.get(key) or []):
            if value_any(candidate, paths, select) is not None:
                return candidate
        return by_case.get(key)
    by_case, by_case_any = {}, {}
    for row in rows:
        key = row.get("case") or row.get("id")
        if key:
            by_case_any[key] = row
            if carries(row) or key not in by_case:
                by_case[key] = row if carries(row) else by_case.get(key) or row
        # A table names an experiment, which is stable; lines written before
        # `case` carried it record it in `bench.experiment`.
        experiment = (row.get("bench") or {}).get("experiment")
        if experiment and (carries(row) or experiment not in by_case):
            by_case[experiment] = row if carries(row) else by_case.get(experiment) or row
    if tables.get("mode") == "pairs":
        # A row pairs two systems, whose numbers live in two results lines
        # often measured at different times: `left` and `right` name the
        # experiments and `field` the quantity, as a path list (first that
        # resolves wins). `ratio` says which side is divided by which.
        # A row may ask for its ModelOS side's output agreement with the reference; then the table gains
        # one column, and it must gain it in the header too, or the number sits under the wrong title.
        wants_agreement = any(row.get("agreement") for row in tables["rows"])
        columns = list(tables["columns"]) + (["ModelOS output agreement"] if wants_agreement else [])
        print(f"# {tables['title']}\n")
        print("| " + " | ".join(columns) + " |")
        print("|" + "---|" * len(columns))
        for row in tables["rows"]:
            left_fields = row["field"]
            right_fields = row.get("right_field", row["field"])
            left = value_any(latest_carrying(row["left"], left_fields,
                                              row.get("left_select", row.get("field_select"))),
                              left_fields, row.get("left_select", row.get("field_select")))
            right = value_any(latest_carrying(row["right"], right_fields, row.get("right_select")),
                              right_fields, row.get("right_select"))
            # Each side may be recorded in a different unit (a strata receipt
            # keeps seconds, a ModelOS receipt milliseconds).
            left_scale = row.get("scale", 1)
            right_scale = row.get("right_scale", left_scale)
            show = lambda v, scale: "-" if v is None else "%.2f" % (v * scale)
            # A missing agreement prints its reason, never a blank: silence is what let 47 garbled
            # jobs stand.
            agreement = (" | " + agreement_cell(by_case.get(row["left"]))) if wants_agreement else ""
            # Compare the two sides in one unit: each is multiplied by its
            # own scale first, so a seconds/milliseconds pair still divides.
            lhs = None if left is None else left * left_scale
            rhs = None if right is None else right * right_scale
            if lhs is None or rhs is None:
                ratio = "-"
            elif row.get("invert_left"):
                # A left value recorded as a per-stream latency against a
                # right value recorded as aggregate throughput: state the left
                # as throughput of its own streams before comparing.
                ratio = "%.2fx" % ((row["invert_left"] / lhs * 1000) / rhs)
            elif row.get("ratio", "right/left") == "left/right":
                ratio = "%.2fx" % (lhs / rhs)
            else:
                ratio = "%.2fx" % (rhs / lhs)
            print("| %s | %s | %s | %s | %s%s |" % (row["label"], show(left, left_scale),
                                                   show(right, right_scale), ratio,
                                                   row.get("source", "%s; %s" % (row["left"], row["right"])),
                                                   agreement))
        if tables.get("note"):
            print("\n" + tables["note"])
        return
    if tables.get("mode") == "lines":
        # A row is one system on one scene, and `fields` names each column's
        # quantity in order (a path list per field: the first that resolves).
        print(f"# {tables['title']}\n")
        print("| " + " | ".join(tables["columns"]) + " |")
        print("|" + "---|" * len(tables["columns"]))
        for row in tables["rows"]:
            line = by_case.get(row["line"])
            cells = [row["label"]]
            for paths in row["fields"]:
                # A per-request receipt is a list: a row may ask for the
                # median (or the minimum) over the requests it selects.
                got = value_any(line, paths if isinstance(paths, list) else [paths],
                                row.get("select"))
                if row.get("first_of_list"):
                    # A per-request row keeps its token intervals as a list;
                    # the first interval is that request's first token.
                    found = None
                    for prefix in ("", "values.", "values.measurements.", "measurements."):
                        found = at(line, prefix + (paths[0] if isinstance(paths, list) else paths))
                        if isinstance(found, list):
                            break
                    leaves = [v[0] for v in found if isinstance(v, list) and v and isinstance(v[0], (int, float))] \
                        if isinstance(found, list) else []
                    if leaves:
                        leaves.sort()
                        got = leaves[len(leaves) // 2]
                if row.get("aggregate") == "median":
                    found = None
                    for prefix in ("", "values.", "values.measurements.", "measurements."):
                        found = at(line, prefix + (paths[0] if isinstance(paths, list) else paths))
                        if isinstance(found, list):
                            break
                    if isinstance(found, list):
                        sel = row.get("select")
                        numbers = [v for v in found if isinstance(v, (int, float))]
                        if numbers:
                            numbers.sort()
                            got = numbers[len(numbers) // 2]
                cells.append("-" if got is None else row.get("format", "%.2f") % got)
            cells.append(row.get("source", row["line"]))
            print("| " + " | ".join(cells) + " |")
        if tables.get("note"):
            print("\n" + tables["note"])
        return
    if tables.get("summary"):
        # A rate sweep is one results line holding many traces. Group the
        # traces by the quantity the table compares (rate and shape), and
        # report the trace metric's minimum over its repeats: a trace either
        # holds the SLO or it does not, so the worst repeat is the answer.
        print(f"# {tables['title']}\n")
        print("| " + " | ".join(tables["columns"]) + " |")
        print("|" + "---|" * len(tables["columns"]))
        for line_case in tables["line"]:
            row = by_case.get(line_case)
            traces = find_summary(row, tables["summary"]) if row else None
            if not traces:
                print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
                continue
            groups = {}
            for trace in traces:
                key = " x ".join(str(at(trace, part)) for part in tables["group"].split(" x "))
                groups.setdefault(key, []).append(at(trace, tables["metric"]))
            for key, metric_values in groups.items():
                present = [v for v in metric_values if v is not None]
                if not present:
                    print(f"| {line_case} | {key} | - | - |")
                    continue
                print("| %s | %s | %.3f | n=%d |" % (line_case, key, min(present), len(present)))
        if tables.get("note"):
            print("\n" + tables["note"])
        return
    if tables.get("mode") == "images":
        return report_images(tables, by_case)
    if tables.get("mode") == "activation":
        return report_activation(tables, by_case)
    if tables.get("mode") == "wake":
        report_wake(tables, by_case)
        return
    if tables.get("mode") == "parking":
        return report_parking(tables, by_case)
    if tables.get("mode") == "numbers":
        return report_numbers(tables, by_case)
    if tables.get("mode") == "per-model":
        return report_per_model(tables, by_case)
    if tables.get("mode") == "static":
        # A table whose rows are already paired (two systems' rows often come
        # from different results lines): print them as written, with sources.
        print(f"# {tables['title']}\n")
        print("| " + " | ".join(tables["columns"]) + " |")
        print("|" + "---|" * len(tables["columns"]))
        for row in tables["rows"]:
            print("| " + " | ".join(row) + " |")
        if tables.get("note"):
            print("\n" + tables["note"])
        return
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        if row is None:
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        values = []
        for field in tables["fields"]:
            alternatives = [option.split(".") for option in field.split("|")]
            parts = alternatives[0]
            # A field names its path into the results line. A `bench run` line
            # holds its numbers under `values`, so a plain name resolves there
            # first and an explicit dotted path is followed as written.
            # A field may name alternatives with `|`: one quantity under the
            # name each measurement path uses (a lifecycle row reports
            # control_to_ready_ns; a ModelOS scene row activate_to_ready_ns).
            current = row
            parts = field.split(".")
            # A dotted path is followed from the line first, then from inside
            # its `values` (where a `bench run` line nests its numbers); a
            # plain name is looked up the same way, plus the `summary`.
            def follow(block, path):
                # A path can cross a list (a cold start's samples): apply the
                # remaining steps to every element and keep the list.
                node = block
                for part in path:
                    if isinstance(node, list):
                        node = [row.get(part) if isinstance(row, dict) else None for row in node]
                    else:
                        node = node.get(part) if isinstance(node, dict) else None
                # A list of misses is a miss: the path reached the samples but
                # this alternative's name is not in them.
                if isinstance(node, list) and not any(v is not None for v in node):
                    return None
                return node
            if len(parts) > 1:
                # A perf job nests its numbers under `values.measurements`; a
                # gpu job leaves them in its own receipt under `values`. Try
                # the path as written, then with `measurements` after `values`.
                candidates = list(alternatives)
                for option in alternatives:
                    if option[0] != "measurements":
                        # A bench line wraps a receipt twice: values holds the
                        # job's own measurements, and a perf job's numbers sit
                        # in another `measurements` inside that.
                        candidates += [["measurements", *option],
                                       ["measurements", "measurements", *option]]
                current, found_path = None, parts
                for candidate in candidates:
                    current = follow(row, candidate)
                    if current is None:
                        current = follow(row.get("values") or {}, candidate)
                    if current is not None:
                        found_path = candidate
                        break
                parts = found_path
                if isinstance(current, list) and current:
                    # A cold start's five guests read as a range and count.
                    values.append(summarise(current, parts[-1]))
                else:
                    values.append("-" if current is None else str(current))
                continue
            # Plain name: the line itself, then its `values`, then the
            # `summary` a replay-style receipt keeps there.
            # A plain name resolves where a `bench run` line actually puts it, including the
            # `measurements.measurements` wrap a perf job's receipt has (values.measurements holds the
            # perf result, whose own `measurements` is the loadgen summary).
            # A plain name can hold a scalar summary and a per-request list under the same name
            # (`measurements.requests` is 178 request rows; `summary.requests` is the count). A row
            # that asks for a plain column wants the scalar, so prefer one wherever it appears.
            current, listed = None, None
            for name in (alternative[0] for alternative in alternatives):
                for block in (row, row.get("values") or {}):
                    for prefix in ((), ("measurements",), ("measurements", "measurements"), ("summary",)):
                        candidate = block
                        for part in (*prefix, name):
                            candidate = candidate.get(part) if isinstance(candidate, dict) else None
                        if candidate is None or candidate is False:
                            continue
                        if isinstance(candidate, list):
                            listed = listed if listed is not None else candidate
                            continue
                        current = candidate
                        break
                    if current is not None:
                        break
                if current is not None:
                    break
            if current is None:
                current = listed
            if isinstance(current, list) and current and isinstance(current[0], dict):
                # A cold-start field is a list of per-guest samples; the
                # question is its range and how many guests produced it.
                values.append(summarise(current, parts[0]))
                continue
            if isinstance(current, float):
                current = round(current, 2)
            values.append("-" if current is None else str(current))
        print(f"| {line_case} | " + " | ".join(values) + " |")
    # A caveat that only lives in the TOML is invisible to whoever reads the table, and the whole
    # point of a boundary note is that the reader of the numbers sees it.
    if tables.get("note"):
        print("\n" + tables["note"])


def report_numbers(tables, by_case):
    """The ten numbers, one row each, from the receipts a row names.

    A number is a sentence with values in it (docs/numbers.md), so a cell is
    either a value the receipt carries or the reason it carries none. A cell
    prints the receipt's own "no receipt" only when the row says so; a value a
    receipt has but the row does not name would be invisible, so `fields`
    names the paths and a missing one prints as "-" rather than blank.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    def part(spec, line):
        """One value from one receipt, or the reason it is absent.

        A number in docs/numbers.md is a sentence with values in it (first
        token p50 and p99, a fraction and the token count behind it), so a
        cell is a sequence of values and read-between text; a bare string is
        the sentence the receipts cannot supply, and it prints as written.
        """
        if isinstance(spec, str):
            return spec
        def one(paths):
            paths = paths if isinstance(paths, list) else [paths]
            return value_any(by_case.get(spec.get("line", line)), paths, spec.get("select"))

        value = one(spec["field"])
        # A quantity the receipt does not carry can still be its own numbers
        # divided (`over`): an aggregate rate is tokens over the window they
        # arrived in, not a field any engine writes.
        if value is not None and "over" in spec:
            divisor = one(spec["over"])
            value = None if not divisor else value / divisor
        if value is None:
            return spec.get("missing", "-")
        return spec.get("format", "%.2f") % (value * spec.get("scale", 1))

    for row in tables["rows"]:
        cells = []
        for column in tables["columns"]:
            spec = (row.get("cells") or {}).get(column)
            if spec is None:
                cells.append("-")
            elif isinstance(spec, str):
                cells.append(spec)
            elif "parts" in spec:
                cells.append("".join(part(one, spec.get("line")) for one in spec["parts"]))
            else:
                cells.append(part(spec, spec.get("line")))
        print("| " + " | ".join(cells) + " |")
    if tables.get("note"):
        print("\n" + tables["note"])


def report_per_model(tables, by_case):
    """One row per logical model, from the loadgen's per-model block.

    The headline question is how many models meet one SLO, which a single total cannot answer: the loadgen now
    emits `models`, one entry per logical model with its own request/completion counts and due->first and
    due->end quantiles. A model with no traffic has no entry, so an idle model never appears as a meeting one.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        models = None
        for prefix in ("", "values.", "values.measurements.", "values.measurements.measurements.",
                       "measurements.", "measurements.measurements."):
            found = at(row, prefix + "models") if row else None
            if isinstance(found, list):
                models = found
                break
        if not models:
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        counted = 0
        for entry in models:
            cells = []
            for field in tables["fields"]:
                value = entry.get("line", line_case) if field == "line" else at(entry, field)
                if isinstance(value, float):
                    value = round(value, 2)
                cells.append("-" if value is None else str(value))
            print("| " + " | ".join(cells) + " |")
            counted += bool(entry.get("meets_interactive_slo"))
        # The design's measure is a COUNT of models held at one SLO, not a per-model latency. State it,
        # so the row set is read as "these are the models this host held" rather than as a sample.
        if tables.get("count_line") and models and models[0].get("meets_interactive_slo") is not None:
            print(f"\n{line_case}: **{counted} of {len(models)} models held at the interactive SLO** "
                  f"(first token <= 500 ms and TPOT <= 30 ms per Request).")
        # A capacity search's answer depends on which SLO: a 100 ms first token admits fewer models. Report
        # the tight tier too, when the run carries it, so the count at each threshold comes from one run.
        if tables.get("count_line") and models and models[0].get("meets_slo_100ms") is not None:
            tight = sum(1 for entry in models if entry.get("meets_slo_100ms"))
            print(f"{line_case}: **{tight} of {len(models)} models held at a 100 ms first token** "
                  f"(TPOT <= 30 ms per Request).")
    if tables.get("note"):
        print("\n" + tables["note"])


def report_images(tables, by_case):
    """What each Instance bound, for a scene that puts two Images in one guest.

    The fact that matters is `bound_image`: the catalogue key the Instance actually loaded. A copy that
    silently fell back to the compiled default would report 1 where the scene asked for another Image, and
    that is invisible in any latency number.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        copies = None
        for prefix in ("", "values.", "values.measurements."):
            found = at(row, prefix + "copies") if row else None
            if isinstance(found, dict):
                copies = found
                break
        if not copies or not copies.get("instances"):
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        forward = (row.get("values") or {}).get("error")
        # The default Instance is not a copy, so `instances` never lists it -- but it is one of the two
        # Images in the guest, and omitting it would leave the table looking like a one-model run.
        rows_by_model = {m.get("model_id") for m in
                         ((row.get("values") or {}).get("measurements", {}).get("measurements", {})
                          .get("models") or [])}
        published = dict(copies["instances"])
        for logical in sorted(rows_by_model - set(published)):
            published[logical] = 0
        for logical, instance in sorted(published.items()):
            cells = []
            for field in tables["fields"]:
                if field == "line":
                    value = line_case
                elif field == "logical":
                    value = logical
                elif field == "published":
                    value = "native-copy-%d" % instance if instance else "default"
                elif field == "image":
                    if not instance:
                        value = 1  # the compiled default Image's catalogue key
                    else:
                        value = copies.get("bound_image") if instance == copies.get("last", {}).get("instance") else None
                elif field in ("requests", "complete"):
                    # Per-model counts come from the run's own traffic report, keyed by the logical model.
                    report = (row.get("values") or {}).get("measurements", {}).get("measurements", {})
                    model = next((m for m in report.get("models", []) if m.get("model_id") == logical), {})
                    value = model.get(field)
                elif field == "forward":
                    value = "failed: %s" % forward if forward else "ok"
                else:
                    value = None
                cells.append("-" if value is None else str(value))
            print("| " + " | ".join(cells) + " |")
    if tables.get("note"):
        print("\n" + tables["note"])


def report_activation(tables, by_case):
    """One row per activation sample: how long it took, and whether the wake served.

    Activation from disk is not a park/wake: a park keeps the weights in RAM and a wake copies them back,
    while this unloads to `unloaded` and loads again from the Image. The completed count is the proof, for
    the same reason a wake needs one: a load can report ready with nothing bound.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        activation = None
        for prefix in ("", "values.", "values.measurements."):
            found = at(row, prefix + "activation") if row else None
            if isinstance(found, dict):
                activation = found
                break
        if not activation or not activation.get("samples"):
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        for sample in activation["samples"]:
            traffic = sample.get("traffic") or {}
            cells = []
            for field in tables["fields"]:
                if field == "line":
                    value = line_case
                elif field == "activate_ms":
                    value = round((sample.get("activate_to_ready_ns") or 0) / 1e6, 1)
                elif field == "first_token_ms":
                    value = round((sample.get("activate_to_first_token_ns") or 0) / 1e6, 1)
                elif field == "wake_complete":
                    value = "%s/%s" % (traffic.get("complete"), traffic.get("requests"))
                else:
                    value = sample.get(field)
                cells.append("-" if value is None else str(value))
            print("| " + " | ".join(cells) + " |")
    if tables.get("note"):
        print("\n" + tables["note"])


def report_wake(tables, by_case):
    """One row per park/wake sample of an engine's own sleep mode, from its lifecycle receipt.

    Two bases, both stated because both are real and they differ by forty times. `wake` is control begin
    to the first token of a completed request -- what a user waits for. `wake_increment` subtracts the
    control process's own park-to-ready time, which is the part attributable to the engine's wake. A table
    quoting only the smaller number without saying which base it is invites exactly the 44.5 ms against
    1798 ms confusion these two runs produced.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        lifecycle = None
        for prefix in ("", "values.", "values.measurements."):
            found = at(row, prefix + "lifecycle") if row else None
            if isinstance(found, dict) and found.get("lifecycle"):
                lifecycle = found
                break
        if not lifecycle:
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        for sample in lifecycle["lifecycle"]:
            cells = []
            for field in tables["fields"]:
                if field == "line":
                    value = line_case
                elif field == "sample":
                    value = sample.get("sample")
                elif field == "wake_ms":
                    value = round((sample.get("activation_to_first_ns") or 0) / 1e6, 1)
                elif field == "control_ms":
                    value = round((sample.get("control_to_ready_ns") or 0) / 1e6, 1)
                elif field == "wake_increment_ms":
                    wake = sample.get("activation_to_first_ns")
                    control = sample.get("control_to_ready_ns")
                    value = round((wake - control) / 1e6, 1) if wake and control else None
                elif field == "mismatches":
                    value = sample.get("token_mismatches")
                elif field == "completed":
                    value = sample.get("completed")
                else:
                    value = sample.get(field)
                cells.append("-" if value is None else str(value))
            print("| " + " | ".join(cells) + " |")
    if tables.get("note"):
        print("\n" + tables["note"])


def report_parking(tables, by_case):
    """One row per park/wake sample, from the scene's own parking receipts.

    A parked model must be proved to wake by completed Requests, not by a state field, and the
    cost must be the guest's own phases rather than host wall time: park and wake each split
    into submit, copy, map and fence, over the model's real weight bytes. `parked_delta_bytes`
    is the object-tier difference against the final unloaded state, so it says whether the
    weights actually left the tier they parked out of.
    """
    print(f"# {tables['title']}\n")
    print("| " + " | ".join(tables["columns"]) + " |")
    print("|" + "---|" * len(tables["columns"]))
    for line_case in tables["line"]:
        row = by_case.get(line_case)
        parking = None
        for prefix in ("", "values.", "values.measurements."):
            found = at(row, prefix + "parking") if row else None
            if isinstance(found, dict):
                parking = found
                break
        if not parking or not parking.get("samples"):
            print(f"| {line_case} |" + " not measured |" * (len(tables["columns"]) - 1))
            continue
        for sample in parking["samples"]:
            park, wake = sample.get("park_profile") or {}, sample.get("wake_profile") or {}
            traffic = sample.get("traffic") or {}
            cells = []
            for field in tables["fields"]:
                if field == "line":
                    value = line_case
                elif field == "park_ms":
                    value = round((sample.get("park_to_retained_ns") or 0) / 1e6, 2)
                elif field == "wake_ms":
                    value = round((sample.get("wake_to_ready_ns") or 0) / 1e6, 2)
                elif field == "park_copy_ms":
                    value = round((park.get("park_copy_ns") or 0) / 1e6, 2)
                elif field == "wake_copy_ms":
                    value = round((wake.get("wake_copy_ns") or 0) / 1e6, 2)
                elif field == "wake_complete":
                    value = "%s/%s" % (traffic.get("complete"), traffic.get("requests"))
                else:
                    value = sample.get(field)
                cells.append("-" if value is None else str(value))
            print("| " + " | ".join(cells) + " |")
    if tables.get("note"):
        print("\n" + tables["note"])


def summarise(values, field):
    """Range and count for per-guest samples; `_ns` values report in seconds."""
    numbers = []
    for row in values:
        value = row.get(field) if isinstance(row, dict) else row
        if value is not None:
            numbers.append(value)
    if not numbers:
        return "-"
    scale = 1e9 if field.endswith("_ns") else 1
    numbers.sort()
    if len(numbers) == 1:
        return "%.2f s" % (numbers[0] / scale) if scale > 1 else str(numbers[0])
    if scale > 1:
        return "%.2f-%.2f s (median %.2f, n=%d)" % (numbers[0] / scale, numbers[-1] / scale,
                                                     numbers[len(numbers) // 2] / scale, len(numbers))
    # A flat list of counts: one value when they agree, else the range.
    spread = str(numbers[0]) if len(set(numbers)) == 1 else "%d-%d" % (numbers[0], numbers[-1])
    return "%s (n=%d)" % (spread, len(numbers))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="every experiment and its claim")
    listing.add_argument("--claim", help="only this claim's experiments")
    listing.set_defaults(fn=cmd_list)
    run = sub.add_parser("run", help="run one experiment, a whole claim, or all")
    run.add_argument("experiment", nargs="?")
    run.add_argument("--claim", help="run every experiment behind this claim")
    run.add_argument("--all", action="store_true", help="run every experiment")
    run.add_argument("--build", default=str(ROOT.parent / "core/mtp-build"))
    run.add_argument("--output", type=Path)
    run.add_argument("--wait", action="store_true")
    run.add_argument("--dry-run", action="store_true",
                     help="freeze and check the scene, then stop: no guest, no GPU lock")
    run.set_defaults(fn=cmd_run)
    index = sub.add_parser("index", help="append a results row for every finished job that has none")
    index.set_defaults(fn=cmd_index)
    fetch = sub.add_parser("fetch", help="check (and name the source of) every large input")
    fetch.add_argument("--strict", action="store_true", help="exit non-zero when one is missing")
    fetch.set_defaults(fn=cmd_fetch)
    report = sub.add_parser("report", help="regenerate a paper table")
    report.add_argument("table")
    report.set_defaults(fn=cmd_report)
    a = p.parse_args()
    raise SystemExit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
