#!/usr/bin/env python3
"""The two-hour paper suite. --dry-run reads existing receipts; it never boots.

Run from an execution worktree: python3 eval/bench/suite.py --out /absolute/new-dir
Budget censoring is recorded separately from completing the frozen experiment.
"""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.result import save
from tools.paths import paths

spec = importlib.util.spec_from_file_location("paper_bench", ROOT / "eval/bench/bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
PARTS = {"RQ1": 2700, "RQ4": 1500, "RQ2": 900, "RQ3": 900, "RQ5-M1": 900}


def canonical(name):
    return name.removesuffix("-window300")


def receipts():
    found = {}
    for line in (ROOT / "results/index.jsonl").read_text().split('\n'):
        if not line.strip():
            continue
        row = json.loads(line)
        name = row.get("bench", {}).get("experiment", row.get("case", ""))
        found.setdefault(canonical(name), []).append(row)
    return found


def scene(name):
    return bench.substitute(json.loads(bench.scene_path(name).read_text()), bench.data())


def absolute(value):
    return str(ROOT / "eval" / value) if value.startswith("bench/") else value


def timing(names, history):
    """Latest measured setup/traffic boundary, including submission and build."""
    for name in names:
        for row in reversed(history.get(canonical(name), [])):
            job = paths["jobs"] / row["id"]
            request = next((job / path for path in ("requests-config.json", "window-0-config.json",
                "client-start.json", "cold-0/client-start.json") if (job / path).is_file()), None)
            if request is None:
                continue
            ready = json.loads(request.read_text())["end"]
            suffix = row["id"].rsplit("-", 1)[-1]
            if not suffix.isdigit():
                continue
            done = job / "done.json"
            if not done.exists():
                continue
            result = json.loads(done.read_text())
            end = result["end"]
            return dict(job=str(job), setup_s=round(ready-int(suffix)/1e9, 3),
                        before_job_start_s=round(result['start']-int(suffix)/1e9, 3),
                        job_start_to_ready_s=round(ready-result['start'], 3),
                        traffic_and_teardown_s=round(end-ready, 3),
                        boundary=f"submission (build/queue included) to {request.relative_to(job)}; remainder through final done includes traffic, subsequent cold guests and teardown")
    return dict(setup_s=None, traffic_and_teardown_s=None, boundary="no observed setup boundary")


def plan(history):
    jobs = {part: [] for part in PARTS}
    reused = []

    def add(part, names, seconds, window=10, vendor=False):
        if isinstance(names, str):
            names = [names]
        if vendor and history.get(canonical(names[0])):
            r = history[canonical(names[0])][-1]
            reused.append(dict(part=part, scene=names[0], receipt=r["id"],
                               raw_data=r.get("raw_data"), pass_=r.get("values", {}).get("pass")))
            return
        jobs[part].append(dict(names=names, limit_s=seconds, window_s=window,
                               timing=timing(names, history)))

    for fixed in ("", "-fixed"):
        add("RQ1", [f"rq1-count-{n}{fixed}-modelos" for n in (2, 4, 6, 8)]
            + [f"rq1-rate-{r}{fixed}-modelos" for r in ("0_125", "0_25", "1", "2", "4")]
            + [f"rq1-slo-{s}{fixed}-modelos" for s in ("0_5", "0_3")]
            + [f"rq1-count-{n}{fixed}-modelos" for n in (12, 16)], 690 if fixed else 510)
    add("RQ1", [f"rq1-large-count-{n}-modelos-sample20" for n in (2, 4, 6, 8)], 1140, window=None)
    for item in jobs['RQ1']:
        item['independent_boot_timings'] = {name: timing([name], history) for name in item['names']}
    for vendor in ("kvcached", "sleep1", "sleep2", "sllm-native", "mps", "resident-timeslice"):
        add("RQ1", f"rq1-count-2-{vendor}", 90, vendor=True)

    for model in ("27b", "flash"):
        add("RQ4", [f"agentx-{model}-modelos-sample20"], 900 if model == 'flash' else 540, window=None)
    for name in ("agentx-27b-vllm-mtp-sample20", "agentx-27b-sglang-mtp-sample20",
                 "agentx-27b-sglang-mtp-hicache-sample20", "agentx-flash-strata-sample20",
                 "agentx-flash-llamacpp-sample20"):
        add("RQ4", name, 84, window=None, vendor=True)
    for model in ("27b", "flash"):
        add("RQ2", f"cold-start-{model}-modelos-sample20", 240, window=None)
    add("RQ2", "agentx-flash-modelos-sample20", 180, window=None)
    jobs['RQ2'][-1]['sessions'] = True
    for name in ("cold-start-criu", "cold-start-sglang", "cold-start-27b-sglang-sample20",
                 "cold-start-27b-vllm-sample20", "cold-start-27b-llamacpp-sample20",
                 "cold-start-flash-llamacpp-sample20",
                 "activation-27b-vllm-sleep1-sample20", "activation-27b-vllm-sleep2-sample20"):
        add("RQ2", name, 60, window=None, vendor=True)
    # Budget on/off is already RQ1's twins. The default chat is shared by two bars.
    for model in ("27b", "flash"):
        for state in ("on", "no-priority", "no-preemption"):
            add("RQ3", f"rq3-chat-{model}-{state}-sample20", 84)
        for state in ("off", "on"):
            add("RQ3", f"rq3-copy-{model}-{state}-sample20", 84)
    add("RQ3", "rq3-xsched-chat-agent", 60, vendor=True)
    for name in ("rq5-27b-vllm-sample20", "rq5-flash-strata-sample20",
                 "m1-27b-vllm-stages-sample20", "m1-27b-sglang-stages-sample20",
                 "m1-flash-strata-stages-sample20"):
        add("RQ5-M1", name, 180, window=None, vendor=True)
    return jobs, reused


def prepare(item, out):
    """Only parameter changes to existing scenes and original request prefixes."""
    names = item["names"]
    cfg = copy.deepcopy(scene(names[0]))
    cfg.update(closed_repeats=1, open_repeats=1)
    if cfg.get("cold_start"):
        cfg["cold_start"]["samples"] = 3
    windows = []
    for name in names:
        point = scene(name)
        if not point.get("scene"):
            continue
        source = Path(absolute(point["corpus"]))
        rows = [json.loads(line) for line in source.read_text().split('\n') if line.strip()]
        if item["window_s"] is not None:
            rows = [r for r in rows if r.get("arrival_ns", 0) < item["window_s"]*1e9]
        target = out / (name+".jsonl")
        target.write_text("".join(json.dumps(r)+"\n" for r in rows))
        cfg.setdefault("artifacts", []).append(dict(path=str(target), immutable=True))
        windows.append(dict(label=name, corpus=str(target), slo=point["scene"].get("slo"),
                            timeout_ms=point.get('request_timeout_ms', 120000)))
        if len(names) > 1:
            windows[-1]['instances'] = {key: point['scene'].get(key) or {} for key in
                ('model_names', 'model_instances', 'source_copies', 'instance_classes', 'vram_shares')}
    if windows:
        cfg["corpus"] = windows[0]["corpus"]
        cfg["scene"]["windows"] = windows
        if len(names) > 1:
            cfg['scene'].pop('model_instances', None)
    if item.get('sessions'):
        # Same resident Flash; concurrency changes between windows, never by another boot.
        cfg["scene"]["windows"] = []
        for n in (1, 2, 4):
            rows = [json.loads(line) for line in Path(windows[0]["corpus"]).read_text().split('\n') if line.strip()]
            target = out / f"flash-sessions-{n}.jsonl"
            target.write_text("".join(json.dumps(dict(r, client=f"session-{i % n}"))+"\n"
                              for i, r in enumerate(rows)))
            cfg["artifacts"].append(dict(path=str(target), immutable=True))
            cfg["scene"]["windows"].append(dict(label=f"flash-sessions-{n}", corpus=str(target),
                                                   closed_clients=True))
    if names[0].startswith("agentx-") and "modelos" in names[0] and not item.get('sessions'):
        model = "27b" if "27b" in names[0] else "flash"
        if model == "27b":
            floor = scene("qwen38-27b-nvfp4-modelos")
            for key in ("corpus", "reference_corpus", "long_corpus", "closed_shapes", "python", "client_environment", "reference_engine"):
                if key in floor:
                    cfg[key] = floor[key]
            cfg["artifacts"].extend(floor.get("artifacts", []))
        else:
            agent = cfg['scene']['windows']
            cfg['scene']['windows'] = []
            for n in (1, 4):
                source = scene(f"flash-sharegpt-{n}client" + ("s" if n > 1 else ""))
                cfg["scene"]["windows"].append(dict(label=f"flash-sharegpt-{n}client" + ('s' if n > 1 else ''),
                    corpus=absolute(source["corpus"]), closed_clients=source['scene'].get('closed_clients', False),
                    timeout_ms=source.get('request_timeout_ms', 120000)))
                cfg["artifacts"].extend(source.get("artifacts", []))
            cfg['scene']['windows'].extend(agent)
    cfg["boundary"] = (cfg.get("boundary", "") +
        " Quote565 suite: original request lengths and timestamps; arrival prefix only; one repeat. "
        "Consecutive windows share the boot and its cache state. Budget termination is censored, not completion.")
    if len(names) > 1:
        cfg['boundary'] += " Retained copies require matching source, creation class and placement quota, with drained requests; changed copies are unloaded and recreated. Published unloaded/live=0 is required before reusing their capacity. Base quotas are restored then reapplied. Warm state is not a cold-state equivalence claim. Original per-point response limits and input/output lengths are retained."
    return cfg


def processes(job):
    result = subprocess.run(["pgrep", "-f", re.escape(str(job))], capture_output=True, text=True)
    return [int(p) for p in result.stdout.split() if int(p) != os.getpid()]


def kill(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def run_job(item, cfg, out, deadline, build):
    """run20: TERM perf first, then exact-job processes; cleanup stays inside cap."""
    name = item["names"][0]
    job = paths["jobs"] / f"bench-{name}-{time.time_ns()}"
    args = SimpleNamespace(experiment=name, output=job, build=build, wait=True, dry_run=False)
    def submit():
        os.setsid()
        with (out/(job.name+".log")).open("w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            raise SystemExit(bench.cmd_run(args, scene_override=cfg))
    start = time.monotonic()
    end = min(deadline, start+item["limit_s"])
    child = multiprocessing.get_context("fork").Process(target=submit)
    child.start()
    termed = False
    client_gone = False
    try:
        while child.is_alive() or processes(job):
            now = time.monotonic()
            if not child.is_alive() and not client_gone:
                client_gone = True
                end = min(end, now+70)  # run20: 60 s for a detached job after its client exits.
            if now >= end-10 and not termed:
                termed = True
                pids = processes(job)
                perf = []
                for p in pids:
                    try:
                        if b"eval/perf.py" in Path(f"/proc/{p}/cmdline").read_bytes():
                            perf.append(p)
                    except FileNotFoundError:
                        pass
                kill(perf or pids, signal.SIGTERM)
                if not perf:
                    group(child.pid, signal.SIGTERM)
            if now >= end-2:
                break
            child.join(.2)
            if not child.is_alive():
                time.sleep(.1)
    finally:
        kill(processes(job), signal.SIGKILL)
        group(child.pid, signal.SIGKILL)
        if child.is_alive():
            child.kill()
        child.join(timeout=max(0, end-time.monotonic()))
    # Each consecutive window keeps the original figure's case key in the index.
    with (ROOT/'results/index.jsonl').open('a') as index:
        fcntl.flock(index, fcntl.LOCK_EX)
        for n, window in enumerate(cfg.get('scene', {}).get('windows', [])):
            raw = job/f'window-{n}.json'
            if not raw.exists():
                continue
            values = json.loads(raw.read_text())
            row = dict(id=f'{job.name}-window-{n}', case=window['label'],
                date=datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(), status='current',
                table=bench.manifest()[name]['claim'],
                boundary='Consecutive suite window; same boot/cache state; see original raw receipt',
                raw_data=[str(raw), str(job/f'window-{n}-observed.jsonl')],
                commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                job_id=job.name, host_load=os.getloadavg(),
                bench=dict(experiment=window['label'], suite_job=str(job),
                           scene=str(bench.scene_path(name).relative_to(ROOT))),
                values=dict(measurements=dict(measurements=values),
                    **{'pass': values.get('complete') == values.get('requests')}))
            setup = job/f'window-{n}-setup'
            if setup.exists():
                row['raw_data'].append(str(setup))
            index.write(json.dumps(row)+'\n')
    files = [str(job)] if job.exists() else []
    return dict(points=item["names"], job=str(job), censored=termed, exitcode=child.exitcode,
                elapsed_s=round(time.monotonic()-start, 3), raw_data=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build", default=str(paths["build"]))
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs, reused = plan(receipts())
    report = dict(dry_run=args.dry_run, gpu_started=False, reused=reused, parts={},
                  margin_s=300, complete=False,
                  unavailable=["RQ1 Aegaeon: no bench scene", "RQ3 LithOS: no bench scene",
                               "RQ4 KTransformers: no bench scene",
                               "RQ3 access-counter placement, replayable faults, 2MiB pages: no engaged off/on scenes"])
    for part, baseline, filename, key, kind in (
        ('RQ3', 'LithOS', 'libsmctrl-function-r2.json', 'native_function_pass', 'recorded_native_function_failure'),
        ('RQ4', 'KTransformers', 'ktransformers-v0.7.2-architecture.json', 'supported', 'recorded_source_support_limitation')):
        path = ROOT/'eval/bench/evidence'/filename
        evidence = json.loads(path.read_text())
        if evidence[key] is False:
            reused.append(dict(part=part, baseline=baseline, receipt=str(path), kind=kind,
                performance_measurement=False, pass_=False,
                boundary=evidence.get('scope', evidence.get('boundary')),
                raw_data=[str(path), *evidence.get('raw_receipts', []),
                    *(test['log'] for test in evidence.get('tests', {}).values()),
                    *(str(Path(evidence['source_root'])/row['file']) for row in evidence.get('evidence', []))]))
            report['unavailable'].remove(f'{part} {baseline}: no bench scene')
    report['cpu'] = []
    for script, extra in (('m2_model_idle.py', []), ('m3_agentx_state.py', []),
                          ('rq5_static.py', ['lines', '--repo', str(ROOT)])):
        command = [sys.executable, str(ROOT/'eval'/script), *extra,
                   '--out', str(args.out/script.removesuffix('.py'))]
        if args.dry_run:
            report['cpu'].append(dict(command=command, status='CPU only; run before first GPU boot'))
        else:
            with (args.out/(script+'.log')).open('w') as log:
                try:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=120).returncode
                    report['cpu'].append(dict(command=command, exitcode=code))
                except subprocess.TimeoutExpired:
                    report['cpu'].append(dict(command=command, censored=True))
    report['M4'] = dict(reused_directory='/workspaces/modelos/jobs/m4-uvm-20261125/r2',
                         boundary='Existing UVM receipt; no GPU rerun')
    prepared = {}
    for part, items in jobs.items():
        folder = args.out/part
        folder.mkdir()
        for n, item in enumerate(items):
            try:
                prepared[part, n] = prepare(item, folder)
            except (Exception, SystemExit) as error:
                prepared[part, n] = error
    start = time.monotonic()
    for part, seconds in PARTS.items():
        deadline = min(start+6900, time.monotonic()+seconds)
        result = dict(budget_s=seconds, jobs=[], planned_jobs=jobs[part])
        report["parts"][part] = result
        for n, item in enumerate(jobs[part]):
            try:
                cfg = prepared[part, n]
                if isinstance(cfg, BaseException):
                    raise cfg
                if args.dry_run:
                    bench.cmd_run(SimpleNamespace(experiment=item["names"][0], build=args.build,
                        output=paths["jobs"]/("suite-dry-"+str(time.time_ns())), wait=True,
                        dry_run=True), scene_override=cfg)
                    result["jobs"].append(dict(points=item["names"], status="resolved"))
                elif time.monotonic() < deadline-12:
                    report["gpu_started"] = True
                    result["jobs"].append(run_job(item, cfg, args.out, deadline, args.build))
                else:
                    result["jobs"].append(dict(points=item["names"], status="part_budget_exhausted", censored=True))
            except (Exception, SystemExit) as error:
                result["jobs"].append(dict(points=item["names"], error=repr(error)))
            save(args.out/"suite.json", report)
        result["sum_job_caps_s"] = sum(j["limit_s"] for j in jobs[part])
        result["hard_bound_s"] = seconds
        result['unverified_timing'] = [[name] for j in jobs[part] for name, timing_row in
            j.get('independent_boot_timings', {j['names'][0]: j['timing']}).items()
            if timing_row['setup_s'] is None]
        result['setup_exceeds_cap'] = [j for j in jobs[part]
            if j['timing']['setup_s'] is not None and j['timing']['setup_s'] >= j['limit_s']-10]
    report["total_hard_bound_s"] = sum(PARTS.values())+300
    report['parts']['RQ2']['park_wake_sources'] = [j['job'] for j in report['parts']['RQ1']['jobs'] if 'job' in j]
    report['parts']['RQ5-M1']['native_counter_sources'] = [j['job'] for j in report['parts']['RQ4']['jobs'] if 'job' in j]
    report["elapsed_s"] = round(time.monotonic()-start, 3)
    save(args.out/"suite.json", report)
    print(json.dumps(report, indent=1))
    # A bounded attempt is not evidence that every figure can be completed.
    return 1 if report["unavailable"] or any("error" in j for p in report["parts"].values() for j in p["jobs"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
