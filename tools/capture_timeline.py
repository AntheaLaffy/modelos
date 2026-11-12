#!/usr/bin/env python3
"""Audit original CUPTI evidence and export a timestamp-ordered GPU schedule.

Buffer delivery order is not execution order. A sorted view is useful for
inspection, but does not invent dependencies between concurrent streams.
No phase/shape is inferred from a kernel name, and no binary identity is
inferred from an entry name. This tool launches nothing and changes no capture.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

GPU_EVENTS = {"gpu_kernel", "gpu_copy", "synchronization"}
BOUNDARY = ("Read-only observation audit. GPU timestamps order this view, not "
            "dependencies across streams. Request/shape boundaries and exact "
            "entry-to-loaded-binary binding require separate evidence. No "
            "ModelOS parity or uninstrumented performance claim.")


def audit(root):
    root = Path(root)
    counts, issues = collections.Counter(), collections.Counter()
    examples, modules, gpu = [], [], []
    apis, launches = collections.defaultdict(list), collections.defaultdict(list)
    callback_apis = collections.defaultdict(list)

    def issue(kind, source):
        issues[kind] += 1
        if len(examples) < 50:
            examples.append(dict(issue=kind, source=source))

    files = sorted(root.glob("cupti-*.jsonl"))
    for path in files:
        # Setup records have no PID; their filename is the observer's identity.
        file_pid = int(path.stem.removeprefix("cupti-"))
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                source = dict(file=path.name, line=number)
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get("event"), str):
                        raise ValueError("missing event object")
                except ValueError:
                    issue("malformed_record", source)
                    continue
                row = dict(row, pid=row.get("pid", file_pid))
                if row["pid"] != file_pid:
                    issue("pid_filename_mismatch", source)
                event = row["event"]
                counts[event] += 1
                key = (row["pid"], row.get("correlation"))
                if event == "driver_api":
                    apis[key].append(dict(row, source=source))
                elif event == "callback_api":
                    callback_apis[key].append(dict(row, source=source))
                    if row.get("timestamp_status") or not 0 < row["start_ns"] <= row["end_ns"]:
                        issue("callback_api_timestamp_invalid", source)
                elif event in ("launch", "graph_launch"):
                    launches[key].append(dict(row, source=source))
                    if event == "launch":
                        if not row.get("parameters"):
                            issue("launch_parameter_abi_unresolved", source)
                        if row.get("extra"):
                            issue("launch_extra_buffer_unrecorded", source)
                        if any(a.get("value") == "unknown" for a in row.get("attributes", [])):
                            issue("launch_attribute_unresolved", source)
                elif event == "module":
                    module = root / f'module-{row["pid"]}-{row["module_id"]}.cubin'
                    meta = dict(row, file=module.name)
                    if not row.get("saved") or not module.is_file():
                        issue("module_not_saved", source)
                    elif module.stat().st_size != row["bytes"]:
                        issue("module_size_mismatch", source)
                    else:
                        with module.open("rb") as binary:
                            meta["sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
                    modules.append(meta)
                if event in ("subscribe", "activity_setup", "activity_buffer") and row.get("status", 0):
                    issue("observer_status_nonzero", source)
                if event == "activity_buffer":
                    if row.get("dropped", 0):
                        issues["activity_records_dropped"] += row["dropped"]
                    # CUPTI_ERROR_MAX_LIMIT_REACHED (12) terminates a valid buffer.
                    if row.get("record_status") not in (0, 12):
                        issue("activity_buffer_decode_error", source)
                if event == "gap":
                    issue("observer_gap", source)
                if event in GPU_EVENTS:
                    if not (isinstance(row.get("start_ns"), int) and
                            isinstance(row.get("end_ns"), int) and
                            0 < row["start_ns"] <= row["end_ns"]):
                        issue("invalid_gpu_timestamp", source)
                        continue
                    gpu.append(dict(row, source=source))

    gpu.sort(key=lambda r: (r["start_ns"], r["end_ns"], r["pid"],
                            r["source"]["file"], r["source"]["line"]))
    streams, correlations, api_sources = {}, collections.Counter(), collections.Counter()
    for row in gpu:
        stream = (row["pid"], row.get("context"), row.get("stream"))
        if stream not in streams:
            streams[stream] = len(streams)
        row["stream_view"] = streams[stream]
        row["duration_ns"] = row["end_ns"] - row["start_ns"]
        key = (row["pid"], row.get("correlation"))
        row["driver_api"] = apis.get(key, [])
        row["callback_api"] = callback_apis.get(key, [])
        row["launch_callbacks"] = launches.get(key, [])
        row["phase"] = None  # No request-to-CUPTI-clock mapping was captured.
        if not row["driver_api"] and len(row["callback_api"]) == 1:
            correlations["matched"] += 1
            api_sources["callback"] += 1
        elif len(row["driver_api"]) != 1:
            reason = "missing" if not row["driver_api"] else "ambiguous"
            if len(row["callback_api"]) > 1:
                reason = "ambiguous"
            correlations[reason] += 1
        else:
            correlations["matched"] += 1
            api_sources["activity"] += 1
    if not files:
        issue("no_observer_files", dict(file=str(root)))
    if not counts["gpu_kernel"]:
        issue("no_gpu_kernels", dict(file=str(root)))
    summary = dict(format="modelos-production-timeline-audit-v1", boundary=BOUNDARY,
                   capture=str(root), files=len(files), events=dict(counts),
                   issues=dict(issues), examples=examples, modules=modules,
                   gpu_records=len(gpu), correlation=dict(correlations),
                   api_sources=dict(api_sources),
                   graph_kernels=sum(r["event"] == "gpu_kernel" and bool(
                       r.get("graph") or r.get("graph_node")) for r in gpu),
                   streams=[dict(pid=p, context=c, stream=s, view=v)
                            for (p, c, s), v in streams.items()],
                   completeness_established=False, shape_alignment_established=False,
                   entry_binary_binding_established=False)
    return summary, gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New report directory; raw capture remains unchanged")
    args = parser.parse_args()
    summary, schedule = audit(args.capture)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "schedule.jsonl").open("w") as output:
        for row in schedule:
            output.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("modules", "streams")}, indent=2))


if __name__ == "__main__":
    main()
