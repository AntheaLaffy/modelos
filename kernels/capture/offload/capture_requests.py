#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Correlate guest generate->first-token records with same-engine CUPTI activity.

Use measured clock-call brackets, never an assumed offset or busiest burst.
Both clocks must preserve order during the request. No interpolation or drift
model is needed: a timestamp sampled wholly before/after a boundary bounds it.
The resulting inner/outer windows expose the finite observation uncertainty.
"""
import argparse
import json
from pathlib import Path

from kernels.capture.offload.capture_activity import summarise_many


def read_clocks(path, pid):
    samples, issues = [], []
    with Path(path).open() as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if row.get('event') != 'clock_bridge' or row.get('pid') != pid:
                    raise ValueError('clock identity/event mismatch')
                if row['status'] or not 0 < row['mono_before_ns'] <= row['mono_after_ns'] or row['cupti_ns'] <= 0:
                    raise ValueError('failed/invalid clock sample')
                samples.append(row)
            except (ValueError, KeyError, TypeError) as error:
                issues.append(dict(file=str(path), line=number, error=str(error)))
    return samples, issues


def bracket(samples, mono_ns):
    lower = [r['cupti_ns'] for r in samples if r['mono_after_ns'] <= mono_ns]
    upper = [r['cupti_ns'] for r in samples if r['mono_before_ns'] >= mono_ns]
    if not lower or not upper:
        return dict(mono_ns=mono_ns, error='boundary not enclosed by measured clock calls')
    lo, hi = max(lower), min(upper)
    if hi < lo:
        return dict(mono_ns=mono_ns, error='observed clock order inconsistent', lower_ns=lo, upper_ns=hi)
    return dict(mono_ns=mono_ns, lower_ns=lo, upper_ns=hi, uncertainty_ns=hi-lo)


def correlate(activity_paths, clock_path, request_path, pid):
    samples, issues = read_clocks(clock_path, pid)
    records, windows = [], {}
    with Path(request_path).open() as source:
        for number, line in enumerate(source, 1):
            try:
                request = json.loads(line)
            except ValueError as error:
                issues.append(dict(file=str(request_path), line=number, error=str(error)))
                continue
            for index, engine in enumerate(request.get('engine', [])):
                record = dict(request_line=number, engine_record=index, pid=pid,
                              input_ids=engine.get('input_ids'), requested=engine.get('requested'),
                              output_tokens=len(engine.get('output_ids', [])))
                records.append(record)
                begin, first = engine.get('begin_ns'), engine.get('first_ns')
                if begin is None or first is None or first <= begin:
                    record['error'] = 'no completed first-token interval'
                    continue
                record.update(guest_generate_to_first_ns=first-begin,
                              begin=bracket(samples, begin), first=bracket(samples, first))
                if 'error' in record['begin'] or 'error' in record['first']:
                    record['error'] = 'clock boundary unavailable; no GPU window inferred'
                    continue
                b, e = record['begin'], record['first']
                key = len(records)-1
                windows[key, 'possible_window'] = (b['lower_ns'], e['upper_ns'], pid)
                if b['upper_ns'] < e['lower_ns']:
                    windows[key, 'definite_window'] = (b['upper_ns'], e['lower_ns'], pid)
                else:
                    record['definite_window'] = None
                    record['definite_window_boundary'] = 'uncertainty overlaps; no definite interior'
    activity = summarise_many(activity_paths, windows)
    # Clock-call validity and capture completeness are different observations.
    # Publish the source activity issues at top level too, so callers cannot
    # mistake zero clock issues for an intact GPU activity tail.
    activity_issues = []
    if activity:
        first_window = next(iter(activity.values()))
        activity_issues = [dict(scope='activity', **row) for row in first_window['malformed_lines']]
        if first_window['source_dropped_activity_records']:
            activity_issues.append(dict(scope='activity', dropped_records=first_window['source_dropped_activity_records']))
    for (key, kind), value in activity.items():
        records[key][kind] = value
    return dict(pid=pid, clock_file=str(clock_path), request_file=str(request_path),
                clock_samples=len(samples), clock_issues=issues, activity_issues=activity_issues,
                issues=issues+activity_issues, records=records,
                boundary='Instrumented guest engine.generate begin to first native token, including final decode; NOT pure prefill or host HTTP TTFT. Same-engine PID activity only. Inner/outer windows use measured monotonic-order brackets, not an offset or inferred burst. Source counts describe whole input; activity totals describe each window.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='directory containing cupti-*.jsonl and clock-*.jsonl')
    parser.add_argument('--requests', type=Path, required=True, help='guest observer http-requests.jsonl')
    parser.add_argument('--pid', type=int, required=True, help='actual Strata engine subprocess PID')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = correlate(sorted(args.capture.glob('cupti-*.jsonl')),
                       args.capture/f'clock-{args.pid}.jsonl', args.requests, args.pid)
    with args.output.open('x') as target:
        json.dump(result, target, indent=2)
        target.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
