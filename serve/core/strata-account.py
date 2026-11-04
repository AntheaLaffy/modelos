#!/usr/bin/env python3
"""Join a separate CUPTI-observed run to its real HTTP client intervals.

This is an overlapping activity account, never an additive latency breakdown.
Unobserved placement counters stay unknown rather than becoming zero.
"""
import argparse
import csv
import json
from pathlib import Path


def union_ns(intervals):
    total, right = 0, -1
    for start, end in sorted(intervals):
        total += max(0, end-max(start, right))
        right = max(right, end)
    return total


def clock_offset(account):
    samples = [(account['begin_clock_bracket'], account['guest_begin_ns']),
               (account, account['guest_end_ns'])]
    low = max(guest-row['_host_recv_ns'] for row, guest in samples)
    high = min(guest-row['_host_send_ns'] for row, guest in samples)
    if low > high:
        raise ValueError('host/guest clock brackets do not intersect; clock drift or bad record')
    return (low+high)//2, high-low


def account_run(run):
    config = json.loads((run/'config.json').read_text())
    assert config.get('activity'), 'use a separate --activity run; never relabel baseline latency'
    assert config.get('scheduler_stats_enabled'), 'zero runqueue counters without schedstats are not a measurement'
    rows = json.loads((run/'http-matrix.json').read_text())
    assert (run/'COMPLETE').exists(), 'incomplete profile'
    calibration = []
    with (run/'activity.csv').open() as stream:
        for kind, *values in csv.reader(stream):
            values = list(map(int, values))
            if kind == 'C':
                stamp, before, after = values[:3]
                assert before <= after
                calibration.append((stamp, (before+after)//2, after-before))
            if kind in ('D', 'E'):
                assert values[0] == 0, 'CUPTI dropped records or reported an error'
    assert len(calibration) >= 2, 'need start/end CUPTI clock calibration'
    calibration.sort()
    first, last = calibration[0], calibration[-1]
    assert last[0] > first[0]
    slope = (last[1]-first[1])/(last[0]-first[0])
    assert abs(slope-1) < .001, 'CUPTI/guest clocks drift excessively'

    def guest(stamp):
        return first[1]+round((stamp-first[0])*slope)

    output = []
    for row in rows:
        requests = row['requests']
        assert all(len(r['output_ids']) == row['output_tokens_each'] for r in requests)
        count, tokens = len(requests), sum(len(r['output_ids']) for r in requests)
        offset, uncertainty = clock_offset(row['account'])
        start = round(min(r['started'] for r in requests)*1e9)+offset
        end = round(max(r['ended'] for r in requests)*1e9)+offset
        assert first[1] <= start < end <= last[1], 'profile must cover client interval'
        spans = {kind: [] for kind in 'KWVPMSA'}
        byte_counts = {'dma_h2d': 0, 'dma_d2h': 0, 'dma_other': 0}
        crossing_bytes = 0
        with (run/'activity.csv').open() as stream:
            for kind, *values in csv.reader(stream):
                if kind not in spans:
                    continue
                t0, t1, size, detail, correlation = map(int, values)
                assert t0 > 0 and t1 >= t0, 'missing activity timestamp'
                a, b = guest(t0), guest(t1)
                if b <= start or a >= end:
                    continue
                spans[kind].append((max(a, start), min(b, end)))
                if kind == 'M':
                    # Count full observed copies, with a separate boundary-crossing
                    # bound. Do not invent partial bytes from duration fractions.
                    byte_counts['dma_h2d' if detail == 1 else 'dma_d2h' if detail == 2 else 'dma_other'] += size
                    if a < start or b > end:
                        crossing_bytes += size
        gpu = [span for k in 'KWVPMS' for span in spans[k]]
        useful = [span for k in 'KPMS' for span in spans[k]]
        assert gpu, 'no GPU activity: do not report a zero GPU time'
        wall = end-start
        active = union_ns(gpu)
        measured = {k: union_ns(v) for k, v in spans.items()}
        records = row['account']['records']
        counters = row['account']['counters_delta']
        before, after = row['account']['tasks_before'], row['account']['tasks_after']
        stable = set(before) & set(after)
        sched = {key: sum(after[t][index]-before[t][index] for t in stable)
                 for index, key in enumerate(('cpu_run_ns', 'runqueue_wait_ns', 'timeslices'))}
        host = {key: sum(r[key] for r in records) for key in
                ('handler_cpu_ns', 'tokenizer_wall_ns', 'tokenizer_cpu_ns',
                 'detokenizer_wall_ns', 'detokenizer_cpu_ns',
                 'socket_write_wall_ns', 'socket_write_cpu_ns', 'socket_bytes')}
        host.update(sched)
        totals = dict(**byte_counts, disk_read_bytes=counters['disk_read_bytes'],
                      disk_busy_ns=counters['disk_busy_ms']*1000000, **host)
        route_totals = {phase: dict(vram=0, resident_ram=0, file_tier=0, skipped=0, peer=0)
                        for phase in ('decode', 'prefill')}
        work = {}
        tier_path = run/'tiers.csv'
        if tier_path.exists():
            with tier_path.open() as stream:
                for event in csv.reader(stream):
                    if not start <= int(event[1]) <= end:
                        continue
                    if event[0] == 'R':
                        phase, layer, *counts = map(int, event[2:])
                        assert phase in (0, 1) and 0 <= layer < 48 and len(counts) == 5
                        target = route_totals['prefill' if phase else 'decode']
                        for key, value in zip(target, counts):
                            assert value >= 0
                            target[key] += value
                    elif event[0] == 'H':
                        label = event[2]
                        a, b, n = map(int, event[3:])
                        target = work.setdefault(label, dict(count=0, intervals=[]))
                        target['count'] += n
                        if a or b:
                            assert b >= a > 0
                            target['intervals'].append((max(start, a), min(end, b)))
        work = {label: dict(count=w['count'], union_ns=union_ns(w['intervals']))
                for label,w in work.items()}
        routes_seen = all(sum(v.values()) > 0 for v in route_totals.values())
        routes_covered = routes_seen and not work.get('unobserved-prefill-routes', {}).get('count', 0)
        routes = {key: sum(p[key] for p in route_totals.values()) for key in route_totals['decode']}
        output.append(dict(prompt_tokens=row['prompt_tokens'], clients=count,
            output_tokens_each=row['output_tokens_each'], config=config,
            boundary='separate CUPTI profile; production Strata HTTP/SSE/TCP incl tokenizer, 32768 MiB; actual output-ID gate',
            client=row.get('client'), wall_ns=wall, gpu_active_union_ns=active,
            outside_gpu_fraction=1-active/wall,
            useful_gpu_union_ns=union_ns(useful), gpu_busy_wait_union_ns=measured['W'],
            gpu_mixed_wait_copy_union_ns=measured['V'],
            activities_union_ns=measured, totals=totals,
            logical_route_counts_by_phase=route_totals, host_work=work,
            route_coverage_qualified=routes_covered,
            logical_routes_mean_per_request={k: v/count for k,v in routes.items()},
            logical_routes_mean_per_committed_output_token={k: v/tokens for k,v in routes.items()},
            mean_per_request={k: v/count for k,v in totals.items()},
            mean_per_committed_output_token={k: v/tokens for k,v in totals.items()},
            clock_uncertainty_ns=uncertainty+max(c[2] for c in calibration),
            cupti_clock_slope=slope, dma_boundary_crossing_bytes=crossing_bytes,
            incomplete_thread_account=len(set(before)^set(after)),
            limits=['Times overlap and are not additive. Outside-GPU means outside CUPTI-visible activities, not an OS gain.',
                'Known waits are separate; fused wait/copy duration cannot be split into compute and wait here.',
                'DMA byte counts omit mapped host loads and custom mapped-copy kernel bytes.',
                'Disk/scheduler counters cover observer brackets, slightly wider than client timing.',
                'C4 normalization is a cohort mean; not causal per-request attribution.',
                'Socket-write API time includes Python and kernel work; not isolated TCP latency.',
                'Logical file routes can hit Linux page cache; they are not physical disk misses.',
                'Route counts include prefill and speculative windows; incomplete coverage is explicitly unqualified.',
                'Stream-all route observation adds a production D2H helper and stream sync; host_work records its bytes/time. Profile latency is not baseline latency.',
                'Host prefetch scope is overlapping CPU/wait time; mapped-copy kernel byte count remains unknown.']))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    result = account_run(args.run)
    target = args.run/'account.json'
    target.write_text(json.dumps(result, indent=2)+'\n')
    for row in result:
        print('STRATA_ACCOUNT', row['prompt_tokens'], row['clients'], row['outside_gpu_fraction'])
