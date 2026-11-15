#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reduce GPU activity, with explicit time bounds and no burst-as-prompt guess.

Host runtime/driver callbacks and graph construction are intentionally excluded
from GPU execution totals. Unbounded output describes the whole capture only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def overlap(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return total


class ActivityWindow:
    def __init__(self, start_ns=None, end_ns=None, pid=None):
        if (start_ns is None) != (end_ns is None):
            raise ValueError('Both start_ns and end_ns are needed for a bounded window')
        if start_ns is not None and start_ns >= end_ns:
            raise ValueError('The window must have positive duration')
        self.start, self.end, self.pid = start_ns, end_ns, pid
        self.kernels = defaultdict(lambda: dict(count=0, summed_ns=0))
        self.graphs, self.copies, self.names = Counter(), Counter(), Counter()
        self.intervals = defaultdict(list)
        self.copy_count = self.copy_bytes = self.clipped_copies = 0

    def add(self, row):
        event = row['event']
        if self.pid is not None and row.get('pid') != self.pid:
            return
        first, last = row.get('start_ns', 0), row.get('end_ns', 0)
        if last <= first:
            return
        if self.start is not None:
            if last <= self.start or first >= self.end:
                return
            clipped = first < self.start or last > self.end
            first, last = max(first, self.start), min(last, self.end)
        else:
            clipped = False
        self.intervals[event].append((first, last))
        if event == 'gpu_kernel':
            name = row.get('name', '')
            self.kernels[name]['count'] += 1
            self.kernels[name]['summed_ns'] += last-first
            self.graphs[str(row.get('graph', 0))] += 1
            self.names[name] += 1
        elif event == 'gpu_copy':
            self.copy_count += 1
            if clipped:
                # A clipped interval does not reveal which DMA bytes crossed.
                self.clipped_copies += 1
            else:
                self.copy_bytes += row.get('bytes', 0)
                self.copies[str(row.get('copy_kind'))] += row.get('bytes', 0)

    def result(self, counts, malformed, dropped):
        kernels = union(self.intervals['gpu_kernel'])
        moves = union(self.intervals['gpu_copy'])
        active = union([x for values in self.intervals.values() for x in values])
        length = lambda values: sum(b-a for a, b in values)
        return dict(
            boundary='explicit GPU activity time window' if self.start is not None else
                     'whole capture, includes startup/warmups/prompt/decode; NOT a prompt',
            start_ns=self.start, end_ns=self.end, pid=self.pid, source_counts=dict(counts),
            malformed_lines=malformed, source_dropped_activity_records=dropped,
            kernels_by_name=dict(self.kernels), graph_kernel_counts=dict(self.graphs),
            kernel_activity_count=sum(value['count'] for value in self.kernels.values()),
            gpu_kernel_union_ns=length(kernels), gpu_copy_union_ns=length(moves),
            gpu_copy_kernel_overlap_ns=overlap(kernels, moves),
            gpu_activity_union_ns=length(active),
            gpu_copy_count=self.copy_count, complete_copy_bytes=self.copy_bytes,
            complete_copy_bytes_by_kind=dict(self.copies), clipped_copy_records=self.clipped_copies,
            kernel_names=dict(self.names.most_common()),
        )


def summarise_many(paths, windows):
    """One streaming parse for several explicit windows; memory tracks GPU intervals.

    Runtime callback metadata can be much larger than the GPU records. Never
    parse the complete capture twice for every request's inner/outer window.
    Keys are caller-supplied identities; tuples are (start_ns, end_ns, pid).
    """
    accumulators = {key: ActivityWindow(*bounds) for key, bounds in windows.items()}
    counts, malformed, dropped = Counter(), [], 0
    for path in paths:
        with Path(path).open() as source:
            for number, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('activity record is not an object')
                except ValueError:
                    malformed.append(dict(file=str(path), line=number))
                    continue
                event = row.get('event')
                counts[event] += 1
                if event == 'activity_buffer':
                    dropped += row.get('dropped', 0)
                if event in ('gpu_kernel', 'gpu_copy', 'gpu_memset'):
                    for window in accumulators.values():
                        window.add(row)
    return {key: window.result(counts, malformed, dropped) for key, window in accumulators.items()}


def summarise(paths, start_ns=None, end_ns=None, pid=None):
    return summarise_many(paths, {'window': (start_ns, end_ns, pid)})['window']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--start-ns', type=int)
    parser.add_argument('--end-ns', type=int)
    parser.add_argument('--pid', type=int, help='exact captured engine PID; never infer it from kernel names')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarise(sorted((args.job/'kernel-capture').glob('cupti-*.jsonl')),
                       args.start_ns, args.end_ns, args.pid)
    result['job'] = str(args.job)
    encoded = json.dumps(result, indent=2)+'\n'
    if args.output:
        # Derived evidence is retained just like the capture; do not overwrite.
        with args.output.open('x') as target:
            target.write(encoded)
        print(args.output)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
