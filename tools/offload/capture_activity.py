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


def kernel_class(name):
    for text, label in (
        ('cutlass', 'gemm'), ('gemm', 'gemm'), ('dequant', 'dequant'),
        ('mmq', 'expert_mmq'), ('gdn_chunk', 'gdn_chunk'),
        ('prefill', 'prefill_named'), ('wait_flag', 'device_wait'),
        ('mmvq', 'decode_mmvq'), ('mmvf', 'decode_mmvf'),
        ('attn', 'attention'), ('quantize', 'quantize'),
    ):
        if text in name.lower():
            return label
    return 'other'


def summarise(paths, start_ns=None, end_ns=None):
    if (start_ns is None) != (end_ns is None):
        raise ValueError('Both start_ns and end_ns are needed for a bounded window')
    if start_ns is not None and start_ns >= end_ns:
        raise ValueError('The window must have positive duration')
    counts = Counter()
    classes = defaultdict(lambda: dict(count=0, summed_ns=0))
    graphs = Counter()
    intervals = defaultdict(list)
    malformed = []
    copies = Counter()
    names = Counter()
    copy_count = 0
    copy_bytes = 0
    clipped_copies = 0
    for path in paths:
        with Path(path).open() as source:
            for number, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    malformed.append(dict(file=str(path), line=number))
                    continue
                event = row.get('event')
                counts[event] += 1
                if event not in ('gpu_kernel', 'gpu_copy', 'gpu_memset'):
                    continue
                first, last = row.get('start_ns', 0), row.get('end_ns', 0)
                if last <= first:
                    continue
                if start_ns is not None:
                    if last <= start_ns or first >= end_ns:
                        continue
                    clipped = first < start_ns or last > end_ns
                    first, last = max(first, start_ns), min(last, end_ns)
                else:
                    clipped = False
                intervals[event].append((first, last))
                if event == 'gpu_kernel':
                    kind = kernel_class(row.get('name', ''))
                    classes[kind]['count'] += 1
                    classes[kind]['summed_ns'] += last-first
                    graphs[str(row.get('graph', 0))] += 1
                    names[row.get('name', '')] += 1
                elif event == 'gpu_copy':
                    copy_count += 1
                    if clipped:
                        # A clipped execution interval does not reveal which
                        # bytes crossed within it. Never prorate DMA bytes.
                        clipped_copies += 1
                    else:
                        copy_bytes += row.get('bytes', 0)
                        copies[str(row.get('copy_kind'))] += row.get('bytes', 0)
    kernels = union(intervals['gpu_kernel'])
    moves = union(intervals['gpu_copy'])
    active = union([x for values in intervals.values() for x in values])
    length = lambda values: sum(b-a for a, b in values)
    return dict(
        boundary='explicit GPU activity time window' if start_ns is not None else
                 'whole capture, includes startup/warmups/prompt/decode; NOT a prompt',
        start_ns=start_ns, end_ns=end_ns, source_counts=dict(counts),
        malformed_lines=malformed, classes=dict(classes), graph_kernel_counts=dict(graphs),
        kernel_activity_count=sum(value['count'] for value in classes.values()),
        gpu_kernel_union_ns=length(kernels), gpu_copy_union_ns=length(moves),
        gpu_copy_kernel_overlap_ns=overlap(kernels, moves),
        gpu_activity_union_ns=length(active),
        gpu_copy_count=copy_count, complete_copy_bytes=copy_bytes,
        complete_copy_bytes_by_kind=dict(copies), clipped_copy_records=clipped_copies,
        kernel_names=dict(names.most_common()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--start-ns', type=int)
    parser.add_argument('--end-ns', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarise(sorted((args.job/'kernel-capture').glob('cupti-*.jsonl')),
                       args.start_ns, args.end_ns)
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
