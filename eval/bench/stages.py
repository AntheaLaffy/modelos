"""M1 observations from the existing timeline, engine logs and HTTP receipts."""
from collections import Counter
import json
import re
from pathlib import Path

FIELDS = ('driver_init_s', 'weight_load_components_s', 'pinned_staging_s', 'graph_capture_s',
          'first_token_s', 'graph_count', 'graph_memory_bytes')
SCENES = tuple('m1-'+name+'-stages-sample20' for name in ('27b-vllm', '27b-sglang', 'flash-strata'))


def collect(job):
    job = Path(job)
    result = dict.fromkeys(FIELDS)
    result.update(graphs=[], sources={}, weight_load_components_s=[], requests=[])
    intervals = {'driver_init_s': [], 'pinned_staging_s': [], 'graph_capture_s': []}
    raw_graphs = []
    for path in sorted(job.rglob('cupti-*.jsonl')):
        for n, line in enumerate(path.open(), 1):
            try:
                row = json.loads(line)
            except ValueError:
                continue  # A terminated writer may leave its final line partial.
            event = row.get('event')
            if event == 'graph':
                raw_graphs.append(dict(row, capture_s=None, memory_bytes=None, source=dict(file=str(path), line=n)))
    for path in sorted(job.rglob('m1-api-*.jsonl')):
        for n, line in enumerate(path.open(), 1):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row['status'] != 0:
                continue
            if row['event'] == 'graph':
                result['graphs'].append(dict(row, pid=int(path.stem.rsplit('-', 1)[1]), capture_s=(row['end_ns']-row['start_ns'])/1e9
                    if row['start_ns'] is not None else None, source=dict(file=str(path), line=n)))
                if row['start_ns'] is not None:
                    intervals['graph_capture_s'].append((row['start_ns'], row['end_ns']))
            elif row['event'] in intervals:
                intervals[row['event']].append((row['start_ns'], row['end_ns']))
                result['sources'].setdefault(row['event'], []).append(dict(file=str(path), line=n))
    # Union intervals: nested and overlapping API/capture work is counted once.
    for field, rows in intervals.items():
        end = total = 0
        for begin, finish in sorted(rows):
            total += max(0, finish-max(begin, end))
            end = max(end, finish)
        if rows:
            result[field] = total/1e9
    # CUPTI is the independent inventory: native/library graphs that bypass a
    # runtime entry point remain visible with missing timing/memory, never zero.
    observed = Counter((r['pid'], r['executable']) for r in result['graphs'])
    for row in raw_graphs:
        key = (row['pid'], row['executable'])
        if observed[key]:
            observed[key] -= 1
        else:
            result['graphs'].append(row)
    if result['graphs']:
        result['graph_count'] = len(result['graphs'])
        if any(r.get('capture_s') is None for r in result['graphs']):
            result['graph_capture_s'] = None
        rows = sorted(result['graphs'], key=lambda r: r.get('start_ns') or 0)
        if all(r.get('free_before_bytes') is not None and r.get('free_after_bytes') is not None for r in rows):
            last = max(rows, key=lambda r: r['end_ns'])
            result['graph_memory_bytes'] = rows[0]['free_before_bytes']-last['free_after_bytes']
    for path in sorted(job.rglob('server.log')) + sorted(job.rglob('engine.log')):
        for n, line in enumerate(path.open(errors='replace', newline='\n'), 1):
            values = re.findall(r'Load weight end\. elapsed=([\d.]+) s', line)
            # vLLM writes a space before its duration.
            values += re.findall(r'Loading weights took ([\d.]+)', line)
            if 'strata' in str(path):
                values += re.findall(r'token embedding .*?, ([\d.]+) s\)', line)
                values += re.findall(r'(?:weights loaded.*? in |native projection matrices.*? in |draft layer loaded.*?files read in |native Q5_K head.*? in |pre-filled .*? in )([\d.]+) s', line)
            staging = re.search(r'mapped pinned cache complement ready:.*? in ([\d.]+) s', line)
            if staging:
                result['pinned_staging_s'] = float(staging[1])
                result['sources']['pinned_staging_s'] = [dict(file=str(path), line=n)]
                result['pinned_staging_boundary'] = 'Engine-logged mapped pinned cache complement allocation, pinning and population; engine seconds precision, not the API-only interval sum.'
            if values:
                result['weight_load_components_s'].extend(dict(seconds=float(v), source=dict(file=str(path), line=n)) for v in values)
            match = re.search(r'Model loading took .*?([\d.]+) seconds', line)
            if match:
                result['model_loading_s'] = float(match[1])
                result['sources']['model_loading_s'] = [dict(file=str(path), line=n)]
    path = job/'requests-observed.jsonl'
    if path.is_file():
        for n, line in enumerate(path.open(), 1):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            result['requests'].append(dict(case_id=row.get('case_id'), shape=row.get('shape'),
                first_token_s=row['ttft_ms']/1000 if row.get('ttft_ms') is not None else None,
                complete=row.get('complete'), source=dict(file=str(path), line=n)))
        if result['requests']:
            result['first_token_s'] = result['requests'][0]['first_token_s']
    result['boundary'] = ('Instrumented observations, not additive startup phases. Driver initialization is the union of each process first cudaGetDeviceCount/cudaSetDevice call; '
        'pinned staging uses its explicit engine-log boundary when available, otherwise the union of successful host allocation/registration runtime API intervals excluding CPU memcpy. Weight loading retains the engine target/draft and Strata loader component durations separately; components are never summed into an inferred wall interval. '
        'Graph capture is stream begin through successful instantiation; '
        'per-graph memory is signed device-free-memory delta across that interval. Aggregate memory is the first capture free-before minus the last instantiation free-after, including shared pools, driver graph storage and intervening allocations; overlapping deltas are not summed. '
        'First token is first original request due-to-token HTTP TTFT; all original shapes remain separate. Unobserved intervals and memory samples remain null.')
    return result
