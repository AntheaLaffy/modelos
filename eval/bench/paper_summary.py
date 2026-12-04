#!/usr/bin/env python3
"""Read committed receipts and write the frozen paper's data/coverage table.

    python3 eval/bench/paper_summary.py

No jobs, device access, imports of the suite runner, or third-party packages.
The point inventory follows experiments.md; sweep coordinates follow suite.py
and rq1_plot.py. Unknown measurements and provenance remain explicit gaps.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]
STAGES = ('driver_init_s', 'weight_load_components_s', 'pinned_staging_s',
          'graph_capture_s', 'first_token_s', 'graph_count', 'graph_memory_bytes')
HIGH = ('jobs_', 'agent_requests_', 'slo_', 'capacity_', 'reused_', 'cached_')


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def flatten(value, prefix=''):
    """Keep recorded distributions' n alongside each statistic, without pooling."""
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        path = prefix+'.'+key if prefix else key
        if isinstance(child, dict):
            yield from flatten(child, path)
        elif numeric(child) and key != 'n':
            yield path, child, value.get('n')


def distribution(values, unit, boundary, source):
    values = sorted(v for v in values if numeric(v))
    if not values:
        return {}
    n = len(values)
    return dict(p50=values[(50*n+99)//100-1], p99=values[(99*n+99)//100-1],
        n=n, unit=unit, boundary=boundary, source=source)


def collect(root):
    records, documents = [], []
    stage_files = {path: json.loads(path.read_text())
                   for path in sorted((root/'eval/bench/evidence').glob('m1-*.json'))}
    stage_scenes = {doc['scene']: doc for doc in stage_files.values()}

    def add(row, report, source, date):
        for key, metric in row.get('metrics', {}).items():
            for statistic in ('value', 'median', 'p50', 'p99'):
                value = metric.get(statistic)
                if numeric(value) or isinstance(value, list) and value:
                    records.append(dict(row, metric=key, statistic=statistic,
                        value=value, n=metric.get('n'), unit=metric.get('unit'),
                        boundary=metric.get('boundary') or row.get('boundary'),
                        source=metric.get('source') or row.get('source') or row.get('job') or source,
                        report=report, date=row.get('date') or date))

    def add_requests(row, requests, report, source, date):
        for request in requests:
            provenance = request.get('source') or {}
            add(dict(row, point=row['scene']+'/shape/'+request['shape'],
                metrics=dict(first_token_s=dict(value=request.get('first_token_s'), n=1, unit='s',
                    source=str(provenance.get('file', source))+'#'+str(provenance.get('line', '?')),
                    boundary='Original request '+request.get('case_id', '')+'; shape='+request['shape']+
                             '; complete='+str(request.get('complete'))))), report, source, date)

    index = root/'results/index.jsonl'
    for line in index.read_text().splitlines() if index.is_file() else ():
        receipt = json.loads(line)
        name = receipt.get('bench', {}).get('experiment', receipt.get('case', ''))
        if name not in ('qwen38-27b-nvfp4-modelos', 'flash-sharegpt-1client', 'flash-sharegpt-4clients',
                        'agentx-27b-modelos-sessions20', 'agentx-flash-modelos-sessions20'):
            continue
        source = str(index.relative_to(root))+'#'+receipt['id']
        values = receipt.get('values') or {}
        measured = values.get('session_replay') or values.get('measurements') or {}
        while isinstance(measured.get('measurements'), dict):
            measured = measured['measurements']
        model = '27b' if '27b' in name else 'flash'
        row = dict(scene=name, point=name, part='RQ4', model=model, baseline=False,
            commit=receipt.get('commit'), job=str(Path(receipt['raw_data'][0]).parent) if receipt.get('raw_data') else receipt['id'],
            source=source, partial=measured.get('partial', False))
        if name.endswith('-sessions20'):
            jobs = measured.get('jobs') or {}
            row.update(corpus=f'bench/corpora/agentx-eval-{model}-sessions20.jsonl',
                requests=dict(offered=measured.get('planned_requests'), complete=measured.get('complete_requests')),
                metrics={k: dict(value=jobs.get(k), n=jobs.get('offered'), unit='jobs/hour', boundary=jobs.get('boundary'))
                         for k in ('jobs_per_hour_per_user', 'jobs_per_hour_per_gpu')})
            add(row, source, source, receipt.get('date', ''))
        elif model == 'flash':
            point = 'rq4-flash-sharegpt-c'+('4' if name.endswith('4clients') else '1')
            add(dict(row, point=point, corpus=(measured.get('config') or {}).get('replay'),
                metrics={key+'_ms': dict(p50=measured.get(key+'_p50_ms'), p99=measured.get(key+'_p99_ms'),
                    n=measured.get('requests'), unit='ms', boundary=measured.get('dispatch_boundary') or measured.get('boundary'))
                    for key in ('ttft', 'tpot')}), source, source, receipt.get('date', ''))
        else:
            loops = measured.get('closed_loops') or (measured.get('closed') or {}).get('closed_loops') or []
            for shape, batch in (('128/128', 1), ('2048/128', 1), ('128/128', 16)):
                observed = [r for r in loops if f"{r['input_tokens']}/{r['output_tokens']}" == shape and r['batch'] == batch]
                add(dict(row, point=f'rq4-27b-{shape}-c{batch}', corpus='bench/corpora/qwen35-nvfp4/'+('long' if shape.startswith('2048') else 'short')+'.jsonl',
                    metrics=dict(ttft_ms=distribution([r.get('client_ttft_s')*1000 for r in observed if numeric(r.get('client_ttft_s'))],
                        'ms', 'Closed batch send to first token; one observation per batch repeat', source),
                        tpot_ms=distribution([r['client_stream_tail_s']*1000/(r['output_tokens']-1) for r in observed if numeric(r.get('client_stream_tail_s'))],
                        'ms', 'Closed batch first token through final SSE divided by output tokens minus one', source))), source, source, receipt.get('date', ''))

    for path in sorted([*(root/'results/bench').glob('*.json'),
                        *(root/'results').glob('m2-w3-cpu-*/m2-w3.json')]):
        doc = json.loads(path.read_text())
        source = str(path.relative_to(root))
        documents.append((source, doc))
        # Summary creation time is not a reused measurement's time. Job names
        # carry the original nanosecond timestamp; order() uses that first.
        date = doc.get('time', '')
        for receipt in [dict(observation=doc, receipt=source), *doc.get('cpu', [])]:
            observation = receipt.get('observation') or {}
            for model, label in (('dense', 'dense Qwen3 (0.6B and 8B)'),
                                 ('hybrid', 'hybrid Qwen3.8-27B'), ('moe', 'MoE Flash')):
                counts = observation.get('by_label', {}).get(label)
                if counts is not None:
                    add(dict(scene='rq5-generality', point=model, part='RQ5', model=model,
                        baseline=False, commit=observation.get('commit'),
                        sample_basis='static count of committed model code; no sampling n',
                        metrics=dict(lines_per_model=dict(value=sum(counts.get(k, 0) for k in ('rust', 'python', 'catalog')),
                            unit='lines', source=receipt['receipt'], boundary=observation.get('rule')))), source, source, date)
        baseline_keys = {(r.get('scene'), r.get('point'), r.get('job'))
                         for r in doc.get('baselines', [])}
        for row in [*doc.get('figure_numbers', []), *doc.get('baselines', [])]:
            if row.get('scene', '').startswith('m1-'):
                continue  # M1 composite stages need per-field original provenance.
            baseline = (row.get('scene'), row.get('point'), row.get('job')) in baseline_keys
            baseline |= '-fixed-modelos' in row.get('scene', '')
            baseline |= bool(re.search(r'rq3-.*-(?:off|no-priority|no-preemption)-', row.get('scene', '')))
            add(dict(row, baseline=baseline), source, source, date)
            if row.get('scene') in ('agentx-27b-modelos-sample20', 'agentx-flash-modelos-sample20'):
                add(dict(row, part='RQ5-M1', point=f"rq5-{row['model']}-modelos-sample20", baseline=False,
                    metrics={k: v for k, v in row.get('metrics', {}).items()
                             if k in ('tpot_ms', 'cpu_cycles', 'threads', 'interrupts', 'kernel_text_bytes')}), source, source, date)
        for row in doc.get('M2', {}).get('figure_numbers', []):
            add(dict(row, baseline=True), source, source, date)
        for part in doc.get('parts', {}).values():
            for stages in part.get('baseline_stages', []):
                for observation in stages.get('observations', []):
                    if str(observation.get('source', '')).startswith('eval/bench/evidence/'):
                        continue  # Read the original file below, including reused field commits.
                    values = observation.get('stages') or {}
                    evidence = stage_scenes.get(stages['scene'], {})
                    copied = {key for prior in evidence.get('existing_stage_receipts', [])
                              for key in prior.get('fields', [])
                              if observation.get('commit') == evidence.get('commit')
                              and values.get(key) == (prior.get('stages') or {}).get(key)}
                    row = dict(scene=stages['scene'], point=stages['scene'], part='M1',
                        model='27b' if '27b' in stages['scene'] else 'flash', baseline=True,
                        commit=observation.get('commit'), job=observation.get('source'),
                        metrics={k: dict(value=values[k], n=1,
                                 unit='s' if k.endswith('_s') else 'bytes' if k.endswith('_bytes') else 'graphs',
                                 boundary=values.get('boundary'))
                                 for k in STAGES if values.get(k) is not None and k not in copied})
                    add(row, source, observation.get('source'), date)
                    if 'first_token_s' not in copied:
                        add_requests(row, values.get('requests', []), source, observation.get('source'), date)

    for path, doc in stage_files.items():
        source = str(path.relative_to(root))
        for key in STAGES:
            # Some stage files include fields copied from earlier receipts.
            original = next((r for r in doc.get('existing_stage_receipts', [])
                             if key in r.get('fields', [])), doc)
            value = (original.get('stages') or {}).get(key)
            row = dict(scene=doc['scene'], point=doc['scene'], part='M1',
                model='27b' if '27b' in doc['scene'] else 'flash', baseline=True,
                commit=original.get('commit'), job=original.get('job'),
                metrics={key: dict(value=value, n=1,
                    unit='s' if key.endswith('_s') else 'bytes' if key.endswith('_bytes') else 'graphs',
                    boundary=original.get('boundary'))})
            add(row, source, source, '')
        original = next((r for r in doc.get('existing_stage_receipts', [])
                         if 'first_token_s' in r.get('fields', [])), doc)
        add_requests(dict(row, commit=original.get('commit'), job=original.get('job')),
                     (doc.get('stages') or {}).get('requests', []), source, source, '')

    for name in ('m2-model-idle', 'm3-agentx-state'):
        path = root/'eval/bench/evidence'/f'{name}.json'
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        source = str(path.relative_to(root))
        for key, value, n in flatten({k: v for k, v in doc.items() if k not in ('recording', 'source')}):
            sample_basis = None
            if name == 'm3-agentx-state':
                if key == 'kv_27b.sessions_over_room':
                    n = doc['sessions']
                elif key in ('kv_27b.full_context_bytes', 'kv_27b.instance_state_at_full_context_bytes',
                             'kv_27b.room_bytes'):
                    sample_basis = 'layout calculation (eval/m3_agentx_state.py); no sampling n'
            add(dict(scene=name, point=name, part='M2' if name.startswith('m2') else 'M3',
                model='trace', baseline=True, commit=doc.get('recording', {}).get('commit'),
                sample_basis=sample_basis,
                metrics={key: dict(value=value, n=n, boundary=doc.get('kv_residency', {}).get('boundary'))}),
                source, source, '')
    path = root/'results/m2-m3-cpu-20261204.json'
    if path.exists():
        doc = json.loads(path.read_text())
        source = str(path.relative_to(root))
        for row in doc.get('azure_burst_source_statistics', []):
            for key in ('idle_time_fraction', 'fixed_share_vram_time_idle',
                        'gap_p50_s', 'gap_p99_s', 'gap_max_s'):
                add(dict(scene=Path(row['trace']).stem, point=Path(row['trace']).stem,
                    part='M2', model='trace', baseline=True, commit=doc.get('commit'),
                    metrics={key: dict(value=row.get(key), n=row.get('requests'),
                        boundary=row.get('method'))}), source, source, doc.get('date', ''))
    # M4's raw directory is on g485. This committed receipt retains its values
    # and explicitly says the original measurement commit is unknown.
    path = root/'results/rq5-m1-host-readiness-20261204.json'
    if path.exists():
        doc = json.loads(path.read_text()).get('M4', {})
        source = str(path.relative_to(root))
        text = doc.get('observation', '')
        sizes = re.search(r'(\d+)/(\d+)/(\d+) MiB', text)
        repeats = 5 if 'five-repeat' in text else None
        for label, key in [('fault migration', 'fault_migrate_ms'), ('prefetch', 'prefetch_hint_ms'),
                           ('pinned copy', 'pinned_copy_ms'), ('resident read', 'resident_read_ms')]:
            match = re.search(label+r' ([\d.]+)/([\d.]+)/([\d.]+) ms', text)
            if sizes and match:
                for size, value in zip(sizes.groups(), match.groups()):
                    add(dict(scene='m4-uvm', point=f'm4-uvm-{size}MiB', part='M4', model='micro', baseline=True,
                        commit=doc.get('original_measurement_commit'), job=doc.get('original_job'),
                        metrics={key: dict(value=float(value), n=repeats, unit='ms',
                            boundary='Retained five-repeat medians; original raw receipt on g485; recording document commit '+str(doc.get('source_document_commit')))}),
                        source, source, '')
        for key in ('together_ms', 'separate_ms'):
            add(dict(scene='m4-copy', point='m4-copy', part='M4', model='micro', baseline=True,
                metrics={key: dict(value=doc.get('copy_overlap', {}).get(key), n=None, unit='ms',
                    boundary='Existing copy/compute microbenchmark; '+doc.get('copy_overlap', {}).get('source', ''))}), source, source, '')
    # Reused rows can appear in many suite summaries; never count them as repeats.
    unique = {}
    for r in records:
        identity = (r.get('scene'), r.get('point'), r['metric'], r['statistic'], r.get('commit'),
                    r.get('job'), r.get('source'), json.dumps({k: r.get(k) for k in
                        ('value', 'n', 'unit', 'boundary', 'corpus', 'requests', 'slo', 'partial', 'censored', 'exitcode', 'baseline')}, sort_keys=True))
        retained = unique.setdefault(identity, {k: v for k, v in r.items()
            if k not in ('metrics', 'strongest_baseline', 'baseline_selection')})
        reports = retained.setdefault('reports', [])
        if r['report'] not in reports:
            reports.append(r['report'])
    return list(unique.values()), documents


def order(row):
    match = re.search(r'-(\d{19})(?:/|$)', row.get('job') or row.get('source') or '')
    return (match[1] if match else '', str(row.get('date') or ''), str(row.get('commit') or ''))


def family(point):
    if point.startswith('rq5-'):
        return 'same-image'
    for pattern in (r'rq1-(?:large-)?(?:count|rate|slo)-[\d_]+',
                    r'rq3-(?:copy|pages|faults|counters|budget)-(?:large|27b|flash)',
                    r'rq3-chat-(?:27b|flash)'):
        if match := re.match(pattern, point):
            return match[0]
    if match := re.fullmatch(r'rq3-(?:mps-priority|resident-timeslice)-(27b|flash)-sample20', point):
        return 'rq3-chat-'+match[1]
    if point.startswith('cold-start-'):
        return 'cold-start'
    if point.startswith('activation-'):
        return 'activation'
    if point in ('flash-sessions-1', 'agentx-flash-strata-sessions20'):
        return 'flash-sessions-1'
    if point.startswith('w2-'):
        return point
    if point.startswith('agentx-'):
        return 'agentx-sessions20' if point.endswith('sessions20') else 'agentx-sample20'
    return point


def comparable(a, b):
    """Compare recorded cohorts/boundaries; do not use the suite's loose RQ2 match."""
    corpus_a, corpus_b = (Path(r.get('corpus') or '').name for r in (a, b))
    return (a.get('part') == b.get('part')
        and a.get('model') == b.get('model') and family(a['point']) == family(b['point'])
        and corpus_a and corpus_a == corpus_b and a['metric'] == b['metric']
        and a['statistic'] == b['statistic'] and a.get('unit') == b.get('unit')
        and a.get('boundary') and a.get('boundary') == b.get('boundary')
        and a.get('slo') == b.get('slo')
        and (a.get('requests') or {}).get('offered') == (b.get('requests') or {}).get('offered')
        and a.get('partial', False) == b.get('partial', False))


def inventory():
    """Each row is a figure coordinate and a required metric/statistic."""
    points = []

    def add(figure, point, metrics, side='ours'):
        for metric in metrics:
            key, _, statistic = metric.partition(':')
            points.append((figure, point, key, statistic or 'value', side))

    for model in ('0.6b', '27b', 'flash'):
        for engine in ('vllm-sleep1', 'vllm-sleep2', 'sglang', 'strata'):
            for action in ('cold-start', 'switch', 'new-shape'):
                # Existing instrumented scenes measure startup. Sleep levels
                # retain separate missing points; no sleep mode is inferred.
                point = f'm1-{model}-{engine}-{action}'
                if action == 'cold-start' and (model, engine) in (('27b', 'sglang'), ('flash', 'strata')):
                    point = f'm1-{model}-{engine}-stages-sample20'
                add('M1', point, STAGES, 'baseline')
    # Actual stage receipts have no sleep level in their scene identity.
    for scene in ('m1-27b-vllm-stages-sample20',):
        add('M1 recorded startup', scene, STAGES, 'baseline')
    for trace in ('azure-code', 'azure-conv', 'burst'):
        add('M2 idle', trace, ('idle_time_fraction',), 'baseline')
        for n in (2, 4, 6, 8, 12, 16):
            add('M2 idle VRAM', f'{trace}-count-{n}', ('idle_vram_bytes',), 'baseline')
    for key in ('gap_s.main', 'gap_s.sub', 'prompt_tokens', 'session_peak_tokens', 'kv_27b.session_peak_bytes'):
        add('M3', 'm3-agentx-state', tuple(key+'.'+p for p in ('p50', 'p90', 'p99', 'max')), 'baseline')
    add('M3', 'm3-agentx-state', ('kv_27b.full_context_bytes', 'kv_27b.instance_state_at_full_context_bytes',
        'kv_27b.room_bytes', 'kv_27b.sessions_over_room'), 'baseline')
    for size in (256, 1024, 4096):
        add('M4 UVM', f'm4-uvm-{size}MiB', ('fault_migrate_ms', 'prefetch_hint_ms', 'pinned_copy_ms', 'resident_read_ms'), 'baseline')
    add('M4 copy', 'm4-copy', ('together_ms', 'separate_ms'), 'baseline')
    for sweep, coords in [('count', ('2', '4', '6', '8', '12', '16')),
                          ('rate', ('0_125', '0_25', '0_5', '1', '2', '4')),
                          ('slo', ('1', '0_5', '0_3'))]:
        for x in coords:
            point = 'rq1-count-8-modelos' if (sweep, x) in (('rate', '0_5'), ('slo', '1')) else f'rq1-{sweep}-{x}-modelos'
            add('RQ1 '+sweep, point, ('slo_attainment', 'slo_models_at_90pct'))
    for n in (2, 4, 6, 8):
        add('RQ1 large', f'rq1-large-count-{n}-modelos-sample20', ('slo_attainment', 'slo_models_at_90pct'))
    for model in ('27b', 'flash'):
        for action in ('park', 'wake'):
            add('RQ2 stage CDF', f'activation-modelos-{model}',
                (f'{action}_s:p99', *(f'{action}_{stage}_s:p99' for stage in ('submit', 'copy', 'map', 'fence', 'ready'))))
        add('RQ2 activation', f'activation-modelos-{model}', ('activate_to_ready_s:p50', 'activate_to_first_token_s:p50', 'deactivate_to_inactive_s:p50'))
        add('RQ2 cold', f'cold-start-{model}-modelos-sample20', ('qemu_to_first_s:p50',))
        for mechanism in ('copy', 'pages', 'faults', 'counters'):
            add('RQ3 '+mechanism, f'rq3-{mechanism}-{model}-on-sample20', ('tpot_ms:p50',))
        add('RQ3 pages', f'rq3-pages-{model}-on-sample20', ('weight_tlb_misses',))
        add('RQ3 chat', f'rq3-chat-{model}-on-sample20', ('chat_ttft_ms:p99', 'agent_requests_per_hour'))
        add('RQ3 physical memory', f'activation-modelos-{model}', ('activate_to_ready_s:p50',))
        for corpus in ('sample20', 'sessions20'):
            add('RQ4 W1', f'agentx-{model}-modelos-{corpus}',
                ('jobs_per_hour_per_user', 'jobs_per_hour_per_gpu', 'ttft_ms:p50', 'ttft_ms:p99', 'tpot_ms:p50', 'tpot_ms:p99', 'cached_input_tokens:p50'))
        for variant in ('1x', 'in2x', 'out2x'):
            for rate in ('0.125', '0.25', '0.5', '1', '2', '4'):
                add('RQ4 W2', f'w2-{model}-{variant}-rate-{rate}', ('slo_attainment', 'ttft_ms:p50', 'ttft_ms:p99', 'tpot_ms:p50', 'tpot_ms:p99'))
        add('RQ5', f'rq5-{model}-modelos-sample20', ('tpot_ms:p50', 'cpu_cycles', 'threads', 'interrupts', 'kernel_text_bytes'))
    for model, shapes in [('27b', ('128/128-c1', '2048/128-c1', '128/128-c16')),
                          ('flash', ('sharegpt-c1', 'sharegpt-c4'))]:
        for shape in shapes:
            add('RQ4 concurrency', f'rq4-{model}-{shape}', ('jobs_per_hour_per_user', 'jobs_per_hour_per_gpu',
                'ttft_ms:p50', 'ttft_ms:p99', 'tpot_ms:p50', 'tpot_ms:p99'))
    add('RQ3 budget', 'rq3-budget-large-on-sample20', ('slo_attainment',))
    for n in (1, 2, 4):
        add('RQ2 shapes', f'flash-sessions-{n}', ('ttft_ms:p50', 'jobs_per_hour_per_gpu'))
    # Plan requirements with no single numeric coordinate in the suite stay
    # named gaps instead of silently disappearing from the denominator.
    for model in ('27b', 'flash'):
        add('RQ1 breakdown', f'rq1-large-count-2-{model}', tuple(f'{s}_s:p99' for s in ('queue', 'activation', 'prefill', 'decode')))
    for model in ('dense', 'hybrid', 'moe'):
        add('RQ5 generality', model, ('lines_per_model',))
    return points


def choose(records, point, metric, statistic, side):
    return [r for r in records if r.get('point') == point and r['metric'] == metric
            and r['statistic'] == statistic and (side == 'baseline' or not r.get('baseline'))]


def cell(row):
    if row is None:
        return 'missing'
    value = json.dumps(row['value'], separators=(',', ':'))
    return (f"{value} {row.get('unit') or ''}; n={row.get('n') if row.get('n') is not None else row.get('sample_basis') or '?'}; "
            f"commit={row.get('commit') or '?'}; {row.get('point')}; source={row.get('source')}; report={row['report']}")


def table(lines, headers, rows):
    lines += ['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']
    for row in rows:
        lines.append('| '+' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in row)+' |')
    lines.append('')


def figure_points(records, documents):
    """One selection for Markdown, plots and machine-readable paper data."""
    for figure, point, metric, statistic, side in inventory():
        candidates = choose(records, point, metric, statistic, side)
        latest = max(candidates, key=order) if candidates else None
        cohort = [r for r in candidates if r is latest or comparable(latest, r)] if latest else []
        maximize = metric.startswith(HIGH)
        # Weight components are distinct stages, not comparable scalar totals.
        best = (latest if isinstance(latest['value'], list) else
                sorted(cohort, key=lambda r: r['value'], reverse=maximize)[0]) if cohort else None
        baselines = [r for r in records if latest and r.get('baseline') and comparable(latest, r)
                     and (figure != 'RQ5' or r.get('same_image_linux'))] if side == 'ours' else []
        strongest = sorted(baselines, key=lambda r: r['value'], reverse=maximize)[0] if baselines else None
        missing = []
        if latest is None:
            reason = next((r.get('missing') for _, doc in documents for r in [*doc.get('figure_numbers', []), *doc.get('M2', {}).get('figure_numbers', [])]
                           if r.get('point') == point and metric in r.get('metrics', {}) and r.get('missing')), None)
            missing.append('measurement'+(': '+reason if reason else ''))
        else:
            if latest.get('commit') is None:
                missing.append('measurement commit')
            if latest.get('n') is None and not latest.get('sample_basis'):
                missing.append('n')
            if figure == 'RQ2 cold' and numeric(latest.get('n')) and latest['n'] < 5:
                missing.append(f"fresh-guest samples: {latest['n']}/5 required by frozen plan")
        if side == 'ours' and figure != 'RQ5 generality' and strongest is None:
            missing.append('same-cohort strongest_baseline')
        model = next((m for m in ('27b', 'flash') if m in point), None)
        available = [r for r in records if r.get('baseline') and family(r['point']) == family(point)
                     and (model is None or r.get('model') == model)
                     and r['metric'] == metric and r['statistic'] == statistic] if side == 'ours' else []
        yield dict(figure=figure, point=point, metric=metric, statistic=statistic, side=side,
                   latest=latest, best=best, strongest_baseline=strongest, missing=missing,
                   baselines={scene: max((r for r in available if r['scene'] == scene), key=order)
                              for scene in sorted({r['scene'] for r in available})})


def render(root):
    records, documents = collect(root)
    rows, counts, baseline_rows, baseline_counts = [], Counter(), [], Counter()
    for p in figure_points(records, documents):
        figure = p['figure']
        counts[(figure, 'total')] += 1
        counts[(figure, 'recorded')] += p['latest'] is not None
        counts[(figure, 'complete')] += not p['missing']
        rows.append((figure, p['point'], p['metric']+':'+p['statistic'], cell(p['latest']), cell(p['best']),
                     cell(p['strongest_baseline']) if p['side'] == 'ours' else 'baseline-only motivation', ', '.join(p['missing']) or 'none'))
        if p['side'] == 'ours':
            baseline_counts[figure, 'total'] += 1
            baseline_counts[figure, 'recorded'] += bool(p['baselines'])
            baseline_rows.extend((figure, p['point'], p['metric']+':'+p['statistic'], scene, cell(row))
                                 for scene, row in p['baselines'].items())
    total = sum(v for (f, k), v in counts.items() if k == 'total')
    recorded = sum(v for (f, k), v in counts.items() if k == 'recorded')
    complete = sum(v for (f, k), v in counts.items() if k == 'complete')
    lines = ['# Paper data summary — 2026-12-04', '',
        'Generated by `python3 eval/bench/paper_summary.py` from committed receipts only. Frozen plan: `docs/osdi/experiments.md`.', '',
        f'Coverage: recorded {recorded}/{total} ({recorded/total:.2%}); with required provenance and matching comparison {complete}/{total} ({complete/total:.2%}).', '',
        'The denominator is the explicit figure-coordinate × metric/statistic inventory below, including missing points. '
        'It is not a percentage of completed experiments. For RQs, Recorded counts ModelOS coordinates; '
        'Recorded baselines counts available comparator coordinates separately, without asserting a match. '
        'In particular, W2 baseline windows never fill ModelOS W2 measurements. '
        'RQ4 closed batches retain per-batch TTFT/tail boundaries and never supply full-session jobs/hour. '
        'W1 sessions20 index receipts retain their original planned-session denominator and partial-window flag; sample20 independent requests do not supply session throughput. '
        'Baseline-only motivation has no ModelOS requirement. '
        'For M2/M3/M4 and RQ5 generality, the provenance and comparison column checks provenance only, with no paired comparator required. '
        'M3 layout constants have no sampling n; sessions_over_room uses the recorded session count. '
        'M4 UVM retains n=5 but lacks its original measurement commit; M4 copy lacks both n and the original commit. '
        'M1 named sleep modes and actions remain separate from stage receipts without those labels. '
        'RQ1 rate 0.5 and SLO 1 reuse the count-eight point. RQ3 controls are baseline candidates. '
        'RQ2 stage CDF includes the recorded park_s/wake_s totals and each stage separately; '
        'overlapping stage intervals are not summed. RQ1-load lifecycle observations retain their original points '
        'in the receipt inventory; a budget-large receipt does not fill RQ1-large count or per-model coordinates.', '',
        'Latest means latest recorded measurement by original job timestamp, not a later summary reusing it. '
        'Best means the lowest latency/cost or highest throughput/attainment within the latest recorded cohort. '
        'strongest_baseline uses the same direction and matches model, point family, corpus basename, SLO targets, '
        'offered requests, partial-window status, statistic, unit and recorded timing boundary. '
        'Different repeated-sample n is retained, never pooled. Existing broader suite selections are not copied. '
        'No matched comparator is inferred from a different workload. Unreported matching conditions remain visible in the source inventory.', '',
        'All numeric observations, including zeroes, failed and interrupted runs, are retained. '
        'A missing value is never zero. Coverage reports availability only. Original receipt commit is kept; '
        'a document recording an older number is not its measurement commit. Unknown n/commit is `?`.', '',
        '## Coverage by figure', '']
    table(lines, ('Figure', 'Recorded', 'Provenance and comparison', 'Required', 'Recorded baselines'),
          [(f, counts[f, 'recorded'], counts[f, 'complete'], counts[f, 'total'], baseline_counts[f, 'recorded']
            if (f, 'total') in baseline_counts else 'motivation only') for f in sorted({f for f, _ in counts})])
    lines += ['## Figure points and missing items', '']
    table(lines, ('Figure', 'Point', 'Metric:statistic', 'Latest (ours for RQs)', 'Best same cohort', 'strongest_baseline', 'Missing'), rows)
    lines += ['## Receipt inventory', '',
        'All extracted metrics, including unmatched baselines and auxiliary trace statistics. '
        'M2 `m2-model-idle` is the recorded Functions trace; it does not fill the Azure/BurstGPT idle fractions. '
        'M4 values below come from the committed host-readiness receipt, whose raw job is on g485.', '']
    table(lines, ('Part', 'Point', 'Metric:statistic', 'Value and provenance', 'Cohort / observation conditions'),
        [(r.get('part'), r.get('point'), r['metric']+':'+r['statistic'], cell(r),
          json.dumps({k: r.get(k) for k in ('scene', 'job', 'model', 'corpus', 'requests', 'slo', 'partial', 'censored', 'exitcode', 'boundary', 'reports')}, sort_keys=True))
         for r in sorted(records, key=lambda r: (str(r.get('part')), str(r.get('point')), r['metric'], r['statistic'], order(r)))])
    lines += ['## Recorded baseline coordinates', '',
        'Available baseline observations; coverage counts appear above. The strongest_baseline selection still requires a measured matching cohort.', '']
    table(lines, ('Figure', 'ModelOS coordinate', 'Metric:statistic', 'Baseline scene', 'Latest recorded baseline'), baseline_rows)
    lines += ['## Baseline scene coverage', '',
        'Every baseline scene named by the manifest or the input reports is listed, including attempts with no numeric fields. '
        'A measured baseline is not automatically a matched comparator for another point.', '']
    manifest = root/'eval/bench/manifest.toml'
    expected = {name: entry['baseline_part'] for name, entry in
                tomllib.loads(manifest.read_text()).get('experiment', {}).items()
                if entry.get('baseline_part')} if manifest.exists() else {}
    statuses = {}
    for _, doc in documents:
        for row in doc.get('baseline_status', []):
            expected[row['baseline']] = row['part']
            statuses[row['baseline']] = row
        expected.update({r['scene']: r.get('part') for r in doc.get('baselines', []) if r.get('scene')})
    table(lines, ('Part', 'Baseline scene', 'Measured fields', 'Missing'),
          [(part, name, ', '.join(sorted({r['metric']+':'+r['statistic'] for r in records
                if r.get('scene') == name and r.get('baseline')})) or 'none',
            (str(statuses[name].get('kind'))+'; source='+str(statuses[name].get('receipt'))+
             '; recording_commit='+str(statuses[name].get('recording_commit'))) if name in statuses else
            'numeric receipt' if not any(r.get('scene') == name for r in records) else
            'see point table for required fields and matching cohort') for name, part in sorted(expected.items())])
    lines += ['## Input reports and remaining receipt fields', '',
        'These are recorded report fields; they do not replace the per-point coverage inventory.', '']
    table(lines, ('Report', 'Commit', 'Recorded missing outputs'),
          [(name, doc.get('commit', '?'), json.dumps(doc.get('missing_outputs', []))) for name, doc in documents])
    return '\n'.join(lines).rstrip(), (recorded, complete, total)


def export(root, output):
    """Export values without rounding; JSON carries every receipt and condition."""
    records, documents = collect(root)
    points = list(figure_points(records, documents))
    output.mkdir(parents=True, exist_ok=True)
    (output/'paper-data.json').write_text(json.dumps(dict(points=points, receipts=records,
        reports=[name for name, _ in documents]), indent=2, allow_nan=False)+'\n')
    lines = ['% Generated by eval/bench/paper_summary.py; provenance: paper-data.json.',
             '% Read with \\csname paper/<figure>/<point>/<metric>/<statistic>/<selection>\\endcsname.',
             '% Missing scalars expand to an empty string; recorded zeroes remain zeroes.']
    for p in points:
        key = '/'.join(p[k] for k in ('figure', 'point', 'metric', 'statistic'))
        selections = {k: p[k] for k in ('latest', 'best', 'strongest_baseline')}
        selections.update({'baseline/'+scene: row for scene, row in p['baselines'].items()})
        for selection, row in selections.items():
            value = json.dumps(row['value']) if row and numeric(row['value']) else ''
            lines.append(r'\expandafter\def\csname paper/'+key+'/'+selection+r'\endcsname{'+value+'}')
    (output/'paper-data.tex').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--export-dir', type=Path, help='write paper-data.json and paper-data.tex beside figures')
    args = parser.parse_args()
    output = args.output or args.root/'results/paper-summary-20261204.md'
    document, (recorded, complete, total) = render(args.root)
    output.write_text(document+'\n')
    if args.export_dir:
        export(args.root, args.export_dir)
    print(f'{output}: recorded {recorded}/{total}; provenance and comparison {complete}/{total}')


if __name__ == '__main__':
    main()
