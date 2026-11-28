#!/usr/bin/env python3
"""Seeded whole-session AgentX samples for quote 483; no guest or GPU work.

The immutable prepared eval corpus is the population: sessions are never cut,
inputs and recorded output lengths are copied verbatim. Each session gets one
closed client, recording-order edges, original tool gaps, and a zero first
arrival. Original fanout/cross-session edges are retained as provenance only.
Sizing is an estimate from the operator-provided measured single-GPU paces,
not a measurement or population throughput estimate. Engines keep their stock
sample20 launch settings and all receive the same model-specific sample.
"""
import argparse
from array import array
from bisect import bisect_left, insort
from collections import defaultdict
import copy
import heapq
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'eval/bench'
ASSETS = Path('/workspaces/modelos/assets/agentx-sessions20')
SEED = 473
TARGET_S = 900
TOKEN_BOUNDS = (0, 500000, 1000000, None)
MODELS = {'27b': 'qwen3.8-27b-nvfp4', 'flash': 'qwen3.8-flash-next-iq3_s'}


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def analyze(tokenizer):
    """Count actual token-prefix reuse against earlier inputs of this session.

    Sorted token sequences need only the two insertion neighbours for longest
    common prefix. A full retained session prefix cache is optimistic; eviction
    and engine-specific cache behaviour remain actual-run observations.
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    sessions = defaultdict(list)
    bank = []
    group = None
    for row in rows(BENCH/'corpora/agentx-eval-27b.jsonl'):
        if row['prefix_group'] != group:
            bank = []
            group = row['prefix_group']
        encoded = array('I', tok.encode(row.pop('text'), add_special_tokens=False).ids)
        pos = bisect_left(bank, encoded)
        reused = 0
        for previous in bank[max(0, pos-1):pos+1]:
            n = next((i for i, (a, b) in enumerate(zip(encoded, previous)) if a != b),
                     min(len(encoded), len(previous)))
            reused = max(reused, n)
        insort(bank, encoded)
        row['reusable_prefix_tokens'] = reused
        row['tokenized_input_tokens'] = len(encoded)
        sessions[group].append(row)
    return dict(sessions)


def stratum(members):
    turns = len(members)
    total = sum(r['input_tokens'] + r['output_tokens'] for r in members)
    return ('turns1-6' if turns <= 6 else 'turns7-16' if turns <= 16 else 'turns17+') + '/' + (
        'tokens<500k' if total < 500000 else 'tokens500k-1m' if total < 1000000 else 'tokens>=1m')


def service(row, model, pace='mid'):
    fresh = max(0, row['input_tokens'] - row['reusable_prefix_tokens'])
    if model == '27b':
        ttft = max(.001, 12.1 + (fresh-27648) * (22.7-12.1)/(48064-27648))
        token_s = {'low': .014, 'mid': .0155, 'high': .017}[pace]
    else:
        ttft = max(.001, 1.7 + (fresh-448) * (34.7-1.7)/(156224-448))
        token_s = {'low': .005, 'mid': .00705, 'high': .0091}[pace]
    return ttft + max(0, row['output_tokens']-1) * token_s


def duration(ids, sessions, model, pace='mid'):
    # FCFS one GPU, all closed sessions initially ready. Tools overlap other
    # sessions; GPU prefill/decode work never overlaps for the sizing estimate.
    ready = [(0., i, name, 0) for i, name in enumerate(ids)]
    heapq.heapify(ready)
    clock = 0.
    while ready:
        due, order, name, index = heapq.heappop(ready)
        members = sessions[name]
        clock = max(clock, due) + service(members[index], model, pace)
        if index+1 < len(members):
            gap = float(members[index+1].get('tool_s') or 0)
            heapq.heappush(ready, (clock+gap, order, name, index+1))
    return clock


def select(sessions, model):
    # Only complete sessions that fit alone are eligible. Choose uniformly
    # seeded representatives within each joint size stratum, then pack those
    # strata. All eligible candidates may be considered; never condition on
    # an output-token maximum. Seed breaks ties, not data lengths.
    alone = {name: duration([name], sessions, model) for name in sessions}
    eligible = [name for name in sorted(sessions) if alone[name] <= TARGET_S]
    rng = random.Random(SEED)
    pools = defaultdict(list)
    for name in eligible:
        pools[stratum(sessions[name])].append(name)
    keys = sorted(pools)
    rng.shuffle(keys)
    for names in pools.values():
        rng.shuffle(names)
    # Interleave joint strata; every candidate is a possible start. Greedy
    # packing of these seeded rotations has no client-count or turn-count cap.
    order = []
    while any(pools.values()):
        for key in keys:
            if pools[key]:
                order.append(pools[key].pop())
    best = None
    for start in range(len(order)):
        chosen = []
        for name in order[start:]+order[:start]:
            trial = chosen+[name]
            if duration(trial,sessions,model) <= TARGET_S:
                chosen = trial
        if len(chosen)<2 or max(r['input_tokens'] for k in chosen for r in sessions[k])<131072:
            continue
        seconds = duration(chosen,sessions,model)
        score = (len({stratum(sessions[k]) for k in chosen}),
                 any(len(sessions[k])>6 for k in chosen), -abs(seconds-TARGET_S),
                 sum(len(sessions[k]) for k in chosen))
        if best is None or score>best[0]:
            best = score, tuple(chosen), seconds

    if best is None:
        raise ValueError('No whole-session pack with parallel clients and a long context fits')
    return list(best[1]), alone


def coverage(names, sessions):
    selected = [r for k in names for r in sessions[k]]
    return dict(sessions=len(names), requests=len(selected),
        input_tokens=sum(r['input_tokens'] for r in selected),
        recorded_output_tokens=sum(r['output_tokens'] for r in selected),
        reusable_input_prefix_tokens=sum(r['reusable_prefix_tokens'] for r in selected))


def immutable(path, payload):
    if path.exists():
        if path.read_text() != payload:
            raise ValueError('Immutable artifact differs: '+str(path))
    else:
        path.write_text(payload)


def build(model, sessions):
    chosen, alone = select(sessions, model)
    name = 'agentx-eval-'+model+'-sessions20'
    source = 'bench/corpora/agentx-eval-'+model+'.jsonl'
    source_rows = {r['case_id']: r for r in rows(BENCH/source.removeprefix('bench/'))
                   if r['prefix_group'] in chosen}
    sampled = []
    for group in chosen:
        previous = None
        for metadata in sessions[group]:
            row = source_rows[metadata['case_id']]
            assert row['model_id'] == MODELS[model]
            for field in ('input_tokens', 'output_tokens', 'shape', 'prefix_group', 'tool_s'):
                assert row.get(field) == metadata.get(field)
            row = dict(row)
            row['sessions20_original'] = {k: row.get(k) for k in ('client','after','arrival_ns')}
            row.update(client=group, arrival_ns=0, after=[previous] if previous else [])
            previous = row['case_id']
            sampled.append(row)
    all_names = list(sessions)
    population, selected = coverage(all_names, sessions), coverage(chosen, sessions)
    fractions = {k: selected[k]/population[k] if population[k] else None
                 for k in ('sessions','requests','recorded_output_tokens')}
    grouped = defaultdict(list)
    for k in all_names:
        grouped[stratum(sessions[k])].append(k)
    strata = {key: dict(population=coverage(names,sessions),
        selected=coverage([k for k in chosen if k in names],sessions),
        selected_sessions=[k for k in chosen if k in names],
        too_long_for_target_sessions=[k for k in names if alone[k]>TARGET_S])
        for key,names in sorted(grouped.items())}
    manifest = dict(corpus=name, builder='eval/traces/sessions20.py',source=source,seed=SEED,
        population=population,selected=selected,coverage_fractions=fractions,
        selected_sessions=chosen,session_size_strata=strata,
        sampling='seeded within-stratum shuffles interleaved across joint turns/total-token strata; greedy packing for every candidate start, choose most strata then turn-count variation then proximity to 900s; size-biased bounded sample, not population performance inference',
        output_policy='every original recorded output_tokens and input text retained; no output cap/truncation/filter',
        replay='one closed client per session, recording row order, next turn after previous answer plus original tool_s (missing ->0), all first arrivals0; original dependencies/arrivals retained as provenance',
        simultaneous_closed_clients=len(chosen),
        model_engine='ModelOS' if model=='27b' else 'Strata',
        sizing=dict(target_workload_s=TARGET_S,whole_run_cap_s=1200,boot_headroom_s=300,
            boot_observation_s=8.81 if model=='27b' else 180.562,
            budget_boundary='900s midpoint workload target leaves300s for boot; upper pace estimate may miss1200s, which is recorded rather than reducing sample',
            expected_workload_s={p:duration(chosen,sessions,model,p) for p in ('low','mid','high')},
            method='single GPU FCFS per-turn service + recorded tool gaps, tools overlap other sessions; no free compute overlap; prefills discounted only by actual longest token prefix against earlier session inputs',
            ttft_points=([[27648,12.1],[48064,22.7]] if model=='27b' else [[448,1.7],[156224,34.7]]),
            output_token_ms=([14,17] if model=='27b' else [5,9.1]),
            extrapolation='linear TTFT through measured points, nonnegative floor; outside measured context range is unverified extrapolation, not a receipt',
            cache='optimistic full per-session retained input-prefix cache; no cross-session reuse assumed; actual eviction, queueing and engine batching may change runtime'),
        too_long_for_target_workload=[dict(session=k,stratum=stratum(sessions[k]),estimated_s=alone[k],
             turns=len(sessions[k]),recorded_output_tokens=sum(r['output_tokens'] for r in sessions[k]))
             for k in all_names if alone[k]>TARGET_S],
        too_long_to_fit_even_fastest=[dict(session=k,estimated_workload_s=duration([k],sessions,model,'low'),
            minimum_with_observed_boot_s=duration([k],sessions,model,'low')+(8.81 if model=='27b' else 180.562))
            for k in all_names if duration([k],sessions,model,'low')+(8.81 if model=='27b' else 180.562)>1200],
        sessions=[dict(session=k,stratum=stratum(sessions[k]),selected=k in chosen,
             estimated_s=alone[k],**coverage([k],sessions),
             max_input_tokens=max(r['input_tokens'] for r in sessions[k]),
             turns=[dict(case_id=r['case_id'],input_tokens=r['input_tokens'],
                 recorded_output_tokens=r['output_tokens'],tokenized_input_tokens=r['tokenized_input_tokens'],
                 reusable_prefix_tokens=r['reusable_prefix_tokens'],tool_s=r.get('tool_s') or 0)
                 for r in sessions[k]]) for k in all_names])
    ASSETS.mkdir(exist_ok=True,parents=True)
    for suffix,payload in [('.jsonl',''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in sampled)),
                           ('.manifest.json',json.dumps(manifest,indent=1)+'\n')]:
        target=ASSETS/(name+suffix)
        immutable(target,payload)
        link=BENCH/'corpora'/(name+suffix)
        if link.is_symlink():
            assert link.resolve()==target
        else:
            link.symlink_to(target)
    print(model,selected,chosen,manifest['sizing']['expected_workload_s'],flush=True)
    return 'bench/corpora/'+name+'.jsonl',manifest


def scenes(corpora):
    names=['agentx-27b-modelos','agentx-27b-sglang-mtp','agentx-27b-sglang-mtp-hicache',
           'agentx-27b-vllm-mtp','agentx-flash-modelos','agentx-flash-strata','agentx-flash-llamacpp']
    entries=[]
    for base in names:
        original=next((BENCH/'experiments').glob('*/'+base+'-sample20.json'))
        scene=json.loads(original.read_text())
        model='flash' if 'flash' in base else '27b'
        corpus,manifest=corpora[model]
        old=scene['corpus']
        def replace(value):
            if isinstance(value,str):return value.replace(old,corpus).replace(old.replace('.jsonl','.manifest.json'),corpus.replace('.jsonl','.manifest.json'))
            if isinstance(value,list):return [replace(v) for v in value]
            if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
            return value
        scene=replace(scene)
        note=('Quote483 whole recorded sessions, every input and recorded output length unchanged; '
              'one sequential closed client per session with recorded tool delays; parallel sessions. '
              'Same model sample across engines. Per-request timeout1200s is not an output cap; '
              'coordinator must cap whole run1200s including boot and teardown. Incomplete requests '
              'and sessions are misses; never shrink sample for slower engines. TTFT and TPOT are '
              'per request; per-session completion time and jobs/hour require all planned turns. '
              'Coalesced SSE TPOT is response-span/token-count, not proven per-token ITL.')
        scene.update(boundary=note,measurement_policy=note,request_timeout_ms=1200000,
            whole_run_timeout_s=1200,oracle_provenance=dict(engine=scene['engine'],diagnostic=True,
            boundary='Engine settings inherited from '+original.name+'; historical old-sample receipts do not measure this sample.'),
            session_sample_manifest=corpus.replace('.jsonl','.manifest.json'),
            result_metrics=dict(requests='values.session_replay.request_timings: case_id, session, ttft_ms, tpot_ms, complete',
                sessions='values.session_replay.jobs.sessions: planned_turns, complete_turns, completion_time_s, miss',
                throughput='values.session_replay.jobs.jobs_per_hour_per_gpu; all planned sessions denominator on interruption'))
        name=base+'-sessions20'
        path=original.with_name(name+'.json')
        immutable(path,json.dumps(scene,indent=1)+'\n')
        expected=manifest['sizing']['expected_workload_s']['mid']/60
        block=f'[experiment.{name}]'
        entry=dict(claim='RQ4: whole-session AgentX '+model,kind='perf',case=name,
            runtime=f'~{expected:.1f} min workload on best measured engine + boot; whole-run cap20min on every engine',
            tolerance='per-request TTFT/TPOT; per-session completion time/jobs/hour; incomplete sessions are misses',
            backs='docs/osdi/experiments.md; operator quotes470/473/483',note=note)
        text=block+'\n'+''.join(k+' = '+json.dumps(v)+'\n' for k,v in entry.items())
        mp=BENCH/'manifest.toml'
        if block not in mp.read_text():
            with mp.open('a') as out:out.write('\n'+text)
        entries.append(dict(name=name,path=str(path.relative_to(ROOT)),expected_workload_minutes=expected))
    return entries


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',type=Path,default=Path('/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json'))
    p.add_argument('--analysis',type=Path,help='optional previously generated token-prefix analysis JSON')
    p.add_argument('--write-analysis',type=Path)
    args=p.parse_args()
    sessions=json.loads(args.analysis.read_text())['sessions'] if args.analysis else analyze(args.tokenizer)
    if args.write_analysis:args.write_analysis.write_text(json.dumps(dict(sessions=sessions))+'\n')
    entries=scenes({model:build(model,sessions) for model in MODELS})
    print(json.dumps(entries,indent=1),flush=True)
