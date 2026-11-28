#!/usr/bin/env python3
"""Prepare quote 473's <=20-minute scene subsets; never launch a guest.

AgentX is sampled uniformly without replacement inside five input-length strata
from requests with <=128 recorded output tokens. This conditional population
keeps complete original prompts AND outputs, including 128K+ contexts, within a
short run; it is not an estimate of full-session or full-output-distribution
performance. The same selected case IDs serve each engine and model. Every
sampled request is independent; no recorded dependencies or tool delays remain.
Old scenes and corpora are immutable. Run from the single project checkout:

    python3 /workspaces/.agent-state/lanes/ws/eval20/patch-generator.py
python3 eval/traces/sample20.py --group agentx|cold|rq1|all

The coordinator caps the whole scheduled run, boot and teardown included, at
1200 seconds. Per-request/readiness timeouts below are not that whole-run cap.
"""
import argparse
import copy
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'eval/bench'
ASSETS = Path('/workspaces/modelos/assets/sample20')
SEED = 473
STRATA = (0, 8192, 32768, 65536, 131072, 262145)
LARGE = ('qwen3.8-27b-nvfp4', 'qwen3.8-flash-next-iq3_s')


def read(path):
    return [json.loads(line) for line in path.read_text().split('\n') if line.strip()]


def sample(rows):
    rng = random.Random(SEED)
    chosen = []
    for lo, hi in zip(STRATA, STRATA[1:]):
        candidates = sorted((r for r in rows if lo <= r['input_tokens'] < hi
                             and r['output_tokens'] <= 128), key=lambda r: r['case_id'])
        if not candidates:
            raise ValueError(f'Empty context stratum {lo}:{hi}')
        chosen.append(rng.choice(candidates))
    return chosen


def independent(row, index):
    return dict(row, arrival_ns=0, after=[], tool_s=0.0, prefix_group='',
                client='sample20-' + row['model_id'],
                sample20_original=dict(arrival_ns=row.get('arrival_ns'),
                    after=row.get('after'), tool_s=row.get('tool_s'),
                    prefix_group=row.get('prefix_group'), client=row.get('client')))


def corpus(name, rows, source, **details):
    ASSETS.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'))+'\n' for r in rows)
    manifest = dict(corpus=name, source=source, seed=SEED, requests=len(rows),
        context_strata=list(STRATA), recorded_output_tokens_max=128,
        sampling='one seeded uniform request per context stratum among recorded output <=128; no truncation',
        independent=True, builder='eval/traces/sample20.py', **details)
    for suffix, text in [('.jsonl', payload), ('.manifest.json', json.dumps(manifest, indent=1)+'\n')]:
        target = ASSETS / (name+suffix)
        if target.exists():
            if target.read_text() != text:
                raise ValueError(f'Immutable corpus already differs: {target}')
        else:
            with target.open('x') as out:
                out.write(text)
        link = BENCH / 'corpora' / (name+suffix)
        if not link.is_symlink():
            link.symlink_to(target)
        elif link.resolve() != target:
            raise ValueError(f'Existing corpus link differs: {link}')
    return f'bench/corpora/{name}.jsonl'


def original(name):
    paths = list((BENCH/'experiments').glob('*/'+name+'.json'))
    if len(paths) != 1:
        raise ValueError(name)
    return paths[0], json.loads(paths[0].read_text())


def add(name, scene, folder, minutes, claim, note):
    path = BENCH/'experiments'/folder/(name+'.json')
    path.parent.mkdir(exist_ok=True)
    scene.setdefault('oracle_provenance', dict(engine=scene.get('engine'), diagnostic=True, boundary=note))
    scene['ready_timeout_s'] = 300
    scene['request_timeout_ms'] = 180000
    path.write_text(json.dumps(scene, indent=1)+'\n')
    manifest = BENCH/'manifest.toml'
    block = f'[experiment.{name}]'
    if block not in manifest.read_text():
        with manifest.open('a') as out:
            out.write('\n'+block+'\n')
            for key, value in dict(claim=claim, kind='perf', case=name,
                runtime=f'~{minutes} min including boot; coordinator whole-run cap 20 min',
                tolerance='report completion counts and per-request timings; no full-session inference',
                backs='docs/osdi/experiments.md; operator quotes 470 and 473', note=note).items():
                out.write(key+' = '+json.dumps(value, ensure_ascii=False)+'\n')
    print(f'{name} | expected {minutes} min', flush=True)


def replay(scene, path):
    old = scene['corpus']
    scene['corpus'] = path
    if 'replay' in scene:
        scene['replay'] = path
    for artifact in scene.get('artifacts', []):
        if artifact['path'] == old:
            artifact.update(path=path, immutable=True)
    scene.setdefault('artifacts', []).append(dict(path=path.replace('.jsonl', '.manifest.json'), immutable=True))
    settings = scene.get('scene', scene)
    settings.update(closed_clients=True, think_s=0, replay_time_scale=1.0)
    scene['boundary'] = ('Quote 473: conditional AgentX request sample, seed473, five context strata, '
        'recorded outputs <=128, original input and output lengths unchanged; independent serial '
        'requests per model, no session dependencies, no tool gaps. Not full-session/job-level results. '
        'Queue must cap entire run including boot and teardown at1200s; timeout is incomplete, not success.')
    scene.pop('traffic', None)
    if scene.get('engine') != 'modelos':
        engine = scene['engine']
        script = scene['server_script']
        model = LARGE[1] if engine in ('strata','llamacpp') else LARGE[0]
        checkpoint = ('/local-nvme/assets/offload-original-worker-r2' if engine == 'strata'
            else '{data:llamacpp}' if engine == 'llamacpp' else '{data:qwen38-27b-nvfp4}')
        if engine in ('strata','llamacpp'):
            script = f'bench/scripts/{engine}-flash-agentx-sample20.sh'
            scene['server_script'] = script
            scene['artifacts'].append(dict(path=script, immutable=True))
        scene.setdefault('artifacts', []).append(dict(path=checkpoint, immutable=True))
        scene.pop('replay', None)
        scene['lifecycle'] = dict(engine=engine, together=True, recorded_replay=True,
            corpus=path, closed_clients=True, think_s=0, replay_time_scale=1,
            models=[dict(engine=engine, name=scene.get('served_model','perf'),
                model_id=model, served_model=scene.get('served_model','perf'),
                path=checkpoint, corpus=path, port=scene.get('port',8000),
                api='chat' if engine in ('strata','llamacpp') else 'completions',
                argv=['bash', script], env=dict(MODELOS_SCENE_JOB='{job}'),
                headers=scene.get('headers',{}))])



def agentx():
    base = read(BENCH/'corpora/agentx-eval-27b.jsonl')
    selected = sample(base)
    print('sampled shapes:', [(r['case_id'], r['input_tokens'], r['output_tokens']) for r in selected])
    corpora = {}
    for tag, model in [('27b', LARGE[0]), ('flash', LARGE[1])]:
        rows = [independent(dict(r, model_id=model), i) for i, r in enumerate(selected)]
        corpora[tag] = corpus('agentx-eval-'+tag+'-sample20', rows,
            'bench/corpora/agentx-eval-'+tag+'.jsonl', cases=[r['case_id'] for r in selected])
    # Reuse the existing compiled lifecycle recorded client, including chat
    # routes and closed-client pacing. The older arrivals adapter acquires
    # untimed references and does not forward those chat/pacing interfaces.
    for engine in ['strata', 'llamacpp']:
        source = BENCH/'scripts'/f'{engine}-flash-agentx.sh'
        target = BENCH/'scripts'/f'{engine}-flash-agentx-sample20.sh'
        wrapper = source.read_text().replace('/workspaces/modelos/assets/offload-original-worker-r2',
            '/local-nvme/assets/offload-original-worker-r2')
        wrapper = wrapper.replace('JOB_DIR=$(cd -- "$(dirname -- "$0")" && pwd)',
            'JOB_DIR=${MODELOS_SCENE_JOB:-$(cd -- "$(dirname -- "$0")" && pwd)}')
        target.write_text(wrapper)
    names = ['agentx-27b-modelos', 'agentx-flash-modelos', 'agentx-27b-sglang-mtp',
        'agentx-27b-vllm-mtp', 'agentx-27b-sglang-mtp-hicache', 'agentx-flash-strata', 'agentx-flash-llamacpp']
    for name in names:
        path, scene = original(name)
        replay(scene, corpora['flash' if 'flash' in name else '27b'])
        # The originals carry a historical8192 oracle note, but their deployed
        # wrappers already select262144; retain those unchanged launchers.
        scene.pop('oracle_provenance', None)
        add(name+'-sample20', scene, path.parent.name, 18,
            'RQ4: independent AgentX context-stratified sample', 'Same five complete requests for every engine; seeded conditional output<=128 sample; no full-session estimate.')
    name = 'agent-27b-flash-modelos'
    path, scene = original(name)
    rows = [independent(dict(r, model_id=model, case_id=r['case_id']+'-'+tag), i)
        for tag, model in [('27b', LARGE[0]), ('flash', LARGE[1])] for i, r in enumerate(selected)]
    combined = corpus('agentx-eval-27b-flash-sample20', rows,
        'bench/corpora/agentx-eval-27b.jsonl + corresponding Flash model_id', cases=[r['case_id'] for r in selected])
    replay(scene, combined)
    add(name+'-sample20', scene, path.parent.name, 18,
        'RQ1: 27B and offloaded Flash on one GPU', 'Five complete independent requests per model; same stratified sample as the single-model controls.')


def cold():
    for engine, samples, minutes in [('modelos', 5, 2), ('sglang', 2, 16), ('vllm', 2, 18)]:
        name = 'cold-start-27b-'+engine
        path, scene = original(name)
        scene['cold_start']['samples'] = samples
        scene.pop('oracle_provenance', None)
        scene['boundary'] = (f'Quote473: {samples} fresh guests, original128/1 request and cold-page protocol; '
            'QEMU start to first token. Coordinator caps whole run including teardown at1200s; '
            'partial samples retain their raw receipts and are not a completed run.')
        add(name+'-sample20', scene, path.parent.name, minutes,
            'RQ2: 27B cold start', f'{samples} fresh guests; original128/1 cold boundary, no shortened prompt.')


def rq1():
    # Sample actual AgentX requests already carried by the original RQ1-large
    # points. Each retains its original paired identity on27B andFlash.
    source = read(BENCH/'corpora/rq1-large-count-2.jsonl')
    chosen = sample([r for r in source if r['model_id'] == LARGE[0]])
    large = []
    for model in LARGE:
        peers = [r for r in source if r['model_id'] == model]
        for i, row in enumerate(chosen):
            root = row['case_id'].removesuffix('-27b')
            peer = next(r for r in peers if r['case_id'].removesuffix('-27b').removesuffix('-flash') == root)
            large.append(independent(peer, i))
    for count in (2, 4, 6, 8):
        name = f'rq1-large-count-{count}-modelos'
        path, scene = original(name)
        old = scene['corpus']
        rows = read(ROOT/'eval'/old)
        small = [r for r in rows if r['model_id'] not in LARGE and int(r['arrival_ns']) < 180_000_000_000]
        merged = sorted(small+large, key=lambda r:(int(r['arrival_ns']),r['case_id']))
        new = corpus(f'rq1-large-count-{count}-sample20', merged, old,
            small_window_s=180, small_rate_rps=0.5, large_requests=len(large),
            cases=[r['case_id'] for r in chosen])
        replay(scene, new)
        scene['boundary'] += ' Small models keep their original arrivals/rate/SLO over the first180s; no new arrivals afterwards.'
        # Preserve model routes, boot inputs, offload and existing SLO unchanged.
        for artifact in scene['artifacts']:
            if artifact['path'] == old.replace('.jsonl','.manifest.json'):
                artifact['path'] = new.replace('.jsonl','.manifest.json')
        add(name+'-sample20', scene, path.parent.name, 18,
            'RQ1: large-model mixes, bounded request sample', 'Two large models, five independent AgentX requests each; small-model original180s window/rate/SLO; cap includes boot.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['agentx','cold','rq1','all'], default='all')
    args = parser.parse_args()
    for name, action in [('agentx', agentx), ('cold', cold), ('rq1', rq1)]:
        if args.group in (name, 'all'):
            action()
