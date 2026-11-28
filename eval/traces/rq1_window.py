#!/usr/bin/env python3
"""Prepare matched first-300-second RQ1 corpora and scene twins; no GPU/build.

Existing vendor points and their ModelOS counterpart use the SAME immutable
request subset, original arrival timestamps, text, output lengths, model IDs,
rate, routing and per-model scaled SLO. No timestamp compression or resampling.
Old600s corpora/scenes stay intact. Bounds:750s HTTP readiness +300s arrivals
+120s request drain +30s boot/teardown =1200s; coordinator whole-run cap remains
required. Failure to initialize inside this budget is a censored startup result,
never zero SLO or evidence that a model count cannot fit.

Measured per-model start intervals come only from real transitions.jsonl.
Their sum excludes park fences and other initialization, so it is not total
startup. Missing/censored startup observations are explicitly unavailable.
"""
import argparse
import copy
import json
from pathlib import Path
import tomllib

ROOT=Path(__file__).resolve().parents[2]
BENCH=ROOT/'eval/bench'
SCENES=BENCH/'experiments/rq1'
ASSETS=Path('/workspaces/modelos/assets/rq1/window300')
SUFFIXES=('resident-timeslice','sllm-native','kvcached','sleep1','sleep2','mps')
WINDOW=300


def load_rows(path):
    return [json.loads(line) for line in path.read_text().split('\n') if line.strip()]


def workload(row):
    return {key:value for key,value in row.items() if key not in ('references',)}


def replace(value,mapping):
    if isinstance(value,str):return mapping.get(value,value)
    if isinstance(value,list):return [replace(v,mapping) for v in value]
    if isinstance(value,dict):return {k:replace(v,mapping) for k,v in value.items()}
    return value


def observed_starts(original_name):
    jobs=sorted(Path('/workspaces/modelos/jobs').glob('bench-'+original_name+'-*'),
                key=lambda p:p.stat().st_mtime,reverse=True)
    for job in jobs:
        journal=job/'lifecycle/transitions.jsonl'
        if not journal.exists():continue
        starts=[]
        for row in load_rows(journal):
            if row.get('operation')=='start':
                starts.append(dict(model_id=row['model_id'],start_ns=row['start_ns'],end_ns=row['end_ns'],
                    seconds=(row['end_ns']-row['start_ns'])/1e9))
        if starts:
            total=sum(r['seconds'] for r in starts)
            return dict(job=str(job),journal=str(journal),models=starts,
                recorded_model_start_sum_s=total,recorded_start_sum_exceeds_15min=total>900,
                lifecycle_ready_recorded=(job/'lifecycle/ready.json').exists(),
                boundary='Measured completed per-model start intervals; excludes park fences, guest boot and other initialization. Missing final park/ready is not complete startup.')
    return dict(models=[],recorded_model_start_sum_s=None,recorded_start_sum_exceeds_15min=None,
        boundary='No completed per-model start journal for this exact original point; no extrapolation from other engines/counts.')


def immutable_file(path,payload):
    if path.exists():
        if path.read_text()!=payload:raise ValueError('Immutable corpus differs: '+str(path))
    else:
        with path.open('x') as out:out.write(payload)


def prepare():
    ASSETS.mkdir(parents=True,exist_ok=True)
    original_manifest=tomllib.loads((BENCH/'manifest.toml').read_text())['experiment']
    vendors=[]
    for path in sorted(SCENES.glob('*.json')):
        for suffix in SUFFIXES:
            if path.stem.endswith('-'+suffix):
                vendors.append((path,path.stem[:-(len(suffix)+1)],suffix));break
    points=sorted({point for _,point,_ in vendors})
    paths=[];summary=[];payloads={};modelos_slo={}
    for point in points:
        source=SCENES/(point+'-modelos.json')
        scene=json.loads(source.read_text());old=scene['corpus']
        rows=load_rows(ROOT/'eval'/old)
        subset=[r for r in rows if 0<=int(r['arrival_ns'])<WINDOW*1_000_000_000]
        if not subset:raise ValueError('Empty window: '+point)
        name=point+'-window300'
        for suffix,payload in [('.jsonl',''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in subset)),
            ('.manifest.json',json.dumps(dict(corpus=name,source=old,window_s=WINDOW,source_window_s=600,
                selection='retain original rows with 0<=arrival_ns<300000000000; original order/timestamps, no compression',
                source_requests=len(rows),requests=len(subset),
                requests_per_model={model:sum(r['model_id']==model for r in subset) for model in sorted({r['model_id'] for r in subset})},
                builder='eval/traces/rq1_window.py'),indent=1)+'\n')]:
            target=ASSETS/(name+suffix);immutable_file(target,payload)
            link=BENCH/'corpora'/(name+suffix)
            if not link.is_symlink():link.symlink_to(target)
            elif link.resolve()!=target:raise ValueError('Existing corpus link differs')
            paths.append(str(link.relative_to(ROOT)))
        new='bench/corpora/'+name+'.jsonl'
        payloads[point]=(old,new,subset)
        modelos_slo[point]=scene['scene']['slo']
        twin=point+'-modelos-window300'
        scene=replace(scene,{old:new,old.replace('.jsonl','.manifest.json'):new.replace('.jsonl','.manifest.json')})
        scene['ready_timeout_s']=750
        scene['boundary']=(f'Matched RQ1 {WINDOW}s window, source {source.name}. Same original requests/arrivals/rate/modelIDs/Images/SLO; '
            'only first300s arrival prefix, not a compressed600s trace. Readiness750s +arrival300s +drain120s +boot/teardown30s '
            '=1200s. Whole-run queue cap required; unfinished startup/traffic is censored, not zero attainment. '
            'Compare only vendor twins carrying window300, never old600s ModelOS numbers.')
        target=SCENES/(twin+'.json');target.write_text(json.dumps(scene,indent=1)+'\n');paths.append(str(target.relative_to(ROOT)))
        summary.append(dict(scene=twin,source=source.stem,kind='modelos',point=point,requests=len(subset),
            expected_minutes=20,corpus=new,source_arrival_window_s=600,arrival_window_s=300))
    for source,point,engine in vendors:
        scene=json.loads(source.read_text());old,new,subset=payloads[point]
        own_rows=load_rows(ROOT/'eval'/scene['corpus'])
        own_subset=[r for r in own_rows if 0<=int(r['arrival_ns'])<WINDOW*1_000_000_000]
        if [workload(r) for r in own_subset]!=[workload(r) for r in subset]:
            raise ValueError('Vendor/ModelOS source workload mismatch: '+source.stem)
        slo=scene.get('slo',scene.get('lifecycle',{}).get('slo'))
        if slo!=modelos_slo[point]:raise ValueError('Vendor/ModelOS SLO mismatch: '+source.stem)
        mapping={scene['corpus']:new,scene['corpus'].replace('.jsonl','.manifest.json'):new.replace('.jsonl','.manifest.json')}
        scene=replace(scene,mapping)
        scene['ready_timeout_s']=750
        name=source.stem+'-window300';twin=point+'-modelos-window300'
        observation=observed_starts(source.stem)
        startup_note=(' Recorded starts: '+', '.join(f"{r['model_id']}={r['seconds']:.3f}s" for r in observation['models'])+
            f"; sum={observation['recorded_model_start_sum_s']:.3f}s; lifecycle_ready_recorded={observation['lifecycle_ready_recorded']}. "
            if observation['models'] else ' No measured per-model startup journal available for this exact point. ')
        if observation.get('recorded_start_sum_exceeds_15min'):
            startup_note+='Measured model-start sum alone exceeds15min: retained startup-cost result; no completed300s SLO/capacity claim.'
        scene['boundary']=(f'RQ1 first{WINDOW}s arrival window; comparison ModelOS twin={twin}. Same immutable corpus, original timestamps/text/outputlengths/modelIDs/rate/scaledSLO; '
            'unchanged vendor engine/process/sleep/MPS/storage policy and memory shares. No time dilation/resampling. '
            'Readiness750s +arrival300s +drain120s +boot/teardown30s=1200s; queuehardcap required. '
            'A readiness refusal is budget-censored startup, not zero SLO/model-count infeasibility.'+startup_note+
            ' Start intervals exclude parks and other setup; the300s replay alone cannot fix a park that never completes.')
        provenance=scene.setdefault('oracle_provenance',{})
        provenance.update(original_point='bench/experiments/rq1/'+twin+'.json',
            source_scene=str(source.relative_to(ROOT)),comparison_scene=twin,window_s=WINDOW,
            startup_observation=observation)
        target=SCENES/(name+'.json');target.write_text(json.dumps(scene,indent=1)+'\n');paths.append(str(target.relative_to(ROOT)))
        summary.append(dict(scene=name,source=source.stem,kind=engine,point=point,requests=len(subset),
            expected_minutes=20,corpus=new,comparison_scene=twin,startup_observation=observation,arrival_window_s=300))
    additions=[]
    for row in summary:
        if row['scene'] in original_manifest:continue
        entry=dict(claim='RQ1 matched300s windows including startup',kind='perf',case=row['scene'],
            runtime='expected20min including boot; hardcap20min (750s readiness+300s arrivals+120s drain+30s boundary)',
            tolerance='completion counts and per-model scaled SLO; incomplete setup is censored, not zero attainment',
            backs='docs/osdi/experiments.md RQ1; operator quote473',
            baseline=row.get('comparison_scene','same-point vendor window300 scenes'),
            note=f"First300s of {row['source']}, {row['requests']} unchanged requests; same original arrivals/SLO. Source600s scenes remain historical, not matched controls.")
        if row.get('startup_observation',{}).get('models'):
            entry['note']+=' Measured completed starts: '+', '.join(f"{r['model_id']}={r['seconds']:.3f}s" for r in row['startup_observation']['models'])+'; excludes park fences/other setup.'
        additions.append('\n[experiment.'+row['scene']+']\n'+''.join(k+' = '+json.dumps(v)+'\n' for k,v in entry.items()))
    with (BENCH/'manifest.toml').open('a') as out:out.write(''.join(additions))
    paths.append('eval/bench/manifest.toml')
    return dict(window_s=WINDOW,vendor_scenes=len(vendors),modelos_twins=len(points),paths=paths,scenes=summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args();result=prepare();args.receipt.write_text(json.dumps(result,indent=1)+'\n')
    print('prepared',result['vendor_scenes'],'vendor scenes and',result['modelos_twins'],'ModelOS twins')
