#!/usr/bin/env python3
"""Check real request/counter/provenance invariants for the extension."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'docs/perf/results'
def load(p):return json.loads(p.read_text())
counts={'successful_guests':0,'failed_guests_retained':0,'prefill_rows':0,'prefill_requests':0,'flash_cohorts':0,'flash_requests':0,'quality_comparisons':0,'frozen_source_files':0}
for p in sorted(ROOT.glob('20*T*/manifest.json')):
    if p.parent.name<'20261102T030000Z':continue
    m=load(p);run=p.parent
    if not m.get('pass'):
        counts['failed_guests_retained']+=1;continue
    counts['successful_guests']+=1
    assert not m['gpu_stop'] and m['before']==m['after'],run
    assert m['after']['0000:02:00.0']['vendor']=='0x10de'
    if (run/'source').exists():
        for name,expected in m['script_sha256'].items():
            if Path(name).suffix not in ('.py','.sh'):continue
            file=run/'source'/name;assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,(run,name)
            counts['frozen_source_files']+=1
    if m.get('suite')=='prefill' and (run/'metrics.json').exists():
        rows=load(run/'metrics.json')
        assert len(rows)==24
        records=[json.loads(line) for line in (Path(m['raw'])/'requests.jsonl').read_text().splitlines()]
        assert len(records)==len(rows) and [r['row'] for r in records]==list(range(len(rows)))
        for cell,r in zip(rows,records):
            assert cell['errors']==0 and cell['requests']==16
            assert abs(cell['prefill_prompt_tokens_per_second']-16*cell['prompt_tokens']/cell['elapsed_seconds'])<1e-6
            for x in r['requests']:
                assert not x['error'] and x['output_tokens']==cell['requested_output_tokens']
                assert x['usage']['prompt_tokens']==cell['prompt_tokens']
                assert abs(x['ttft_seconds']-(x['stream_event_times'][0]-x['sent']))<1e-9
                assert x['metric_contract']=='submission-ttft-half-open-arrivals-v2'
            counts['prefill_rows']+=1;counts['prefill_requests']+=len(r['requests'])
    if m.get('suite')=='path' and m.get('precision')=='nvfp4' and m.get('traffic_only'):
        rows=load(run/'metrics.json');assert len(rows)==6
        groups=[json.loads(line) for line in (Path(m['raw'])/'requests.jsonl').read_text().splitlines()]
        assert len(groups)==6
        for r,g in zip(rows,groups):
            assert r['prompt_tokens']==128 and r['requested_output_tokens']==32 and r['batch'] in (1,16)
            assert r['requests']==r['batch'] and r['errors']==0
            assert all(not x['error'] and x['output_tokens']==32 and x['usage']['prompt_tokens']==128 for x in g['requests'])
        counts['nvfp4_decode_rows']=len(rows);counts['nvfp4_decode_requests']=sum(r['requests'] for r in rows)
    if m.get('backend')=='resident':
        command=m['command'];assert command[command.index('-m')+1]=='32768'
        assert any('cache=none' in x and 'resident-' in x for x in command)
        boundary=load(run/'boundary.json');assert len(boundary['no_swap'].strip().splitlines())==1
        for path in run.glob('*-16-b*-*.json'):
            row=load(path);records=row['records'];assert len(records)==row['batch']
            assert all(len(x['tokens'])==16 and x['final']['timings']['cache_n']==0 for x in records)
            assert all(x['final']['timings']['prompt_n']==row['shape'][0] for x in records)
            assert all(x['done']>=x['sent'] and 0<x['ttft_seconds']<=x['done']-x['sent'] for x in records)
            assert abs(row['output_tokens_per_second']-16*row['batch']/row['elapsed_seconds'])<1e-9
            assert abs(row['prompt_tokens_per_second']-row['shape'][0]*row['batch']/row['elapsed_seconds'])<1e-9
            assert row['before']['disk_stat'][6]==row['after']['disk_stat'][6]
            counts['resident_cohorts']=counts.get('resident_cohorts',0)+1
        continue
    if m.get('suite')=='flash':
        command=m['command'];assert command[command.index('-m')+1]=='30000'
        assert any('cache=none' in x and 'flashnext.raw' in x for x in command)
        boundary=load(run/'boundary.json');assert len(boundary['no_swap'].strip().splitlines())==1
        for r in load(run/'metrics.json'):
            assert len(r['requests'])==r['batch']
            assert all(not x['error'] and x['usage']['completion_tokens']==16 for x in r['requests'])
            assert r['output_tokens']==16*r['batch']
            assert abs(r['tokens_per_second']-r['output_tokens']/r['measurement_elapsed_seconds'])<1e-10
            assert r['memory_peak']['rss_bytes']<=30000*1024**2
            assert r['counters_delta']['guest_block_read_bytes']>=0
            assert r['after']['disk_stat'][6]==r['before']['disk_stat'][6],'Read-only model disk received writes'
            counts['flash_cohorts']+=1;counts['flash_requests']+=len(r['requests'])
for r in load(ROOT/'nvfp4-quality.json'):
    assert r['sequences']==12 and r['token_positions']==384
    assert r['equal_sequences']==sum(x['equal_sequence'] for x in r['case_results'])
    assert r['equal_token_positions']==sum(x['matched_positions'] for x in r['case_results'])
    counts['quality_comparisons']+=1
receipt={'machine':'g485 / modelos-vfio / RTX 5090 VFIO','date_utc':__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ',__import__('time').gmtime()),
    'counts':counts,'status':'passed','scope':'Actual completed runs, frozen harness hashes, healthy GPU teardown, TTFT identity, output/throughput arithmetic, private direct-I/O disk, guest memory cap and read-only block path. Does not qualify missing CUDA events or establish model quality.'}
(ROOT/'extended-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
