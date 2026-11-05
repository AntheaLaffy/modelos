#!/usr/bin/env python3
"""Recheck retained TCP outputs and expose overlapping six-layer counters."""
import argparse,hashlib,json,re,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[3];D=R/'docs/gpu-serve'
p=argparse.ArgumentParser();p.add_argument('name');a=p.parse_args();stem=D/('l1-throughput-tcp-'+a.name)
def load(s):return json.loads(Path(str(stem)+s).read_text())
client=load('-acceptance.json');receipt=load('-result.json');log=Path(str(stem)+'.log').read_text()
assert client['pass'] and receipt['pass'] and receipt['tcp_pass']
assert not receipt['needs_host_reboot'] and receipt['build_metadata']['static_user_audit_pass']
assert all(v['vendor']=='0x10de' for k,v in receipt['after'].items() if k.startswith('0000:02:00.'))
assert 'SERVE_USER_ENTRY compiled_out=1 no_initramfs=1' in log
assert 'L1_RM_CONTEXT cpl=0 mm=none' in log and 'no_libcuda=1' in log
assert not re.search(r'Xid.*?:|Kernel panic',log)
gold=json.loads((R/'docs/minimal-serve/reference.json').read_text())['cases']
refs=json.loads((D/'l1-throughput-reference.json').read_text())['cases']
assert len(client['golden'])==len(client['concurrency_cancel'])==len(gold)==5
assert len(client['rows']) in (4,12)
repeats=3 if len(client['rows'])==12 else 1
assert [(r['shape'],r['batch'],r['repeat']) for r in client['rows']]==[(shape,batch,rep) for shape,batch in [([128,128],1),([64,1],1),([1024,16],1),([128,128],4)] for rep in range(repeats)]
for c,g in zip(client['golden'],gold):assert c['output_ids']==g['output_ids']
for i,c in enumerate(client['concurrency_cancel']):
 assert c['output_ids']==gold[i]['output_ids'][:len(c['output_ids'])]
 assert c['reason']==(i==4)
 assert (4<=len(c['output_ids'])<64) if i==4 else len(c['output_ids'])==64
for key in ['after_cancel','after_100','final']+(['after_persistent'] if 'after_persistent' in client else []):
 v=client[key];assert v['active']==v['live']==v['arena_bytes']==v['userspace_tasks']==0 and v['admitted']==v['released']
accounts={}
for line in re.findall(r'L1_TCP_ACCOUNT ([^\n]+)',log):
 v={k:int(x) for k,x in re.findall(r'(\w+)=(\d+)',line)};assert v['id'] not in accounts;assert v['canaries']==32;accounts[v['id']]=v
components={}
for line in re.findall(r'L1_TCP_COMPONENTS ([^\n]+)',log):
 v={k:int(x) for k,x in re.findall(r'(\w+)=(\d+)',line)};ident=v['id'];assert ident not in components;assert v['timing_valid_steps']==accounts[ident]['steps'];assert v['gpu_math_ns']+v['gpu_layout_ns']+v['gpu_gap_ns']==accounts[ident]['gpu_ns'];assert v['layout_transitions']<=1
 if accounts[ident]['output']>1:assert v['layout_transitions']==1
 components[ident]=v;accounts[ident].update({k:x for k,x in v.items() if k!='id'})
if components:assert len(components)==len(accounts)
assert len(accounts)==client['final']['admitted']
assert len([v for k,v in accounts.items() if 100200<=k<100300 and v['output']==1])==100
extra=client.get('persistent_cancel_reuse',[])
if extra:
 assert len(extra)==2
 connects=client['gateway_connect_records'];assert len([v for v in connects if v['phase']=='startup'])==4
 assert len([v for v in connects if v['phase']=='acquire'])==sum(len(r['requests']) for r in client['rows'])
 assert not [v for v in connects if v['phase']=='replacement']
for i,c in enumerate(extra):
 assert c['output_ids']==gold[i]['output_ids'][:len(c['output_ids'])] and c['reason']==(i==0)
 assert (4<=len(c['output_ids'])<64) if i==0 else len(c['output_ids'])==64
rows=[];rid=1;tokens=sum(len(c['output_ids']) for c in client['golden']+client['concurrency_cancel']+extra)+100
for row in client['rows']:
 shape=row['shape'];cases=[c for c in refs if c['shape']==shape];counts=len(row['requests']);assert counts in (row['batch'],16)
 for run,ref in zip(row['requests'],cases):
  assert run['output_ids']==ref['output_ids'] and not run['error']
  assert run['exact_single_token_events'];tokens+=len(run['output_ids'])
  assert run['slo_pass']==(run['ttft_seconds']<=1 and all(t<=.05 for t in run['itl_seconds']))
 eligible=sum(r['output_tokens'] for r in row['requests'] if r['slo_pass'])/row['measurement_elapsed_seconds']
 assert abs(row['slo_goodput_tokens_per_second']-eligible)<1e-6
 selected=[accounts[i] for i in range(rid,rid+counts)];rid+=counts
 assert all(v['input']==shape[0] and v['output']==shape[1] for v in selected)
 means={k:statistics.mean(v[k] for v in selected) for k in selected[0] if k.endswith('_ns')}
 gpu_ms=sum(v['gpu_ns'] for v in selected)/1e6
 rows.append({'shape':shape,'batch':row['batch'],'repeat':row['repeat'],'requests':counts,'tokens_per_second':row['tokens_per_second'],'slo_goodput_tokens_per_second':row['slo_goodput_tokens_per_second'],'ttft_p50_ms':row['ttft_p50_seconds']*1000,'ttft_p99_ms':row['ttft_p99_seconds']*1000,'host_window_ms':row['measurement_elapsed_seconds']*1000,'gpu_work_ms_sum':gpu_ms,'request_mean_ms':{k[:-3]:v/1e6 for k,v in means.items()},'guest_page_fault_entries_max':max(v['guest_pf_entries'] for v in selected) if all('guest_pf_entries' in v for v in selected) else None,'gpu_frontend_valid_steps':sum(v.get('gpu_frontend_valid_steps',0) for v in selected),'steps':sum(v['steps'] for v in selected)})
copy=re.search(r'L1_MODEL_COPY ([^\n]+)',log)
upload=re.search(r'L1_GRAPH_QWEN_WEIGHTS [^\n]*upload_ns=(\d+)',log)
metadata=receipt['build_metadata']; result={'pass':True,'profile':a.name,'checked_output_tokens':tokens,'requests':client['final']['admitted'],'rows':rows,'final':client['final'],'static_user_audit_pass':True,'linux_commit':metadata['source_linux'],'linux_patch_sha256':metadata['linux_patch_sha256'],'linux_dirty':metadata['linux_dirty'],'image_sha256':metadata['files']['arch/x86/boot/bzImage'],'build_resource_trace_sha256':receipt.get('build_resource_trace_sha256'),'cold_copy_record':copy[1] if copy else None,'cold_upload_ms':int(upload[1])/1e6 if upload else None,'batch_histogram':re.findall(r'L1_GPU_BATCH_HIST [^\n]+',log),'accounting_limits':['GPU body includes device memory accesses, barriers and arithmetic; no independent DRAM stall attribution','prefill/decode CPU windows include submission and GPU-lock waits; do not add these overlapping fields','batched GPU work is divided among members and charged exactly once; GPU sum is work, not per-request latency','request-path residual includes gateway, transport, client drain and uninstrumented CPU bookkeeping; not TCP-only time','allocation/release windows include waiting for arena mutex; fault entries count all guest CPUs, not fault nanoseconds','warm weights and KV stay in VRAM; input metadata and result/control traffic still cross PCIe','cold weight upload is reported separately and is outside warm protocol throughput','no energy meter is read by this harness; tokens/J unknown']}
if 'L1_GPU_SCHEDULER fair_rounds=1 gpu_microbatch=0' in log:
 result['scheduling_round_histogram']=result.pop('batch_histogram');result['gpu_microbatch']=False
Path(str(stem)+'-checked.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'pass':True,'profile':a.name,'requests':result['requests'],'checked_tokens':tokens,'rows':[{k:r[k] for k in ['shape','batch','tokens_per_second','ttft_p50_ms']} for r in rows]},indent=2))
