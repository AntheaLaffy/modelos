"""Recheck every printed token and warm repeat; do not count failed suites."""
import argparse,hashlib,json,re,shutil,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('build');p.add_argument('--native',action='store_true');a=p.parse_args()
repo=Path(__file__).resolve().parents[2];public=repo/'docs/megakernel';base=Path('/workspaces/megakernel/batch');build=base/a.build
gold=json.loads((base/'reference.json').read_text())['cases']
log=public/(a.name+('.log'if a.native else '-boot.log'));manifest=public/(a.name+'-result.json')
t=log.read_text();m=json.loads(manifest.read_text());cfg=json.loads((build/'config.json').read_text());host=json.loads((build/'host-config.json').read_text())
host.setdefault('pool_pages',32768)
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
assert sha(build/'parallel.cubin')==cfg['cubin_sha256'] and sha(build/'parallel.cu')==cfg['source_sha256']
for filename,digest in host['source_sha256'].items():assert sha(build/filename)==digest,filename
if not a.native:assert any(cfg['cubin_sha256']in value for value in m['artifacts'])
assert m['before']==m['after'] and m['after']['0000:02:00.0']['vendor']=='0x10de' and not m['needs_host_reboot']
assert m['command'][m['command'].index('-m')+1]=='24576' and m['command'][m['command'].index('-smp')+1]=='4'
outputs=[]
for v in re.findall(r'DPS_BATCH_OUTPUT run=(\d+) repeat=(\d+) batch=(\d+) slot=(\d+) id=(\d+) case=(\d+) state=(\d+) count=(\d+) ids=([\d,]+)',t):
 run,repeat,batch,slot,request,case,state,count=map(int,v[:8]);ids=list(map(int,v[8].split(',')))
 assert len(ids)==count and state in (3,4)
 assert ids==gold[case]['output_ids'][:count] and (state==4 or count==len(gold[case]['output_ids']))
 outputs.append(dict(run=run,repeat=repeat,batch=batch,slot=slot,request=request,case=case,state=state,ids=ids))
timings=[]
for v in re.findall(r'DPS_BATCH_TIME run=(\d+) repeat=(\d+) batch=(\d+) case=(\d+) request_ns=(\d+) gpu_ns=(\d+) outputs=(\d+) pages_free=(\d+) policy=(\d+)',t):
 run,repeat,batch,case,cpu,gpu,n,free,policy=map(int,v)
 assert free==host['pool_pages'] and policy==host['policy']
 rows=[r for r in outputs if r['run']==run and r['batch']==batch and r['repeat']==repeat]
 assert len(rows)==batch and {r['slot']for r in rows}==set(range(batch))
 if case>=5:assert all(r['case']==case for r in rows)
 assert sum(len(r['ids'])for r in rows)==n
 timings.append(dict(run=run,repeat=repeat,batch=batch,case=case,request_ns=cpu,gpu_ns=gpu,outputs=n,rate=n*1e9/cpu,signed_host_residual_ns=cpu-gpu))
qualified=('DPS_BATCH_PASS policy='+str(host['policy'])+' max_batch='+str(host['max_batch'])+' shapes='+str(host['shapes']))in t
qualified &= m['parallel_pass'] if a.native else m['reference_pass']
cells=[]
if qualified:
 for batch in (1,4,16):
  if batch>host['max_batch']:continue
  for slot in range(batch):
   checks=[r for r in outputs if r['batch']==batch and r['slot']==slot and r['run']<100 and r['case']<5]
   assert sorted(r['case']for r in checks)==list(range(5))
  for case in range(5,5+host['shapes']):
   rows=[r for r in timings if r['batch']==batch and r['case']==case];assert sorted(r['repeat']for r in rows)==[0,1,2,3]
   measured=[r for r in rows if r['repeat']]
   cells.append(dict(batch=batch,shape=gold[case]['name'],median_output_tokens_per_second=statistics.median(r['rate']for r in measured),request_ns_median=statistics.median(r['request_ns']for r in measured),gpu_ns_median=statistics.median(r['gpu_ns']for r in measured),repeats=measured))
continuous=[dict(zip(('batch','cancelled_prefix','reclaimed_at_cancel','reused_pages','final_free'),map(int,v)))for v in re.findall(r'DPS_BATCH_CONTINUOUS_PASS batch=(\d+) joined_after_decode=1 cancelled_prefix=(\d+) reclaimed_at_cancel=(\d+) reused_pages=(\d+) final_free=(\d+)',t)]
if qualified and not host['policy']:
 assert {r['batch']for r in continuous}=={b for b in (4,16)if b<=host['max_batch']}
 assert all(r['cancelled_prefix']>0 and r['reused_pages']>0 and r['final_free']==host['pool_pages']for r in continuous)
if a.native and qualified:
 assert 'L1_BATCH_CONTEXT cpl=0 mm=none' in t and 'cpl=0 mm=none no_libcuda=1' in t
 assert '-initrd'not in m['command']
phases=[dict(zip(('run','repeat','batch','case','prefill_ns','decode_ns'),map(int,v)))for v in re.findall(r'DPS_BATCH_PHASE run=(\d+) repeat=(\d+) batch=(\d+) case=(\d+) prefill_ns=(\d+) decode_ns=(\d+)',t)]
result=dict(name=a.name,qualified=bool(qualified),rate_eligible=bool(qualified and not cfg.get('profile')),config=cfg,host_config=host,token_comparisons=sum(len(r['ids'])for r in outputs),all_printed_tokens_exact=True,cells=cells,continuous=continuous,outputs=outputs,timings=timings,phases=phases,log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
out=public/'batching'/a.name;out.mkdir(parents=True,exist_ok=True)
for src in (log,manifest,build/'config.json',build/'host-config.json',build/'build.log'):shutil.copyfile(src,out/src.name)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('BATCH_RECHECK',a.name,'qualified',qualified,'tokens',result['token_comparisons'],'cells',[(c['batch'],c['shape'],round(c['median_output_tokens_per_second'],3))for c in cells])
