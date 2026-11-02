#!/usr/bin/env python3
"""Recompute continuation and timing evidence from actual serial token arrays."""
from pathlib import Path
import json,re,statistics,sys
ROOT=Path(__file__).resolve().parents[3]
GOLD=json.loads((ROOT/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((ROOT/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][:1]
def analyze_run(path):
 r=json.loads((path/'result.json').read_text());text=(path/'boot.log').read_text(errors='replace');split=r['split'];rows=[]
 for os_,stage,c,slot,position,offset,count,wall,gpu,ids in re.findall(r'KEXEC_CONT_CHUNK os=(\w+) stage=(\w+) case=(\d+) slot=(\d+) position=(\d+) offset=(\d+) count=(\d+) elapsed_ns=(\d+) gpu_ns=(\d+) ids=([\d,]+)',text):
  c,slot,position,offset,count=map(int,[c,slot,position,offset,count]);ids=list(map(int,ids.split(',')))
  assert c<6 and ids==GOLD[c]['output_ids'][offset:offset+count]and len(ids)==count,(path,os_,stage,c,offset,ids)
  assert slot==(6 if stage=='recompute'else c)
  expected_pos=0 if stage in ['full','control_prefix','park','recompute']else len(GOLD[c]['input_ids'])+offset-1
  assert position==expected_pos,(path,stage,c,position,expected_pos)
  rows.append(dict(os=os_,stage=stage,case=c,slot=slot,position=position,offset=offset,count=count,elapsed_ns=int(wall),gpu_ns=int(gpu),ids=ids))
 src=[x for x in rows if x['os']=='linux'];target=[x for x in rows if x['os']=='modelos'];assert len(src)==48
 for c in range(6):
  v=[x for x in src if x['case']==c];full=[x for x in v if x['stage']=='full'];assert len(full)==4 and all(x['offset']==0 and x['count']==len(GOLD[c]['output_ids'])for x in full)
  for stage,n,offset in [('control_prefix',split,0),('control_next',1,split),('control_suffix',len(GOLD[c]['output_ids'])-split-1,split+1),('park',split,0)]:
   got=[x for x in v if x['stage']==stage];assert len(got)==1 and got[0]['count']==n and got[0]['offset']==offset
 assert 'KEXEC_DPS_SOURCE_PROBE status=1 command=49 ack=49'in text
 assert 'KEXEC_DPS_PREJUMP_PROBE status=1 command=50 ack=50'in text
 assert 'MODELOS_PRIVILEGE cpl=0'in text and 'pid1_mm=none'in text
 assert r['qemu_exit']==0 and r['before_vendor']==r['after_vendor']=='0x10de'
 memory=re.search(r'KEXEC_FREE_RECLAIM source_pages=(\d+) returned_pages=(\d+) returned_bytes=(\d+)',text);assert memory and int(memory[2])*4096==int(memory[3])
 if r['corrupt_cursor']:
  assert not target and 'KEXEC_CONT_REJECT reason=cursor case=0 command=50 ack=50'in text and 'KEXEC_CONT_PASS'not in text
 else:
  assert len(target)==18 and 'KEXEC_CONT_PASS requests=6'in text
  for c in range(6):
   v={x['stage']:x for x in target if x['case']==c};assert set(v)=={'next','suffix','recompute'}
   assert v['next']['offset']==split and v['next']['count']==1
   assert v['suffix']['offset']==split+1 and v['suffix']['count']==len(GOLD[c]['output_ids'])-split-1
   assert v['recompute']['offset']==0 and v['recompute']['count']==split+1
   park=next(x for x in src if x['case']==c and x['stage']=='park')
   assert park['ids']+v['next']['ids']+v['suffix']['ids']==GOLD[c]['output_ids']
 return dict(run=path.name,split=split,corrupt_cursor=r['corrupt_cursor'],returned_bytes=int(memory[3]),source_comparisons=sum(x['count']for x in src),target_comparisons=sum(x['count']for x in target),resumed_comparisons=sum(x['count']for x in target if x['stage']!='recompute'),chunks=rows,**{k:r[k]for k in ['source_sha256','target_sha256','initrd_sha256','cubin_sha256','markers']})
def matrix(base):
 paths=sorted(base.glob('*/result.json'));assert all(json.loads(p.read_text())['pass']for p in paths)
 rows=[analyze_run(p.parent)for p in paths];assert len(rows)==7
 assert sorted((r['split'],r['corrupt_cursor'])for r in rows)==[(8,False)]*3+[(8,True)]+[(32,False)]*3
 assert len({tuple(r[k]for k in ['source_sha256','target_sha256','initrd_sha256','cubin_sha256'])for r in rows})==1
 summaries=[]
 for split in [8,32]:
  v=[r for r in rows if r['split']==split and not r['corrupt_cursor']];times=[];pause=[];nexts=[];recomps=[]
  for r in v:
   m=r['markers'];end=m['KEXEC_CONT_CHUNK os=modelos stage=next case=0'];times.append(end-m['KEXEC_EXEC_BEGIN']);pause.append(end-m['KEXEC_DPS_QUIESCE_BEGIN'])
   nexts += [x['elapsed_ns']for x in r['chunks']if x['os']=='modelos'and x['stage']=='next']
   recomps += [x['elapsed_ns']for x in r['chunks']if x['os']=='modelos'and x['stage']=='recompute']
  def stats(v):return dict(n=len(v),median=statistics.median(v),min=min(v),max=max(v))
  summaries.append(dict(split=split,kexec_first_valid_resumed_token_seconds=stats(times),pause_first_valid_resumed_token_seconds=stats(pause),next_command_ns=stats(nexts),recompute_command_ns=stats(recomps)))
 return dict(role='supporting C2 request continuation; no OS/SOTA throughput claim',rows=rows,summary=summaries,total_comparisons=sum(r['source_comparisons']+r['target_comparisons']for r in rows),new_kernel_comparisons=sum(r['target_comparisons']for r in rows),actual_resumed_comparisons=sum(r['resumed_comparisons']for r in rows))
if __name__=='__main__':print(json.dumps(matrix(Path(sys.argv[1])),indent=2))
