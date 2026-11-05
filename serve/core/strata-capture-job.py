#!/usr/bin/env python3
"""One bounded real-engine segmented capture, not a native serving result."""
import argparse,collections,json,os
from pathlib import Path
import signal,struct,subprocess,time
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--end-marker',type=Path,required=True)
p.add_argument('--eval-launcher',type=Path);p.add_argument('--require-tiers',action='store_true');p.add_argument('--build-engine',action='store_true');p.add_argument('--restore-local',action='store_true')
p.add_argument('--capture-window',action='store_true');p.add_argument('--window-target',choices=('first','decode','prefill-decode','mtp'),default='first');p.add_argument('--initial-state',action='store_true');a=p.parse_args();state=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent
assert a.window_target=='first' or a.capture_window
assert not a.initial_state or a.capture_window
assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
a.end_marker.parent.mkdir(parents=True,exist_ok=True)
model=Path('/workspaces/models/strata-resident/iq3_s/model-config.json');meta=json.loads(model.read_text())
disk=Path('/var/tmp/modelos-disk-tier')/Path(meta['disk']).name
active=None;result=1;error=None;target=None;summary={};stage='capture';before=set((state/'runs').iterdir())
def stopped(signum,frame):
 if active is not None and active.poll() is None:os.killpg(active.pid,signal.SIGTERM)
 raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stopped)
try:
 if a.restore_local:
  stage='restore-local'
  active=subprocess.Popen(['python3',str(code/'strata-resident-next.py'),'--model-config',str(model),'--restore-only'],start_new_session=True)
  result=active.wait();active=None
  if result:raise RuntimeError(f'local image restore failed: {result}')
 stage='build-recorder'
 active=subprocess.Popen(['python3',str(code/'strata-recorder-build.py')],start_new_session=True)
 result=active.wait();active=None
 if result:raise RuntimeError(f'segmented recorder build failed: {result}')
 if a.require_tiers:
  exported=subprocess.check_output(['nm','-D','--defined-only',str(state/'segmented-recorder/recorder.so')],text=True)
  assert any(line.split()[-1]=='modelos_strata_tier_map' for line in exported.splitlines()),'recorder lacks tier-map callback'
 if a.build_engine:
  stage='build-engine'
  active=subprocess.Popen(['python3',str(code/'strata-engine-build.py')],start_new_session=True)
  result=active.wait();active=None
  if result:raise RuntimeError(f'annotated engine build failed: {result}')
 stage='capture';setup_retries=0
 while True:
  attempt_before=set((state/'runs').iterdir())
  active=subprocess.Popen(['python3',str(code/'strata-guest.py'),'--disk',str(disk),'--model-config',str(model),
   '--memory-mib','32768','--resident-required','--headroom-gib','0.5','--prefill','512',
   '--slots','4','--slot-context','8192','--context','8192','--engine-path',str(state/'annotated-build/strata'),
   '--capture','--mode','matrix','--length','64','--clients','1','--timeout',str(1800 if a.window_target=='mtp' else 900 if a.capture_window else 600)]+
   (['--capture-window','--window-target',a.window_target] if a.capture_window else [])+(['--initial-state'] if a.initial_state else [])+(['--eval-launcher',str(a.eval_launcher)] if a.eval_launcher else []),start_new_session=True)
  result=active.wait();active=None
  if result!=75:break
  transient=set((state/'runs').iterdir())-attempt_before
  if transient:
   setup_retries+=1
   if setup_retries>=3:result=1;break
   before.update(transient)
  time.sleep(5)
 added=set((state/'runs').iterdir())-before
 assert len(added)==1,added
 target=added.pop()
 if result:raise RuntimeError(f'capture failed: {result}')
 stage='capture-metadata-gate';frame=struct.Struct('<IIQQQQqII');counts=collections.Counter();total=0;checkpoints=0;tiers={};warm_tiers={}
 windows=[];bindings=[];window_labels=[];resident_ids={};window_residency=[];contexts=[];commits=[];mtp=[];model_memory={};ready_model_memory={};window_model_memory={};initial_model_memory={}
 for path in (target/'capture').glob('events-*.bin'):
  total+=path.stat().st_size
  with path.open('rb') as stream:
   while raw:=stream.read(frame.size):
    assert len(raw)==frame.size
    magic,kind,seq,address,identity,offset,status,record_error,n=frame.unpack(raw)
    assert magic==0x31544c4d and n<=64<<20
    payload=stream.read(n);assert len(payload)==n
    counts[kind]+=1
    if kind==27 and payload in (b'strata-ready',b'strata-done'):
     checkpoints+=1
     if checkpoints==2:warm_tiers=dict(tiers)
     if payload==b'strata-ready':ready_model_memory=dict(model_memory)
    if kind==27 and payload==b'strata-window-before':window_model_memory=dict(model_memory)
    if kind==27 and payload==b'strata-model-initial':
     assert not initial_model_memory
     initial_model_memory=dict(model_memory)
    if kind==27 and payload.startswith(b'strata-window-'):window_labels.append(payload.decode())
    if kind==50:
     assert identity==512 and offset==20 and len(payload)==(20+512*3)*8 and 0<=address<48
     values=struct.unpack('<'+str(20+512*3)+'Q',payload)
     tiers[address]=dict(unplaced=sum(not(values[20+3*i] or values[21+3*i]) for i in range(512)),hadamard=any(values[14:19]))
     resident_ids[address]=values[20:]
    if kind==54:
     assert len(payload)==28*8 and not status and not record_error
     values=struct.unpack('<28Q',payload)
     assert values[0]==1 and offset==len(windows)%2 and address and identity
     windows.append(dict(owner=address,graph=identity,phase=offset,info=list(values)))
     window_residency.append(dict(resident_ids))
    if kind==55:
     assert len(payload)==20*8 and not record_error and windows and len(windows)%2==1
     values=struct.unpack('<20Q',payload)
     assert status==len(bindings)%48 and 0<=address<48 and 1<=identity<=8 and offset==10
     assert values[3]==2560 and values[16]==windows[0]['owner'] and values[15] in (1,2)
     bindings.append(dict(layer=address,tokens=identity,top=offset,step=status,info=list(values)))
    if kind==56:
     assert identity==16 and len(payload)==16*8 and not status and not record_error
     context=dict(owner=address,info=list(struct.unpack('<16Q',payload)));contexts.append(context)
     assert context['info'][0]==1
    if kind==59:
     assert len(payload)==64 and offset==len(commits)%2 and not status and not record_error
     values=list(struct.unpack('<8Q',payload));assert values[0]==1 and address and identity
     commits.append(dict(owner=address,graph=identity,phase=offset,info=values))
    if kind==60:
     assert len(payload)==320 and offset in (0,1) and not status and not record_error
     values=list(struct.unpack('<40Q',payload));assert values[0]==1 and values[1] in (0,1)
     mtp.append(dict(owner=address,graph=identity,phase=offset,info=values))
    if kind==57:
     assert address and offset in (0,1) and status in (0,1) and not record_error and not payload
     if status:
      assert identity>0
      model_memory[(offset,address)]=identity
     else:model_memory.pop((offset,address),None)
    assert kind!=9,'recorder omitted state; incomplete capture'
 assert total<=8<<30 and checkpoints>=3 and counts[43]+counts[44]>0 and all(counts[k]>0 for k in (45,46,47,48)),counts
 if a.require_tiers:assert len(warm_tiers)==48 and all(not t['unplaced'] for t in warm_tiers.values()),('incomplete resident tier map',warm_tiers)
 if a.capture_window:
  pairs=3 if a.window_target=='mtp' else 2 if a.window_target=='prefill-decode' else 1
  assert window_labels==['strata-window-before','strata-window-after']*pairs and len(windows)==2*pairs and len(contexts)==pairs
  at=0
  for index in range(pairs):
   first,last=windows[index*2:index*2+2];assert first['owner']==last['owner'] and first['graph']==last['graph']
   before_info=first['info'];after_info=last['info'];assert before_info[:21]==after_info[:21] and before_info[3:5]==[0,48]
   groups=before_info[2];assert groups==1
   selected=bindings[at:at+48];at+=48
   assert [b['layer'] for b in selected]==list(range(48)) and all(b['tokens']==before_info[1] for b in selected)
   assert len(window_residency[index*2])==48 and window_residency[index*2]==window_residency[index*2+1]
   assert contexts[index]['owner']==first['owner'] and contexts[index]['info'][15]==before_info[5]
  assert at==len(bindings)
  if a.window_target in ('decode','prefill-decode','mtp'):
   decode_index=1 if pairs>=2 else 0;decode_info=windows[decode_index*2]['info']
   assert decode_info[1]==1 and decode_info[5]>0 and contexts[decode_index]['info'][3]==1
  if pairs>=2:
   assert windows[0]['info'][1]==8 and windows[0]['info'][5]==0 and len(commits)==2*(pairs-1)
   assert commits[0]['owner']==windows[0]['owner']==commits[1]['owner'] and commits[0]['graph']==commits[1]['graph']
   assert commits[0]['info']==commits[1]['info'] and commits[0]['info'][3:6]==[8,8,0]
  if a.window_target=='mtp':
   assert len(mtp)>=4 and len(mtp)%2==0
   observed=set()
   for first,last in zip(mtp[::2],mtp[1::2]):
    assert [first['phase'],last['phase']]==[0,1] and first['owner']==last['owner'] and first['graph']==last['graph']
    assert first['info'][:37]==last['info'][:37]
    kind,rows=first['info'][1:3];assert (kind,rows) not in observed;observed.add((kind,rows))
    if kind:assert 1<=last['info'][37]<=last['info'][6]
   assert {(0,8),(0,1),(1,1)}<=observed,'missing prompt-tail or first-draft template'
   assert windows[4]['info'][1]>1 and windows[4]['info'][5]>=64

 else:assert not windows and not bindings and not window_labels

 summary=dict(bytes=total,records=dict(counts),warm_tier_layers=len(warm_tiers),unplaced_experts=sum(t['unplaced'] for t in warm_tiers.values()),hadamard_layers=sum(t['hadamard'] for t in warm_tiers.values()),boundary='source Strata IQ3_S, 32768 MiB; native token-ID pipe, no TCP; four slots, 64/16 C1 plus 64/16 warmup; actual ID count; capture only, no native replay claim')
 if a.capture_window:
  assert ready_model_memory and window_model_memory and any(not host for host,address in ready_model_memory),'missing engine model allocation ownership'
  summary.update(window=windows,window_steps=len(bindings),window_context=contexts[0] if len(contexts)==1 else contexts,window_commits=commits,window_target=a.window_target,mtp_transactions=len(mtp),model_objects_ready=len(ready_model_memory),model_objects_window=len(window_model_memory),window_inputs='existing production CPU PLE gather materialized before the pre-image; native PLE I/O not covered')
 if a.initial_state:
  assert initial_model_memory and counts[58]==1,'initialized model checkpoint missing'
  summary.update(model_objects_initial=len(initial_model_memory),model_initial_checkpoint=True)
 (target/'capture-gate.json').write_text(json.dumps(summary,indent=2)+'\n')
 result=0
except BaseException as exc:
 error=repr(exc);result=result or 1;raise
finally:
 try:
  if active is not None and active.poll() is None:
   os.killpg(active.pid,signal.SIGTERM);active.wait(timeout=60)
 finally:
  # Rejected recordings are not retained as another large data copy. Keep
  # only this job's small diagnostics after all guest descriptors are closed.
  if result and target is not None:
   rejected=[]
   for path in (target/'capture').glob('events-*.bin'):
    assert path.resolve().is_relative_to(state/'runs')
    rejected.append(dict(name=path.name,bytes=path.stat().st_size))
    path.unlink()
   summary['rejected_recordings']=rejected
   log=target/'engine.log'
   if log.exists():summary['omissions']=[line for line in log.read_text(errors='replace').splitlines() if line.startswith('STRATA_CAPTURE_OMISSION ')][:32]
  out=dict(stage=stage,returncode=result,error=error,run=str(target) if target else None,summary=summary)
  tmp=a.end_marker.with_suffix('.new');tmp.write_text(json.dumps(out)+'\n');os.replace(tmp,a.end_marker)
