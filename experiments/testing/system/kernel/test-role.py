#!/usr/bin/env python3
"""Real TCP CPU role acceptance: production text, compiled generator, no GPU."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import shutil
import time
import urllib.request
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('kernel',type=Path);p.add_argument('run',type=Path)
p.add_argument('--oracle',type=Path,required=True);p.add_argument('--disk',type=Path,required=True)
p.add_argument('--requests',type=int,default=8)
p.add_argument('--loadgen',type=Path,default=Path('/workspaces/serve/loadgen/loadgen'))
p.add_argument('--duration',type=float,default=30);p.add_argument('--rate',type=float,default=8)
p.add_argument('--memory-mib',type=int,default=2048)
p.add_argument('--loss',type=float,default=0)
a=p.parse_args();a.run=a.run.resolve();a.run.mkdir(parents=True,exist_ok=False)
loadgen_source=a.loadgen.resolve();a.loadgen=a.run/'loadgen';shutil.copyfile(loadgen_source,a.loadgen);a.loadgen.chmod(0o755)
spec=importlib.util.spec_from_file_location('eval_guest',Path(__file__).resolve().parents[1]/'serve/eval/guest.py')
guest=importlib.util.module_from_spec(spec);spec.loader.exec_module(guest)
def forbidden_vendor():raise AssertionError('CPU role profile attempted GPU PCI access')
guest.vendor=forbidden_vendor
reference=json.loads(a.oracle.read_text())[0]
result=dict(pass_=False,transport='real TCP; tap/vhost-net; smoltcp 0.12',gpu=False,
            fixture='recorded 128-token sequence; no model arithmetic',repeated_prompt=True,
            kernel_sha256=hashlib.sha256(a.kernel.read_bytes()).hexdigest(),
            disk_sha256=hashlib.sha256(a.disk.read_bytes()).hexdigest(),
            oracle_sha256=hashlib.sha256(a.oracle.read_bytes()).hexdigest(),
            loadgen_sha256=hashlib.sha256(a.loadgen.read_bytes()).hexdigest())
start=time.monotonic()
try:
 with guest.launch(['qemu-system-x86_64','-kernel',str(a.kernel.resolve())],a.run/'guest',profile='cpu-only',timing_disk=a.disk,guest_host='10.0.7.15',tap_host='10.0.7.2/24',role_memory_mib=a.memory_mib)as vm:
  assert vm.guard is None and not vm.gpu
  assert not any('vfio-pci'in arg or 'loader,'in arg or 'cpu-http' in arg for arg in vm.args)
  deadline=time.monotonic()+20
  while time.monotonic()<deadline:
   log=(vm.run_dir/'eval-boot.log').read_text(errors='replace')
   if 'ROLE_HTTP_READY transport=TCP' in log:break
   if 'ROLE_EXCEPTION'in log or 'ROLE_ERROR'in log or 'ROLE_RUNTIME_ERROR'in log or 'ROLE_NET_ERROR'in log or vm.poll()is not None:raise RuntimeError(log)
   time.sleep(.01)
  else:raise TimeoutError(log)
  assert log.count('ROLE_AP parked')==3,log
  if a.memory_mib>4096:assert 'ROLE_HIGH_RAM_OBJECT_PASS' in log,log
  result['boot_ready_wall_s']=time.monotonic()-start;vm.verify()
  opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
  base='http://'+vm.host+':8000'
  assert json.loads(opener.open(base+'/server_info',timeout=10).read())=={'internal_states':[]}
  result['first_http_wall_s']=time.monotonic()-start
  body=json.dumps(dict(text=reference['text'],stream=True,sampling_params=dict(max_new_tokens=reference['outputs']))).encode()
  for request in range(a.requests):
   raw=opener.open(urllib.request.Request(base+'/generate',data=body,headers={'Content-Type':'application/json'}),timeout=15).read()
   events=[line[6:]for line in raw.splitlines()if line.startswith(b'data: ')]
   assert events[-1]==b'[DONE]',raw[-1024:]
   last=json.loads(events[-2]);assert last['output_ids']==reference['output_ids'],last
   assert last['text']==reference['output_text'],last
  if a.loss:subprocess.run(['tc','qdisc','add','dev',vm.tap,'root','netem','loss',str(a.loss)+'%'],check=True)
  corpus=a.run/'fixture-corpus.jsonl'
  with corpus.open('w')as f:
   for i in range(max(500,int(a.rate*a.duration*3))):
    f.write(json.dumps(dict(case_id=f'role-fixture-repeat-{i}',shape='128/128',text=reference['text'],references={'role-fixture':dict(output_ids=reference['output_ids'],output_text=reference['output_text'])}))+'\n')
  config=dict(engine='role-fixture',protocol='sglang',model='checked-CPU-fixture',url=base+'/generate',
              corpus=str(corpus),shape='128/128',rate=a.rate,duration_s=a.duration,seed=20261105,
              output=str(a.run/'loadgen.json'),raw_output=str(a.run/'requests.jsonl'),capture_reference=True,
              diagnostic=True,allow_repeated_prompts=True,io_spin=True,qemu_pids=[vm.pid],
              launcher_manifest=str(vm.run_dir/'launcher.json'),timeout_ms=60000)
  (a.run/'loadgen-config.json').write_text(json.dumps(config,indent=2)+'\n')
  with vm.client_affinity(),(a.run/'loadgen.log').open('w')as log:
   subprocess.run([str(a.loadgen.resolve()),str(a.run/'loadgen-config.json')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=a.duration+90)
  summary=json.loads((a.run/'loadgen.json').read_text());result['loadgen']=summary
  rows=[json.loads(line)for line in (a.run/'requests.jsonl').read_text().splitlines()]
  assert summary['requests']==summary['complete']==summary['exact_streams']==len(rows)
  assert summary['complete_output_tokens']==len(rows)*128
  assert not summary['mismatched_complete_streams'] and not summary['exact_gate_unavailable']
  assert summary['per_token_sse_qualified']
  for row in rows:
   assert row['complete']and row['exact']and row['output_ids']==reference['output_ids'],row
   assert row['output_text']==reference['output_text'],row
  result['checked_output_tokens']=(a.requests+len(rows))*128
  result['dispatch_qualified']=summary['dispatch_p999_us']<100
  if a.loss:
   qdisc=json.loads(subprocess.check_output(['tc','-s','-j','qdisc','show','dev',vm.tap],text=True))
   result['netem_drops']=sum(row.get('drops',0)for row in qdisc);assert result['netem_drops']>0
  log=(vm.run_dir/'eval-boot.log').read_text(errors='replace')
  assert log.count('ROLE_FIXTURE_INPUT_PASS')==len(rows)+a.requests,log[-4000:]
  assert log.count('ROLE_OBJECT_MOVE_PASS')==len(rows)+a.requests,log[-4000:]
  for cpu in range(1,4):
   for role in [0,1]:assert f'ROLE_CHANGE cpu=0x{cpu:016x} role=0x{role:016x}'in log,log[-4000:]
  result['completed_object_moves']=log.count('ROLE_OBJECT_MOVE_PASS')
  def ticks():
   result={}
   for row in vm.record['vcpus']:
    fields=Path(f'/proc/{vm.pid}/task/{row["tid"]}/stat').read_text().rsplit(')',1)[1].split()
    result[row['index']]=int(fields[11])+int(fields[12])
   return result
  before=ticks();time.sleep(1);after=ticks();idle={cpu:after[cpu]-before[cpu]for cpu in before}
  assert all(value==0 for cpu,value in idle.items()if cpu!=0),idle
  assert idle[0]<=2,idle
  result.update(idle_interval_s=1,idle_vcpu_ticks=idle,host_clock_ticks=os.sysconf('SC_CLK_TCK'))
  vm.qmp('inject-nmi');deadline=time.monotonic()+3
  while time.monotonic()<deadline:
   log=(vm.run_dir/'eval-boot.log').read_text(errors='replace')
   if log.count('ROLE_EXCEPTION vector/error/rip/cr2=0x0000000000000002')==4:break
   time.sleep(.01)
  else:raise RuntimeError('NMI failed to print/halt four cores: '+log)
  result.update(nmi_print_halt_cores=4,pass_=True)
except BaseException as error:
 result['error']=repr(error);raise
finally:
 (a.run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k!='loadgen'},indent=2))
