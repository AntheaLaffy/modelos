#!/usr/bin/env python3
"""CPU-only role boot: actual KVM idle and NMI acceptance, through eval/guest.py."""
import argparse
import importlib.util
import json
import os
import socket
import hashlib
import time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('kernel',type=Path);p.add_argument('run',type=Path)
p.add_argument('--oracle',type=Path,help='Existing text-reference.json for the checked fixture engine')
p.add_argument('--disk',type=Path);p.add_argument('--requests',type=int,default=8)
a=p.parse_args()
spec=importlib.util.spec_from_file_location('eval_guest',Path(__file__).resolve().parents[1]/'serve/eval/guest.py')
guest=importlib.util.module_from_spec(spec);spec.loader.exec_module(guest)
start=time.monotonic()
with guest.launch(['qemu-system-x86_64','-kernel',str(a.kernel.resolve())],a.run,profile='cpu-only',timing_disk=a.disk)as vm:
 deadline=time.monotonic()+20
 while time.monotonic()<deadline:
  log=(a.run/'eval-boot.log').read_text(errors='replace')
  if ('ROLE_HTTP_READY' if a.oracle else 'ROLE_PARKED') in log:break
  if 'ROLE_EXCEPTION' in log or vm.poll()is not None:raise RuntimeError(log)
  time.sleep(.01)
 else:raise TimeoutError(log)
 assert log.count('ROLE_AP parked')==3,log
 ready=time.monotonic()-start
 first_http=None;checked=0
 if a.oracle:
  reference=json.loads(a.oracle.read_text())[0]
  with socket.socket(socket.AF_UNIX)as stream:
   stream.settimeout(10);stream.connect(str(vm.http_socket));io=stream.makefile('rwb',buffering=0)
   def exact(n):
    data=b''
    while len(data)<n:
     part=io.read(n-len(data))
     if not part:raise RuntimeError('HTTP transport closed')
     data+=part
    return data
   def headers():
    assert io.readline()==b'HTTP/1.1 200 OK\r\n'
    result={}
    while True:
     line=io.readline()
     if line==b'\r\n':return result
     if not line:raise RuntimeError('HTTP headers closed')
     key,value=line.decode().strip().split(':',1);result[key.lower()]=value.strip()
   io.write(b'GET /server_info HTTP/1.1\r\nHost: fixture\r\n\r\n')
   head=headers();assert json.loads(exact(int(head['content-length'])))=={'internal_states':[]}
   first_http=time.monotonic()-start
   for request in range(a.requests):
    body=json.dumps(dict(text=reference['text'],stream=True,sampling_params=dict(max_new_tokens=reference['outputs']))).encode()
    io.write(b'POST /generate HTTP/1.1\r\nHost: fixture\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
    assert headers()['transfer-encoding']=='chunked'
    last=None;done=False
    while True:
     n=int(io.readline().strip(),16)
     if not n:assert exact(2)==b'\r\n';break
     chunk=exact(n);assert exact(2)==b'\r\n'
     if chunk==b'data: [DONE]\n\n':done=True
     else:last=json.loads(chunk.removeprefix(b'data: '))
    assert done and last['output_ids']==reference['output_ids'],last
    assert last['text']==reference['output_text'],last
    checked+=len(last['output_ids'])
   io.close()
 def ticks():
  result={}
  for row in vm.record['vcpus']:
   fields=Path(f'/proc/{vm.pid}/task/{row["tid"]}/stat').read_text().rsplit(')',1)[1].split()
   result[row['index']]=int(fields[11])+int(fields[12])
  return result
 log=(a.run/'eval-boot.log').read_text(errors='replace')
 if a.oracle:
  assert log.count('ROLE_OBJECT_MOVE_PASS')==a.requests,log
  for cpu in range(1,4):
   assert f'ROLE_CHANGE cpu=0x{cpu:016x} role=0x0000000000000001' in log,log
   assert f'ROLE_CHANGE cpu=0x{cpu:016x} role=0x0000000000000000' in log,log
 before=ticks();time.sleep(1);after=ticks()
 idle={cpu:after[cpu]-before[cpu]for cpu in before}
 # A missing tick/HLT regression consumes ~100 ticks, not one rounding tick.
 assert all(value<=2 for value in idle.values()),idle
 vm.qmp('inject-nmi');deadline=time.monotonic()+3
 while time.monotonic()<deadline:
  log=(a.run/'eval-boot.log').read_text(errors='replace')
  if log.count('ROLE_EXCEPTION vector/error/rip/cr2=0x0000000000000002')==4:break
  time.sleep(.01)
 else:raise RuntimeError('NMI did not print and halt all four cores: '+log)
 result=dict(boot_ready_wall_s=ready,first_http_wall_s=first_http,token_check=('pass: input IDs, output IDs and final text against existing oracle' if a.oracle else 'not run: boot-only checkpoint'),checked_output_tokens=checked,
             idle_interval_s=1,idle_vcpu_ticks=idle,host_clock_ticks=os.sysconf('SC_CLK_TCK'),
             nmi_print_halt_cores=4,transport=('HTTP over COM2; no guest TCP' if a.oracle else 'none at boot-only checkpoint'),gpu=False)
 result['kernel_sha256']=hashlib.sha256(a.kernel.read_bytes()).hexdigest()
 if a.disk:result['disk_sha256']=hashlib.sha256(a.disk.read_bytes()).hexdigest()
 (a.run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
