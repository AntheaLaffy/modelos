#!/usr/bin/env python3
"""CPU-only role boot: actual KVM idle and NMI acceptance, through eval/guest.py."""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('kernel',type=Path);p.add_argument('run',type=Path)
a=p.parse_args()
spec=importlib.util.spec_from_file_location('eval_guest',Path(__file__).resolve().parents[1]/'serve/eval/guest.py')
guest=importlib.util.module_from_spec(spec);spec.loader.exec_module(guest)
start=time.monotonic()
with guest.launch(['qemu-system-x86_64','-kernel',str(a.kernel.resolve())],a.run,profile='cpu-only')as vm:
 deadline=time.monotonic()+20
 while time.monotonic()<deadline:
  log=(a.run/'eval-boot.log').read_text(errors='replace')
  if 'ROLE_PARKED' in log:break
  if 'ROLE_EXCEPTION' in log or vm.poll()is not None:raise RuntimeError(log)
  time.sleep(.01)
 else:raise TimeoutError(log)
 assert log.count('ROLE_AP parked')==3,log
 ready=time.monotonic()-start
 def ticks():
  result={}
  for row in vm.record['vcpus']:
   fields=Path(f'/proc/{vm.pid}/task/{row["tid"]}/stat').read_text().rsplit(')',1)[1].split()
   result[row['index']]=int(fields[11])+int(fields[12])
  return result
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
 result=dict(boot_ready_wall_s=ready,first_http_wall_s=None,token_check='not run: boot-only checkpoint',
             idle_interval_s=1,idle_vcpu_ticks=idle,host_clock_ticks=os.sysconf('SC_CLK_TCK'),
             nmi_print_halt_cores=4,transport='none at boot-only checkpoint',gpu=False)
 (a.run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
