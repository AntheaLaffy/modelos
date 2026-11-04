#!/usr/bin/env python3
"""10 Hz XML telemetry and guest-scoped controls while retained graphs serve."""
import json,os,subprocess,threading,time,xml.etree.ElementTree as E
from pathlib import Path
p=Path(os.environ['HW_RUN']);stop=threading.Event();current_phase='boot'
def smi(*args):
 r=subprocess.run(['nvidia-smi',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 return dict(code=r.returncode,output=r.stdout)
def sampler():
 with(p/'telemetry.jsonl').open('w')as log:
  deadline=time.monotonic()
  while not stop.is_set():
   row=dict(wall_ns=time.time_ns(),phase=current_phase)
   try:
    xml=E.fromstring(smi('-q','-x')['output']);gpu=xml.find('gpu')
    selected=['performance_state','clocks','max_clocks','clocks_event_reasons','clocks_event_reasons_counters','temperature','gpu_power_readings','pci/pci_gpu_link_info']
    row['fields']={key:{e.tag:e.text.strip()for e in gpu.find(key).iter()if len(e)==0 and e.text}for key in selected if gpu.find(key)is not None}
   except Exception as e:row['error']=repr(e)
   log.write(json.dumps(row)+'\n');log.flush();deadline+=.1;stop.wait(max(0,deadline-time.monotonic()))
def controller():
 global current_phase
 while not stop.wait(.05):
  f=p/'control.json'
  if not f.exists():continue
  command=json.loads(f.read_text());f.unlink();results=[smi(*args)for args in command['commands']]
  current_phase=command.get('phase','idle')
  tmp=p/'control-ack.next';tmp.write_text(json.dumps(dict(id=command['id'],results=results)));tmp.replace(p/'control-ack.json')
threading.Thread(target=sampler,daemon=True).start();threading.Thread(target=controller,daemon=True).start()
try:
 subprocess.run(['/workspaces/venvs/perf-sglang/bin/python',str(p/'capture.py'),str(p)],check=True)
finally:
 stop.set()
 # Settings are confined to this guest and reset before releasing the device.
 for args in [('-rgc',),('-rmc',),('-pl','575'),('-pm','0')]:
  with(p/'reset.jsonl').open('a')as f:f.write(json.dumps(smi(*args))+'\n')
