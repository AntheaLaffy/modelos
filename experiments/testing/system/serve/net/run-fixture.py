#!/usr/bin/env python3
"""M2 diagnostic: shared CPU guest, compiled loadgen, fixed-token engine.

No GPU lock or passthrough. This is a transport test, never an LLM benchmark.
"""
import argparse,ctypes,fcntl,hashlib,json,os,re,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'serve/eval'))
from guest import launch
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kernel',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--corpus',type=Path,default=Path('/workspaces/serve/eval-sglang-best-r1/reference-corpus.jsonl'));p.add_argument('--tokenizer',type=Path,default=Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json'));p.add_argument('--loadgen',type=Path,default=Path('/workspaces/serve/loadgen/loadgen'));p.add_argument('--text-library',type=Path,default=Path('/workspaces/serve/text-build/libmodelos-text.so'));p.add_argument('--rate',type=float,default=8);p.add_argument('--duration',type=float,default=30);p.add_argument('--loss',type=float,default=0);p.add_argument('--subnet',type=int,help='10.253.N.0/24; default leases a fresh N to isolate host TIME_WAIT');p.add_argument('--probe',action='store_true',help='Retain overload failures without treating them as correctness-qualified');p.add_argument('--timeout-ms',type=int,default=10000);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
if a.subnet is None:
 state=Path('/workspaces/net/subnet-state');state.parent.mkdir(parents=True,exist_ok=True)
 with state.open('a+')as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);subnet=int(f.read()or'0')%254+1
  f.seek(0);f.truncate();f.write(str(subnet));f.flush()
else:subnet=a.subnet
assert 1<=subnet<=254
host=f'10.253.{subnet}.15';tap_host=f'10.253.{subnet}.2/24'
def save(name,value):(a.output/name).write_text(json.dumps(value,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
# Produce fixture text through the existing independent native HF decoder.
lib=ctypes.CDLL(str(a.text_library));lib.mos_text_init.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t];lib.mos_text_step.argtypes=[ctypes.c_size_t,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p,ctypes.c_size_t]
Fill=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
@Fill
def entropy(dst,n):ctypes.memmove(dst,os.urandom(n),n);return 0
lib.mos_text_set_entropy.argtypes=[Fill];lib.mos_text_set_entropy(entropy)
asset=a.tokenizer.read_bytes();assert lib.mos_text_init(asset,len(asset),128)==0
assert lib.mos_text_reset(0)==0
text=b'';buffer=ctypes.create_string_buffer(65536)
for i in range(128):
 n=lib.mos_text_step(0,421,i==127,buffer,len(buffer));assert n>=0;text+=buffer.raw[:n]
reference=dict(output_ids=[421]*128,output_text=text.decode())
corpus=a.output/'fixture-corpus.jsonl';seen=set()
with a.corpus.open()as src,corpus.open('w')as dst:
 for line in src:
  row=json.loads(line)
  if row['shape']!='128/128' or row['text'] in seen:continue
  seen.add(row['text']);row['references']={'net-fixture':reference};dst.write(json.dumps(row)+'\n')
assert len(seen)>=200
command=['qemu-system-x86_64','-kernel',str(a.kernel.resolve()),'-append','earlyprintk=serial,ttyS0,115200,keep console=ttyS0 nokaslr memmap=16M$0x800000000 modelos_net_subnet='+str(subnet),'-device',f'loader,file={a.tokenizer.resolve()},addr=0x800000000,force-raw=on']
result=dict(subnet=subnet,pass_=False,diagnostic=True,fixture=True,rate=a.rate,duration_s=a.duration,loss_pct=a.loss,hashes={str(x):sha(x)for x in [a.kernel,a.tokenizer,a.loadgen,a.text_library]},boundary='same synchronous CPL0 HTTP/SSE owner and production CPU text; fixed token 421, no GPU; first successful owner read to parsed/tokenized request; owner send-call CPU includes Step-boundary smoltcp poll/egress, excludes wait polling and asynchronous Linux receive softirq')
try:
 with launch(command,a.output/'guest',gpu=False,guest_host=host,tap_host=tap_host) as vm:
  deadline=time.monotonic()+180
  while time.monotonic()<deadline:
   log=(vm.run_dir/'eval-boot.log').read_text(errors='replace')
   if 'NET_FIXTURE_READY' in log:break
   if vm.poll()is not None or 'Kernel panic' in log:raise RuntimeError(log[-3000:])
   time.sleep(.2)
  else:raise RuntimeError('Guest readiness timed out: '+log[-3000:])
  vm.verify();result['polled']='NET_FIXTURE_READY polled=1' in log
  base='http://'+vm.host+':8000'
  def get(path):return json.loads(urllib.request.urlopen(base+path,timeout=60).read())
  # Warm exactly the same text path outside the measured profile.
  body=json.dumps(dict(text='Warm transport fixture',sampling_params=dict(temperature=0,max_new_tokens=128),stream=True)).encode()
  urllib.request.urlopen(urllib.request.Request(base+'/generate',data=body,headers={'Content-Type':'application/json'}),timeout=60).read()
  if a.loss:subprocess.run(['tc','qdisc','add','dev',vm.tap,'root','netem','loss',str(a.loss)+'%'],check=True)
  get('/modelos_gateway_profile?op=1')
  config=dict(engine='net-fixture',protocol='sglang',model='CPU-fixed-token-421',url=base+'/generate',corpus=str(corpus.resolve()),shape='128/128',rate=a.rate,duration_s=a.duration,seed=20261105,output=str((a.output/'loadgen.json').resolve()),raw_output=str((a.output/'requests.jsonl').resolve()),diagnostic=True,io_spin=True,qemu_pids=[vm.pid],launcher_manifest=str(vm.run_dir/'launcher.json'),timeout_ms=a.timeout_ms)
  save('loadgen-config.json',config)
  begin=time.monotonic()
  with vm.client_affinity(),(a.output/'loadgen.log').open('w')as log:
   subprocess.run([str(a.loadgen.resolve()),str((a.output/'loadgen-config.json').resolve())],check=True,stdout=log,stderr=subprocess.STDOUT,timeout=a.duration+180)
  result['elapsed_including_client_setup_drain_s']=time.monotonic()-begin
  # Stop accounting before fetching the profile; profile GET sends are excluded.
  get('/modelos_gateway_profile?op=0');result['profile']=get('/modelos_gateway_profile?op=2')
  if a.loss:
   qdisc=json.loads(subprocess.check_output(['tc','-s','-j','qdisc','show','dev',vm.tap],text=True));save('netem.json',qdisc)
   result['netem_drops']=sum(row.get('drops',0)for row in qdisc);assert result['netem_drops']>0,'Loss run dropped no packets'
  boot_log=(vm.run_dir/'eval-boot.log').read_text(errors='replace')
  nic_lines=re.findall(r'NET_NIC_STATS ([^\r\n]+)',boot_log)
  if nic_lines:result['nic_counters']={k:int(v)for k,v in re.findall(r'(\w+)=(\d+)',nic_lines[-1])}
  stats=re.findall(r'NET_FIXTURE_STATS send_cpu_ns=(\d+) receive_parse_ns=(\d+) parsed=(\d+) completed=(\d+) tokens=(\d+) wait_poll_cpu_ns=(\d+)',(vm.run_dir/'eval-boot.log').read_text(errors='replace'))
  assert stats,'Guest metrics absent'
  counters=dict(zip(['send_cpu_ns','receive_parse_ns','parsed','completed','tokens','wait_poll_cpu_ns'],map(int,stats[-1])));result['counters']=counters
  summary=json.loads((a.output/'loadgen.json').read_text());result['loadgen']=summary
  result['send_cpu_ns_per_token']=counters['send_cpu_ns']/counters['tokens']
  result['receive_to_parsed_ns_per_request']=counters['receive_parse_ns']/counters['parsed']
  result['complete_rps_arrival_window']=summary['complete']/a.duration
  result['complete_rps_with_client_setup_drain']=summary['complete']/result['elapsed_including_client_setup_drain_s']
  rows=[json.loads(l)for l in (a.output/'requests.jsonl').read_text().splitlines()]
  if rows and 'done_offset_ns' in rows[0]:
   # Actual completions during arrival, not requests completed later divided by
   # offered duration. Exclude the first second for the plateau diagnostic.
   result['completions_by_second']=[sum(r['complete'] and i*1e9<=r['done_offset_ns']<(i+1)*1e9 for r in rows)for i in range(int(a.duration))]
   result['complete_rps_during_arrival']=sum(result['completions_by_second'])/a.duration
   result['plateau_rps']=sum(result['completions_by_second'][1:])/(int(a.duration)-1) if int(a.duration)>1 else result['complete_rps_during_arrival']
  result['dispatch_qualified']=summary['dispatch_p999_us']<100
  result['streams_qualified']=(summary['complete']==summary['requests']==summary['exact_streams']==counters['completed']==counters['parsed'] and summary['complete_output_tokens']==counters['tokens']==summary['requests']*128 and not summary['mismatched_complete_streams'] and not summary['exact_gate_unavailable'] and summary['per_token_sse_qualified'])
  result['pass_']=result['streams_qualified'] and result['dispatch_qualified']
  if not a.probe:assert result['pass_'],'stream/counter/dispatch gate failed'

except BaseException as error:
 result['error']=repr(error)
 raise
finally:save('result.json',result)
print(json.dumps({k:v for k,v in result.items()if k not in ['loadgen','profile','hashes']},indent=2))
