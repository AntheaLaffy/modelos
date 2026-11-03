#!/usr/bin/env python3
"""Caller holds gpu.lock. Own instrumented kernel-only TCP guest and client."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import struct
import subprocess
import time
from metrics import request_metrics, contract_metrics

repo=Path(__file__).resolve().parents[2];base=Path('/tmp/modelos-perf')
devices=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
stop=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')
def state():return {d:{'vendor':(Path('/sys/bus/pci/devices')/d/'vendor').read_text().strip(),
    'driver':(Path('/sys/bus/pci/devices')/d/'driver').resolve().name} for d in devices}
before=state();assert not stop.exists() and before[devices[0]]['vendor']=='0x10de'
assert all(x['driver']=='vfio-pci' for x in before.values())
shape=tuple(map(int,os.getenv('PERF_NATIVE_SHAPE','64,1').split(',')));batch=int(os.getenv('PERF_NATIVE_BATCH','1'))
current=os.getenv('PERF_NATIVE_CURRENT')=='1'
run=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+f'-native-{"current-" if current else ""}{shape[0]}-{shape[1]}-b{batch}'
out=repo/'docs/perf/results'/run;out.mkdir(exist_ok=False)
for script in ('native-path.py','metrics.py'):shutil.copyfile(Path(__file__).parent/script,out/script)
raw=base/'traces'/run;raw.mkdir(parents=True,exist_ok=False)
template=json.loads(((base/'native-current/template.json') if current else (repo/'docs/gpu-serve/l1-tcp-result.json')).read_text())
cmd=template['command'][:];image=(base/'native-current/bzImage') if current else (base/'native-build/arch/x86/boot/bzImage');qmp=raw/'qmp.sock'
if current:assert hashlib.sha256(image.read_bytes()).hexdigest()==template['image_sha256']
cmd[cmd.index('-kernel')+1]=str(image);cmd[cmd.index('-qmp')+1]=f'unix:{qmp},server=on,wait=off'
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
cmd[cmd.index('-netdev')+1]=f'user,id=n0,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:7373'
shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',raw/'vars.fd')
for i,arg in enumerate(cmd):
    if arg.startswith('if=pflash,format=raw,unit=1,'):cmd[i]=f'if=pflash,format=raw,unit=1,file={raw}/vars.fd'
H=struct.Struct('<4I');magic=0x31534f4d
def connect():
    s=socket.create_connection(('127.0.0.1',port),timeout=3600)
    s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);return s
def exact(s,n):
    data=b''
    while len(data)<n:
        chunk=s.recv(n-len(data))
        if not chunk:raise EOFError('closed before complete frame')
        data+=chunk
    return data
def frame(s):
    m,op,rid,arg=H.unpack(exact(s,16));assert m==magic;return op,rid,arg
def stats():
    with connect() as s:
        s.sendall(H.pack(magic,3,0,0));op,_,active=frame(s);assert op==18
        return {'active':active,'counters':list(struct.unpack('<10Q',exact(s,80)))}
def generate(i,length,output,due,ids_override=None):
    rng=random.Random(4700000+i);ids=ids_override if ids_override is not None else [rng.randrange(1000,12000) for _ in range(length)]
    times=[];tokens=[];error=None;start=time.monotonic();reason=None;connection_done=None;send_done=None
    try:
        with connect() as s:
            connection_done=time.monotonic()
            s.sendall(H.pack(magic,1,i,length)+struct.pack('<I',output)+struct.pack('<'+'I'*length,*ids))
            send_done=time.monotonic()
            while True:
                op,rid,arg=frame(s);assert rid==i
                if op==16:times.append(time.monotonic());tokens.append(arg)
                elif op==17:reason=arg;break
                elif op==19:error=f'kernel errno {arg}';break
                else:raise RuntimeError((op,arg))
    except Exception as exc:error=repr(exc)
    return request_metrics({'id':i,'due':due,'sent':start,'done':time.monotonic(),'stream_event_times':times,
        'stream_event_token_counts':[1]*len(times),'exact_single_token_events':True,
        'itl_seconds':[b-a for a,b in zip(times,times[1:])],'output_tokens':len(tokens),'output_ids':tokens,
        'error':error,'reason':reason,'client_connection_seconds':connection_done-start if connection_done is not None else None,
        'client_request_send_seconds':send_done-connection_done if send_done is not None else None},output)
def save(name,d): (out/name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
manifest={'date_utc':run[:16],'machine':'g485 / modelos-vfio / RTX 5090','shape':shape,'batch':batch,'pass':False,
    'boundary':'host binary TCP client -> QEMU user networking -> kernel-only L1 service -> streamed IDs; pretokenized, excludes boot/load',
    'command':cmd,'before':before,'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
    'runtime_source_sha256':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ('native-path.py','metrics.py')},
    'native_variant':'current graph TCP image' if current else 'earlier instrumented persistent TCP core',
    'native_source':json.loads(((base/'native-current/source.json') if current else (base/'native-source.json')).read_text()),
    'instrumentation':'Unmodified accepted L1 graph image; existing L1_TCP_ACCOUNT GPU/submission/queue/send/allocation counters dumped at drain' if current else 'GPU cubin unchanged; existing per-step globaltimer words plus CPU counters, dumped after measured requests'}
for name in (() if current else ('native-source.json','native-entry-audit.json','native-timing.patch','native-artifacts.sha256')):
    shutil.copyfile(base/name,out/name)
with (out/'console.log').open('w') as log:
    proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    def cpu():
        text=Path(f'/proc/{proc.pid}/stat').read_text();f=text[text.rfind(')')+2:].split()
        return (int(f[11])+int(f[12]))/os.sysconf('SC_CLK_TCK')
    try:
        deadline=time.monotonic()+240
        while time.monotonic()<deadline and proc.poll() is None:
            if 'SERVE_READY port=7373' in (out/'console.log').read_text():break
            time.sleep(.2)
        assert 'SERVE_READY port=7373' in (out/'console.log').read_text()
        sample=json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases'][0]
        warm=generate(77,len(sample['input_ids']),1,time.monotonic(),sample['input_ids'])
        assert not warm['error'] and warm['output_ids']==sample['output_ids'][:1],warm
        manifest['warm_checked_first_token']=warm
        initial=stats();rows=[]
        cohorts=[shape]
        if shape==(64,1) and not current:cohorts += [(512,8),(1024,16),(2048,32)]
        for cell,(length,output) in enumerate(cohorts):
            cpu0=cpu();start=time.monotonic();due=start
            with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                futures=[pool.submit(generate,1000+cell*100+i,length,output,due) for i in range(batch)]
                records=[f.result() for f in futures]
            elapsed=time.monotonic()-start;cpu1=cpu();total=sum(r['output_tokens'] for r in records)
            row={'prompt_tokens':length,'requested_output_tokens':output,'batch':batch,'repeat':0,'requests':records,
                'elapsed_seconds':elapsed,'output_tokens':total,'tokens_per_second':total/elapsed,
                'host_qemu_cpu_seconds':cpu1-cpu0,'host_qemu_cpu_seconds_per_output_token':(cpu1-cpu0)/total if total else None,
                'errors':sum(bool(r['error']) for r in records)}
            row.update(contract_metrics(records,elapsed,output));rows.append(row);save('native-metrics.json',rows)
            print('PERF_NATIVE_CELL',run,length,output,batch,total,row['errors'],elapsed,flush=True)
        final=stats();manifest.update(initial_stats=initial,final_stats=final)
        assert final['active']==final['counters'][0]==final['counters'][1]==0
        with connect() as s:
            s.sendall(H.pack(magic,4,9001,0));assert frame(s)==(17,9001,0)
        time.sleep(.5)
    finally:
        if proc.poll() is None:
            try:
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
                    s.settimeout(30);s.connect(str(qmp));stream=s.makefile('rb')
                    greeting=json.loads(stream.readline());assert 'QMP' in greeting
                    s.sendall(b'{"execute":"qmp_capabilities","id":"caps"}\n')
                    while True:
                        reply=json.loads(stream.readline())
                        if reply.get('id')=='caps':assert 'return' in reply,reply;break
                    s.sendall(b'{"execute":"quit","id":"quit"}\n')
                    while True:
                        line=stream.readline()
                        if not line:break
                        reply=json.loads(line)
                        if reply.get('id')=='quit':assert 'return' in reply,reply;break
                    manifest['qmp_quit_acknowledged']=True
                proc.wait(timeout=120)
            except Exception as exc:
                manifest['qmp_cleanup_error']=repr(exc);proc.kill();proc.wait()
        manifest.update(qemu_exit=proc.returncode,after=state())
        bad=manifest['after'][devices[0]]['vendor']=='0xffff'
        if bad:stop.write_text('GPU vendor 0xffff after perf native guest; stop GPU work\n')
        manifest['gpu_stop']=bad;save('manifest.json',manifest)
assert proc.returncode==0 and state()==before and not bad
text=(out/'console.log').read_text();steps=[];domains=[];accounts=[]
for line in text.splitlines():
    if 'PERF_NATIVE_STEP ' in line:steps.append({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
    if 'PERF_NATIVE_DOMAIN ' in line:domains.append({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
    if 'L1_TCP_ACCOUNT ' in line:accounts.append({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
save('native-counters.json',{'steps':steps,'domains':domains,'accounts':accounts,'intervals':'GPU globaltimer ns and guest ktime ns are distinct clocks; compare durations, do not subtract absolute epochs',
    'timing_dump':'after all measured responses, during explicit drain; does not add serial log volume per token to request timing'})
assert 'L1_RM_FREE status=0x00000000 tcp_drain=1' in text
manifest['pass']=True;save('manifest.json',manifest)
print('PERF_NATIVE_DONE',run,'healthy_vendor',state()[devices[0]]['vendor'],flush=True)
