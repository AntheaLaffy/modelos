#!/usr/bin/env python3
"""Caller holds /workspaces/gpu.lock. Only short checked streams; logs outside Git."""
import argparse,concurrent.futures,hashlib,json,os,socket,struct,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--policy',choices=['deadline','round-robin'],default='deadline');p.add_argument('--linux',action='store_true');p.add_argument('--prefix',choices=['none','off','device'],default='none');a=p.parse_args()
repo=Path(__file__).resolve().parents[2];build=Path('/workspaces/build/core-kernel')
os.environ.update(L1_GATE='tcp',L1_KERNEL_BUILD=str(build),L1_UEFI='1',L1_GUEST_MIB=os.environ.get('CORE_GUEST_MIB','8192'))
# Reuse the device/firmware/weight placement contract, not its long test matrix
# or evidence writers. No GPU guest runs unless the caller holds gpu.lock.
runner=repo/'serve/gpu-l1/throughput/run-native.py'
ns={};exec(compile(runner.read_text().split('archive=Path(')[0],str(runner),'exec'),ns)
args=ns['args'];args[args.index('-append')+1]+=' modelos_core_policy='+a.policy
if a.linux:
    filtered=[];i=0
    while i<len(args):
        if args[i]=='-device' and args[i+1].startswith('loader,'):i+=2;continue
        filtered.append(args[i]);i+=1
    args=filtered
    args[args.index('-kernel')+1]='/boot/vmlinuz-6.12.113+deb13-amd64'
    args[args.index('-append')+1]='console=ttyS0 panic=-1 efi=noruntime modelos_core_policy='+a.policy
    args+=['-initrd','/workspaces/build/core-linux-control/init.cpio.gz',
        '-virtfs','local,path=/workspaces/build/perf/root,mount_tag=reference,security_model=none,readonly=on',
        '-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none,readonly=on']
if a.prefix!='none':args[args.index('-append')+1]+=' modelos_core_prefix='+a.prefix
out=Path('/workspaces/logs/core')/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+('linux-' if a.linux else 'modelos-')+a.policy+'-prefix-'+a.prefix);out.mkdir(parents=True)
port=ns['port'];qmp=ns['qmp'];boot=out/'boot.log'
MAGIC=0x31534f4d

def exact(s,n):
    b=b''
    while len(b)<n:
        v=s.recv(n-len(b))
        if not v:raise RuntimeError('unexpected EOF')
        b+=v
    return b

def request(case,request_id,due=None,connected=None):
    with (connected or socket.create_connection(('127.0.0.1',port),timeout=20)) as s:
        s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        if due:time.sleep(max(0,due-time.monotonic()))
        ids=case['input_ids'];expected=case['output_ids'];times=[];got=[]
        start=time.monotonic();s.sendall(struct.pack('<IIIII',MAGIC,1,request_id,len(ids),len(expected))+struct.pack('<'+'I'*len(ids),*ids))
        while True:
            magic,op,rid,arg=struct.unpack('<IIII',exact(s,16));assert magic==MAGIC and rid==request_id
            if op==16:got.append(arg);times.append(time.monotonic())
            elif op==17:assert arg==0;break
            else:raise RuntimeError((op,arg))
        done=time.monotonic();assert got==expected,(request_id,len(got),'token mismatch')
        itl=[b-a for a,b in zip(times,times[1:])]
        return dict(first_token_time=times[0],request=request_id,shape=[len(ids),len(expected)],tokens=len(got),start=start,done=done,
            ttft=times[0]-start,max_itl=max(itl,default=0),slo=times[0]-start<=1 and max(itl,default=0)<=.05)

def control(op):
    with socket.create_connection(('127.0.0.1',port),timeout=20) as s:
        s.sendall(struct.pack('<IIII',MAGIC,op,999,0));h=struct.unpack('<IIII',exact(s,16))
        if op==3:return dict(zip(['live','arena_bytes','admitted','released','peak','user_tasks','steps','prefix_hits','prefix_publishes','prefix_skipped'],struct.unpack('<10Q',exact(s,80))))
        assert h==(MAGIC,17,999,0),h

record={'policy':a.policy,'prefix':a.prefix,'system':'linux' if a.linux else 'modelos','command':args,'image_sha256':hashlib.sha256(Path(args[args.index('-kernel')+1]).read_bytes()).hexdigest()}
record['controller_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
record['modules']={n:hashlib.sha256((Path('/workspaces/build/gpu-serve/throughput/alpin-hybrid')/n).read_bytes()).hexdigest() for n in ['parallel.cubin','prefill.cubin']}
if a.linux:
    record['control_build']=json.loads(Path('/workspaces/build/core-linux-control/build.json').read_text())
    assert record['control_build']['server']==hashlib.sha256(Path('/workspaces/build/core-linux-control/server').read_bytes()).hexdigest()
with boot.open('w') as log:
    record['vm_start']=time.monotonic()
    vm=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+300
        while time.monotonic()<deadline and vm.poll() is None:
            text=boot.read_text(errors='replace')
            if vm.poll() is not None:raise RuntimeError('guest exited before service readiness')
            if 'SERVE_READY port=7373' in text:break
            if 'Kernel panic' in text:raise RuntimeError('kernel panic')
            time.sleep(.2)
        assert 'MODEL_OBJECTS ready=1 rust=1' in boot.read_text(errors='replace'),'object service not ready'
        record['ready_observed']=time.monotonic()
        short=json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases'];assert len(short)==5
        cases=json.loads((repo/'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases']
        shape=next(c for c in cases if len(c['input_ids'])==128 and len(c['output_ids'])==128)
        record["warmup"]=request(shape,1) # excluded from timed row; includes publication cost
        record['vm_to_first_correct_token']=record['warmup']['first_token_time']-record['vm_start']
        record['vm_to_ready']=record['ready_observed']-record['vm_start']
        record['b1']=request(shape,2)
        connected=[socket.create_connection(('127.0.0.1',port),timeout=20) for _ in short]
        due=time.monotonic()+.2
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            record['mixed'] = list(pool.map(lambda x:request(x[1],10+x[0],due,connected[x[0]]),enumerate(short)))
        record['arrival_skew_seconds']=max(r['start'] for r in record['mixed'])-min(r['start'] for r in record['mixed'])
        record['stats']=control(3);assert record['stats']['live']==0 and record['stats']['admitted']==record['stats']['released']==7
        assert record['stats']['peak']==5,'mixed cohort was not concurrently admitted'
        assert record['stats']['prefix_hits']==(1 if a.prefix=='device' else 0)
        assert record['stats']['prefix_skipped']==(64 if a.prefix=='device' else 0)
        control(4)
        record['pass']=True
    except BaseException as e:
        record.update(error=repr(e),pass_=False)
    finally:
        if vm.poll() is None:
            try:ns['quit_guest'](qmp)
            except Exception:vm.kill()
        record['qemu_exit']=vm.wait(timeout=20)
        time.sleep(3)
record['after']=ns['devices']();record['pass']=record.get('pass',False) and record['qemu_exit']==0
(out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'out':str(out),**record},indent=2))
raise SystemExit(0 if record['pass'] else 1)
