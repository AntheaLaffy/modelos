"""Mixed-engine lifecycle baselines through the shared guest and HTTP client."""
import json
from contextlib import ExitStack, contextmanager
import signal
import socket
import shutil
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def request(base,path,body=None,headers=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json',**(headers or {})})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=900) as reply:
            raw=reply.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        error.msg=str(error.reason)+'; endpoint='+base+path+'; response='+error.read().decode(errors='replace')
        raise


def discard_request_body(handler):
    remaining=int(handler.headers.get('Content-Length',0))
    while remaining:
        chunk=handler.rfile.read(min(remaining,64<<10))
        if not chunk:break
        remaining-=len(chunk)


def control(base,path):
    return request(base,path,{})


class Backend:
    def __init__(self,model,root,job):
        self.model=model;self.root=root;self.job=job;self.child=None;self.ipc=None
        self.base='http://127.0.0.1:'+str(model['port'])
        self.root.mkdir(parents=True,exist_ok=True)
        inputs=json.loads((job/'inputs.json').read_text()) if (job/'inputs.json').exists() else {}
        cfg = inputs.get('perf') or inputs.get('lifecycle',{})
        self.timeline = cfg.get('timeline_capture')
        mount=cfg.get('lifecycle',{}).get('disk_mount')
        self.disk_mount=mount if isinstance(mount,str) else str(job/'lifecycle/model')

    def expand(self,value):
        return value.replace('{job}',str(self.job)).replace('{backend}',str(self.root)).replace('{model_disk}',self.disk_mount).replace('{repository}',str(ROOT))

    def start(self):
        from eval.baselines import command
        if self.child is not None:return
        for name in ('home','tmp','triton','inductor','cache'):(self.root/name).mkdir(exist_ok=True)
        if 'argv' in self.model:
            argv=[self.expand(v) for v in self.model['argv']]
            env=dict(HOME=str(self.root/'home'),TMPDIR=str(self.root/'tmp'),XDG_CACHE_HOME=str(self.root/'cache')) | {k:self.expand(v) for k,v in self.model.get('env',{}).items()}
            if self.model.get('server_config'):
                text=json.dumps(self.model['server_config'])
                (self.root/'server.json').write_text(self.expand(text)+'\n')
        else:
            argv,env=command(self.model['engine'],self.model['path'],self.root,ROOT)
            argv[argv.index('--port')+1]=str(self.model['port'])
            # A model sharing the GPU with another engine gets its own static share.
            if self.model.get('gpu_memory_utilization') is not None:
                argv[argv.index('--gpu-memory-utilization')+1]=str(self.model['gpu_memory_utilization'])
            # A scene's argv is the deployment; these are per-run options.
            argv += [str(v) for v in self.model.get('extra_argv', [])]
            if self.model['engine']=='vllm':
                if not self.model.get('together'):argv+=['--enable-sleep-mode']
        env.update({k:self.expand(v) for k,v in self.model.get('env',{}).items()})
        if self.model['engine']=='vllm':
            # Honor each deployment's short IPC namespace before ZMQ binds.
            if env.get('VLLM_RPC_BASE_PATH'):
                Path(env['VLLM_RPC_BASE_PATH']).mkdir(parents=True,exist_ok=True)
            else:
                self.ipc=tempfile.TemporaryDirectory(prefix='vllm-',dir='/run')
                env['VLLM_RPC_BASE_PATH']=self.ipc.name
        if self.model['engine']=='strata' and self.model.get('drop_page_cache'):
            # The guest's page cache may hold earlier runs' model files, which
            # is host state, not a property of this deployment. Release it
            # immediately before Strata starts so its own residency decision
            # sees the RAM a fresh boot would give it.
            os.sync()
            Path('/proc/sys/vm/drop_caches').write_text('3\n')
        if self.timeline and self.timeline.get('stages'):
            env['LD_PRELOAD']=self.timeline['stages']['library']+':'+env.get('LD_PRELOAD', '')
            env['MODELOS_STAGE_CAPTURE']=str(self.root)
        if self.model['engine']=='strata':
            hooks=self.root/'hooks';hooks.mkdir(exist_ok=True)
            shutil.copyfile(ROOT/'eval/strata/observe.py',hooks/'sitecustomize.py')
            env['STRATA_OBSERVE_OUT']=str(self.root)
            env['PYTHONPATH']=str(hooks)+':'+str(ROOT/'eval/strata')+':'+env.get('PYTHONPATH','')
            (self.root/'config.json').write_text(json.dumps(dict(fresh_prompts=True))+'\n')
        with (self.root/'server.log').open('ab') as log:
            self.child=subprocess.Popen(argv,env=dict(os.environ,**env),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+1200
        while True:
            try:
                request(self.base,self.model.get('health','/v1/models'),headers=self.model.get('headers'))
                return
            except (OSError,ValueError):
                if self.child.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Baseline readiness failed: '+str(self.root/'server.log'))
                time.sleep(.1)

    def stop(self):
        from eval.process import stop_group
        if self.child is not None:
            stop_group(self.child);self.child=None
        if self.ipc is not None:self.ipc.cleanup();self.ipc=None

    def park(self,level):
        if self.model['engine']=='vllm':control(self.base,'/sleep?level='+str(level))
        else:self.stop()

    def activate(self,level):
        if self.model['engine']!='vllm':self.start();return
        control(self.base,'/wake_up')
        if level==2:request(self.base,'/collective_rpc',dict(method='reload_weights'))

    def resources(self):
        pids=[];pending=[self.child.pid] if self.child is not None else []
        rss=0;threads={};errors=[]
        while pending:
            pid=pending.pop()
            if pid in pids:continue
            pids.append(pid)
            try:
                status=Path(f'/proc/{pid}/status').read_text().splitlines()
                rss+=int(next(x for x in status if x.startswith('VmRSS:')).split()[1])*1024
                threads[str(pid)]=int(next(x for x in status if x.startswith('Threads:')).split()[1])
                children=set()
                for task in Path(f'/proc/{pid}/task').iterdir():children.update(map(int,(task/'children').read_text().split()))
                pending.extend(children)
            except (OSError,StopIteration) as error:errors.append(repr(error))
        contexts=None;vram=None
        try:
            import pynvml
            pynvml.nvmlInit()
            try:
                device=pynvml.nvmlDeviceGetHandleByIndex(0)
                contexts=[dict(pid=p.pid,used_bytes=p.usedGpuMemory) for p in pynvml.nvmlDeviceGetComputeRunningProcesses(device) if p.pid in pids]
                values=[p['used_bytes'] for p in contexts]
                vram=sum(values) if all(value is not None for value in values) else None
            finally:pynvml.nvmlShutdown()
        except Exception as error:errors.append(repr(error))
        return dict(pids=pids,threads=threads,thread_count=sum(threads.values()),rss_bytes=rss,vram_bytes=vram,cuda_contexts=contexts,errors=errors,
            boundary='Target process tree; RSS sums shared mappings conservatively; NVML process accounting, not inferred model allocation or observed multi-model capacity')



class RestoredProcess:
    """The public restore-sibling API leaves the restored PID our child."""
    def __init__(self,pid):self.pid=pid;self.returncode=None

    def poll(self):
        if self.returncode is None:
            pid,status=os.waitpid(self.pid,os.WNOHANG)
            if pid:self.returncode=os.waitstatus_to_exitcode(status)
        return self.returncode

    def wait(self,timeout):
        deadline=time.monotonic()+timeout
        while self.poll() is None:
            if time.monotonic()>deadline:raise subprocess.TimeoutExpired('restored namespace',timeout)
            time.sleep(.02)
        return self.returncode


class CheckpointBackend(Backend):
    """Restore public CRIU images; the checkpoint and cited logs stay immutable."""
    def __init__(self,model,root,job):
        super().__init__(model,root,job)
        self.checkpoint=model['checkpoint'];self.stage=None;self.root_mount=None;self.sequence=0
        from eval.baselines import command
        _,env=command(model['engine'],model['path'],root,ROOT)
        self.environment=dict(os.environ) | env | self.checkpoint.get('environment',{})

    def tool(self,argv,name,**kwargs):
        with (self.stage/(name+'-console.log')).open('ab') as log:
            subprocess.run(list(map(str,argv)),env=self.environment,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360,**kwargs)

    def start(self):
        if self.child is not None:return
        self.stage=self.root/('restore-'+str(self.sequence));self.sequence+=1;self.stage.mkdir()
        cp=self.checkpoint
        Path('/proc/sys/kernel/io_uring_disabled').write_text('2\n')
        if self.sequence==1:
            for module in cp.get('modules',[]):self.tool([cp['modprobe'],module],'modules')
        rootfs=self.stage/'rootfs';rootfs.mkdir()
        self.tool(['/run/busybox','mount','--bind','/',rootfs],'rootfs');self.root_mount=rootfs
        argv=[cp['binary'],'restore','-L',cp['plugins'],'-D',self.expand(cp['images']),'-v4',
            '--shell-job','--tcp-established','--link-remap','--file-locks','--manage-cgroups=ignore',
            '--external','mnt[]:sm','--ghost-limit',str(cp.get('ghost_limit_bytes',64<<20)),
            '--external','mnt[perfroot]:'+str(rootfs),'-W',str(self.stage),
            '--mntns-compat-mode','--root',str(rootfs),'--restore-detached','--restore-sibling',
            '--pidfile',str(self.stage/'restored.pid'),'-o','restore.log']
        for name,mount in cp['mounts'].items():argv+=['--external','mnt['+name+']:'+self.expand(mount)]
        with ExitStack() as files:
            inherited=[]
            if cp.get('stdio'):
                # Public CRIU path inheritance reaches the new mount namespace;
                # a bind beneath an external mount does not. Only our log changes.
                stdio=cp['stdio'];working=self.stage/'server.log'
                shutil.copyfile(stdio['input'],working)
                output=files.enter_context(working.open('ab'))
                inherited.append(output.fileno())
                argv+=['--inherit-fd','fd['+str(output.fileno())+']:'+stdio['path'].lstrip('/')]
            self.tool(argv,'restore',pass_fds=tuple(inherited))
        self.child=RestoredProcess(int((self.stage/'restored.pid').read_text()))
        deadline=time.monotonic()+120
        while True:
            try:request(self.base,self.model.get('health','/v1/models'));return
            except (OSError,ValueError):
                if self.child.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Restored HTTP readiness failed: '+str(self.stage))
                time.sleep(.1)

    def stop(self):
        if self.child is not None:
            if self.child.poll() is None:os.kill(self.child.pid,signal.SIGKILL)
            self.child.wait(timeout=30);self.child=None
        if self.root_mount is not None:
            self.tool(['/run/busybox','umount',self.root_mount],'unmount-rootfs');self.root_mount=None
        self.stage=None


def block_reads():
    """Linux block counters count sectors in512-byte units, independent of LBA size."""
    devices={};errors=[]
    for device in Path('/sys/class/block').iterdir():
        if (device/'partition').exists():continue
        try:devices[device.name]=int((device/'stat').read_text().split()[2])*512
        except (OSError,ValueError,IndexError) as error:errors.append(dict(device=device.name,error=repr(error)))
    return dict(bytes_read=devices,errors=errors,boundary='Guest block-device counters; excludes9p workspace reads; includes all activity on each reported device')


def together_servers(job,mode,root):
    """Every listed model serves at once, each engine its own process and
    static GPU share, started in list order as an operator would deploy them."""
    from eval.result import save
    backends=[Backend(dict(m,together=True),root/('model-'+str(i)),job) for i,m in enumerate(mode['models'])]
    error=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            discard_request_body(self)
            try:
                if self.path=='/resources':result=[b.resources() for b in backends]
                elif self.path=='/counters':result=block_reads()
                else:raise ValueError('Unknown together operation: '+self.path)
                payload=json.dumps(result).encode();self.send_response(200)
            except Exception as failure:
                error.append(repr(failure));payload=json.dumps(dict(error=repr(failure))).encode();self.send_response(500)
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    server=HTTPServer(('0.0.0.0',mode.get('control_port',8002)),Handler);server.timeout=.2
    try:
        for backend in backends:backend.start()
        save(root/'ready.json',dict(reference_ready=True,together=[b.model['name'] for b in backends]))
        while True:
            server.handle_request()
            if error:raise RuntimeError(error[-1])
            for backend in backends:
                if backend.child is not None and backend.child.poll() is not None:raise RuntimeError('Together backend exited: '+str(backend.root))
    finally:
        server.server_close()
        for backend in backends:backend.stop()


def gpu_free_bytes():
    import pynvml
    pynvml.nvmlInit()
    try:return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).free
    finally:pynvml.nvmlShutdown()


class ReplayPool:
    """Pin each streamed response; lend capacity measured at actual park fences."""
    def __init__(self,backends,level,journal,free=gpu_free_bytes):
        self.entries={b.model['model_id']:dict(backend=b,awake=False,users=0,demand=0,last=0) for b in backends}
        self.level=level;self.journal=journal;self.free=free;self.changed=threading.Condition();self.failure=None

    def note(self,operation,key,began,**fields):
        with self.journal.open('a') as stream:
            stream.write(json.dumps(dict(operation=operation,model_id=key,start_ns=began,end_ns=time.monotonic_ns(),**fields))+'\n')

    def park(self,key,entry):
        began=time.monotonic_ns();before=self.free()
        entry['backend'].park(self.level)
        after=self.free();entry['awake']=False
        entry['demand']=max(entry['demand'],after-before)
        self.note('park',key,began,free_before=before,free_after=after,demand_bytes=entry['demand'])

    def prepare(self):
        # Match resident setup: readiness before arrivals, then retain each
        # backend in the mechanism's real parked state. Failure stays a refusal.
        for key,entry in self.entries.items():
            began=time.monotonic_ns();before=self.free();entry['backend'].start();entry['awake']=True
            entry['demand']=max(0,before-self.free())
            self.note('start',key,began,demand_bytes=entry['demand'])
            self.park(key,entry)

    @contextmanager
    def lease(self,key,deadline):
        entry=self.entries[key]
        with self.changed:
            began=time.monotonic_ns()
            while True:
                if self.failure is not None:raise RuntimeError('Lifecycle transition failed') from self.failure
                if entry['awake']:break
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Lifecycle admission deadline: '+key)
                if self.free()>=entry['demand'] or not any(e['awake'] for e in self.entries.values()):
                    before=time.monotonic_ns()
                    try:
                        entry['backend'].activate(self.level);entry['awake']=True
                        self.note('activate',key,before,queued_ns=before-began,free_after=self.free())
                    except Exception as error:
                        self.failure=error;self.note('activate_error',key,before,error=repr(error));raise
                    finally:self.changed.notify_all()
                    break
                idle=[(e['last'],k,e)for k,e in self.entries.items()if e['awake'] and not e['users']]
                if idle:
                    _,victim,other=min(idle,key=lambda item:item[0])
                    try:self.park(victim,other)
                    except Exception as error:
                        self.failure=error;self.changed.notify_all();raise
                else:self.changed.wait(remaining)
            if time.monotonic()>=deadline:raise TimeoutError('Lifecycle activation deadline: '+key)
            entry['users']+=1
        try:yield entry['backend']
        finally:
            with self.changed:
                entry['users']-=1;entry['last']=time.monotonic_ns();self.changed.notify_all()


def replay_server(pool,mode,timeout):
    """Forward original SSE bytes immediately; queue/activation stay in TTFT."""
    from urllib.parse import unquote
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            sent=False
            try:
                body=self.rfile.read(int(self.headers.get('Content-Length',0)))
                if self.path in ('/resources','/counters'):
                    result=([e['backend'].resources()for e in pool.entries.values()] if self.path=='/resources' else block_reads())
                    payload=json.dumps(result).encode();self.send_response(200)
                    self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload);return
                _,prefix,key,path=self.path.split('/',3)
                if prefix!='model':raise ValueError('Unknown lifecycle replay route')
                deadline=time.monotonic()+timeout
                with pool.lease(unquote(key),deadline) as backend:
                    headers={k:v for k,v in self.headers.items() if k.lower() not in ('host','connection','content-length','transfer-encoding')}
                    headers.update(backend.model.get('headers',{}))
                    message=urllib.request.Request(backend.base+'/'+path,data=body,headers=headers,method='POST')
                    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    try:response=opener.open(message,timeout=max(.001,deadline-time.monotonic()))
                    except urllib.error.HTTPError as error:response=error
                    with response:
                        self.send_response(response.status)
                        for name in ('Content-Type','Content-Length'):
                            value=response.headers.get(name)
                            if value is not None:self.send_header(name,value)
                        self.end_headers();sent=True
                        while chunk:=response.read1(64<<10):self.wfile.write(chunk)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as error:
                if not sent:
                    payload=json.dumps(dict(error=repr(error))).encode();self.send_response(503)
                    self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            finally:self.close_connection=True
        def log_message(self,*args):pass
    class Server(ThreadingHTTPServer):request_queue_size=socket.SOMAXCONN
    return Server(('0.0.0.0',mode.get('control_port',8002)),Handler)


def replay_servers(job,mode,root,timeout):
    from eval.result import save
    backends=[(CheckpointBackend if m.get('checkpoint') else Backend)(m,root/('model-'+str(i)),job) for i,m in enumerate(mode['models'])]
    pool=ReplayPool(backends,mode.get('level',1),root/'transitions.jsonl')
    server=replay_server(pool,mode,timeout);server.timeout=.2
    try:
        pool.prepare()
        save(root/'ready.json',dict(reference_ready=True,parked=list(pool.entries)))
        while True:
            server.handle_request()
            for backend in backends:
                if backend.child is not None and backend.child.poll() is not None:raise RuntimeError('Replay backend exited: '+str(backend.root))
    finally:
        server.server_close()
        for backend in backends:backend.stop()


def recorded_together(job,cfg,activation):
    """Use the same recorded-arrival client and per-model SLO as ModelOS."""
    from urllib.parse import urlsplit,quote
    from eval.result import save
    mode=cfg['lifecycle'];host=urlsplit(activation['base']).hostname
    routes={key:dict(url=f"http://{host}:{m['port']}/v1/"+('chat/completions' if m.get('api')=='chat' else 'completions'),
        model=served,engine=m['engine'],protocol='openai-chat' if m.get('api')=='chat' else 'openai')
        for m in mode['models'] for key,served in m.get('served_models',{m['model_id']:m['served_model']}).items()}
    if not mode.get('together'):
        for key,route in routes.items():
            api=route['url'].split('/v1/',1)[1]
            route['url']=f"http://{host}:{mode.get('control_port',8002)}/model/{quote(key,safe='')}/v1/{api}"
    first=next(iter(routes.values()))
    config=dict(engine='mixed',protocol='openai',model=first['model'],url=first['url'],
        replay=mode['corpus'],replay_time_scale=mode.get('replay_time_scale',1),model_map=routes,
        # The same per-model SLO and recorded-agent pacing as a ModelOS scene (eval/perf.py): the
        # client judges and sends each request's deadline by them. RQ1's baseline scenes keep the
        # block in `lifecycle` (and at the top); without it they were judged by the fixed tiers.
        slo=mode.get('slo',cfg.get('slo')),
        closed_clients=bool(mode.get('closed_clients',cfg.get('closed_clients'))),
        think_s=float(mode.get('think_s',cfg.get('think_s')) or 0),
        allow_missing_reference=True,diagnostic=True,timeout_ms=cfg.get('request_timeout_ms',120000),
        qemu_pids=activation.get('qemu_pids',[]),launcher_manifest=activation.get('launcher'),
        headers=cfg.get('headers',{}),output=str(job/'requests.json'),raw_output=str(job/'requests-observed.jsonl'))
    save(job/'requests-config.json',config)
    controller=f"http://{host}:{mode.get('control_port',8002)}"
    before=control(controller,'/counters')
    with (job/'requests.log').open('w')as log:
        rc=subprocess.run([str(job/'loadgen'),str(job/'requests-config.json')],stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:raise RuntimeError('Recorded mixed replay client failed; see requests.log')
    measured=json.loads((job/'requests.json').read_text())
    result=dict(pass_=measured['complete']==measured['requests'],diagnostic=True,measurements=measured,
        resources=control(controller,'/resources'),block_reads_before=before,block_reads_after=control(controller,'/counters'),
        deployment_models=mode['models'],boundary='Same recorded-arrival HTTP/SSE client, deadline, due-time TTFT/TPOT and per-model SLO as ModelOS; private resident processes or pinned lifecycle streams (queue, wake/restore and full response included). Chat counts from actual usage; coalesced/ID-unavailable streams explicitly retained. Setup refusal is not replay completion.')
    save(job/'lifecycle/together.json',result)
    return result


def together(job,cfg,activation):
    """Replay one corpus across the engines serving together. Rows route by
    model_id; each request is OpenAI streaming HTTP through SGLang's client
    (chat for a chat-only engine, else completions of the raw text)."""
    if cfg['lifecycle'].get('recorded_replay'):return recorded_together(job,cfg,activation)
    import asyncio
    from urllib.parse import urlsplit
    from eval.result import save
    from eval.strata.http_client import upstream
    mode=cfg['lifecycle'];host=urlsplit(activation['base']).hostname
    scale=float(mode.get('replay_time_scale',1))
    route={m['model_id']:m for m in mode['models']}
    rows=[json.loads(line) for line in Path(mode['corpus']).read_text().split('\n') if line.strip()]
    sampling={'temperature':0,'seed':42,'presence_penalty':0,'frequency_penalty':0,'repetition_penalty':1}
    # The upstream completions reader indexes choices[0] of every chunk, so the
    # usage-only final chunk is requested from chat engines only.
    chat={'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},
          'stream_options':{'include_usage':True}}
    async def one(row,begin):
        m=route[row['model_id']];base=f"http://{host}:{m['port']}"
        delay=begin+row['arrival_ns']/1e9*scale-time.monotonic()
        if delay>0:await asyncio.sleep(delay)
        is_chat=m.get('api','completions')=='chat'
        request=upstream.RequestFuncInput(prompt=row['text'],
            api_url=base+('/v1/chat/completions' if is_chat else '/v1/completions'),
            prompt_len=row['input_tokens'],output_len=row['output_tokens'],model=m['served_model'],
            lora_name='',image_data=None,extra_request_body=dict(sampling,**(chat if is_chat else {})))
        due=time.monotonic()
        result=await (upstream.async_request_openai_chat_completions if is_chat else upstream.async_request_openai_completions)(request)
        return dict(case_id=row['case_id'],model_id=row['model_id'],engine=m['engine'],arrival_s=row['arrival_ns']/1e9*scale,
            due_s=due-begin,success=result.success,error=result.error,output_tokens=result.output_len,
            ttft_ms=result.ttft*1e3 if result.ttft else None,latency_ms=result.latency*1e3,
            tpot_ms=(result.latency-result.ttft)*1e3/(result.output_len-1) if result.success and result.output_len>1 else None,
            itl_ms=[x*1e3 for x in result.itl],text=result.generated_text)
    async def replay():
        begin=time.monotonic()+.5
        return await asyncio.gather(*(one(row,begin) for row in rows))
    controller=f"http://{host}:{mode.get('control_port',8002)}"
    before=control(controller,'/counters')
    measured=asyncio.run(replay())
    after=control(controller,'/counters')
    resources=control(controller,'/resources')
    result=dict(pass_=all(r['success'] and r['output_tokens']==row['output_tokens'] for r,row in zip(measured,rows)),
        diagnostic=True,requests=measured,resources=resources,block_reads_before=before,block_reads_after=after,
        models=[dict(name=m['name'],engine=m['engine'],model_id=m['model_id'],gpu_memory_utilization=m.get('gpu_memory_utilization')) for m in mode['models']],
        boundary='Engines serving together in one guest on one GPU, each its own process and static GPU share; OpenAI '
                 'streaming HTTP/SSE over the tap TCP through SGLang\'s Python client on the host; arrivals replayed '
                 'from the corpus; each model\'s own server logs keep its counters.')
    save(job/'lifecycle/together.json',result)
    return result


def servers(job):
    from eval.process import own_descendants
    from eval.result import save
    own_descendants()
    inputs=json.loads((job/'inputs.json').read_text())
    mode=(inputs.get('perf') or inputs['lifecycle'])['lifecycle']
    root=job/'lifecycle';root.mkdir(exist_ok=True)
    if mode.get('together'):return together_servers(job,mode,root)
    if mode.get('recorded_replay'):
        cfg=inputs.get('perf') or inputs['lifecycle']
        return replay_servers(job,mode,root,cfg.get('request_timeout_ms',120000)/1000)
    active=Backend(mode['models'][0],root/'active',job)
    target_type=CheckpointBackend if mode['models'][1].get('checkpoint') else Backend
    target=target_type(mode['models'][1],root/'target',job)
    level=mode.get('level',1)
    error=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            discard_request_body(self)
            try:
                before=time.monotonic_ns()
                if self.path in ('/begin','/park'):
                    target.park(level)
                    parked=target.resources()
                    with (root/'idle-cost.jsonl').open('a') as journal:journal.write(json.dumps(parked)+'\n')
                    save(root/'idle-cost.json',parked)
                    active.start();result=dict(parked_target=parked)
                elif self.path=='/prepare':
                    from eval.cold import evict
                    files=[];errors=[]
                    for path in target.model.get('guest_cold_files',[]):
                        path=Path(target.expand(path))
                        for file in (path.rglob('*') if path.is_dir() else [path]):
                            if file.is_dir():continue
                            try:files.append(evict(file))
                            except OSError as failure:errors.append(dict(path=str(file),error=repr(failure)))
                    result=dict(files=files,errors=errors)
                elif self.path=='/counters':result=block_reads()
                elif self.path=='/resources':result=target.resources()
                elif self.path=='/activate':
                    active.stop();stopped=time.monotonic_ns()
                    target.activate(level);awake=time.monotonic_ns()
                    result=dict(park_active_ns=stopped-before,activate_target_ns=awake-stopped)
                else:raise ValueError('Unknown lifecycle operation: '+self.path)
                payload=json.dumps(result).encode();self.send_response(200)
            except Exception as failure:
                error.append(repr(failure));payload=json.dumps(dict(error=repr(failure))).encode();self.send_response(500)
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    server=HTTPServer(('0.0.0.0',mode.get('control_port',8002)),Handler);server.timeout=.2
    try:
        target.start()
        save(root/'ready.json',dict(reference_ready=True))
        # The host launcher owns guest termination. A published client result
        # precedes host process exit and must not make guest PID1 exit first.
        while True:
            server.handle_request()
            if error:raise RuntimeError(error[-1])
            for backend in (active,target):
                if backend.child is not None and backend.child.poll() is not None:raise RuntimeError('Lifecycle backend exited: '+str(backend.root))
    finally:
        server.server_close();target.stop();active.stop()


def target_request(job, base, model, case, index):
    if model['engine']=='strata':
        import asyncio
        from eval.strata.http_client import cohort
        root=job/'lifecycle';root.mkdir(exist_ok=True)
        (root/'config.json').write_text(json.dumps(dict(fresh_prompts=True))+'\n')
        row=asyncio.run(cohort([dict(case,output_tokens=1)],model['served_model'],base,root))
        actual=row['requests'][0]
        result=dict(protocol_completed=len(actual['output_ids'])==1,
                    output_texts=[actual['sglang_client']['generated_text']])
        # Upstream start_time and TTFT use the host CLOCK_MONOTONIC clock.
        first=int((actual['started']+actual['ttft_s'])*1e9)
        from eval.result import save
        save(root/('target-'+str(index)+'.json'),row)
        return result,actual['output_ids'],first
    from eval.boundary import measure
    first=[]
    backend='sglang' if model['engine'].startswith('sglang') else 'vllm'
    result,ids=measure(base,[case],len(case['input_ids']),1,job/'lifecycle/harness.jsonl',
        'activation-'+str(index),backend=backend,model_name=model.get('served_model','perf'),
        cache_policy='preflushed',on_first_token=first.append)
    return result,ids[0],first[0] if first else None


def run(job,cfg,activation):
    from eval.boundary import original_worker
    from eval.cold import evict
    from eval.result import save
    from urllib.parse import urlsplit
    if cfg['lifecycle'].get('together'):return together(job,cfg,activation)
    if cfg['lifecycle'].get('recorded_replay'):return recorded_together(job,cfg,activation)
    mode=cfg['lifecycle'];active,target=mode['models'];samples=mode.get('samples',5)
    backend='sglang' if target['engine'].startswith('sglang') else 'vllm'
    host=urlsplit(activation['base']).hostname
    target_base=f"http://{host}:{target['port']}";active_base=f"http://{host}:{active['port']}"
    controller=f"http://{host}:{mode.get('control_port',8002)}"
    cases=[]
    with Path(target['corpus']).open() as corpus:
        for line in corpus:
            case=json.loads(line)
            if len(case['input_ids'])==128:cases.append(dict(case,output_tokens=1))
            if len(cases)==samples:break
    if target['engine']=='strata':
        references=[]
        for index,case in enumerate(cases):
            measured,ids,_=target_request(job,target_base,target,case,'reference-'+str(index))
            references.append(dict(case,output_ids=ids,output_text=measured['output_texts'][0]))
    else:
        references=[dict(case,**original_worker(target_base,case,backend=backend,model_name=target.get('served_model','perf'))) for case in cases]
    control(controller,'/begin')
    rows=[]
    with Path(active['corpus']).open() as corpus:active_case=json.loads(next(corpus))
    for index,case in enumerate(references):
        # An actual completed A request immediately precedes activation.
        active_reply=request(active_base,'/v1/chat/completions',dict(model=active['served_model'],messages=[dict(role='user',content=active_case['text'])],temperature=0,max_tokens=1,stream=False,reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=False)),active.get('headers'))
        active_count=active_reply.get('usage',{}).get('completion_tokens')
        cold=[evict(path) for path in target.get('cold_files',[])] if mode.get('level')==2 or target['engine']!='vllm' else []
        guest_cold=control(controller,'/prepare')
        before_io=control(controller,'/counters')
        begin=time.monotonic_ns();phases=control(controller,'/activate');ready=time.monotonic_ns()
        measured,actual,first=target_request(job,target_base,target,case,index)
        after_io=control(controller,'/counters')
        expected=case['output_ids']
        mismatch=abs(len(actual)-len(expected))+sum(a!=b for a,b in zip(actual,expected)) if actual is not None else None
        row=dict(sample=index,activation_to_first_ns=first-begin if first else None,control_to_ready_ns=ready-begin,completed=measured['protocol_completed'],active_completed_tokens=active_count,
            token_mismatches=mismatch,token_mismatch_rate=mismatch/max(len(actual),len(expected)) if mismatch is not None else None,text_mismatch=measured['output_texts'][0]!=case['output_text'],output_ids=actual,output_text=measured['output_texts'][0],cold_files=cold,guest_cold_files=guest_cold,block_reads_before=before_io,block_reads_after=after_io,block_read_bytes={name:value-before_io['bytes_read'][name] for name,value in after_io['bytes_read'].items() if name in before_io['bytes_read']},**phases)
        rows.append(row);save(job/'lifecycle/activation.json',dict(samples=rows,requested_samples=samples,available_inputs=len(cases),completed_samples=sum(r['completed'] for r in rows),active_model=active['name'],target_model=target['name']))
        if not measured['protocol_completed']:raise RuntimeError('Incomplete lifecycle output count')
        if index+1<len(references):control(controller,'/park')
    return dict(pass_=True,diagnostic=True,lifecycle=rows,requested_samples=samples,available_inputs=len(cases),completed_samples=sum(r['completed'] for r in rows),active_model=active['name'],target_model=target['name'],idle_cost=json.loads((job/'lifecycle/idle-cost.json').read_text()),idle_cost_samples=[json.loads(line) for line in (job/'lifecycle/idle-cost.jsonl').read_text().splitlines()],
        boundary='Canonical tap TCP, 128/1 upstream SGLang HTTP/SSE client. The active model completes a production chat request before trigger; stopping it and target wake/reload/fresh start are reported separately. Includes A stop; no simultaneous-serving SLO or retained-A claim. Each output mismatch is an observation.')


if __name__=='__main__':
    job=Path(sys.argv[1])
    try:servers(job)
    except BaseException as error:
        from eval.result import save
        save(job/'lifecycle/ready.json',dict(error=repr(error)))
        raise
