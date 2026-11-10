#!/usr/bin/env python3
"""Bounded existing-engine disk experiment, in a RAM-limited Linux guest.

Only the guest page cache is dropped. The private QEMU disk uses cache=none.
CPU, storage busy time and CUDA work can overlap; never add their durations.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import threading
import time

import aiohttp
import psutil
from bench import Meter, save, percentile, host_cpu_snapshot, host_cpu_result

BASE=Path('/tmp/modelos-perf')
MODEL=Path('/tmp/offload')
URL='http://127.0.0.1:8091'

def snapshot(pid):
    p=Path(f'/proc/{pid}')
    value={'realtime_ns':time.time_ns(),'monotonic':time.monotonic(),
        'meminfo':Path('/proc/meminfo').read_text(),'disk_stat':list(map(int,Path('/sys/block/vda/stat').read_text().split()))}
    for name in ('status','io','smaps_rollup'):
        try:value[name]=(p/name).read_text()
        except OSError:value[name]=None
    threads=[];unreadable=[]
    for task in (p/'task').iterdir():
        try:
            text=(task/'stat').read_text();f=text[text.rfind(')')+2:].split()
            threads.append({'tid':int(task.name),'comm':(task/'comm').read_text().strip(),
                'user_ticks':int(f[11]),'system_ticks':int(f[12]),'minor_faults':int(f[7]),'major_faults':int(f[9])})
        except OSError as error:
            # A thread that exited mid-scan cannot contribute to the delta;
            # name it so the CPU split is not silently short.
            unreadable.append(dict(tid=task.name,error=repr(error)))
    value['threads']=threads;value['threads_unreadable']=unreadable
    return value

def delta(before,after):
    a,b=before['disk_stat'],after['disk_stat'];hz=os.sysconf('SC_CLK_TCK')
    old={t['tid']:t for t in before['threads']};cpu={'expert':0,'reader':0,'other':0}
    for t in after['threads']:
        p=old.get(t['tid'],{'user_ticks':0,'system_ticks':0})
        category='expert' if t['comm'].startswith('oominf-expert') else 'reader' if t['comm'].startswith('oominf-read') else 'other'
        cpu[category]+=(t['user_ticks']+t['system_ticks']-p['user_ticks']-p['system_ticks'])/hz
    return {'guest_block_read_bytes':(b[2]-a[2])*512,'guest_read_requests':b[0]-a[0],
        'guest_disk_read_seconds_sum':(b[3]-a[3])/1000,'guest_disk_busy_seconds':(b[9]-a[9])/1000,
        'guest_disk_weighted_io_seconds':(b[10]-a[10])/1000,'cpu_seconds_by_thread_role':cpu,
        'limits':'Block reads include engine metadata and all model regions, not only experts. Read service-time sum can exceed wall time. CPU thread-role counters do not measure stalled wall time.'}

async def stats(session):
    async with session.get(URL+'/v1/stats') as r:
        body=await r.text()
        return {'status':r.status,'body':json.loads(body) if r.status==200 else body}

async def request(session,text,output):
    body={'model':'flash-perf','messages':[{'role':'user','content':text}],
        'max_tokens':output,'temperature':0,'stream':True,'stream_options':{'include_usage':True},
        'chat_template_kwargs':{'enable_thinking':False}}
    submitted=time.monotonic();events=[];usage=None;pieces=[];error=None
    try:
        async with session.post(URL+'/v1/chat/completions',json=body) as response:
            if response.status!=200:raise RuntimeError(f'{response.status}: '+await response.text())
            async for raw in response.content:
                line=raw.decode().strip()
                if not line.startswith('data:') or line=='data: [DONE]':continue
                obj=json.loads(line[5:]);usage=obj.get('usage') or usage
                for choice in obj.get('choices',[]):
                    d=choice.get('delta',{});part=(d.get('content') or '')+(d.get('reasoning_content') or '')
                    if part:events.append(time.monotonic());pieces.append(part)
                if obj.get('error'):raise RuntimeError(str(obj['error']))
    except Exception as exc:error=repr(exc)
    done=time.monotonic()
    return {'sent':submitted,'done':done,'ttft_seconds':events[0]-submitted if events else None,
        'stream_event_times':events,'usage':usage,'text':''.join(pieces),'error':error,
        'ttft_boundary':'Immediately before HTTP submission through first nonempty generated content/reasoning SSE; empty role frames excluded',
        'itl_note':'Streaming text chunks are not guaranteed single-token events; exact ITL unavailable'}

def fio(out):
    root=BASE/'fio-root';env=dict(os.environ)
    env['LD_LIBRARY_PATH']=str(root/'usr/lib/x86_64-linux-gnu')+':'+str(root/'usr/lib/x86_64-linux-gnu/ceph')+':'+env.get('LD_LIBRARY_PATH','')
    for depth in (1,32):
        cmd=[str(root/'usr/bin/fio'),'--name=readonly-model-randread','--filename='+str(MODEL/'experts.bin'),
             '--readonly','--rw=randread','--bs=4k','--direct=1','--ioengine=libaio','--iodepth='+str(depth),
             '--size=4G','--time_based','--runtime=15','--randrepeat=1','--group_reporting','--output-format=json']
        result=subprocess.run(cmd,capture_output=True,text=True,env=env)
        save(out/f'fio-qd{depth}.json',{'command':cmd,'returncode':result.returncode,'stderr':result.stderr,
             'result':json.loads(result.stdout) if result.returncode==0 else result.stdout})
        assert result.returncode==0,result.stderr

async def run(args):
    fio(args.out)
    binary=BASE/'oom-target/release/oominf'
    save(args.out/'boundary.json',{'machine':'g485 / modelos-vfio / RTX 5090 VFIO','date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'host_ram_mib':30000,'no_swap':Path('/proc/swaps').read_text(),'meminfo':Path('/proc/meminfo').read_text(),
        'memlock_limit_bytes':resource.getrlimit(resource.RLIMIT_MEMLOCK),'mounts':Path('/proc/mounts').read_text(),
        'precision':'source NVFP4 experts, FP8 PLE, BF16 dense; --dense fp8 storage, --expert-precision bf16 and --attention-precision bf16 for prefill; decode attention fp32; K8V6 KV',
        'request_path':'loopback TCP HTTP chat, client text JSON; engine tokenizer/chat template included',
        'disk_path':'/tmp/modelos-perf/disks/flashnext.raw on Workspace container root filesystem; QEMU cache=none -> guest ext4 /tmp/offload',
        'cache_note':'cold means guest drop_caches after model load/probe. Engine tier caches from startup are recorded, not claimed empty. Warm repeats include possible prefix reuse; usage.cached_tokens retained.'})
    cmd=[str(binary),'serve','--model',str(MODEL),'--host','127.0.0.1','--port','8091','--served-model-name','flash-perf',
        '--max-context','8192','--max-streams','4','--max-queued','16','--host-reserve-gib','8',
        '--vram-reserve-gib','2','--host-compute','6','--host-threads','12','--experts','tiered',
        '--dense','fp8','--expert-precision','bf16','--attention-precision','bf16','--io','auto']
    if os.getenv('PERF_FLASH_AUTO')=='1':
        i=cmd.index('--host-compute');del cmd[i:i+2]
    nsys_mode=os.getenv('PERF_TOOL')=='nsys';target=cmd[:]
    if nsys_mode:
        nsys='/tmp/modelos-perf/nsys/opt/nvidia/nsight-systems/2026.3.2/target-linux-x64/nsys'
        os.environ['NSYS_TMPDIR']=str(args.raw/'nsys-temp');(args.raw/'nsys-temp').mkdir(exist_ok=True)
        cmd=[nsys,'profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node',
            '--force-overwrite=true','-o',str(args.raw/'oominf-nsys'),*cmd]
    save(args.out/'server-command.json',cmd)
    with (args.out/'server.log').open('w') as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
                unreachable=None
                while True:
                    if server.poll() is not None:raise RuntimeError(f'Engine exited {server.returncode} before readiness: {unreachable}; inspect server.log')
                    try:
                        async with session.get(URL+'/health',timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status==200:break
                            unreachable=f'health returned HTTP {r.status}'
                    except (aiohttp.ClientError,asyncio.TimeoutError) as error:unreachable=repr(error)
                    await asyncio.sleep(1)
                pids=[p.pid for p in psutil.Process(server.pid).children(recursive=True) if p.name()=='oominf'] if nsys_mode else [server.pid]
                assert len(pids)==1,pids
                pid=pids[0];save(args.out/'startup-stats.json',await stats(session))
                rows=[]
                for length in ((512,) if nsys_mode else (64,512,2048)):
                    for batch in (1,4):
                        # Text length is approximate; actual tokenizer count comes from API usage.
                        text=('Explain how an operating system manages memory and storage. '*length)[:length*4]
                        for cache in ('guest-page-cache-cold','warm-repeat'):
                            if cache.startswith('guest'):
                                os.sync();Path('/proc/sys/vm/drop_caches').write_text('3\n')
                            before_stats=await stats(session);before=snapshot(pid);hb=host_cpu_snapshot(args)
                            peak={'rss_bytes':0,'locked_kib':0,'pinned_kib':0};stop=threading.Event()
                            sample_errors=[]
                            def sample():
                                while not stop.is_set():
                                    try:
                                        peak['rss_bytes']=max(peak['rss_bytes'],psutil.Process(pid).memory_info().rss)
                                        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                                            for field,label in (('VmLck:','locked_kib'),('VmPin:','pinned_kib')):
                                                if line.startswith(field):peak[label]=max(peak[label],int(line.split()[1]))
                                    except (OSError,psutil.Error) as error:
                                        # An unread sample is a missing peak, not
                                        # evidence that the peak stayed low.
                                        sample_errors.append(repr(error))
                                    stop.wait(.1)
                            thread=threading.Thread(target=sample,daemon=True);thread.start()
                            try:
                                with Meter() as meter:
                                    start=time.monotonic();start_ns=time.time_ns()
                                    records=await asyncio.gather(*(request(session,f'Case {length}/{batch}/{i}. '+text,16) for i in range(batch)))
                                    end_ns=time.time_ns();elapsed=time.monotonic()-start
                            finally:stop.set();thread.join()
                            after=snapshot(pid);after_stats=await stats(session)
                            tokens=sum((r['usage'] or {}).get('completion_tokens',0) for r in records)
                            prompt_tokens=sum((r['usage'] or {}).get('prompt_tokens',0) for r in records)
                            row={'approx_prompt_tokens':length,'max_output_tokens':16,'batch':batch,'cache':cache,
                                'measurement_elapsed_seconds':elapsed,'traffic_start_realtime_ns':start_ns,'traffic_end_realtime_ns':end_ns,
                                'output_tokens':tokens,'prompt_tokens':prompt_tokens,'tokens_per_second':tokens/elapsed,
                                'prompt_tokens_per_second':prompt_tokens/elapsed,'ttft_p50_seconds':percentile([r['ttft_seconds'] for r in records if r['ttft_seconds'] is not None],.5),
                                'ttft_p99_seconds':percentile([r['ttft_seconds'] for r in records if r['ttft_seconds'] is not None],.99),
                                'requests':records,'before':before,'after':after,'counters_delta':delta(before,after),
                                'engine_stats_before':before_stats,'engine_stats_after':after_stats,'memory_peak':peak,
                                'memory_peak_unread_samples':len(sample_errors),
                                'memory_peak_first_error':sample_errors[0] if sample_errors else None,'nvml':meter.summary()}
                            row.update(host_cpu_result(hb,host_cpu_snapshot(args),tokens))
                            rows.append(row);save(args.out/'metrics.json',rows)
                            with (args.raw/'meter.jsonl').open('a') as f:f.write(json.dumps({'row':len(rows)-1,'samples':meter.rows})+'\n')
                            print('PERF_FLASH_ROW',length,batch,cache,tokens,elapsed,flush=True)
                            assert all(not r['error'] and r['usage'] for r in records),records
        finally:
            if server.poll() is None:
                if nsys_mode:
                    for p in psutil.Process(server.pid).children(recursive=True):
                        if p.name()=='oominf':p.terminate()
                else:os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=120)
                except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
    if nsys_mode:
        os.environ['PATH']='/tmp/modelos-perf/nsys/opt/nvidia/nsight-systems/2026.3.2/host-linux-x64:'+os.environ['PATH']
        os.environ['QT_QPA_PLATFORM']='offscreen'
        result=subprocess.run([nsys,'export','--type','sqlite','--ts-normalize=true','--force-overwrite=true',
            '--output',str(args.raw/'oominf-nsys.sqlite'),str(args.raw/'oominf-nsys.nsys-rep')],capture_output=True,text=True)
        save(args.out/'nsys-export.json',{'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--backend',choices=['oominf']);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--raw',type=Path,required=True)
    asyncio.run(run(parser.parse_args()))
