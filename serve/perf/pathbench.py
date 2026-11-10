#!/usr/bin/env python3
"""Whole-path observations: client wall time, server counters and native Kineto.

CPU/GPU/copy/launch intervals overlap. These are observations, not an additive
critical-path decomposition. No residual is silently assigned to the OS.
"""
import asyncio
import json
import os
from pathlib import Path
import signal
import re
import subprocess
import time

import aiohttp
import psutil
from bench import MODEL, Meter, cpu_tree, host_cpu_snapshot, host_cpu_result, prompts, request, save, summarize


def counters(pid):
    result={'clock_monotonic_ns':time.monotonic_ns(),'clock_realtime_ns':time.time_ns(),
            'minor_faults':0,'major_faults':0,'voluntary_context_switches':0,'involuntary_context_switches':0,
            'vmstat':{},'processes':[],'unreadable':[],'vm_locked_kib':0,'vm_pinned_kib':0,'tcp_snmp':{},'tcp_snmp_error':None,
            'user_cpu_seconds':0,'system_cpu_seconds':0}
    try:procs=[psutil.Process(pid)]+psutil.Process(pid).children(recursive=True)
    except psutil.Error as error:result['unreadable'].append(dict(pid=pid,error=repr(error)));procs=[]
    for p in procs:
        try:
            text=Path(f'/proc/{p.pid}/stat').read_text();fields=text[text.rfind(')')+2:].split()
            result['minor_faults']+=int(fields[7]);result['major_faults']+=int(fields[9])
            switches=p.num_ctx_switches()
            result['voluntary_context_switches']+=switches.voluntary
            result['involuntary_context_switches']+=switches.involuntary
            result['processes'].append(p.pid)
            cpu=p.cpu_times();result['user_cpu_seconds']+=cpu.user;result['system_cpu_seconds']+=cpu.system
            status=Path(f'/proc/{p.pid}/status').read_text()
            for line in status.splitlines():
                if line.startswith('VmLck:'):result['vm_locked_kib']+=int(line.split()[1])
                if line.startswith('VmPin:'):result['vm_pinned_kib']+=int(line.split()[1])
        except (OSError,psutil.Error) as error:
            # A process that exited between sampling and reading leaves this
            # sample short of it; say which one rather than understating totals.
            result['unreadable'].append(dict(pid=p.pid,error=repr(error)))
    for line in Path('/proc/vmstat').read_text().splitlines():
        k,v=line.split()
        if k in ('pgfault','pgmajfault','pswpin','pswpout','nr_mlock','nr_foll_pin_acquired','nr_foll_pin_released'):result['vmstat'][k]=int(v)
    lines=Path('/proc/net/snmp').read_text().splitlines()
    for a,b in zip(lines,lines[1:]):
        if a.startswith('Tcp:') and b.startswith('Tcp:'):
            try:result['tcp_snmp']=dict(zip(a.split()[1:],map(int,b.split()[1:])))
            except ValueError as error:result['tcp_snmp_error']=repr(error)
    return result


def client_trace_config():
    config=aiohttp.TraceConfig()
    for name in ('on_request_start','on_request_headers_sent','on_request_chunk_sent','on_connection_queued_start',
                 'on_connection_queued_end','on_connection_create_start','on_connection_create_end','on_connection_reuseconn'):
        async def observe(session,context,params,event=name):
            if context.trace_request_ctx is not None:
                context.trace_request_ctx.setdefault(event,[]).append({'monotonic':time.monotonic(),
                    'chunk_bytes':len(params.chunk) if hasattr(params,'chunk') else None})
        getattr(config,name).append(observe)
    return config


async def engine_metrics(session):
    """Native histogram sums/counts; never infer per-request values if counts mismatch."""
    async with session.get('http://127.0.0.1:8000/metrics') as response:
        text=await response.text()
        if response.status!=200:return {'status':response.status,'values':{}}
    values={}
    for line in text.splitlines():
        match=re.match(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{.*\})?\s+([-+0-9.eE]+)(?:\s|$)',line)
        if not match:continue
        key,value=match.groups()
        if key.endswith(('_sum','_count')) and any(x in key for x in ('queue_time','request_latency','prefill_time','decode_time','inference_time','first_token')):
            values[key]=values.get(key,0)+float(value)
    return {'status':200,'values':values}


async def serving(args):
    offload=os.getenv('PERF_SUITE')=='offload'
    nsys_mode=os.getenv('PERF_TOOL')=='nsys'
    traffic_only=os.getenv('PERF_TRAFFIC_ONLY')=='1'
    prefill=os.getenv('PERF_SUITE')=='prefill'
    batches=(1,4) if prefill else (1,16)
    context='8192' if prefill else '4096'
    budget='8192';python=os.sys.executable
    if args.backend=='llama':
        lib=Path('/tmp/modelos-perf/llama')
        os.environ['LD_LIBRARY_PATH']=str(lib/'llama-b12032')+':'+str(lib/'cudart-llama-b12032-bin-ubuntu-cuda-12.8-x64')+':'+os.getenv('LD_LIBRARY_PATH','')
        cmd=[str(lib/'llama-b12032/llama-server'),'-m','/tmp/modelos-perf/models/qwen3-8b-bf16.gguf',
            '--alias','perf','--host','127.0.0.1','--port','8000','--n-gpu-layers','24','--parallel','16',
            '--ctx-size','65536','--threads','4','--batch-size','2048','--ubatch-size','512','--flash-attn','on']
    elif args.backend=='vllm':
        cmd=[python,'-m','vllm.entrypoints.openai.api_server','--model',MODEL,'--served-model-name','perf',
             '--host','127.0.0.1','--port','8000','--dtype','bfloat16','--max-model-len',context,
             '--max-num-seqs','128','--max-num-batched-tokens',budget,'--gpu-memory-utilization','0.85',
             '--profiler-config',json.dumps({'profiler':'cuda'} if nsys_mode else {'profiler':'torch','torch_profiler_dir':str(args.raw/'profile'),
                 'torch_profiler_with_stack':True,'torch_profiler_record_shapes':True,'torch_profiler_with_memory':True})]
    elif args.backend=='trtllm':
        cmd=[python,str(Path(__file__).with_name('trt-entry.py')),MODEL,'--host','127.0.0.1','--port','8000',
             '--backend','pytorch','--max_batch_size','128','--max_num_tokens',budget,'--max_seq_len',context,'--enable_chunked_prefill']
    else:
        cmd=[python,'-m','sglang.launch_server','--model-path',MODEL,'--served-model-name','perf',
             '--host','127.0.0.1','--port','8000','--dtype','bfloat16','--context-length',context,
             '--mem-fraction-static','0.85','--max-running-requests','128','--chunked-prefill-size',budget,
             '--attention-backend','triton']
        if nsys_mode:cmd+=['--enable-metrics']
    if offload and args.backend in ('vllm','sglang'):
        if os.getenv('PERF_PREFETCH')=='1':
            cmd+=['--offload-group-size','3','--offload-num-in-group','1','--offload-prefetch-step','1']
        else:cmd+=['--cpu-offload-gb',os.getenv('PERF_OFFLOAD_GB','4')]
    if os.getenv('PERF_PRECISION')=='nvfp4' and args.backend=='vllm':
        # Public ModelOpt 0.33 checkpoint omits the dispatch tag. Preserve its
        # weights/config and make the metadata repair visible in the command.
        quant=json.loads((Path(MODEL)/'config.json').read_text())['quantization_config']
        quant['quant_method']='modelopt'
        cmd+=['--quantization','modelopt_fp4','--hf-overrides',json.dumps({'quantization_config':quant})]
    if os.getenv('PERF_KV_BF16')=='1':cmd+=['--kv-cache-dtype','bfloat16']
    target_cmd=cmd[:]
    if nsys_mode:
        nsys='/tmp/modelos-perf/nsys/opt/nvidia/nsight-systems/2026.3.2/target-linux-x64/nsys'
        os.environ['PATH']='/tmp/modelos-perf/nsys/opt/nvidia/nsight-systems/2026.3.2/host-linux-x64:'+os.environ['PATH']
        os.environ['QT_QPA_PLATFORM']='offscreen'
        os.environ['NSYS_TMPDIR']=str(args.raw/'nsys-temp')
        (args.raw/'nsys-temp').mkdir(exist_ok=True)
        cmd=[nsys,'profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--force-overwrite=true',
             '-o',str(args.raw/(args.backend+'-nsys')),*cmd]
        if args.backend not in ('llama','trtllm'):cmd[2:2]=['--capture-range=cudaProfilerApi','--capture-range-end=stop','--kill=none']
    save(args.out/'server-command.json',cmd)
    save(args.out/'path-boundary.json',{'suite':os.getenv('PERF_SUITE'),'tokenizer':'pretokenized input IDs; no input tokenizer in measured path; TRT explicitly detokenize=false, token-ID output' if args.backend=='trtllm' else 'pretokenized input IDs; no input tokenizer in measured path; native server detokenization retained',
        'request_path':'client in same Linux guest, HTTP over loopback TCP; aiohttp JSON encode/send through final SSE receive',
        'allocation_counters':'/proc/PID/stat minflt/majflt for sampled server process tree; /proc/vmstat guest-wide; faults are counts, not fault service durations',
        'profiling':'native torch/Kineto, separate fresh prompt batch after uninstrumented matrix; records client realtime/monotonic endpoints for alignment',
        'pinned_allowance_bytes':__import__('resource').getrlimit(__import__('resource').RLIMIT_MEMLOCK),
        'meminfo':Path('/proc/meminfo').read_text(),'pcie_speed':Path('/sys/bus/pci/devices/0000:01:00.0/current_link_speed').read_text() if Path('/sys/bus/pci/devices/0000:01:00.0/current_link_speed').exists() else None})
    with (args.out/'server.log').open('w') as log:
        startup_begin=time.monotonic()
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200),trace_configs=[client_trace_config()]) as session:
                unreachable=None
                while True:
                    if server.poll() is not None:raise RuntimeError(f'Server exited {server.returncode} before readiness: {unreachable}')
                    try:
                        async with session.get('http://127.0.0.1:8000/health',timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status==200:break
                            unreachable=f'health returned HTTP {r.status}'
                    except (aiohttp.ClientError,asyncio.TimeoutError) as error:unreachable=repr(error)
                    await asyncio.sleep(1)
                save(args.out/'server-ready.json',{'seconds_from_server_launch_to_health_200':time.monotonic()-startup_begin,
                    'boundary':'Includes model load, lazy compilation/autotuning and readiness polling; outside measured request throughput and TTFT.'})
                for ids in prompts(2,128,seed=476001):
                    warm=await request(session,ids,8,args.backend,time.monotonic())
                    if warm['error']:raise RuntimeError(warm['error'])
                if os.getenv('PERF_SUITE')=='quality':
                    from quality import run as quality_run
                    return await quality_run(session,args)
                shapes=[(64,1),(128,128),(512,8),(1024,16),(2048,32)] if not offload else [(64,1),(128,32),(512,8)]
                if prefill:shapes=[(512,1),(1024,1),(2048,4),(4096,1)]
                if traffic_only:shapes=[(128,32)]
                rows=[]
                for length,output in ([] if nsys_mode and not offload else shapes):
                    for batch in batches:
                        for repeat in range(3):
                            n=batch if traffic_only else max(16,2*batch);seed=4700000+len(rows)
                            inputs=prompts(n,length,seed=seed);hb=host_cpu_snapshot(args)
                            before=counters(server.pid);cpu0=cpu_tree(server.pid);client=time.process_time()
                            with Meter() as meter:
                                start=time.monotonic();start_realtime=time.time_ns();results=[]
                                for offset in range(0,n,batch):
                                    due=time.monotonic()
                                    results+=await asyncio.gather(*(request(session,ids,output,args.backend,due) for ids in inputs[offset:offset+batch]))
                                elapsed=time.monotonic()-start;end_realtime=time.time_ns()
                            after=counters(server.pid)
                            row=summarize(results,elapsed,meter,cpu0,cpu_tree(server.pid),time.process_time()-client,output)
                            row.update(host_cpu_result(hb,host_cpu_snapshot(args),row['output_tokens']))
                            row.update(prompt_tokens=length,requested_output_tokens=output,batch=batch,repeat=repeat,
                                load='closed-loop synchronized batches',prompt_seed=seed,process_counters_before=before,process_counters_after=after,
                                traffic_start_realtime_ns=start_realtime,traffic_end_realtime_ns=end_realtime)
                            row['prefill_prompt_tokens_per_second']=length*sum(not r['error'] for r in results)/elapsed
                            rows.append(row);save(args.out/'metrics.json',rows)
                            with (args.raw/'requests.jsonl').open('a') as f:f.write(json.dumps({'row':len(rows)-1,'requests':results})+'\n')
                            with (args.raw/'meter.jsonl').open('a') as f:f.write(json.dumps({'row':len(rows)-1,'samples':meter.rows,'error':meter.error})+'\n')
                            print('PERF_PATH_ROW',length,output,batch,repeat,row['tokens_per_second'],row['errors'],flush=True)
                profiles=[];nsys_started=False
                for length,output in ([] if args.backend=='llama' else shapes):
                    for batch in batches:
                        label=f'{length}-{output}-b{batch}';dest=args.raw/'profile'/label;dest.mkdir(parents=True,exist_ok=True)
                        warm=await asyncio.gather(*(request(session,ids,output,args.backend,time.monotonic()) for ids in prompts(batch,length,seed=4900000+len(profiles))))
                        assert not any(r['error'] for r in warm),'Shape-specific profile warmup failed'
                        metrics_before=await engine_metrics(session) if nsys_mode else None
                        old=set((args.raw/'profile').rglob('*trace.json*'))
                        options={'output_dir':str(dest),'activities':['CUDA_PROFILER'] if nsys_mode else ['CPU','GPU'],'with_stack':True,'record_shapes':True,'profile_memory':True} if args.backend=='sglang' else None
                        if nsys_mode and args.backend=='trtllm':status=200;body='process-lifetime Nsight capture; TRT has no start_profile endpoint'
                        elif nsys_mode and nsys_started:status=200;body='same continuous Nsight capture, native profiler already active'
                        else:
                            async with session.post('http://127.0.0.1:8000/start_profile',json=options) as r:
                                status=r.status;body=await r.text()
                            if nsys_mode and status==200:nsys_started=True
                        item={'shape':[length,output],'batch':batch,'started_status':status,'start_response':body,
                              'shape_warmup':'one full same-shape cohort, unique seed, outside measured profile cohort'}
                        if status==200:
                            before=counters(server.pid);due=time.monotonic();start_wall=time.time_ns()
                            results=await asyncio.gather(*(request(session,ids,output,args.backend,due) for ids in prompts(batch,length,seed=4800000+len(profiles))))
                            end_wall=time.time_ns();after=counters(server.pid)
                            if nsys_mode:stop_status=None;stop_body='capture stops after all cohorts, before server teardown'
                            else:
                                async with session.post('http://127.0.0.1:8000/stop_profile') as r:stop_status=r.status;stop_body=await r.text()
                            metrics_after=await engine_metrics(session) if nsys_mode else None
                            files=set((args.raw/'profile').rglob('*trace.json*'))-old
                            item.update(client_start_realtime_ns=start_wall,client_end_realtime_ns=end_wall,
                                before=before,after=after,requests=results,stop_status=stop_status,stop_response=stop_body,
                                engine_metrics_before=metrics_before,engine_metrics_after=metrics_after,
                                traces=[str(p) for p in sorted(files)])
                        profiles.append(item);save(args.out/'path-profiles.json',profiles)
                        print('PERF_PATH_PROFILE',label,status,flush=True)
                if nsys_started:
                    async with session.post('http://127.0.0.1:8000/stop_profile') as r:
                        save(args.out/'nsys-capture-stop.json',{'status':r.status,'response':await r.text(),
                             'boundary':'explicit CUDA profiler stop while server/worker are still alive, before termination'})
        finally:
            if server.poll() is None:
                if nsys_mode:
                    for child in psutil.Process(server.pid).children(recursive=True):
                        if child.cmdline()[1:]==target_cmd[1:]:child.terminate()
                else:os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=120 if nsys_mode else 30)
                except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
    if nsys_mode:
        report=args.raw/(args.backend+'-nsys.nsys-rep')
        result=subprocess.run([nsys,'export','--type','sqlite','--ts-normalize=true','--force-overwrite=true','--output',str(args.raw/(args.backend+'-nsys.sqlite')),str(report)],capture_output=True,text=True)
        save(args.out/'nsys-export.json',{'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'report':str(report)})
        if result.returncode!=0:
            captures=list((args.raw/'nsys-temp').rglob('*.qdstrm'))
            assert captures and all(p.stat().st_size>0 for p in captures),'Neither a report nor retained raw Nsight capture exists'
            save(args.out/'nsys-pending-import.json',{'status':'raw capture retained; numeric qualification pending host import/analysis',
                'captures':[str(p) for p in captures],'converter_error':result.stderr})
            return
        import sqlite3
        with sqlite3.connect(args.raw/(args.backend+'-nsys.sqlite')) as db:
            tables=[r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            kernels=[t for t in tables if t in ('CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL')]
            assert kernels and sum(db.execute('SELECT COUNT(*) FROM '+t).fetchone()[0] for t in kernels)>0,'Nsight export has no CUDA kernels'
