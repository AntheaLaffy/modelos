#!/usr/bin/env python3
"""Queue one immutable production DMA/control milestone; never wait for a GPU."""
import argparse,datetime,fcntl,json,os,shutil,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
WORKSPACE=Path('/workspaces/serve')
PYTHON='/workspaces/venvs/perf-sglang/bin/python'

def save(path,value):
    temporary=path.with_suffix('.next');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def run(job):
    config=json.loads((job/'job.json').read_text());result=dict(start=stamp(),pass_=False,stage='paired DMA capture/control')
    if config.get('launch_only'):result['stage']='paired resident launch capture/control'
    save(job/'running.json',result)
    try:
        if config.get('restore_policies'):
            import statistics
            result['stage']='CPU-only RM policy runtime build';save(job/'running.json',result)
            subprocess.run(['bash',str(HERE/'rebuild-runtime.sh'),str(job/'image'),config['reuse_built_image']],check=True)
            linux=json.loads(Path(config['linux_control']).read_text());assert linux['pass']
            def rates(data):
                groups={}
                for row in data.get('samples',[]):groups.setdefault(f"{row['input_len']}/{row['output_len']} B{row['batch_size']}",[]).append(row['full_tokens_per_second'])
                return {key:statistics.median(values)for key,values in groups.items()}
            result.update(variants=[],linux_control_reused=True,linux=rates(linux),precision='BF16')
            for policy in ['original','largest-pages','reverse','pitch','compress','single-tenant']:
                result['stage']='RM restoration policy: '+policy;save(job/'running.json',result)
                completed=subprocess.run(['flock','/workspaces/gpu.lock',PYTHON,str(HERE.parent/'production/run.py'),'--root',str(job/'image'),'--batches','1','4','16','32','64','--shape','ledger','--gate-shape','--repeats','3','--restore-policy',policy])
                latest=max((job/'image').glob('run-*/result.json'),key=lambda p:p.parent.name)
                data=json.loads(latest.read_text());qualified=completed.returncode==0 and data['pass']
                result['variants'].append(dict(policy=policy,qualified=qualified,gate_tokens=data.get('gate_tokens'),rates=rates(data)if qualified else{},accounting=data.get('accounting',[]),error=data.get('error'),result=str(latest)))
                assert all(v['vendor']!='0xffff'for v in data.get('after',{}).values()),'GPU vendor 0xffff; stop policy trials'
                if policy=='original':assert qualified,'Original restore policy did not pass'
            result.update(pass_=True,stage='RM policy trials complete; failed candidates rejected, defaults unchanged',boundary=data['boundary'])
            return 0
        if config.get('bar_readback_control')or config.get('frozen_policy'):
            # Isolate readback using identical frozen GPU/CPU code, without
            # another recording, payload copy or CPU-runtime rebuild.
            root=Path(config['reuse_built_image'])
            result['stage']='Frozen image control: '+(config.get('frozen_policy')or'B1 BAR output');save(job/'running.json',result)
            command=['flock','/workspaces/gpu.lock',PYTHON,str(HERE.parent/'production/run.py'),'--root',str(root),'--gate-shape','--repeats','3']
            command+=['--batches','1','4','16','32','64','--shape','ledger','--restore-policy',config['frozen_policy']]if config.get('frozen_policy')else['--batch','1','--shape','128/128','--bar-output-control']
            if config.get('tail_config'):
                result['stage']='native open-loop tails; completed Linux measurement reused';save(job/'running.json',result)
                command+=['--tail-config',config['tail_config'],'--tail-reference',config['tail_reference_cache']]
            completed=subprocess.run(command)
            latest=max(root.glob('run-*/result.json'),key=lambda p:p.parent.name)
            data=json.loads(latest.read_text())
            result.update(pass_=completed.returncode==0 and data['pass'],gate_tokens=data.get('gate_tokens'),samples=[{k:r[k]for k in ['batch_size','input_len','output_len','full_tokens_per_second']}for r in data.get('samples',[])],error=data.get('error'),result=str(latest),boundary=data['boundary'],precision='BF16')
            if config.get('tail_config'):
                linux=json.loads(Path(config['linux_control']).read_text());assert linux['pass']and linux['linux_control']
                if result['pass_']:
                    assert data['tails']['config']==linux['tails']['config'],'Tail repetitions or arrival/SLO boundary changed'
                    result.update(stage='paired open-loop tails complete',qualified=linux['tail_token_gate_pass']and data['tail_token_gate_pass'],linux_control_reused=True,tails=dict(modelos=data['tails'],linux=linux['tails']),gates=dict(modelos=data['gate_tokens'],linux=linux['gate_tokens']))
                return 0 if result['pass_']else 1
            if config.get('linux_control')and result['pass_']:
                import statistics
                linux=json.loads(Path(config['linux_control']).read_text());assert linux['pass']and linux['linux_control']
                def medians(engine):
                    groups={}
                    for row in engine['samples']:groups.setdefault(f"{row['input_len']}/{row['output_len']} B{row['batch_size']}",[]).append(row['full_tokens_per_second'])
                    return {key:statistics.median(values)for key,values in groups.items()}
                mr,lr=medians(data),medians(linux);assert mr.keys()<=lr.keys()
                result.update(linux_control_reused=True,pairs={key:dict(modelos=rate,linux=lr[key])for key,rate in mr.items()},gates=dict(modelos=data['gate_tokens'],linux=linux['gate_tokens']),common_gpu_clock=all(len(engine.get('accounting',[]))==5 and all(row['version']==3 and row['gpu_valid_calls']==row['prefill_calls']+row['decode_calls']for row in engine['accounting'])for engine in[data,linux]))
            return 0 if result['pass_']else 1
        benchmark=['--batches',*map(str,config.get('benchmark_batches',[1,4,16,32,64])),'--shape',config.get('benchmark_shape','ledger'),'--gate-shape','--repeats','3']
        command=[PYTHON,str(HERE/'stock-http.py'),'--corpus',config['corpus'],'--config',str(job/'config'),'--reference-cache',config['reference_cache'],'--text-reference',config['text_reference'],'--linux-image',str(job/'image'),'--output',str(job/'record')]
        command+=['--benchmark-batches',*map(str,config.get('benchmark_batches',[1,4,16,32,64])),'--benchmark-shape',config.get('benchmark_shape','ledger')]
        if config.get('reuse_native_image'):command+=['--reuse-native-image']
        if config.get('preserve_observer_dma'):command+=['--preserve-observer-dma']
        if config.get('tail_config'):command+=['--tail-config',config['tail_config']]
        if config.get('tail_reference_cache'):command+=['--tail-reference-cache',config['tail_reference_cache']]
        if config.get('launch_ablation'):
            result['stage']='CPU-only rebuild of the retained GPU image';save(job/'running.json',result)
            subprocess.run(['bash',str(HERE/'rebuild-runtime.sh'),str(job/'image'),config['reuse_built_image']],check=True)
            result['ablations']=[]
            for mode in ['original','resident']:
                result['stage']='B1 text TCP launch control: '+mode;save(job/'running.json',result)
                command=['flock','/workspaces/gpu.lock',PYTHON,str(HERE.parent/'production/run.py'),'--root',str(job/'image'),'--gate-shape','--repeats','3','--launch-control',mode]
                command+=['--batch','1','--shape','128/128']if mode=='original'else['--batches','1','4','16','32','64','--shape','ledger']
                completed=subprocess.run(command)
                latest=max((job/'image').glob('run-*/result.json'),key=lambda p:p.parent.name)
                data=json.loads(latest.read_text());result['ablations'].append(dict(mode=mode,pass_=data['pass'],gate_tokens=data.get('gate_tokens'),samples=[{k:r[k]for k in ['batch_size','input_len','output_len','full_tokens_per_second']}for r in data.get('samples',[])],error=data.get('error'),result=str(latest)))
                if completed.returncode and mode=='original':break
            result.update(stage='launch ablation complete',pass_=all(row['pass_']for row in result['ablations']),boundary='Qwen3-0.6B BF16, original replay B1 128/128 then resident replay full ledger matrix; warm text HTTP/SSE TCP including tokenizer/detokenizer; cold restore excluded')
            return 0 if result['pass_']else 1
        if config.get('reuse_capture'):
            result['stage']='CPU rebuild from retained recording';save(job/'running.json',result)
            capture=Path(config['reuse_capture'])
            cached=json.loads((capture/'record/reference-cache.json').read_text())
            expected=json.loads(Path(config['reference_cache']).read_text())
            assert cached['profile']==expected['profile'],'Retained capture changed the kernel/reference profile'
            env=dict(os.environ,MODELOS_STATE_CACHE=str(capture/'image/capture/image.json'))
            subprocess.run(['bash',str(HERE/'build.sh'),str(job/'image'),str(capture/'record')],env=env,check=True)
            reference=job/'image/text-reference.json';shutil.copyfile(config['text_reference'],reference)
            binding=job/'image/binding.json';data=json.loads(binding.read_text());data['text_reference']=str(reference);save(binding,data)
            result['stage']='native TCP milestone; existing Linux control reused';save(job/'running.json',result)
            subprocess.run(['flock','/workspaces/gpu.lock',PYTHON,str(HERE.parent/'production/run.py'),'--root',str(job/'image'),*benchmark],check=True)
        else:subprocess.run(command,check=True)
        if config.get('tail_config'):
            linux=json.loads(max((job/'image').glob('linux-run-*/result.json'),key=lambda p:p.parent.name).read_text())
            native=json.loads(max((job/'image').glob('run-*/result.json'),key=lambda p:p.parent.name).read_text())
            assert linux['pass']and native['pass']
            result.update(pass_=True,stage='open-loop text tails complete',qualified=linux['tail_token_gate_pass']and native['tail_token_gate_pass'],linux_control_reused=False,boundary=native['tails']['boundary'],precision='BF16',tails=dict(modelos=native['tails'],linux=linux['tails']),gates=dict(modelos=native['gate_tokens'],linux=linux['gate_tokens']))
            return 0
        if not config.get('launch_only')and not config.get('text_runtime')and not config.get('pair_only'):
            result['stage']='native BAR-read control on the same DMA image'
            save(job/'running.json',result)
            subprocess.run((['flock','/workspaces/gpu.lock']if config.get('reuse_capture')else[])+[PYTHON,str(HERE.parent/'production/run.py'),'--root',str(job/'image'),'--batches','1','4','16','32','64','--shape','ledger','--gate-shape','--repeats','3','--bar-output-control'],check=True)
        # Only scalar summaries go to the marker; raw requests stay in job/.
        import statistics
        def rates(path):
            data=json.loads(path.read_text());assert data['pass'],(path,data.get('error'))
            groups={}
            for row in data['samples']:
                key=f"{row['input_len']}/{row['output_len']} B{row['batch_size']}"
                groups.setdefault(key,[]).append(row['full_tokens_per_second'])
            return data,{key:statistics.median(values)for key,values in groups.items()}
        linux,lr=rates(Path(config['linux_control'])if config.get('reuse_capture')else max((job/'image').glob('linux-run-*/result.json'),key=lambda p:p.parent.name))
        native_paths=sorted((job/'image').glob('run-*/result.json'))
        if config.get('reuse_native_image'):native_paths=native_paths[-1:]
        native=[rates(p)for p in native_paths]
        dma,dr=next((d,r)for d,r in reversed(native)if not d.get('bar_output_control'))
        bar,br=(None,None)if config.get('launch_only')or config.get('text_runtime')or config.get('pair_only')else next((d,r)for d,r in native if d.get('bar_output_control'))
        result.update(linux_control_reused=bool(config.get('reuse_capture')),pass_=True,stage='complete',boundary=dma['boundary'],precision='BF16',pairs={key:dict(modelos=dr[key],linux=lr[key],**({}if br is None else dict(modelos_bar_control=br[key])))for key in dr},gates=dict(modelos=dma['gate_tokens'],linux=linux['gate_tokens'],**({}if bar is None else dict(bar_control=bar['gate_tokens']))),common_gpu_clock=all(len(engine.get('accounting',[]))==sum(batch in(1,4,16,64)for batch in config.get('benchmark_batches',[1,4,16,32,64]))+int(config.get('benchmark_shape','ledger')=='ledger'and 1 in config.get('benchmark_batches',[1,4,16,32,64]))for engine in [dma,linux])and all(row['version']==3 and row['gpu_valid_calls']==row['prefill_calls']+row['decode_calls']for engine in [dma,linux]for row in engine['accounting']))
    except BaseException as error:result['error']=repr(error)
    finally:
        result['end']=stamp();save(job/'done.json',result)
    return 0 if result['pass_']else 1

def submit(args):
    job=args.output.resolve();assert job.is_relative_to(WORKSPACE),'Job data must stay in the serve PVC area'
    # The child inherits this file description, so the lane has at most one
    # queued/running job, including while blocked in the shared GPU flock.
    with (WORKSPACE/'queue.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job.mkdir(parents=True,exist_ok=False);source=job/'source';source.mkdir()
        archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE)
        subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
        config=job/'config';config.mkdir();shutil.copyfile(args.config/'command.json',config/'command.json')
        fixture=json.loads((args.config/'requests.json').read_text());fixture['family_output_dma']=not args.launch_only;fixture['family_joined_graph']=args.launch_only;save(config/'requests.json',fixture)
        data=dict(queued=stamp(),launch_only=args.launch_only,pair_only=args.pair_only,benchmark_batches=args.benchmark_batches,benchmark_shape=args.benchmark_shape,corpus=str(args.corpus.resolve()),reference_cache=str(args.reference_cache.resolve()),text_reference=str(args.text_reference.resolve()))
        for key in ['corpus','reference_cache','text_reference']:assert Path(data[key]).is_file(),key
        if args.tail_config:
            assert(args.pair_only and args.reuse_native_image and args.text_runtime)or(args.frozen_policy and args.linux_control and args.tail_reference_cache),'Tails require the direct-text pair or its missing native half'
            tail=json.loads(args.tail_config.read_text());assert tail['repeats']>=3
            save(job/'tail-config.json',tail);data['tail_config']=str(job/'tail-config.json')
        if args.tail_reference_cache:
            assert args.tail_config
            reference=json.loads(args.tail_reference_cache.read_text())
            reference['kernel_profile']=json.loads((args.tail_reference_cache.parent/'reference-cache.json').read_text())['profile']
            save(job/'tail-reference-cache.json',reference);data['tail_reference_cache']=str(job/'tail-reference-cache.json')
        if args.text_runtime:
            # Freeze CPU code too: a later tokenizer build must not alter a
            # queued image or its same-component Linux control.
            runtime=job/'text-runtime';runtime.mkdir()
            for name in ['text-aot.o','libmodelos-text.so']:
                assert(args.text_runtime/name).is_file()
                shutil.copyfile(args.text_runtime/name,runtime/name)
            data['text_runtime']=str(runtime)
        if args.text_source:
            assert args.text_runtime,'A frozen HTTP component needs its matching text runtime'
            component=job/'text-source';component.mkdir()
            for name in ['http-service.c','http-service.h','posix-platform.c','bridge.h']:
                shutil.copyfile(args.text_source/name,component/name)
            data['text_source']=str(component)
        if args.launch_ablation or args.bar_readback_control or args.restore_policies or args.frozen_policy:
            assert args.reuse_built_image and (args.reuse_built_image/'family.json').is_file()
            data.update(launch_ablation=args.launch_ablation,bar_readback_control=args.bar_readback_control,restore_policies=args.restore_policies,frozen_policy=args.frozen_policy,reuse_built_image=str(args.reuse_built_image.resolve()))
            if args.restore_policies:
                assert args.linux_control and args.linux_control.is_file()
                data['linux_control']=str(args.linux_control.resolve())
        if args.frozen_policy and args.linux_control:
            linux=json.loads(args.linux_control.read_text());assert linux['pass']and linux['linux_control']
            data['linux_control']=str(args.linux_control.resolve())
        if args.preserve_observer_dma:
            assert args.reuse_native_image
            data['preserve_observer_dma']=True
        if args.reuse_native_image:
            assert args.pair_only and args.reuse_built_image and not(args.reuse_capture or args.frozen_policy or args.launch_ablation or args.restore_policies or args.bar_readback_control)
            assert(args.reuse_built_image/'bzImage').is_file()
            (job/'image').symlink_to(args.reuse_built_image.resolve(),target_is_directory=True)
            data['reuse_native_image']=True
        if args.reuse_capture:
            assert args.linux_control,'Rebuild mode requires a qualified Linux control'
            data.update(reuse_capture=str(args.reuse_capture.resolve()),linux_control=str(args.linux_control.resolve()))
            assert Path(data['linux_control']).is_file()
        save(job/'job.json',data)
        env=dict(os.environ,TMPDIR=str(job/'tmp'),HOME=str(job/'home'),CARGO_HOME=str(WORKSPACE/'cargo-home'),PYTHONDONTWRITEBYTECODE='1')
        if data.get('text_runtime'):env['MODELOS_TEXT_RUNTIME']=data['text_runtime']
        if data.get('text_source'):env['MODELOS_TEXT_SOURCE']=data['text_source']
        for name in ['tmp','home']:(job/name).mkdir()
        toolchain=WORKSPACE/'toolchain';lib=toolchain/'usr/lib/x86_64-linux-gnu'
        env.update(PATH=f'{toolchain}/usr/lib/llvm-19/bin:{toolchain}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=str(lib),C_INCLUDE_PATH=f'{toolchain}/usr/include:{toolchain}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=str(lib),PKG_CONFIG_PATH=str(lib/'pkgconfig'))
        # Exercise the actual entrypoint's imports before reserving the GPU.
        # A sibling named queue.py previously shadowed Python's stdlib queue.
        try:
            with (job/'preflight.log').open('wb')as log:
                subprocess.run([PYTHON,str(source/'serve/gpu-l1/generic/stock-http.py'),'--help'],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        except BaseException as error:
            save(job/'done.json',dict(pass_=False,stage='startup imports',error=repr(error),end=stamp()))
            raise
        with (job/'job.log').open('wb')as log:
            child=subprocess.Popen(([]if args.reuse_capture or args.launch_ablation or args.bar_readback_control or args.restore_policies or args.frozen_policy else['flock','/workspaces/gpu.lock'])+[PYTHON,str(source/'serve/gpu-l1/generic/enqueue.py'),'run',str(job)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=source,start_new_session=True,pass_fds=(guard.fileno(),))
        save(job/'queued.json',dict(data,pid=child.pid,marker=str(job/'done.json')))
        print(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    q=s.add_parser('submit');q.add_argument('--output',type=Path,required=True);q.add_argument('--config',type=Path,required=True);q.add_argument('--corpus',type=Path,required=True);q.add_argument('--reference-cache',type=Path,required=True);q.add_argument('--text-reference',type=Path,required=True)
    q.add_argument('--launch-only',action='store_true',help='Capture one whole model/sampler graph and resident plans, keeping the original output-copy boundary')
    q.add_argument('--reuse-capture',type=Path,help='CPU-rebuild a retained completed recording; acquire the GPU only for the native run')
    q.add_argument('--linux-control',type=Path,help='Qualified same-kernel Linux result, explicitly reported as reused')
    q.add_argument('--launch-ablation',action='store_true',help='B1 existing text gate: original publication/reset control then resident resets, grouping disabled')
    q.add_argument('--reuse-built-image',type=Path,help='Share this completed image payload and rebuild only CPU code')
    q.add_argument('--bar-readback-control',action='store_true',help='B1 text gate of a retained DMA image, reading its device slot; no rebuild or recording')
    q.add_argument('--restore-policies',action='store_true',help='One existing TCP milestone per RM policy, sharing the retained image payload')
    q.add_argument('--frozen-policy',choices=['original','largest-pages','reverse','pitch','compress','single-tenant'],help='Retry one existing policy on a frozen runtime, without recording or rebuilding')
    q.add_argument('--preserve-observer-dma',action='store_true',help='Retain the original capture observer DMA setup and calls in a fresh live Linux control')
    q.add_argument('--reuse-native-image',action='store_true',help='Fresh Linux control and frozen native image, retaining BAR aliases and the common clock without another GPU snapshot')
    q.add_argument('--pair-only',action='store_true',help='Only the fresh Linux/native pair; omit the previously qualified BAR ablation')
    q.add_argument('--benchmark-batches',nargs='+',type=int,choices=[1,4,16,32,64],default=[1,4,16,32,64])
    q.add_argument('--benchmark-shape',choices=['128/128','ledger'],default='ledger')
    q.add_argument('--tail-reference-cache',type=Path,help='Freeze an already generated independent-worker corpus; preserve all samples including later mismatches')
    q.add_argument('--tail-config',type=Path,help='Run three-repeat open-loop text tails on both engines; no closed-loop throughput matrix')
    q.add_argument('--text-source',type=Path,help='Freeze the HTTP source matching a retained native image, instead of using newer checkout code')
    q.add_argument('--text-runtime',type=Path,help='Freeze the qualified CPU text objects and capture a fresh direct-HTTP Linux/native pair')
    r=s.add_parser('run');r.add_argument('job',type=Path)
    a=p.parse_args()
    if a.action=='run':raise SystemExit(run(a.job))
    submit(a)
