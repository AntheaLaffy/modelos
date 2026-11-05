#!/usr/bin/env python3
"""Stock SGLang at the shared text HTTP boundary; caller holds gpu.lock."""
import argparse,importlib.util,json,lzma,os,shlex,shutil,socket,subprocess,sys,time
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
sys.path.insert(0,str(REPO/'serve/kernels'));sys.path.insert(0,str(HERE.parent/'production'))
from image_platform import OVMF_CODE,OVMF_VARS,REFERENCE_KERNEL,TMP
from guest import DEVICES,STOP,devices,mark_guest,stop_gpu
from boundary import measure
sys.path.insert(0,str(REPO))
from serve.eval.guest import launch

def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--linux-image',type=Path,help='Build a new native image from the very same live graphs used by the Linux control');p.add_argument('--config',type=Path);p.add_argument('--reference-cache',type=Path);p.add_argument('--text-reference',type=Path);p.add_argument('--account-reference',type=Path,help='One accounting request per required profile, using qualified stock text references');p.add_argument('--benchmark-batches',nargs='+',type=int,choices=[1,4,16,32,64],default=[1,4,16,32,64]);p.add_argument('--benchmark-shape',choices=['128/128','ledger'],default='ledger')
    p.add_argument('--benchmark-repeats',type=int,default=5);p.add_argument('--linux-only',action='store_true',help='Keep the paired native run in the caller so GPU reservations can be released')
    p.add_argument('--reuse-native-image',action='store_true',help='Fresh live Linux graphs from the same profile; reuse an immutable native image and omit GPU snapshots')
    p.add_argument('--preserve-observer-dma',action='store_true',help='Ablate control preparation: retain original recorder CUDA DMA setup and calls, omitting snapshot bytes')
    p.add_argument('--tail-config',type=Path,help='Open-loop SGLang-client tail experiment instead of closed-loop throughput')
    p.add_argument('--tail-reference-cache',type=Path,help='Frozen independent-worker corpus from the same kernel profile')
    a=p.parse_args()
    if a.preserve_observer_dma:assert a.reuse_native_image
    if a.reuse_native_image:assert a.linux_image and (a.linux_image/'bzImage').is_file() and a.reference_cache
    before=devices();assert not STOP.exists()and before[DEVICES[0]]['vendor']=='0x10de'
    run=a.output.resolve();run.mkdir(exist_ok=False);root=run/'init-root'
    shutil.copytree('/workspaces/serve/generic-stock/init-root',root,symlinks=True,copy_function=os.link)
    for name in ['failover','net_failover','virtio_net']:
        source=next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob(name+'.ko.xz'))
        (root/(name+'.ko')).write_bytes(lzma.decompress(source.read_bytes()))
    script=(root/'init').read_text().replace('/workspaces/serve/generic-stock/job.sh',str(run/'job.sh'))
    script=script.replace('ip link set lo up','ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2')
    (root/'init').unlink();(root/'init').write_text(script);(root/'init').chmod(0o755)
    subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(run/'init.cpio.gz')],check=True)
    command=['/workspaces/venvs/perf-sglang/bin/python','-m','sglang.launch_server','--model-path','/workspaces/models/qwen3-0.6b/hf','--served-model-name','perf','--host','0.0.0.0','--port','8000','--dtype','bfloat16','--attention-backend','triton','--context-length','8192','--mem-fraction-static','.85','--max-running-requests','128','--chunked-prefill-size','8192','--cuda-graph-bs-decode','1','2','4','8','16','32','64','--cuda-graph-backend-prefill','disabled']
    # The HTTP payload is one logical batch on both services. Use the stock
    # tokenizer's batch mode so tokenization cannot split it into racy prefill
    # cohorts with different BF16 reduction shapes.
    command+=['--enable-tokenizer-batch-encode']
    env=dict(TMPDIR=str(TMP),HOME=str(run/'home'),TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'),TRITON_CACHE_DIR=str(run/'triton'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MAX_JOBS='4',LD_LIBRARY_PATH='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib')
    env.update(CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin')
    if a.config and not a.linux_image:
        # Independent oracle for an already captured engine. This is a Linux
        # development control, never an alternative serving configuration.
        fixture=json.loads((a.config/'requests.json').read_text())
        command=json.loads((a.config/'command.json').read_text())
        command[command.index('--host')+1]='0.0.0.0'
        command+=['--enable-tokenizer-batch-encode','--disable-chunked-prefix-cache','--max-total-tokens',str(fixture.get('family_max_total_tokens',65536))]
        env.update(fixture.get('environment',{}))
    if a.account_reference:
        assert not a.linux_image,'Account the stock service independently'
        account=run/'account';account.mkdir();hooks=run/'account-hooks';hooks.mkdir()
        library=run/'account-cuda.so';sdk=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13')
        subprocess.run(['cc','-O2','-shared','-fPIC','-I'+str(sdk/'include'),str(HERE/'account-cuda.c'),'-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-l:libcupti.so.13','-ldl','-o',str(library)],check=True)
        oldpath=env.get('PYTHONPATH','')
        (hooks/'sitecustomize.py').write_text('import importlib.machinery,importlib.util,sys,runpy\n'+'s=importlib.machinery.PathFinder.find_spec("sitecustomize",[p for p in sys.path if p!=%r])\n'%str(hooks)+'if s is not None:\n m=importlib.util.module_from_spec(s)\n s.loader.exec_module(m)\n'+'runpy.run_path(%r)\n'%str(HERE/'account-hook.py'))
        env.update(MODELOS_ACCOUNT_DIR=str(account),MODELOS_ACCOUNT_LIBRARY=str(library),LD_PRELOAD=str(library),PYTHONPATH=str(hooks)+(os.pathsep+oldpath if oldpath else''))
        command+=['--enable-metrics']
    if a.linux_image:
        assert a.config,'The Linux control requires the image capture configuration'
        assert a.reuse_native_image or not a.linux_image.exists(),'Use a new image output; existing qualified images are immutable'
        spec=importlib.util.spec_from_file_location('family_image',REPO/'serve/kernels/image.py');compiler=importlib.util.module_from_spec(spec);spec.loader.exec_module(compiler);compiler.prepare()
        shutil.copyfile('/workspaces/kernels/image-build/recorder.so',run/'recorder.so');env['MODELOS_IMAGE_RECORDER']=str(run/'recorder.so')
        if a.reuse_native_image:env['MODELOS_IMAGE_METADATA_ONLY']='dma'if a.preserve_observer_dma else'1'
        config=run/'capture-config';config.mkdir();shutil.copyfile(a.config/'command.json',config/'command.json')
        fixture=json.loads((a.config/'requests.json').read_text());fixture['linux_service']=True;fixture['reference_policy']='current-worker';(config/'requests.json').write_text(json.dumps(fixture)+'\n')
        env['MODELOS_FAMILY_CONFIG']=str(config)
        if os.environ.get('MODELOS_TEXT_SOURCE'):env['MODELOS_TEXT_SOURCE']=os.environ['MODELOS_TEXT_SOURCE']
        if a.tail_config:
            env['MODELOS_TAIL_TEXT_REFERENCE']=str(a.text_reference.resolve());env['MODELOS_TAIL_REFERENCE_CONFIG']=str(a.tail_config.resolve())
        if a.tail_reference_cache:env['MODELOS_TAIL_REFERENCE_CACHE']=str(a.tail_reference_cache.resolve())
        if a.reference_cache:env['MODELOS_FAMILY_REFERENCE']=str(a.reference_cache.resolve())
        command=['/workspaces/venvs/perf-sglang/bin/python',str(HERE/'capture.py'),str(run)]
    (run/'home').mkdir();(run/'job.sh').write_text('set -e\nunset PYTHONPATH\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())+'exec '+shlex.join(command)+'\n')
    shutil.copyfile(OVMF_VARS,run/'vars.fd')
    with socket.socket()as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    with socket.socket()as sock:sock.bind(('127.0.0.1',0));http_port=sock.getsockname()[1]
    port=7373 if a.linux_image else 8000;http_port=8001
    qmp=run/'qmp.sock';cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(REFERENCE_KERNEL),'-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:8000','-device','virtio-net-pci,netdev=n','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={run},mount_tag=perflocal,security_model=none','-drive',f'if=pflash,format=raw,unit=0,file={OVMF_CODE},readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
    for device in DEVICES:cmd+=['-device','vfio-pci,host='+device]
    if a.linux_image:
        index=cmd.index('-netdev')+1;cmd[index]=cmd[index].replace('-:8000','-:7373')
        if os.environ.get('MODELOS_TEXT_RUNTIME'):cmd[index]+=f',hostfwd=tcp:127.0.0.1:{http_port}-:8001'
    result=dict(engine='stock SGLang 0.5.23',precision='BF16',boundary='same one_batch_server HTTP/SSE TCP text client; server tokenization and detokenization; warm engine; cold start excluded',pass_=False,rows=[])
    if a.config and not a.linux_image:result['engine']='original tuned SGLang worker, independent image oracle'
    vm=None
    try:
        with (run/'boot.log').open('wb')as log:
            mark_guest(run,'stock Linux production capture/control; batches '+str(a.benchmark_batches)+'; shape '+a.benchmark_shape)
            vm=launch(cmd,run,profile='small',lock_held=True)
            result['launcher']=str(run/'launcher.json')
            vendor_watch_after=time.monotonic()+30
            url='http://'+vm.host+':'+str(port);deadline=time.monotonic()+(7200 if a.linux_image else 1800)
            while True:
                assert vm.poll()is None,'Stock SGLang guest exited'
                if time.monotonic()>=vendor_watch_after and devices()[DEVICES[0]]['vendor']=='0xffff':stop_gpu(run,'stock Linux capture/readiness');raise RuntimeError('GPU config vendor 0xffff')
                if a.linux_image:
                    if(run/'linux-ready.json').exists():break
                else:
                    try:
                        if requests.get(url+'/model_info',timeout=2).status_code==200:break
                    except requests.RequestException:pass
                assert time.monotonic()<deadline,'Stock SGLang readiness timeout'
                time.sleep(1)
            vm.verify()
            if a.linux_image:
                if a.reuse_native_image:
                    expected=json.loads(a.reference_cache.read_text());observed=json.loads((run/'reference-cache.json').read_text())
                    assert expected['profile']==observed['profile'],'Fresh Linux control changed the frozen kernel/corpus profile'
                    original=Path(json.loads((a.linux_image/'binding.json').read_text())['reference']).parent/'reference-cache.json'
                    assert json.loads(original.read_text())['profile']==observed['profile'],'Native image belongs to another kernel/corpus profile'
                else:subprocess.run(['bash',str(HERE/'build.sh'),str(a.linux_image.resolve()),str(run)],check=True)
                if a.text_reference and not a.reuse_native_image:
                    reference=a.linux_image.resolve()/'text-reference.json';shutil.copyfile(a.text_reference,reference)
                    binding_path=a.linux_image.resolve()/'binding.json';binding=json.loads(binding_path.read_text());binding['text_reference']=str(reference);binding_path.write_text(json.dumps(binding,indent=2)+'\n')
                spec=importlib.util.spec_from_file_location('linux_prepare',HERE/'linux-prepare.py');builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
                mark_guest(run,'same-kernel Rust/Linux text TCP; batches '+str(a.benchmark_batches)+'; shape '+a.benchmark_shape)
                library=builder.prepare(a.linux_image.resolve(),run,run/'control',metadata_only=a.reuse_native_image)
                (run/'linux-start.json').write_text(json.dumps(dict(library=str(library))))
                deadline=time.monotonic()+300
                while 'SERVE_READY port=7373'not in(run/'server.log').read_text():
                    assert not(run/'linux-stopped.json').exists(),(run/'linux-stopped.json').read_text()
                    assert time.monotonic()<deadline,'Linux Rust control readiness timeout'
                    time.sleep(.1)
                benchmark=[sys.executable,str(HERE.parent/'production/run.py'),'--root',str(a.linux_image.resolve()),'--linux-endpoint',str(port),'--batches',*map(str,a.benchmark_batches),'--shape',a.benchmark_shape,'--gate-shape','--repeats',str(a.benchmark_repeats)]
                if a.tail_config:benchmark+=['--tail-config',str(a.tail_config.resolve()),'--tail-reference',str(run/'tail-reference.json')]
                if a.text_reference:benchmark+=['--text-reference',str(a.text_reference.resolve())]
                if os.environ.get('MODELOS_TEXT_RUNTIME'):benchmark+=['--text-http-endpoint',str(http_port)]
                subprocess.run(benchmark,check=True)
                deadline=time.monotonic()+60
                while not(run/'result.json').exists():
                    assert time.monotonic()<deadline,'Linux Rust control did not retire'
                    time.sleep(.1)
                result.update(engine='same Rust core and captured tuned CUDA graphs on stock Linux',linux_control_pass=True,pass_=True,worker=json.loads((run/'result.json').read_text()))
            elif a.account_reference:
                references=json.loads(a.account_reference.read_text())
                for first,case in enumerate(references):
                    if first%2 or not((case['batch']in(1,4,16,64)and case['input_length']==128)or(case['batch'],case['input_length'],case['outputs'])==(1,512,1)):continue
                    batch=case['batch'];ids=case['input_ids'];texts=case['text'];tokens=case['output_ids']
                    group=[dict(case=i,input_ids=x,text=t,output_ids=o,output_text=case['output_text'][i]if batch>1 else case['output_text'])for i,(x,t,o)in enumerate(zip(ids if batch>1 else[ids],texts if batch>1 else[texts],tokens if batch>1 else[tokens]))]
                    measure(url,group,case['input_length'],case['outputs'],run/'warm-accounting.jsonl','stock-account-warm')
                    accounting=dict(begin=lambda:requests.get(url+'/modelos_accounting?reset=true',timeout=30).json(),end=lambda:requests.get(url+'/modelos_accounting?stop=true',timeout=30).json())
                    row,_=measure(url,group,case['input_length'],case['outputs'],run/'accounting.jsonl','stock-accounting',accounting)
                    counter_before,counter_after=accounting['before'],accounting['after']
                    counters={kind:[y-x for x,y in zip(counter_before[kind],counter_after[kind])]for kind in('cpu','cuda')}
                    counters.update(batch=batch,input_len=case['input_length'],output_len=case['outputs'],gate_tokens=2*batch*case['outputs'],nic_ns=counter_after['nic_ns'],nic_events=counter_after['nic_events'],nic_available=counter_before['net_status']==counter_after['net_status']==0,net_status=[counter_before['net_status'],counter_after['net_status']],latency_ns=round(row['latency']*1e9))
                    result.setdefault('accounting',[]).append(counters);(run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                    print('STOCK_ACCOUNTING',json.dumps(counters),flush=True)
                result['pass_']=True
            else:
                references=json.loads(a.corpus.read_text())
                for case in references:
                    batch=case['batch'];ids=case['input_ids'];texts=case['text']
                    group=[dict(case=i,input_ids=x,text=t)for i,(x,t)in enumerate(zip(ids if batch>1 else[ids],texts if batch>1 else[texts]))]
                    reference_row,tokens=measure(url,group,case['input_length'],case['outputs'],run/'warmup.jsonl','stock-text-reference')
                    case['output_ids']=tokens if batch>1 else tokens[0]
                    case['output_text']=reference_row['output_texts']if batch>1 else reference_row['output_texts'][0]
                    (run/'reference.json').write_text(json.dumps(references)+'\n')
                for case in references:
                    batch=case['batch'];ids=case['input_ids'];texts=case['text'];tokens=case['output_ids']
                    group=[dict(case=i,input_ids=x,text=t,output_ids=o,output_text=case['output_text'][i]if batch>1 else case['output_text'])for i,(x,t,o)in enumerate(zip(ids if batch>1 else[ids],texts if batch>1 else[texts],tokens if batch>1 else[tokens]))]
                    measure(url,group,case['input_length'],case['outputs'],run/'gate.jsonl','stock-text-gate')
                for first in range(0,len(references),2):
                    case=references[first];batch=case['batch'];ids=case['input_ids'];texts=case['text'];tokens=case['output_ids']
                    group=[dict(case=i,input_ids=x,text=t,output_ids=o,output_text=case['output_text'][i]if batch>1 else case['output_text'])for i,(x,t,o)in enumerate(zip(ids if batch>1 else[ids],texts if batch>1 else[texts],tokens if batch>1 else[tokens]))]
                    gate=2*batch*case['outputs']
                    for repeat in range(3):
                        row,_=measure(url,group,case['input_length'],case['outputs'],run/'harness.jsonl','stock-text')
                        row.update(batch=batch,input_len=case['input_length'],output_len=case['outputs'],repeat=repeat,gate_tokens=gate,precision='BF16')
                        result['rows'].append(row);(run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                        print('STOCK_TEXT_SAMPLE',json.dumps(row),flush=True)
                result['pass_']=True
    except BaseException as error:
        import traceback
        result['error']=repr(error);result['traceback']=traceback.format_exc()
    finally:
        if vm is not None:
            if vm.poll()is None:
                vm.close()
            vm.wait(timeout=30)
        result['after']=devices()
        if result['after'][DEVICES[0]]['vendor']=='0xffff':stop_gpu(run,'stock Linux production capture/control')
        result['pass_']=result['pass_']and before==result['after']
        (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    if a.linux_image and result['pass_'] and not a.linux_only:
        # The Linux compiler guest has exited. Measure its exact native image
        # before releasing this one GPU reservation; no second job is queued.
        native=[sys.executable,str(HERE.parent/'production/run.py'),'--root',str(a.linux_image.resolve()),'--batches',*map(str,a.benchmark_batches),'--shape',a.benchmark_shape,'--gate-shape','--repeats',str(a.benchmark_repeats)]
        if a.tail_config:native+=['--tail-config',str(a.tail_config.resolve()),'--tail-reference',str(run/'tail-reference.json')]
        if a.text_reference:native+=['--text-reference',str(a.text_reference.resolve())]
        result['native_pair_pass']=subprocess.run(native).returncode==0
        result['pass_']=result['pass_']and result['native_pair_pass'];result['after']=devices()
        (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('STOCK_TEXT_RESULT',run,result['pass_'],result.get('error'),flush=True)
    return 0 if result['pass_']else 1

if __name__=='__main__':raise SystemExit(main())
