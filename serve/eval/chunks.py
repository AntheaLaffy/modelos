#!/usr/bin/env python3
"""M1 production chunk/bucket capture diagnostic, never a baseline result.

Retain the accepted kernel profile and use the production scheduler's chunk
budget at idle fixture boundaries. One CUDA address space holds all programs.
Runtime chunk selection and prefix ownership are qualified separately.
"""
import argparse,fcntl,importlib.util,json,os,shlex,shutil,subprocess,sys,time,traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
PYTHON='/workspaces/venvs/perf-sglang/bin/python'
spec=importlib.util.spec_from_file_location('chunk_guest',HERE/'guest.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
from production import prepare

def save(path,value):
    temporary=path.with_suffix('.next');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def fixture(job,text_reference=None,focus="all"):
    config=job/'config';config.mkdir()
    original=Path('/workspaces/serve/dma-account-r2/config')
    command=json.loads((original/'command.json').read_text())
    # Decode buckets are production CUDA graphs, not new launch programs.
    index=command.index('--cuda-graph-bs-decode')+1;end=index
    while end<len(command)and not command[end].startswith('--'):end+=1
    command[index:end]=list(map(str,[1,2,4,8,16,24,32,48,64]))
    save(config/'command.json',command)
    data=json.loads((original/'requests.json').read_text())
    if focus=='serving-family':
        # Preselected production text inputs, not responses from this image.
        # Regenerate the independent worker gate before graph conversion.
        source=json.loads(Path('/workspaces/serve/m1-http-r1/image-r9/text-reference.json').read_text())
        cases=[]
        for row in source:
            if row.get('phase')=='warmup':continue
            ids=row['input_ids'];batch=len(ids)if isinstance(ids[0],list)else 1
            length=len(ids[0])if batch>1 else len(ids)
            outputs=len(row['output_ids'][0])if batch>1 else len(row['output_ids'])
            assert (length,outputs)in[(128,128),(64,1),(512,1),(1024,1)]
            cases.append(dict(input_ids=ids,text=row['text'],outputs=outputs,prefill_tokens=8192))
            if batch==64:
                for bucket in[24,48]:cases.append(dict(input_ids=ids[:bucket],text=row['text'][:bucket],outputs=128,prefill_tokens=8192))
        spec=importlib.util.spec_from_file_location('family_text_corpus',REPO/'serve/gpu-l1/generic/text-corpus.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        cases+=module.shared_prefix_cases(Path('/workspaces/models/qwen3-0.6b/hf'),Path('/workspaces/engine/data/ShareGPT.json'))
        assert len(cases)==22
        data.update(capture=cases[:2],family_cases=cases[2:],linux_service=False,reference_policy='current-worker',
                    family_step_budgets=True,family_completion_events=True,capture_full_gate=True,require_fixture_reference=False,
                    family_timeout_seconds=3600)
        save(config/'requests.json',data);return
    cases=[*data['capture'],*data.get('family_cases',[])]
    extra=[]
    for case in cases:
        ids=case['input_ids'];batched=isinstance(ids[0],list)
        if batched and len(ids)==64:
            for batch in [24,48]:extra.append(dict(input_ids=ids[:batch],outputs=128,prefill_tokens=8192))
        if not batched and len(ids)in[512,1024]:
            extra.append(dict(input_ids=ids,outputs=128,prefill_tokens=128))
    assert sum(isinstance(c['input_ids'][0],list)and len(c['input_ids'])==24 for c in extra)==2
    assert sum(isinstance(c['input_ids'][0],list)and len(c['input_ids'])==48 for c in extra)==2
    assert sum(c['prefill_tokens']==128 for c in extra)>=4
    if text_reference:
        # Reuse inputs and original-worker outputs chosen before any native
        # response. Never select a replacement corpus from observed mismatches.
        rows=json.loads(text_reference.read_text())
        assert len(rows)==4 and sorted(r['batch']for r in rows)==[24,24,48,48]
        extra=[c for c in extra if not isinstance(c['input_ids'][0],list)]
        for row in rows:
            assert row['input_length']==128 and row['outputs']==128
            assert len(row['input_ids'])==row['batch'] and all(len(v)==128 for v in row['input_ids'])
            assert len(row['output_ids'])==row['batch'] and all(len(v)==128 for v in row['output_ids'])
            extra.append(dict(input_ids=row['input_ids'],outputs=128,prefill_tokens=8192,output_ids=row['output_ids']))
    data.update(linux_service=False,reference_policy='current-worker',family_step_budgets=True,family_completion_events=True,
                capture_full_gate=True,require_fixture_reference=bool(text_reference),
                family_cases=[*data.get('family_cases',[]),*extra])
    save(config/'requests.json',data)

def cleanup_capture(job,failed):
    """Leave one packed output, not a large recorder spool or build copies.

    Run only after the guest and compiler have exited. Every candidate is
    checked against the operator's repository and running-process guards.
    The existing producer itself is the only allowed process using this job.
    """
    paths=[job/'init.cpio.gz',job/'recorder-build',job/'tmp',job/'home']
    paths+=list((job/'record').glob('events-*.bin'))
    if failed:paths.append(job/'image')
    deleted=[];kept=[];total=0
    repository='/workspaces/repository'
    cited_job=subprocess.run(['git','-C',repository,'grep','-F',str(job),'origin/main'],capture_output=True,text=True)
    if cited_job.returncode not in[0,1]:raise RuntimeError(cited_job.stderr)
    active_job=subprocess.run(['pgrep','-af',str(job)],capture_output=True,text=True)
    if active_job.returncode not in[0,1]:raise RuntimeError(active_job.stderr)
    others=[line for line in active_job.stdout.splitlines()if int(line.split(None,1)[0])!=os.getpid()]
    if cited_job.returncode==0 or others:
        return dict(freed_bytes=0,deleted=[],retained=[dict(path=str(job),reason='repository citation'if cited_job.returncode==0 else'active process')])
    for path in paths:
        if not path.exists()and not path.is_symlink():continue
        cited=subprocess.run(['git','-C',repository,'grep','-F',str(path),'origin/main'],capture_output=True,text=True)
        if cited.returncode not in[0,1]:raise RuntimeError(cited.stderr)
        used=subprocess.run(['pgrep','-af',str(path)],capture_output=True,text=True)
        if used.returncode not in[0,1]:raise RuntimeError(used.stderr)
        others=[line for line in used.stdout.splitlines()if int(line.split(None,1)[0])!=os.getpid()]
        if cited.returncode==0 or others:
            kept.append(dict(path=str(path),reason='repository citation'if cited.returncode==0 else'active process'));continue
        size=int(subprocess.check_output(['du','-sx','-B1',str(path)],text=True).split()[0])
        if path.is_dir()and not path.is_symlink():shutil.rmtree(path)
        else:path.unlink()
        total+=size;deleted.append(str(path))
    return dict(freed_bytes=total,deleted=deleted,retained=kept)

def execute(job):
    result=dict(pass_=False,diagnostic=True,stage='guest startup',boundary='Builder diagnostic: Qwen3-0.6B BF16, accepted SGLang 0.5.23 kernels, guest-loopback HTTP/SSE TCP with input IDs, no tokenizer, original-worker output ID gate; no service throughput claim')
    try:
        payload=['qemu-system-x86_64','-kernel','/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64',
                 '-initrd',str(job/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime',
                 '-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on',
                 '-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none']
        with Path('/workspaces/gpu.lock').open('a')as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            save(Path('/workspaces/serve/last-guest.json'),dict(run=str(job/'guest'),activity='M1 production chunked-prefill and B24/B48 capture; stock Linux CUDA guest',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            with launcher.launch(payload,job/'guest',profile='small',lock_held=True)as vm:
                cfg=json.loads((job/'job.json').read_text());full=cfg['focus']=='serving-family'
                deadline=time.monotonic()+(3600 if full else 900);verified=False
                result['stage']='production original-worker gate and coupled capture';save(job/'progress.json',result)
                while not(job/'guest-ended.json').exists():
                    assert vm.poll()is None,'Capture guest exited; see guest/eval-boot.log'
                    assert time.monotonic()<deadline,'Production chunk capture deadline exceeded'
                    if not verified and(job/'record/server.log').exists():vm.verify();verified=True
                    assert sum(p.stat().st_size for p in(job/'record').glob('events-*.bin'))<(24 if full else 16)<<30,'Recorder exceeded its bounded disk budget'
                    time.sleep(.2)
                ended=json.loads((job/'guest-ended.json').read_text());assert ended['status']==0,ended
                assert verified,'Capture ended before shared-launcher affinity verification'
        record=job/'record';captured=json.loads((record/'result.json').read_text());assert captured['family_capture']
        assert captured.get('full_generation_gate'),'Chunk/bucket capture needs the complete original-worker generation gate'
        files=list(record.glob('programs-*.json'));assert len(files)==1
        programs=json.loads(files[0].read_text())
        assert all(p.get('model_completion_event')=='timestamped'for p in programs.values()),'Missing recorded production CUDA timestamped model-completion event'
        cfg=json.loads((job/'job.json').read_text())
        required=['decode-1','prefill-1-128']if cfg['focus']=='chunk-b1'else['decode-24','decode-48','prefill-24-3072','prefill-48-6144']
        if cfg['focus']=='serving-family':required=['decode-'+str(b)for b in[1,4,16,24,32,48,64]]+['prefill-'+str(b)+'-'+str(b*128)for b in[1,4,16,24,32,48,64]]+['prefill-1-64','prefill-1-512','prefill-1-1024','prefill-1-64-p1024-e64']
        assert all(key in programs and len(programs[key]['captures'])==2 for key in required),'Missing paired production buckets'
        prefix=[p for p in programs.values()if any(p.get('prefix_lengths',[]))]
        if cfg['focus']!='buckets-24-48':
            assert prefix and all(len(p['captures'])==2 for p in prefix),'Missing paired production prefix chunks'
            if cfg['focus']=='chunk-b1':assert {p['prefix_lengths'][0]for p in prefix}=={128,256,384}
        rows=json.loads((record/'reference.json').read_text())
        gate_tokens=sum(len(tokens)for row in rows[1:]for tokens in(row['output_ids']if isinstance(row['output_ids'][0],list)else[row['output_ids']]))
        assert gate_tokens==captured['gate_tokens'],'Capture and reported full gate disagree'
        result.update(pass_=True,stage='production chunks captured; runtime integration pending',
                      programs=len(programs),prefix_programs=len(prefix),required=required,
                      gate_tokens=gate_tokens)
        # The GPU lock is already released. Convert the large recorder spool
        # to the self-contained opaque payload needed by CPU runtime rebuilds;
        # keep the worker vectors and program metadata, not another raw copy.
        result['stage']='CPU packing of qualified source programs';save(job/'progress.json',result)
        with(job/'compile.log').open('w')as log:
            subprocess.run([PYTHON,str(REPO/'serve/gpu-l1/generic/compile.py'),str(record),str(job/'image')],
                           env=dict(os.environ,TMPDIR=str(job/'tmp')),stdout=log,stderr=subprocess.STDOUT,check=True)
        packed=json.loads((job/'image/family.json').read_text())
        assert (job/'image/memory.bin').stat().st_size==packed['payload_bytes'],'Incomplete packed image'
        result.update(image=str(job/'image'),stage='source gate and CPU pack complete; native integration pending')
    except BaseException as error:result.update(pass_=False,error=repr(error),traceback=traceback.format_exc())
    finally:
        try:result['cleanup']=cleanup_capture(job,not result['pass_'])
        except BaseException as error:result.update(pass_=False,cleanup_error=repr(error))
        save(job/'done.json',result)
    return 0 if result['pass_']else 1

def submit(args):
    job=args.output.resolve();assert job.is_relative_to('/workspaces/serve')
    with Path('/workspaces/serve/queue.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job.mkdir(exist_ok=False);source=job/'source';source.mkdir()
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
        archive=subprocess.Popen(['git','archive',revision,'serve'],cwd=REPO,stdout=subprocess.PIPE)
        subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
        for name in ['record','tmp','home']:(job/name).mkdir()
        if args.text_reference:assert args.focus=='buckets-24-48' and not args.reference_cache
        fixture(job,args.text_reference,args.focus)
        data=json.loads((job/'config/requests.json').read_text());data['capture_focus']=args.focus;save(job/'config/requests.json',data)
        # Build the existing recorder from this source snapshot before taking
        # the GPU reservation. Its payloads and every temporary stay on PVC.
        spec=importlib.util.spec_from_file_location('chunk_recorder',source/'serve/kernels/image.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        recorder=module.prepare(job/'recorder-build');shutil.copyfile(recorder/'recorder.so',job/'recorder.so')
        fixture_env=json.loads((job/'config/requests.json').read_text())['environment']
        # The supervisor does not import engine hooks. capture.py installs
        # fixture PYTHONPATH only in the actual recorded CUDA worker.
        env=dict({k:v for k,v in fixture_env.items()if k!='PYTHONPATH'},
                 MODELOS_FAMILY_CONFIG=str(job/'config'),MODELOS_IMAGE_RECORDER=str(job/'recorder.so'),
                 MODELOS_IMAGE_BAR_READERS='8',
                 MODELOS_IMAGE_TIMING='1',MODELOS_IMAGE_DMA_RM_RANGES='1',
                 TMPDIR=str(job/'tmp'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',
                 PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin')
        if args.reference_cache:
            shutil.copyfile(args.reference_cache,job/'reference-cache.json')
            env['MODELOS_FAMILY_REFERENCE']=str(job/'reference-cache.json')
            env['MODELOS_FAMILY_REFERENCE_REQUIRED']='1'
        argv=[PYTHON,str(source/'serve/gpu-l1/generic/capture.py'),str(job/'record')]
        finish='from pathlib import Path; import json,sys; Path(sys.argv[1]).write_text(json.dumps(dict(status=int(sys.argv[2]))))'
        script='set -e\nulimit -c 0\nunset PYTHONPATH\n'+''.join('unset '+k+'\n'for k in os.environ if k.startswith(('ENGINE_','MODELOS_')))
        script+=''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())
        script+='set +e\n'+shlex.join(argv)+' > '+shlex.quote(str(job/'capture.log'))+' 2>&1\nstatus=$?\n'
        script+=shlex.join([PYTHON,'-S','-c',finish,str(job/'guest-ended.json')])+' "$status"\nexit "$status"\n'
        (job/'guest.sh').write_text(script);save(job/'job.json',dict(source_commit=revision,diagnostic=True,focus=args.focus))
        prepare(job)
        with(job/'job.log').open('w')as log:
            child=subprocess.Popen([PYTHON,str(source/'serve/eval/chunks.py'),'run',str(job)],cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
        save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('submit');p.add_argument('--output',type=Path,required=True);p.add_argument('--reference-cache',type=Path)
    p.add_argument('--focus',choices=['all','chunk-b1','buckets-24-48','serving-family'],default='all')
    p.add_argument('--text-reference',type=Path,help='Keep preselected text inputs and require their unchanged original-worker vectors before full graph qualification')
    p=sub.add_parser('run');p.add_argument('job',type=Path);args=parser.parse_args()
    if args.action=='run':raise SystemExit(execute(args.job))
    try:submit(args)
    except BaseException as error:
        if args.output.is_dir():save(args.output/'done.json',dict(pass_=False,stage='prepare',error=repr(error)))
        raise
