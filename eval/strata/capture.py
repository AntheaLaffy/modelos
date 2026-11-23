"""Larger Flash context capture on the existing official GPU queue/launcher."""
import fcntl,json,shlex,time
from pathlib import Path
from eval.artifacts import snapshot_file
from eval.guest import launch
from eval.strata.oracle import ENGINE
from tools.paths import build_locks,paths

def freeze(config,storage):
    if config.get('cpu_layers'):
        from eval.strata.cpu_capture import freeze as freeze_cpu
        return freeze_cpu(config,storage)
    # The original engine/observer and this checkout are read-only shares,
    # as in cpu_capture; only the request bytes are submission evidence.
    out={k:config[k] for k in ('context','slot_context')}
    out.update(slots=config.get('slots',1),prefill=config.get('prefill','auto'))
    out['memory_mib']=config.get('memory_mib',32768)
    out['output_tokens']=config.get('output_tokens',128)
    for name in ('engine','recorder'):
        out[name]=str(Path(config[name]).resolve())
    out['root']=str(paths['stock_root'])
    out['state']=str(paths['offload_legacy_state'])
    out['model_config']=str(paths['offload_model_config'])
    out['prompt_ids']=snapshot_file(config['prompt_ids'],storage/'capture-prompt-ids')
    out['worker']=str(Path(__file__).resolve().parents[2]/'kernels/capture/offload/context_capture.py')
    out['adapter']=str(Path(__file__).resolve())
    return out

def execute(job,config):
    c=config['capture'];state=Path(c['state']);root=job/'offload-capture';root.mkdir()
    (root/'prompt_ids').write_bytes(Path(c['prompt_ids']).read_bytes())
    (root/'model-config.json').write_bytes(Path(c['model_config']).read_bytes())
    shares={'capture-source':Path(c['worker']).parents[3],
        'capture-engine':Path(c['engine']).parent,'capture-observer':Path(c['recorder']).parent}
    cmd=[str(state/'image/opt/strata/terminal/python/bin/python3'),'/tmp/capture-source/kernels/capture/offload/context_capture.py',
         '--source',str(state/'source'),
         '--component',str(state/'image/opt/strata/components/engine'/ENGINE),
         '--engine','/tmp/capture-engine/'+Path(c['engine']).name,
         '--recorder','/tmp/capture-observer/'+Path(c['recorder']).name,
         '--model-config','/out/model-config.json',
         '--prompt-ids','/out/prompt_ids','--out','/out','--context',str(c['context']),
         '--slot-context',str(c['slot_context']),'--slots',str(c['slots']),
         '--prefill',str(c['prefill']),'--output-tokens',str(c['output_tokens'])]
    script='set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n'
    script+='export HOME=/tmp/capture-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\nmkdir -p "$HOME"\n'
    for tag in shares:
        script+='mkdir -p /tmp/'+tag+'\nmount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,ro '+tag+' /tmp/'+tag+'\n'
    (root/'guest.sh').write_text(script+shlex.join(cmd)+'\n')
    payload=['qemu-system-x86_64','-kernel',str(paths['build']/'arch/x86/boot/bzImage'),
        '-initrd',str(paths['build']/'init.cpio.gz'),
        '-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs',
        f'local,path={c["root"]},mount_tag=perfroot,security_model=none,readonly=on',
        '-virtfs',f'local,path={paths["workspace"]},mount_tag=workspace,security_model=none,readonly=on',
        '-virtfs',f'local,path={root},mount_tag=offloadout,security_model=none']
    for tag,path in shares.items():
        payload+=['-virtfs',f'local,path={path},mount_tag={tag},security_model=none,readonly=on']
    result=dict(pass_=False,diagnostic=True,boundary='original annotated source capture only; no serving timing/native context claim')
    try:
        with build_locks(paths['build']),paths['gpu_lock'].open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with launch(payload,root,profile='offload',timing_disk=Path(config['disk']),
                        role_memory_mib=c['memory_mib'],lock_held=True) as vm:
                end=time.monotonic()+3600
                while not (root/'COMPLETE').exists():
                    if vm.poll() is not None:raise RuntimeError('source capture guest exited; see eval-boot.log/engine.log')
                    if time.monotonic()>end:raise RuntimeError('source capture did not close within3600s; raw data retained')
                    time.sleep(.2)
        result.update(pass_=True,request=str(root/'request.json'),configuration=str(root/'capture-config.json'),
                      capture=str(root/'capture'),loaded=str(root/'loaded.json'))
    except Exception as error:result['error']=repr(error)
    (root/'capture-result.json').write_text(json.dumps(result,indent=2)+'\n')
    # A capture-only job has no independent ModelOS run whose receipt could
    # succeed. Propagate failure here; ordinary optional oracles stay unchanged.
    if not result['pass_']:raise RuntimeError(result['error'])
    return result
