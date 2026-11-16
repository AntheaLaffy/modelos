"""Larger Flash context capture on the existing official GPU queue/launcher."""
import fcntl,json,shlex,shutil,time
from pathlib import Path
from eval.artifacts import snapshot_file
from eval.guest import launch
from eval.strata.oracle import PYTHON,ENGINE
from tools.paths import paths

def freeze(config,storage):
    if config.get('cpu_layers'):
        from eval.strata.cpu_capture import freeze as freeze_cpu
        return freeze_cpu(config,storage)
    # Host executables are immutable inputs for this job, not another boot
    # Image/kernel/base. Every snapshot is raw submission evidence.
    out={k:config[k] for k in ('context','slot_context','slots')}
    for name in ('engine','recorder','prompt_ids'):
        out[name]=snapshot_file(config[name],storage/('capture-'+name),immutable=name!='prompt_ids')
    worker=Path(__file__).resolve().parents[2]/'kernels/capture/offload/context_capture.py'
    out['worker']=snapshot_file(worker,storage/'context-capture.py')
    out['adapter']=snapshot_file(Path(__file__),storage/'source-capture-adapter.py')
    return out

def execute(job,config):
    c=config['capture'];bundle=Path(config['bundle']);root=job/'offload-capture';root.mkdir()
    for name in ('engine','recorder','prompt_ids','worker'):
        shutil.copy2(c[name],root/name)
    cmd=[str(paths['workspace']/PYTHON),'/out/worker','--source',str(paths['guest_offload_source']),
         '--component',str(paths['guest_state']/'image/opt/strata/components/engine'/ENGINE),
         '--engine','/out/engine','--recorder','/out/recorder','--model-config',str(paths['guest_model_config']),
         '--prompt-ids','/out/prompt_ids','--out','/out','--context',str(c['context']),
         '--slot-context',str(c['slot_context']),'--slots',str(c['slots'])]
    (root/'guest.sh').write_text('set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n'
        'export HOME=/tmp/capture-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\nmkdir -p "$HOME"\n'
        +shlex.join(cmd)+'\n')
    payload=['qemu-system-x86_64','-kernel',str(bundle/'kernel'),'-initrd',str(bundle/'init.cpio.gz'),
        '-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs',
        f'local,path={bundle / "root"},mount_tag=perfroot,security_model=none,readonly=on',
        '-virtfs',f'local,path={bundle},mount_tag=workspace,security_model=none,readonly=on',
        '-virtfs',f'local,path={root},mount_tag=offloadout,security_model=none']
    result=dict(pass_=False,diagnostic=True,boundary='original annotated source capture only; no serving timing/native context claim')
    try:
        with paths['gpu_lock'].open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with launch(payload,root,profile='offload',timing_disk=Path(config['disk']),lock_held=True) as vm:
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
