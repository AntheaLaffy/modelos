"""Original CPU-layer reference observation on the official GPU queue."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from eval.artifacts import snapshot_file
from eval.guest import launch, vendor
from tools.paths import paths


REQUIRED = ('modelos_strata_host_role','modelos_strata_tier_map','modelos_strata_plan_binding',
    'modelos_strata_window_boundary','modelos_strata_dispatch')


def plan(config):
    for name in ('engine','recorder','request_source','source_configuration'):
        if not Path(config[name]).is_file():raise ValueError('Missing original input: '+name)
    symbols=subprocess.check_output(['nm','-D','--defined-only',config['recorder']],text=True)
    exported={line.split()[-1] for line in symbols.splitlines() if line.split()}
    if not set(REQUIRED)<=exported:raise ValueError('Published observer lacks layer annotations')
    original=json.loads(Path(config['source_configuration']).read_text())
    request=json.loads(Path(config['request_source']).read_text())
    if original.get('executable') != config['engine'] or not original.get('engine_modified'):
        raise ValueError('Reference does not name the original annotated engine')
    if len(request['input_ids']) != 64 or len(request['output_ids']) != 16:
        raise ValueError('Not the retained prompt window request')
    return dict(gpu=True,profile='offload',request_input_tokens=64,request_output_tokens=16,
        windows=3,layers_per_window=48,original_args=original['args'],annotations=list(REQUIRED),
        engine=config['engine'],recorder=config['recorder'],
        boundary='Untimed original Strata observation with unchanged numerical code and published observer. '
            'GDB reads layer results before shared-buffer reuse; ModelOS checks remain no-GPU.')


def freeze(config,storage):
    plan(config)
    out={name:str(Path(config[name]).resolve()) for name in ('engine','recorder')}
    for name in ('request_source','source_configuration'):
        out[name]=snapshot_file(config[name],storage/name)
    out.update(cpu_layers=True,adapter=str(Path(__file__).resolve()))
    return out


def execute(job,config):
    c=config['capture'];bundle=Path(config['bundle']);root=job/'offload-capture';root.mkdir()
    source=Path(__file__).resolve().parents[2]
    for name in ('request_source','source_configuration'):
        # Raw request/configuration evidence, not copied project sources.
        (root/name).write_bytes(Path(c[name]).read_bytes())
    shares={'cpu-source':source,'cpu-tools':Path('/usr'),
        'cpu-engine':Path(c['engine']).parent,'cpu-observer':Path(c['recorder']).parent}
    spec=dict(source=str(paths['guest_offload_source']),checkout='/tmp/cpu-source',
        component=str(paths['guest_state']/'image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13'),
        engine='/tmp/cpu-engine/'+Path(c['engine']).name,
        recorder='/tmp/cpu-observer/'+Path(c['recorder']).name)
    (root/'cpu-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    cmd=[str(paths['workspace']/'state/image/opt/strata/terminal/python/bin/python3'),
        '/tmp/cpu-source/kernels/capture/offload/cpu_layers_request.py','/out/cpu-spec.json']
    script='set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n'
    script+='export HOME=/tmp/cpu-reference-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\nmkdir -p "$HOME"\n'
    for tag in shares:
        script+='mkdir -p /tmp/'+tag+'\nmount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,ro '+tag+' /tmp/'+tag+'\n'
    (root/'guest.sh').write_text(script+shlex.join(cmd)+'\n')
    payload=['qemu-system-x86_64','-kernel',str(bundle/'kernel'),'-initrd',str(bundle/'init.cpio.gz'),
        '-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs',
        f'local,path={bundle/"root"},mount_tag=perfroot,security_model=none,readonly=on',
        '-virtfs',f'local,path={bundle},mount_tag=workspace,security_model=none,readonly=on',
        '-virtfs',f'local,path={root},mount_tag=offloadout,security_model=none']
    for tag,path in shares.items():
        payload+=['-virtfs',f'local,path={path},mount_tag={tag},security_model=none,readonly=on']
    observed={name:Path(c[name]).stat() for name in ('engine','recorder')}
    result=dict(pass_=False,diagnostic=True,**plan(c))
    try:
        with paths['gpu_lock'].open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with launch(payload,root,profile='offload',timing_disk=Path(config['disk']),lock_held=True) as vm:
                # Longer than the engine's own READY budget (the driver sets
                # STRATA_ENGINE_READY_S), because this engine fills 23.38 GiB
                # of expert cache before READY and a debugger's stops slow
                # that fill. A shorter outer timer hides which one expired.
                end=time.monotonic()+3600
                while not (root/'COMPLETE').exists():
                    if (root/'cpu-layers/error.json').exists():
                        raise RuntimeError((root/'cpu-layers/error.json').read_text())
                    if vm.poll() is not None:raise RuntimeError('Reference guest exited; see eval-boot.log/engine.log')
                    if time.monotonic()>end:raise RuntimeError('Reference deadline, raw data retained')
                    time.sleep(.2)
        for name,before in observed.items():
            after=Path(c[name]).stat()
            if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
                raise RuntimeError('Original executable changed during observation')
        # The guest's own result says what it wrote; the audit reads the
        # recording back and reports the layers whose operand publication it
        # cannot find. It runs here rather than being trusted from the guest's
        # word, and its numbers are report-only (quote 157): a layer without
        # an operand publication is a number, not a failure.
        if (root/'cpu-layers/image.json').is_file():
            subprocess.check_call([sys.executable,
                str(paths['workspace']/'kernels/capture/offload/cpu_layers_audit.py'),
                str(root/'cpu-layers/image.json'),'--output',str(root/'cpu-layers/audit.json')],
                cwd=str(paths['workspace']))
        result.update(pass_=True,capture=str(root/'cpu-layers/result.json'),request=str(root/'request.json'),
            audit=str(root/'cpu-layers/audit.json') if (root/'cpu-layers/audit.json').is_file() else None,
            vendor_after=hex(vendor()))
    except Exception as error:result['error']=repr(error)
    (root/'capture-result.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['pass_']:raise RuntimeError(result['error'])
    return result
