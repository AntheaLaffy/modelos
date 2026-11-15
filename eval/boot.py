"""Focused serial/HTTP and original GPU-bootstrap diagnostic over the canonical framework.

This is functional bring-up, not a changed benchmark scene or a model test.
It reuses the guest launcher, queue and memory supervisor. No kernel, image,
base, checkout or framework source tree is copied into the job.
"""
import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from tools.paths import build_locks, paths
from eval.guest import launch
from eval.memory import QEMU_OVERHEAD_MIB, supervise
from eval.result import save
ROOT=Path(__file__).resolve().parents[1]

def locks():
    """The one build's two leases, shared: a rebuild waits for this read."""
    return build_locks(paths['build'])

# One table for every mode: what it waits for, and what it then claims. The
# wait and the pass condition are the same list, so a mode cannot stop on
# less than it claims, and a claim cannot be narrower than its wait.
MODES = {
    'control': dict(
        boundary='No-GPU Rust serial/System metadata/control-plane HTTP only; no model arithmetic, parity or performance',
        gpu=False, deadline=90, requires=()),
    'native-image': dict(
        boundary='Actual no-GPU selected Native Image header, directory and body (weights/module bytes) reads plus control-plane HTTP; no model arithmetic, parity or performance',
        gpu=False, deadline=90, requires=(
            'ROLE_NATIVE_IMAGE admitted key=', 'ROLE_NATIVE_BODY disk_steps_complete')),
    'gpu-bootstrap': dict(
        boundary='Actual original GPU bootstrap/private MMU/channel and selected Native Image payload reads and fenced tensor/module/template/local/KV/input initialization and same-Instance native compiler binding plus control-plane HTTP; no model arithmetic, parity or performance',
        gpu=True, deadline=600, requires=(
            'ROLE_GPU_BOOTSTRAP fenced_complete',
            'ROLE_NATIVE_RESOURCES private_space_ready',
            'ROLE_NATIVE_RESOURCES channels_ready',
            'ROLE_NATIVE_IMAGE admitted key=',
            'ROLE_NATIVE_BODY disk_steps_complete',
            'ROLE_NATIVE_UPLOAD tensors_fenced',
            'ROLE_NATIVE_CODE modules_fenced',
            'ROLE_NATIVE_INSTANCE registered id=',
            'ROLE_NATIVE_RESOURCES entries_local_fenced',
            'ROLE_NATIVE_INPUTS pool_inputs_fenced',
            'ROLE_NATIVE_ACCEPTANCE bound instance=')),
}
# The same boot and resource table; this one continues with an original model
# request instead of ending at control-plane readiness.
MODES['native-request'] = dict(MODES['gpu-bootstrap'], native_request=True,
    boundary='Actual0.6B original128/128 HTTP request and exact reference IDs/text; no performance or8B/Flash claim',
    requires=MODES['gpu-bootstrap']['requires']+('ROLE_NATIVE_TEXT ready binding=', 'ROLE_NATIVE_ROUNDS work_data_ready'))

# A mode's own failure markers: reaching one ends its wait at once rather than
# at the deadline, so the failing phase is what the receipt records.
FAILURES = {
    'gpu-bootstrap': ('ROLE_GPU_BOOTSTRAP_ERROR', 'ROLE_GPU_BOOTSTRAP prepare_error',
                      'ROLE_NATIVE_RESOURCES private_space_error',
                      'ROLE_NATIVE_RESOURCES channels_error', 'ROLE_NATIVE_IMAGE_ERROR',
                      'ROLE_NATIVE_IMAGE source_error', 'ROLE_NATIVE_BODY_ERROR',
                      'ROLE_NATIVE_UPLOAD_ERROR', 'ROLE_NATIVE_CODE_ERROR', 'ROLE_NATIVE_RESOURCES init_error',
                      'ROLE_NATIVE_ACCEPTANCE bind_error', 'ROLE_NATIVE_ACCEPTANCE prepare_error'),
    'native-image': ('ROLE_NATIVE_IMAGE_ERROR', 'ROLE_NATIVE_IMAGE source_error',
                     'ROLE_NATIVE_BODY_ERROR'),
}

FAILURES['native-request'] = FAILURES['gpu-bootstrap'] + ('ROLE_NATIVE_ROUND prepare_error',)

def inputs(mode='control'):
    mode=dict(MODES[mode],name=mode)
    build=json.loads((paths['build']/'build-done.json').read_text())
    if not build.get('pass_')or build.get('boot_format')!='uefi-gpt':
        raise ValueError('Run the canonical full build with its one EFI/GPT Image first')
    disk=Path(build['disk']).resolve();kernel=Path(build['kernel']).resolve()
    if not disk.is_file()or not kernel.is_file():raise ValueError('Missing canonical build artifact')
    with disk.open('rb')as stream:
        stream.seek(512)
        if stream.read(8)!=b'EFI PART':raise ValueError('Canonical boot Image has no GPT')
    # The Image is a path that a later build replaces. Record what was there
    # when the job was submitted, so a guest that booted a different Image is
    # visible as such rather than passing for the one that was named.
    # Size and mtime are what changes when a build replaces the file, and they
    # cost one `stat`. The digest is the byte-level identity, taken once and
    # recorded, so a reader can prove it without trusting mtimes.
    stat=disk.stat()
    digest=hashlib.sha256()
    with disk.open('rb')as stream:
        for block in iter(lambda:stream.read(1<<22),b''):digest.update(block)
    image=dict(path=str(disk),bytes=stat.st_size,modified_ns=stat.st_mtime_ns,
               sha256=digest.hexdigest())
    memory=max(26624,build.get('required_memory_mib',0))
    result=dict(suite='boot',mode=mode['name'],boundary=mode['boundary'],
        gpu=mode['gpu'],gpu_passthrough=mode['gpu'],deadline=mode['deadline'],
        requires=list(mode['requires']),failures=list(FAILURES.get(mode['name'],())),
        role_memory_mib=memory,
        build=build,image=image,
        budget_mib=memory+QEMU_OVERHEAD_MIB+8192,host_budget_mib=8192,
        request=dict(method='GET',path='/modelos_stats'),
        source_identity=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    if mode.get('native_request'):
        from eval.native_request import inputs as request_inputs
        result['native_request']=request_inputs()
    return result

def worker(job):
    config=json.loads((job/'inputs.json').read_text())
    result=dict(pass_=False,mode=config['mode'],boundary=config['boundary'],real_guest_started=False,http_attempts=0,http_errors={})
    try:
        with locks(),(paths['jobs']/'queue.lock').open('a')as queue:
            fcntl.flock(queue,fcntl.LOCK_EX)
            build=config['build'];disks=[row['path']for row in build.get('model_disks',[])]
            # Retain addresses/names as raw diagnostic evidence, not a copied
            # kernel. A later canonical build may replace this ELF, so its
            # future symbol table must never be used for this guest's RIP.
            elf=Path(build['kernel']).parents[3]/'vmlinux'
            with (job/'kernel-symbols.txt').open('w') as symbols:
                subprocess.run(['nm','-nC',str(elf)],stdout=symbols,check=True)
            result['kernel_symbols']=dict(path=str(job/'kernel-symbols.txt'),
                actual_build_commit=build['repo'])
            with launch([],job/'guest',profile='small'if config['gpu']else'cpu-only',timing_disk=build['disk'],
                    firmware_disk=build['disk'],nvme=True,gpu=config['gpu'],
                    role_memory_mib=config['role_memory_mib'],data_disks=disks)as vm:
                try:
                    result['real_guest_started']=True;result['qemu_pid']=vm.pid
                    deadline=time.monotonic()+config['deadline'];observed=None
                    while time.monotonic()<deadline:
                        log=(job/'guest/eval-boot.log').read_text(errors='replace')
                        # A stage-boundary observation, once, without a timeout
                        # threshold or another boot. Keep CPU states if the owner
                        # never gets as far as the NVMe/HTTP failure collector.
                        if 'ROLE_READY cores started' in log and 'ROLE_NVME_READY' not in log and 'after_cores' not in result:
                            result['after_cores'] = dict(
                                registers=vm.qmp('human-monitor-command',{'command-line':'info registers'}),
                                cpus=vm.qmp('human-monitor-command',{'command-line':'info cpus'}))
                        if any(marker in log for marker in ('ROLE_EXCEPTION','ROLE_PANIC','ROLE_ABORT','ROLE_SYSTEM_IMAGE_ERROR')):raise RuntimeError('Guest fatal boot state; see retained serial log')
                        if vm.poll()is not None:raise RuntimeError('Guest exited before first HTTP response')
                        if any(marker in log for marker in config['failures']):
                            result['pci']=vm.qmp('human-monitor-command',{'command-line':'info pci'})
                            result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
                            raise RuntimeError('Actual GPU resource activation refused; see original serial diagnostic')
                        if 'ROLE_BOOT rust entry' in log and 'ROLE_SYSTEM_IMAGE segments=' in log and observed is None:
                            connection=http.client.HTTPConnection(vm.host,8000,timeout=.5)
                            try:
                                result['http_attempts']+=1
                                connection.request('GET','/modelos_stats',headers={'Connection':'close'})
                                response=connection.getresponse();body=response.read(4096)
                                observed=dict(status=response.status,body=body.decode('utf-8',errors='replace'))
                                result['http']=observed
                            except(OSError,http.client.HTTPException)as error:
                                kind=type(error).__name__
                                result['http_errors'][kind]=result['http_errors'].get(kind,0)+1
                                result['last_http_error']=repr(error)
                            finally:connection.close()
                        # The mode is done when the answer is in and every line it
                        # requires has been written. Nothing narrower stops it: the
                        # pass condition below is this same list.
                        if observed is not None and all(marker in log for marker in config['requires']):break
                        time.sleep(.05)
                    if config.get('native_request'):
                        if not all(marker in log for marker in config['requires']):
                            result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
                            result['cpus']=vm.qmp('human-monitor-command',{'command-line':'info cpus'})
                            raise RuntimeError('No model request before actual round-data readiness')
                        from eval.native_request import run as request_check
                        result['native_request']=request_check(vm,job,config['native_request'],deadline)
                        log=(job/'guest/eval-boot.log').read_text(errors='replace')
                    result['http']=observed
                    result['rust_entry']='ROLE_BOOT rust entry' in log
                    result['system_header_read']='ROLE_SYSTEM_IMAGE segments=' in log
                    # Every line the mode requires, kept verbatim: the receipt is
                    # the guest's own words, not this file's summary of them.
                    result['requires_lines']={marker:[row for row in log.splitlines()if marker in row][-1:]
                        for marker in config['requires']}
                    result['gpu_bootstrap_complete']='ROLE_GPU_BOOTSTRAP fenced_complete' in log
                    result['private_space_ready']='ROLE_NATIVE_RESOURCES private_space_ready' in log
                    result['native_channels_ready']='ROLE_NATIVE_RESOURCES channels_ready' in log
                    result['native_image_admitted']='ROLE_NATIVE_IMAGE admitted key=' in log
                    if result['native_image_admitted']:
                        result['native_image_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_IMAGE admitted key=' in row][-1]
                        result['model_disk_features']=[row for row in log.splitlines()if 'ROLE_MODEL_DISK_FEATURES' in row]
                    result['native_bound']='ROLE_NATIVE_ACCEPTANCE bound instance=' in log
                    result['native_kv_inputs_initialized']='ROLE_NATIVE_INPUTS pool_inputs_fenced' in log
                    result['native_instance_registered']='ROLE_NATIVE_INSTANCE registered id=' in log
                    result['native_entries_local_initialized']='ROLE_NATIVE_RESOURCES entries_local_fenced' in log
                    if result['native_entries_local_initialized']:
                        result['native_resources_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_RESOURCES entries_local_fenced' in row][-1]
                    result['native_code_uploaded']='ROLE_NATIVE_CODE modules_fenced' in log
                    if result['native_code_uploaded']:
                        result['native_code_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_CODE modules_fenced' in row][-1]
                    result['native_tensors_uploaded']='ROLE_NATIVE_UPLOAD tensors_fenced' in log
                    if result['native_tensors_uploaded']:
                        result['native_upload_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_UPLOAD tensors_fenced' in row][-1]
                    result['native_body_complete']='ROLE_NATIVE_BODY disk_steps_complete' in log
                    if result['native_body_complete']:
                        line=[row for row in log.splitlines()if 'ROLE_NATIVE_BODY disk_steps_complete' in row][-1]
                        result['native_body_line']=line
                        # What the read moved, as its own line states it, so a run
                        # that read nothing cannot look like a full read.
                        result['native_body_bytes']={field.split('=')[0]:int(field.split('=')[1].removesuffix(';'),16)
                            for field in line.split()if '=' in field}
                    # The Image named at submit is the one the guest ran: another
                    # build may have replaced the file under it between the two.
                    stat=Path(config['image']['path']).stat()
                    result['image_unchanged']=(stat.st_size,stat.st_mtime_ns)==(
                        config['image']['bytes'],config['image']['modified_ns'])
                    result['pass_']=bool(observed and observed['status']==200
                        and json.loads(observed['body']).get('control_plane')is True
                        and all(row for row in result['requires_lines'].values())
                        and result['image_unchanged']
                        and (not config.get('native_request')or result['native_request']['pass_']))
                    if not result['pass_']:
                        result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
                        if not result['image_unchanged']:
                            raise RuntimeError('The Image was replaced while the guest ran; this is not a receipt for the Image the job named')
                        raise RuntimeError('Required real boot/HTTP/GPU-resource evidence absent at the declared deadline')
                finally:
                    if not result.get('pass_'):
                        try:
                            result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
                            result['cpus']=vm.qmp('human-monitor-command',{'command-line':'info cpus'})
                        except BaseException as diagnostic:
                            result['register_error']=repr(diagnostic)

    except BaseException as error:result['error']=repr(error);traceback.print_exc()
    finally:save(job/'done.json',result)
    return 0 if result['pass_']else 1

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--worker',action='store_true')
    # One mode says what the run waits for and what it claims. The two older
    # spellings stay as aliases of their mode rather than as second switches,
    # so a caller cannot ask for a combination no mode describes.
    p.add_argument('--mode',choices=sorted(MODES),default='control')
    p.add_argument('--gpu-bootstrap',dest='mode',action='store_const',const='gpu-bootstrap',
        help='the gpu-bootstrap mode (alias)')
    p.add_argument('--native-image',dest='mode',action='store_const',const='native-image',
        help='the native-image mode (alias)')
    args=p.parse_args(argv)
    if args.worker:return worker(args.output.resolve())
    with locks():
        config=inputs(args.mode)
        if args.dry_run:print(json.dumps(config,indent=2));return 0
        job=(args.output or paths['jobs']/('rust-boot-'+str(time.time_ns()))).resolve()
        if not job.is_relative_to(paths['jobs'].resolve())or job.exists():raise ValueError('Use a fresh job directory under the Workspace jobs root')
        job.mkdir(parents=True);save(job/'inputs.json',config)
        command=[sys.executable,'-m','eval.boot','--worker','--output',str(job)]
        code,memory=supervise(job,command,budget_mib=config['budget_mib'],host_mib=config['host_budget_mib'],cwd=ROOT)
        print(job/'done.json',flush=True);return code
if __name__=='__main__':raise SystemExit(main())
