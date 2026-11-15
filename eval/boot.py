"""Focused serial/HTTP and original GPU-bootstrap diagnostic over the canonical framework.

This is functional bring-up, not a changed benchmark scene or a model test.
It reuses the guest launcher, queue and memory supervisor. No kernel, image,
base, checkout or framework source tree is copied into the job.
"""
import argparse
from contextlib import ExitStack
import fcntl
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from tools.paths import paths
from eval.guest import launch
from eval.memory import QEMU_OVERHEAD_MIB, supervise
from eval.result import save
ROOT=Path(__file__).resolve().parents[1]

def locks():
    held=ExitStack()
    for p in [paths['build'].with_name(paths['build'].name+'.lock'),paths['build']/'.build.lock']:
        f=held.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_SH)
    return held

def inputs(gpu_bootstrap=False,native_image=False,cpu_expert=None):
    build=json.loads((paths['build']/'build-done.json').read_text())
    if not build.get('pass_')or build.get('boot_format')!='uefi-gpt':
        raise ValueError('Run the canonical full build with its one EFI/GPT Image first')
    disk=Path(build['disk']).resolve();kernel=Path(build['kernel']).resolve()
    if not disk.is_file()or not kernel.is_file():raise ValueError('Missing canonical build artifact')
    with disk.open('rb')as stream:
        stream.seek(512)
        if stream.read(8)!=b'EFI PART':raise ValueError('Canonical boot Image has no GPT')
    memory=max(26624,build.get('required_memory_mib',0))
    if cpu_expert:
        from tests.cpu_expert import inputs as expert_inputs
        cpu_expert=expert_inputs(cpu_expert)
    result=dict(suite='boot',boundary=('Actual original GPU bootstrap/private MMU/channel and selected Native Image payload reads and fenced tensor/original-module upload plus control-plane HTTP; no model arithmetic, parity or performance' if gpu_bootstrap else 'Actual no-GPU selected Native Image header, directory and body (weights/module bytes) reads plus control-plane HTTP; no model arithmetic, parity or performance' if native_image else 'No-GPU Rust serial/System metadata/control-plane HTTP only; no model arithmetic, parity or performance'),
        build=build,gpu=gpu_bootstrap,gpu_passthrough=gpu_bootstrap,native_image=native_image,cpu_expert=cpu_expert,role_memory_mib=memory,
        budget_mib=memory+QEMU_OVERHEAD_MIB+8192,host_budget_mib=8192,
        request=dict(method='GET',path='/modelos_stats'),
        source_identity=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    if cpu_expert:result['boundary']='Actual no-GPU ring-0 production Expert callback parity plus control-plane HTTP; no full model request or performance'
    return result

def worker(job):
    config=json.loads((job/'inputs.json').read_text());result=dict(pass_=False,boundary=config['boundary'],real_guest_started=False,http_attempts=0,http_errors={})
    try:
        with locks(),(paths['jobs']/'queue.lock').open('a')as queue:
            fcntl.flock(queue,fcntl.LOCK_EX)
            build=config['build'];disks=[row['path']for row in build.get('model_disks',[])]
            with launch([],job/'guest',profile='small'if config['gpu']else'cpu-only',timing_disk=build['disk'],
                    firmware_disk=build['disk'],nvme=True,gpu=config['gpu'],
                    role_memory_mib=config['role_memory_mib'],data_disks=disks)as vm:
                result['real_guest_started']=True;result['qemu_pid']=vm.pid
                deadline=time.monotonic()+(600 if config['gpu']else 90);observed=None
                while time.monotonic()<deadline:
                    log=(job/'guest/eval-boot.log').read_text(errors='replace')
                    if 'ROLE_EXCEPTION' in log or 'ROLE_PANIC' in log:raise RuntimeError('Rust guest fault; see retained serial log')
                    if vm.poll()is not None:raise RuntimeError('Guest exited before first HTTP response')
                    if config['gpu']and any(marker in log for marker in (
                            'ROLE_GPU_BOOTSTRAP_ERROR','ROLE_GPU_BOOTSTRAP prepare_error',
                            'ROLE_NATIVE_RESOURCES private_space_error',
                            'ROLE_NATIVE_RESOURCES channels_error','ROLE_NATIVE_IMAGE_ERROR',
                            'ROLE_NATIVE_IMAGE source_error','ROLE_NATIVE_BODY_ERROR','ROLE_NATIVE_UPLOAD_ERROR','ROLE_NATIVE_CODE_ERROR')):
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
                    # A no-GPU run stops at the first answered request unless
                    # the selected model disk's own read is what is under
                    # test, which needs the payloads and the read to finish.
                    if observed is not None and config.get('native_image')and 'ROLE_NATIVE_BODY disk_steps_complete' in log:break
                    if config.get('native_image')and ('ROLE_NATIVE_BODY_ERROR' in log or 'ROLE_NATIVE_IMAGE_ERROR' in log):break
                    if config.get('native_image')and ('ROLE_NATIVE_IMAGE_ERROR' in log or 'ROLE_NATIVE_IMAGE source_error' in log):break
                    if observed is not None and not config.get('native_image')and (not config['gpu']or
                            'ROLE_GPU_BOOTSTRAP fenced_complete' in log and
                            'ROLE_NATIVE_RESOURCES private_space_ready' in log and
                            'ROLE_NATIVE_RESOURCES channels_ready' in log and
                            'ROLE_NATIVE_IMAGE admitted key=' in log and
                            'ROLE_NATIVE_BODY disk_steps_complete' in log and
                            'ROLE_NATIVE_UPLOAD tensors_fenced' in log and
                            'ROLE_NATIVE_CODE modules_fenced' in log):break
                    time.sleep(.05)
                if config.get('cpu_expert'):
                    from tests.cpu_expert import run as expert_check
                    result['cpu_expert']=expert_check(vm,config['cpu_expert'],job,Path(build['kernel']).parents[3]/'vmlinux')
                result['http']=observed
                result['rust_entry']='ROLE_BOOT rust entry' in log
                result['system_header_read']='ROLE_SYSTEM_IMAGE segments=' in log
                result['gpu_bootstrap_complete']='ROLE_GPU_BOOTSTRAP fenced_complete' in log
                result['private_space_ready']='ROLE_NATIVE_RESOURCES private_space_ready' in log
                result['native_channels_ready']='ROLE_NATIVE_RESOURCES channels_ready' in log
                result['native_image_admitted']='ROLE_NATIVE_IMAGE admitted key=' in log
                if config.get('native_image')and result['native_image_admitted']:
                    # The read's own receipt: the header's directory bytes and
                    # the admitted key, straight from the serial line.
                    line=[row for row in log.splitlines()if 'ROLE_NATIVE_IMAGE admitted key=' in row][-1]
                    result['native_image_line']=line
                    result['model_disk_features']=[row for row in log.splitlines()if 'ROLE_MODEL_DISK_FEATURES' in row]
                result['native_code_uploaded']='ROLE_NATIVE_CODE modules_fenced' in log
                if result['native_code_uploaded']:
                    result['native_code_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_CODE modules_fenced' in row][-1]
                result['native_tensors_uploaded']='ROLE_NATIVE_UPLOAD tensors_fenced' in log
                if result['native_tensors_uploaded']:
                    result['native_upload_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_UPLOAD tensors_fenced' in row][-1]
                result['native_body_complete']='ROLE_NATIVE_BODY disk_steps_complete' in log
                if (config['gpu']or config.get('native_image'))and result['native_body_complete']:
                    line=[row for row in log.splitlines()if 'ROLE_NATIVE_BODY disk_steps_complete' in row][-1]
                    result['native_body_line']=line
                    # What the read moved, as its own line states it, so a run
                    # that read nothing cannot look like a full read.
                    result['native_body_bytes']={field.split('=')[0]:int(field.split('=')[1].removesuffix(';'),16)
                        for field in line.split()if '=' in field}
                result['pass_']=bool(observed and observed['status']==200 and json.loads(observed['body']).get('control_plane')is True
                    and (not config['gpu']or result['gpu_bootstrap_complete']and result['private_space_ready']and result['native_channels_ready']and result['native_image_admitted']and result['native_body_complete']and result['native_tensors_uploaded']and result['native_code_uploaded'])
                    and (not config.get('native_image')or result['native_image_admitted']
                         and result['native_body_complete'])
                    and (not config.get('cpu_expert')or result['cpu_expert']['pass_']))
                if not result['pass_']:
                    result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
                    raise RuntimeError('Required real boot/HTTP/GPU-resource evidence absent at the declared deadline')
    except BaseException as error:result['error']=repr(error);traceback.print_exc()
    finally:save(job/'done.json',result)
    return 0 if result['pass_']else 1

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--gpu-bootstrap',action='store_true');p.add_argument('--native-image',action='store_true');p.add_argument('--cpu-expert',type=Path);args=p.parse_args(argv)
    if args.cpu_expert and (args.gpu_bootstrap or args.native_image):p.error('--cpu-expert uses the no-GPU control boot')
    if args.worker:return worker(args.output.resolve())
    with locks():
        config=inputs(args.gpu_bootstrap,args.native_image,args.cpu_expert)
        if args.dry_run:print(json.dumps(config,indent=2));return 0
        job=(args.output or paths['jobs']/('rust-boot-'+str(time.time_ns()))).resolve()
        if not job.is_relative_to(paths['jobs'].resolve())or job.exists():raise ValueError('Use a fresh job directory under the Workspace jobs root')
        job.mkdir(parents=True);save(job/'inputs.json',config)
        command=[sys.executable,'-m','eval.boot','--worker','--output',str(job)]
        code,memory=supervise(job,command,budget_mib=config['budget_mib'],host_mib=config['host_budget_mib'],cwd=ROOT)
        print(job/'done.json',flush=True);return code
if __name__=='__main__':raise SystemExit(main())
