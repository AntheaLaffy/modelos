#!/usr/bin/env python3
"""Caller holds gpu.lock. One owned stock-Linux guest; no host device changes."""
import hashlib
import json
import os
import resource
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[2]
BASE = Path('/workspaces/build/perf')
DEVICES = ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2')
STOP = Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')

def devices():
    result = {}
    for name in DEVICES:
        p = Path('/sys/bus/pci/devices') / name
        result[name] = {'vendor': (p / 'vendor').read_text().strip(),
                        'device': (p / 'device').read_text().strip(),
                        'driver': (p / 'driver').resolve().name}
    return result

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

backend = sys.argv[1]
before = devices()
if STOP.exists() or before[DEVICES[0]]['vendor'] != '0x10de':
    raise SystemExit('GPU stop condition; external operator recovery required')
assert all(v['driver'] == 'vfio-pci' for v in before.values()), before
suite = os.getenv('PERF_SUITE', 'baseline')
assert suite in ('baseline', 'path', 'offload', 'prefill', 'quality', 'flash', 'ceiling')
flash=suite=='flash'
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
precision=os.getenv('PERF_PRECISION','bf16');assert precision in ('bf16','nvfp4')
resident = backend == 'resident'
resident_variant = os.getenv('PERF_RESIDENT_VARIANT', 'iq2')
assert resident_variant in ('iq2', 'q2', 'mixed', 'bf16')
kv_bf16=os.getenv('PERF_KV_BF16')=='1'
tool = os.getenv('PERF_TOOL','kineto'); assert tool in ('kineto','nsys')
threads=int(os.getenv('PERF_THREADS','4'));assert 1<=threads<=4
run = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + backend + ('' if suite == 'baseline' else '-'+suite) + ('-nvfp4' if precision=='nvfp4' else '') + ('-kvbf16' if kv_bf16 else '') + ('-nsys' if tool=='nsys' else '') + (f'-cpu{threads}' if threads!=4 else '') + ('-traffic' if os.getenv('PERF_TRAFFIC_ONLY')=='1' else '') + ('-prefetch' if os.getenv('PERF_PREFETCH')=='1' else '')
if resident: run += '-' + resident_variant
if resident and 'PERF_RESIDENT_CACHE_MIB' in os.environ: run += '-cache' + str(int(os.environ['PERF_RESIDENT_CACHE_MIB']))
if resident and os.getenv('PERF_RESIDENT_REPACK') == '0': run += '-nopack'
if resident and os.getenv('PERF_RESIDENT_LOAD_MODE') == 'mlock': run += '-mlock'
if resident and os.getenv('PERF_RESIDENT_QUALITY_ONLY') == '1': run += '-quality-only'
out = (Path('/workspaces/perf/q56') if suite == 'ceiling' else REPO / 'docs/perf/results') / run
out.mkdir(parents=True, exist_ok=False)
source = out/'source'
if suite != 'baseline':
    source.mkdir()
    for p in Path(__file__).parent.iterdir():
        if p.suffix in ('.py','.sh'):shutil.copyfile(p,source/p.name)
local = Path('/tmp/modelos-perf'); local.mkdir(exist_ok=True)
raw = (Path('/workspaces/perf/q56-traces') if suite == 'ceiling' else Path('/workspaces/traces/perf') if suite == 'baseline' else local/'traces') / run
raw.mkdir(parents=True, exist_ok=False)
home = local/'homes'/backend if suite in ('prefill','quality') or resident else BASE/('home-'+backend)
home.mkdir(parents=True,exist_ok=True)
venv = '/workspaces/venvs/perf-' + ('vllm' if backend in ('eager', 'profile', 'megakernel', 'ncu', 'l1', 'llama','oominf','resident') else backend)
freeze = BASE / (Path(venv).name.removeprefix('perf-') + '-freeze.txt')
if freeze.exists(): shutil.copyfile(freeze, out / 'requirements.txt')
job = f'''set -euo pipefail
ulimit -c 0
export PATH={venv}/bin:/usr/bin:/bin
export LD_LIBRARY_PATH={venv}/lib/python3.12/site-packages/nvidia/cu13/lib:{venv}/lib/python3.12/site-packages/torch/lib:/usr/lib
export HOME={'/tmp/perf-home-trtllm' if backend=='trtllm' and suite in ('prefill','quality') else home} TMPDIR=/tmp OMP_NUM_THREADS={threads} TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS={1 if precision=='nvfp4' else 4}
export PERF_TOKEN_BUDGET={int(os.environ.get('PERF_TOKEN_BUDGET', '8192'))}
export PERF_ATTENTION={os.environ.get('PERF_ATTENTION', 'auto') if os.environ.get('PERF_ATTENTION', 'auto') in ('auto','xqa','triton') else 'auto'}
export PERF_PROFILE_ONLY={'1' if os.environ.get('PERF_PROFILE_ONLY') == '1' else '0'}
export PERF_HOST_CPU=1
export PERF_SUITE={suite} PERF_OFFLOAD_GB={int(os.getenv('PERF_OFFLOAD_GB','4'))}
export PERF_TOOL={tool}
export PERF_TRAFFIC_ONLY={'1' if os.getenv('PERF_TRAFFIC_ONLY')=='1' else '0'}
export PERF_PREFETCH={'1' if os.getenv('PERF_PREFETCH')=='1' else '0'}
export PERF_PRECISION={precision}
export PERF_KV_BF16={'1' if kv_bf16 else '0'}
export PERF_FLASH_AUTO={'1' if os.getenv('PERF_FLASH_AUTO')=='1' else '0'}
export PERF_RESIDENT_VARIANT={resident_variant}
export PERF_RESIDENT_CACHE_MIB={int(os.getenv('PERF_RESIDENT_CACHE_MIB', '1024'))}
export PERF_RESIDENT_REPACK={'0' if os.getenv('PERF_RESIDENT_REPACK') == '0' else '1'}
export PERF_RESIDENT_LOAD_MODE={os.getenv('PERF_RESIDENT_LOAD_MODE', 'mmap+mlock') if os.getenv('PERF_RESIDENT_LOAD_MODE', 'mmap+mlock') in ('mmap+mlock','mlock') else 'mmap+mlock'}
export PERF_2X_API={os.getenv('PERF_2X_API','openai') if os.getenv('PERF_2X_API','openai') in ('openai','native') else 'openai'}
export PERF_2X_MODE={os.getenv('PERF_2X_MODE','stream') if os.getenv('PERF_2X_MODE','stream') in ('stream','tune','ncu') else 'stream'}
export PERF_2X_CONFIG={os.getenv('PERF_2X_CONFIG','triton') if os.getenv('PERF_2X_CONFIG','triton') in ('triton','auto','flashinfer','xqa','compile','no_overlap') else 'triton'}
export PERF_RESIDENT_QUALITY_ONLY={'1' if os.getenv('PERF_RESIDENT_QUALITY_ONLY') == '1' else '0'}
export PERF_MODEL={'/tmp/offload' if flash else '/tmp/modelos-perf/models/qwen3-0.6b-nvfp4' if precision=='nvfp4' else '/tmp/modelos-perf/models/qwen3-8b' if suite == 'offload' else '/workspaces/models/qwen3-0.6b/hf'}
if [ {backend} = trtllm ]; then
 export LD_LIBRARY_PATH=/workspaces/build/perf/mpi/usr/lib/x86_64-linux-gnu:{venv}/lib/python3.12/site-packages/tensorrt_libs:{venv}/lib/python3.12/site-packages/tensorrt_llm/libs:{venv}/lib/python3.12/site-packages/nvidia/nccl/lib:{venv}/lib/python3.12/site-packages/nvidia/nvshmem/lib:$LD_LIBRARY_PATH
 export MPI4PY_LIBMPI=/usr/lib/x86_64-linux-gnu/libmpi.so.40
 export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
 export PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1
 export OMPI_MCA_btl_tcp_if_include=lo
 export PRTE_MCA_oob_tcp_if_include=lo
fi
if [ -d /workspaces/build/perf/cuda/nvidia/cu13 ]; then
 export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
 export PATH=$CUDA_HOME/bin:$PATH
fi
cd {REPO}
{venv}/bin/python {source/'bench.py' if suite != 'baseline' else 'serve/perf/bench.py'} --backend {backend} --out {out} --raw {raw}
'''
if flash:
    job=job.replace(str(source/'bench.py'),str(source/('residentbench.py' if resident else 'flashbench.py')))
if backend == 'ncu' and suite != 'ceiling':
    job = job[:job.rindex(f'{venv}/bin/python')] + f'''/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu --replay-mode range --clock-control none --cache-control none --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum --csv --log-file {out}/ncu.csv {venv}/bin/python serve/perf/profile-step.py
{venv}/bin/python serve/perf/ncu.py {out}/ncu.csv
'''
if suite == 'ceiling':
    script = '2x-stream.py' if os.getenv('PERF_2X_MODE','stream') == 'stream' else '2x-bench.py'
    job = job[:job.rindex(f'{venv}/bin/python')] + f'{venv}/bin/python {source/script} --out {out}\n'
(BASE / 'job.sh').write_text(job)
shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', raw / 'vars.fd')
cmd = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
       '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '24' if flash else '4', '-m', '32768' if resident else '30000' if flash else '24576',
       '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none',
       '-net', 'none', '-kernel', '/boot/vmlinuz-6.12.113+deb13-amd64',
       '-initrd', str(local/'disk-init.cpio.gz') if flash else str(BASE/'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
       '-virtfs', f'local,path={BASE}/{"root-trtllm" if backend=="trtllm" else "root"},mount_tag=perfroot,security_model=none,readonly=on',
       '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none',
       '-virtfs', 'local,path=/tmp/modelos-perf,mount_tag=perflocal,security_model=none',
       '-drive', 'if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
       '-drive', f'if=pflash,format=raw,unit=1,file={raw}/vars.fd']
for dev in DEVICES: cmd += ['-device', 'vfio-pci,host=' + dev]
if flash:
    disk = f'/tmp/modelos-perf/disks/resident-{resident_variant}.raw' if resident else '/tmp/modelos-perf/disks/flashnext.raw'
    cmd+=['-drive',f'if=none,id=weightdisk,format=raw,cache=none,aio=threads,file={disk}',
          '-device','virtio-blk-pci,drive=weightdisk']
manifest = {'date_utc': run[:16], 'machine': 'g485 / modelos-vfio / RTX 5090 VFIO', 'precision':precision,
            'kv_cache_override':'bfloat16' if kv_bf16 else None,
            'suite':suite, 'profile_tool':tool, 'traffic_only':os.getenv('PERF_TRAFFIC_ONLY')=='1',
            'boundary': 'ordinary Linux 24-vCPU 30000-MiB guest; cache=none private model disk; not ModelOS' if flash else 'ordinary Linux 4-vCPU 24-GiB guest; not ModelOS', 'backend': backend,
            'command': cmd, 'before': before, 'raw': str(raw),
            'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            'script_sha256': {p.name: sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
            'image_sha256': (BASE / 'image-sha256.txt').read_text()}
if suite == 'ceiling':
    manifest['profile_tool'] = {'stream':'CUDA events and Nsight Compute range replay','tune':'HTTP client timers','ncu':'Nsight Compute application-range replay'}.get(os.getenv('PERF_2X_MODE','stream'),'unknown')
if resident:
    assert flash, 'resident GGUF requires PERF_SUITE=flash'
    manifest['precision'] = ('BF16-derived IQ2_XXS routed gate/up, Q2_0 routed down, native Q4_K_M remainder, IQ4_NL PLE' if resident_variant == 'mixed' else 'GSQ-RCO mixed ' + resident_variant + ' / IQ4_NL PLE' if resident_variant != 'bf16' else 'BF16 reference')
    manifest['boundary'] = 'ordinary Linux 24-vCPU 32768-MiB guest; cache=none private GGUF disk; not ModelOS'
    manifest['model_input'] = json.loads((REPO/'docs/perf/results/resident-inputs'/f'{resident_variant}.json').read_text())
manifest['job_script']=job
model_path = local/'offload-download/flashnext.oom' if flash else local/'models/qwen3-0.6b-nvfp4' if precision=='nvfp4' else local/'models/qwen3-8b' if suite == 'offload' else Path('/workspaces/models/qwen3-0.6b/hf')
manifest['model_files_sha256'] = {p.name:sha(p) for p in model_path.glob('*.safetensors')}
start = time.monotonic()
cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
try:
    with (out / 'console.log').open('wb') as log:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        def relay():
            for line in process.stdout:
                log.write(line);log.flush()
                if not line.startswith(b'PERF_HOST_CPU '):continue
                identifier=line.decode().strip().split()[-1]
                if not identifier.isdecimal():continue
                response={'id':identifier,'pid':process.pid,'clock_ticks_per_second':os.sysconf('SC_CLK_TCK'),
                          'counter_source':'physical host /proc/QEMU_PID/stat utime+stime; all QEMU threads, includes guest time'}
                try:
                    stat=Path(f'/proc/{process.pid}/stat').read_text()
                    fields=stat[stat.rfind(')')+2:].split()
                    response['cpu_seconds']=(int(fields[11])+int(fields[12]))/response['clock_ticks_per_second']
                    response['host_sample_monotonic_ns']=time.monotonic_ns()
                    response['host_qemu_storage_io']={k.rstrip(':'):int(v) for k,v in (line.split() for line in Path(f'/proc/{process.pid}/io').read_text().splitlines())}
                except Exception as exc:response['error']=repr(exc)
                destination=raw/f'host-cpu-{identifier}.json'
                temporary=destination.with_suffix('.tmp')
                temporary.write_text(json.dumps(response)+'\n');temporary.replace(destination)
        reader=threading.Thread(target=relay,daemon=True);reader.start()
        try:
            manifest['qemu_exit'] = process.wait(timeout=int(os.environ.get('PERF_TIMEOUT', '3600')))
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            reader.join()
finally:
    manifest['wall_seconds'] = time.monotonic() - start
    cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    manifest['host_qemu_cpu_seconds_boot_to_exit'] = cpu_after.ru_utime+cpu_after.ru_stime-cpu_before.ru_utime-cpu_before.ru_stime
    manifest['host_cpu_boundary'] = 'QEMU total, including boot, model load, warmup and measurement; guest server CPU/token is reported separately'
    manifest['after'] = devices()
    bad = manifest['after'][DEVICES[0]]['vendor'] == '0xffff'
    if bad: STOP.write_text('GPU vendor is 0xffff after perf guest; stop GPU work.\n')
    manifest['gpu_stop'] = bad
    manifest['console_sha256'] = sha(out / 'console.log')
    text = (out / 'console.log').read_text(errors='replace')
    manifest['pass'] = 'PERF_JOB_EXIT=0' in text and manifest.get('qemu_exit') == 0 and manifest['after'] == before
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'run': str(out), 'pass': manifest['pass'], 'gpu_stop': bad}), flush=True)
raise SystemExit(0 if manifest['pass'] else 1)
