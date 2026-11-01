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
run = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + backend
out = REPO / 'docs/perf/results' / run
out.mkdir(parents=True, exist_ok=False)
raw = Path('/workspaces/traces/perf') / run
raw.mkdir(parents=True, exist_ok=False)
home = BASE / ('home-' + backend)
home.mkdir(exist_ok=True)
venv = '/workspaces/venvs/perf-' + ('vllm' if backend in ('eager', 'profile', 'megakernel', 'ncu', 'l1') else backend)
freeze = BASE / (Path(venv).name.removeprefix('perf-') + '-freeze.txt')
if freeze.exists(): shutil.copyfile(freeze, out / 'requirements.txt')
job = f'''set -euo pipefail
export PATH={venv}/bin:/usr/bin:/bin
export LD_LIBRARY_PATH={venv}/lib/python3.12/site-packages/nvidia/cu13/lib:{venv}/lib/python3.12/site-packages/torch/lib:/usr/lib
export HOME={home} TMPDIR=/tmp OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export MAX_JOBS=4
export PERF_TOKEN_BUDGET={int(os.environ.get('PERF_TOKEN_BUDGET', '8192'))}
export PERF_ATTENTION={os.environ.get('PERF_ATTENTION', 'auto') if os.environ.get('PERF_ATTENTION', 'auto') in ('auto','xqa','triton') else 'auto'}
export PERF_PROFILE_ONLY={'1' if os.environ.get('PERF_PROFILE_ONLY') == '1' else '0'}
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
{venv}/bin/python serve/perf/bench.py --backend {backend} --out {out} --raw {raw}
'''
if backend == 'ncu':
    job = job[:job.rindex(f'{venv}/bin/python')] + f'''/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu --replay-mode range --clock-control none --cache-control none --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum --csv --log-file {out}/ncu.csv {venv}/bin/python serve/perf/profile-step.py
{venv}/bin/python serve/perf/ncu.py {out}/ncu.csv
'''
(BASE / 'job.sh').write_text(job)
shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', raw / 'vars.fd')
cmd = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
       '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '24576',
       '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none',
       '-net', 'none', '-kernel', '/boot/vmlinuz-6.12.113+deb13-amd64',
       '-initrd', str(BASE / 'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
       '-virtfs', f'local,path={BASE}/{"root-trtllm" if backend=="trtllm" else "root"},mount_tag=perfroot,security_model=none,readonly=on',
       '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none',
       '-drive', 'if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
       '-drive', f'if=pflash,format=raw,unit=1,file={raw}/vars.fd']
for dev in DEVICES: cmd += ['-device', 'vfio-pci,host=' + dev]
manifest = {'date_utc': run[:16], 'machine': 'g485 / modelos-vfio / RTX 5090 VFIO',
            'boundary': 'ordinary Linux 4-vCPU 24-GiB guest; not ModelOS', 'backend': backend,
            'command': cmd, 'before': before, 'raw': str(raw),
            'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            'script_sha256': {p.name: sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
            'image_sha256': (BASE / 'image-sha256.txt').read_text()}
manifest['job_script']=job
manifest['checkpoint_sha256'] = sha(Path('/workspaces/models/qwen3-0.6b/hf/model.safetensors'))
start = time.monotonic()
cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
try:
    with (out / 'console.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            manifest['qemu_exit'] = process.wait(timeout=int(os.environ.get('PERF_TIMEOUT', '3600')))
        except BaseException:
            process.kill()
            process.wait()
            raise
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
