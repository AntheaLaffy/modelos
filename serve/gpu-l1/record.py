#!/usr/bin/env python3
"""Invoke only through record.sh, which holds the shared GPU flock."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

BUILD=Path('/workspaces/build/gpu-serve/l1')
LOG=Path('/workspaces/logs/gpu-serve')
REPORT=Path('/workspaces/repository/docs/gpu-serve')
DEVICES=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
RAW=Path('/workspaces/traces/l1')/time.strftime('%Y%m%d-%H%M%S',time.gmtime())
RAW.mkdir(parents=True,exist_ok=False)
parser=argparse.ArgumentParser()
parser.add_argument('--omit-control',type=lambda x:int(x,0),action='append',default=[])
parser.add_argument('--build',type=Path)
parser.add_argument('--reference-root',type=Path)
parser.add_argument('--record-full',action='store_true')
parser.add_argument('--prefill-tile',type=int,choices=[16,64],default=16)
parser.add_argument('--variant',type=Path)
parser.add_argument('--extended',action='store_true')
parser.add_argument('--grid-multiplier',type=int,choices=[1,2,3],default=1)
parser.add_argument('--block',type=int,choices=[128,256,512],default=256)
parser.add_argument('--batch-prefill',action='store_true')
parser.add_argument('--name')
parser.add_argument('--expect',default='L1_PERSISTENT_PASS requests=1 words=32 first=7 last=100')
parser.add_argument('--timeout',type=int,default=300)
parser.add_argument('--workspace-readonly',action='store_true')
parser.add_argument('--workload',choices=['smoke','qwen','device','optim','parallel'],default='smoke')
options=parser.parse_args()
if options.build:BUILD=options.build
assert not options.name or all(c.isalnum() or c in '-_' for c in options.name)

def devices():
    out={}
    for name in DEVICES:
        p=Path('/sys/bus/pci/devices')/name
        out[name]={'vendor':(p/'vendor').read_text().strip(),'driver':(p/'driver').resolve().name}
    return out

before=devices()
assert all(x['driver']=='vfio-pci' for x in before.values()),before
assert before[DEVICES[0]]['vendor']=='0x10de',before
assert not (LOG/'GPU_NEEDS_HOST_REBOOT').exists()
args=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
      '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','8192',
      '-nographic','-no-reboot','-monitor','none','-net','none',
      '-kernel','/boot/vmlinuz-6.12.113+deb13-amd64','-initrd',str(BUILD/'init.cpio.gz'),
      '-append','console=ttyS0 panic=-1 loglevel=6',
      '-chardev',f'file,id=l1,path={RAW}/events.bin',
      '-device','virtio-serial-pci','-device','virtserialport,chardev=l1,name=modelos.l1']
for device in DEVICES:args+=['-device',f'vfio-pci,host={device}']
if options.reference_root and not options.record_full:args[args.index('-append')+1]+=' l1_reference_no_record=1'
args[args.index('-append')+1]+=' l1_reference_tile='+str(options.prefill_tile)
if options.reference_root:args+=['-virtfs',f'local,path={options.reference_root},mount_tag=reference,security_model=none,readonly=on']
if options.variant:args[args.index('-append')+1]+=' l1_reference_cubin='+str(options.variant)
args[args.index('-append')+1]+=' l1_reference_grid_multiplier='+str(options.grid_multiplier)+' l1_reference_block='+str(options.block)
if options.extended:args[args.index('-append')+1]+=' l1_reference_extended=1'
if options.batch_prefill:args[args.index('-append')+1]+=' l1_reference_batch=1'
if options.workspace_readonly:args+=['-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none,readonly=on']
name='l1-record' if not options.omit_control else 'l1-ablate-'+'-'.join(f'{c:08x}' for c in sorted(options.omit_control))
if options.name:name=options.name
args[args.index('-append')+1]+=' l1_reference_workload='+options.workload
if options.omit_control:
    args[args.index('-append')+1]+=' l1_omit_control='+','.join(hex(c) for c in options.omit_control)
record={'classification':'temporary full-stack L1 recording reference',
        'before':before,'command':args,'raw_directory':str(RAW),
        'artifacts':(BUILD/'SHA256SUMS').read_text().splitlines(),
        'omit_controls':[hex(c) for c in options.omit_control]}
record['recording']=not options.reference_root or options.record_full
if options.variant:record['variant_sha256']=hashlib.sha256(options.variant.read_bytes()).hexdigest()
started=time.monotonic()
with (RAW/'boot.log').open('w',buffering=1) as log:
    log.write('L1_REFERENCE_QEMU '+json.dumps(args)+'\n')
    try:
        p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=options.timeout)
        record['qemu_exit']=p.returncode
    except subprocess.TimeoutExpired:
        record['qemu_exit']='timeout; this runner terminated its own QEMU'
record['wall_seconds']=time.monotonic()-started
time.sleep(3)
record['after']=devices()
record['needs_host_reboot']=record['after'][DEVICES[0]]['vendor']=='0xffff'
if record['needs_host_reboot']:
    (LOG/'GPU_NEEDS_HOST_REBOOT').write_text('GPU vendor is 0xffff; stop GPU work.\n')
boot=(RAW/'boot.log').read_text(errors='replace')
record['expected_marker']=options.expect
record['persistent_pass']=options.expect in boot and 'L1_REFERENCE_EXIT=0' in boot
record['reference_pass']=record['persistent_pass'] and record['qemu_exit']==0
trace=RAW/'events.bin'
record['trace_bytes']=trace.stat().st_size
record['trace_sha256']=hashlib.sha256(trace.read_bytes()).hexdigest()
(RAW/'result.json').write_text(json.dumps(record,indent=2)+'\n')
(REPORT/(name+'-result.json')).write_text(json.dumps(record,indent=2)+'\n')
(REPORT/(name+'-boot.log')).write_text(boot)
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record['reference_pass'] else 1)
