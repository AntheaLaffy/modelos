#!/usr/bin/env python3
"""Build the same-core/same-cubin Linux TCP control; no GPU access."""
import hashlib,json,lzma,os,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent;repo=root.parents[1];b=Path('/workspaces/build/core-linux-control');b.mkdir(exist_ok=True)
selected=json.loads((repo/'serve/gpu-l1/throughput/selected.json').read_text());modules=Path('/workspaces/build/gpu-serve/throughput/alpin-hybrid')
graph=json.loads((modules/'graph.json').read_text())
for name,key in [('parallel.cubin','cubin_sha256'),('prefill.cubin','prefill_cubin_sha256')]:
    assert hashlib.file_digest((modules/name).open('rb'),'sha256').hexdigest()==selected[key]
model=json.loads(Path('/workspaces/build/gpu-serve/throughput/long/model.json').read_text())
blobs=[dict(file=model['original'],offset=0,sha256=model['original_sha256'])]+model['overlays']+[model['gpu_header']]
lines=['// SPDX-License-Identifier: MIT',f'#define DECODE_CUBIN {json.dumps(str(modules/"parallel.cubin"))}',f'#define PREFILL_CUBIN {json.dumps(str(modules/"prefill.cubin"))}']
lines+=['static const struct {const char *path;uint64_t offset,bytes;} blobs[]={']
for blob in blobs:
    path=Path(blob['file']);assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==blob['sha256']
    lines.append('{'+json.dumps(str(path))+','+str(blob.get('offset',0))+','+str(path.stat().st_size)+'},')
lines+=['};','static const unsigned geometry[4][2]={']
for n in graph['nodes'][:4]:lines.append('{'+str(n['grid'][0])+','+str(n['block'][0])+'},')
lines+=['};'];(b/'linux-image.h').write_text('\n'.join(lines)+'\n')
# The bridge and object source are the exact ones installed into the kernel.
src=Path('/workspaces/core-linux/init/modelos_serve/core')
env=dict(os.environ,RUSTC_BOOTSTRAP='1',CARGO_TARGET_DIR=str(b/'rust'),RUSTFLAGS='-Zunstable-options -Cpanic=immediate-abort -Cjump-tables=no -Cforce-frame-pointers=yes')
subprocess.run(['cargo','build','--release','--target=x86_64-unknown-linux-gnu','-Zbuild-std=core','--manifest-path='+str(src/'freestanding/Cargo.toml')],env=env,check=True)
shutil.copyfile(b/'rust/x86_64-unknown-linux-gnu/release/libmodelos_kernel_core.a',b/'libcore.a')
subprocess.run(['gcc','-O2','-Wall','-Wextra','-Werror=implicit-function-declaration','-I'+str(root),'-I'+str(b),'-I/workspaces/build/perf/cuda/nvidia/cu13/include',str(root/'linux.c'),str(b/'libcore.a'),'-ldl','-o',str(b/'server')],check=True)
base=Path('/workspaces/build/perf/init-root');init=b/'root';(init/'bin').mkdir(parents=True,exist_ok=True)
shutil.copyfile(base/'bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
for name in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:
    f=init/'bin'/name
    if not f.exists():f.symlink_to('busybox')
for name in ['netfs','9pnet','9pnet_virtio','9p','drm','nvidia','nvidia-uvm']:shutil.copyfile(base/(name+'.ko'),init/(name+'.ko'))
for path in Path('/workspaces/build/perf/root/usr/lib/modules/6.12.113+deb13-amd64/kernel').rglob('*.ko.xz'):
    if path.name in ['failover.ko.xz','net_failover.ko.xz','virtio_net.ko.xz']:
        (init/path.stem).write_bytes(lzma.decompress(path.read_bytes()))
for name in ['dev','proc','sys','sysroot']:(init/name).mkdir(exist_ok=True)
script=(repo/'serve/gpu-l1/throughput/thin-init.sh').read_text()
for module in ['drm','nvidia','nvidia-uvm']:script=script.replace('/sysroot/'+module+'.ko','/'+module+'.ko')
start=script.index('if [ "${L1_NO_RECORD:-0}"')
script=script[:start]+'for m in failover net_failover virtio_net;do insmod /$m.ko || poweroff -f;done\n/bin/busybox ip link set eth0 up\n/bin/busybox ip addr add 10.0.2.15/24 dev eth0\n'+f'chroot /sysroot /usr/bin/taskset -c 0 {b}/server "$CORE_POLICY" "${{CORE_PREFIX:-none}}"\nstatus=$?\necho CORE_LINUX_EXIT=$status\npoweroff -f\n'
script=script.replace('for arg in $(cat /proc/cmdline);do case "$arg" in','for arg in $(cat /proc/cmdline);do case "$arg" in\n modelos_core_prefix=*) export CORE_PREFIX=${arg#*=};;\n modelos_core_policy=*) export CORE_POLICY=${arg#*=};;')
(init/'init').write_text(script);(init/'init').chmod(0o755)
subprocess.run(['bash','-c','cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(b/'init.cpio.gz')],check=True)
manifest={'server':hashlib.file_digest((b/'server').open('rb'),'sha256').hexdigest(),'objects':hashlib.file_digest((src/'src/objects.rs').open('rb'),'sha256').hexdigest(),'bridge':hashlib.file_digest((src/'kernel.rs').open('rb'),'sha256').hexdigest(),'linux_source':hashlib.file_digest((root/'linux.c').open('rb'),'sha256').hexdigest(),'modules':graph['modules'],'model':model['original_sha256']}
(b/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('LINUX_CONTROL_BUILT',b)
