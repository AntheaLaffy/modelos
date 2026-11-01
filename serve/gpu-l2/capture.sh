#!/bin/bash
# Pack our independent stock guest, then hold the shared GPU lock for its lifetime.
set -euo pipefail
exec 9>/workspaces/l2/capture.lock
flock 9
root=/workspaces/l2/reference/root
repo=/workspaces/repository
run=${1:-run1}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -e /workspaces/traces/l2/"$run"/tape.bin
mkdir -p /workspaces/traces/l2/"$run" "$root/trace" "$root/l2modules"
cp /workspaces/l2/reference/reference "$root/reference"
cp /workspaces/l2/nvidia/kernel-open/nvidia.ko /workspaces/l2/nvidia/kernel-open/nvidia-uvm.ko "$root/"
list=/workspaces/l2/9p-init
: > "$list"
while read -r module; do
 name=$(basename "$module" .xz)
 xz -dc "$module" > "$root/l2modules/$name"
 echo "insmod /l2modules/$name" >> "$list"
done < <(for m in 9pnet_virtio 9p; do modprobe --show-depends --set-version=6.12.113+deb13-amd64 "$m"; done | awk '$1=="insmod"{print $2}' | awk '!seen[$0]++')
python3 - "$run" <<'PY'
from pathlib import Path
import sys,os,subprocess,shutil
root=Path('/workspaces/l2/reference/root')
s=Path('/workspaces/l2/reference-init.sh').read_text()

if os.environ.get('L2_WITH_USER_TRACE')=='1':
 shutil.copyfile('/workspaces/build/gpu-serve/l1/recorder.so',root/'recorder.so')
 c=Path('/workspaces/repository/serve/gpu/reference.c').read_text()
 helper='static void checkpoint(const char *label)\n{\n void (*fn)(const char *)=dlsym(RTLD_DEFAULT,"l1_checkpoint");\n FILE *f=fopen("/proc/l2marker","w");\n if(f){fputs(label,f);fclose(f);}\n if(fn)fn(label);\n extern void l2_snapshot(const char *); l2_snapshot(label);\n}\n'
 c=c.replace('int main(void)',helper+'int main(void)')
 c=c.replace(' CHECK(cuLaunchKernel(', ' checkpoint("prelaunch");\n CHECK(cuLaunchKernel(')
 c=c.replace(' CHECK(cuCtxSynchronize());',' CHECK(cuCtxSynchronize());checkpoint("completed");')
 src=Path('/workspaces/l2/checkpoint-reference.c');src.write_text(c)
 subprocess.run(['gcc','-O2','-Wall',str(src),'/workspaces/repository/serve/gpu-l2/snapshot.c','-ldl','-o',str(root/'reference')],check=True)
 s=s.replace(' /reference',' : > /trace/user.bin\n L1_TRACE_DEVICE=/trace/user.bin LD_PRELOAD=/recorder.so /reference')

s=s.replace('echo REFERENCE_BOOT',Path('/workspaces/l2/9p-init').read_text()+'\nmount -t 9p -o trans=virtio,version=9p2000.L l2trace /trace\necho REFERENCE_BOOT')
s=s.replace('echo REFERENCE_FINISHED','''echo 1 > /proc/l2freeze
cat /proc/l2freeze > /trace/counters.txt
cat /proc/l2trace > /trace/tape.bin
echo L2_TRACE_SAVED
echo REFERENCE_FINISHED''')
(root/'init').write_text(s)
p=Path('/workspaces/l2/reference-run.py')
s=p.read_text().replace('import fcntl','import fcntl\nimport os').replace("Path('/workspaces/build/gpu-serve/reference')","Path('/workspaces/l2/reference')")
s=s.replace("Path('/workspaces/logs/gpu-serve')",f"Path('/workspaces/traces/l2/{sys.argv[1]}')")
s=s.replace("Path('/workspaces/repository/docs/gpu-serve')",f"Path('/workspaces/traces/l2/{sys.argv[1]}')")
s=s.replace("for name in DEVICES:args+=", "args += ['-qmp',f'unix:{LOG}/snapshot-qmp.sock,server=on,wait=off','-trace','enable=vfio_listener_region_add_ram','-trace','enable=vfio_region_setup','-trace','enable=vfio_region_mmap','-D',str(LOG/'vfio.log')]\nfor name in DEVICES:args+=")
s=s.replace("process=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=300)", """process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,LD_PRELOAD='/workspaces/l2/vfio-log.so',L2_VFIO_DMA_LOG=str(LOG/'vfio-dma.log')))
        import importlib.util
        spec=importlib.util.spec_from_file_location('l2host','/workspaces/repository/serve/gpu-l2/host-snapshot.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        captured=set()
        while process.poll() is None:
            for label in ('prelaunch','completed'):
                if label not in captured and (LOG/f'ready-{label}').exists():
                    module.snapshot(process.pid,LOG,label);captured.add(label)
            if time.monotonic()-started>300:
                process.kill();process.wait();raise subprocess.TimeoutExpired(args,300)
            time.sleep(.02)
        """)
s=s.replace("record['qemu_exit']=process.returncode", "record['qemu_exit']=process.returncode")
s=s.replace("for name in DEVICES:args+=",f"args += ['-fsdev','local,id=l2,path=/workspaces/traces/l2/{sys.argv[1]},security_model=none','-device','virtio-9p-pci,fsdev=l2,mount_tag=l2trace']\nfor name in DEVICES:args+=")
Path('/workspaces/l2/run.py').write_text(s)
PY
(cd "$root" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > /workspaces/l2/reference/init.cpio.gz
sha256sum /workspaces/l2/reference/init.cpio.gz /workspaces/l2/nvidia/kernel-open/nvidia.ko /workspaces/l2/vfio-log.so > /workspaces/l2/reference/SHA256SUMS
flock /workspaces/gpu.lock python3 /workspaces/l2/run.py
