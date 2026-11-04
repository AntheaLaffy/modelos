#!/usr/bin/env python3
"""Read-only NVMe virtio-blk matrix. All mutable output is outside Git."""
import argparse,json,lzma,os,shutil,subprocess,time
from pathlib import Path
BASE=Path('/workspaces/hw')
ROOT=Path('/workspaces/build/perf/root')
INIT=Path('/workspaces/serve/generic-stock/init-root')
KERNEL='/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64'
DISK='/var/tmp/modelos-disk-tier/pack-ud-q3_k_xl-38bb39ee.raw'

def initrd(run,script,modules,driver=False,network=None):
    root=run/'init-root'
    omit=[] if driver else ['nvidia.ko','nvidia-uvm.ko','drm.ko','smoke.cubin','reference']
    shutil.copytree(INIT,root,symlinks=True,copy_function=os.link,ignore=shutil.ignore_patterns(*omit))
    for name in modules:
        src=next((ROOT/'usr/lib/modules').rglob(name+'.ko.xz'))
        (root/(name+'.ko')).write_bytes(lzma.decompress(src.read_bytes()))
    init=(root/'init').read_text();init=init[:init.index('insmod /drm.ko')]
    init+='\n'.join('insmod /'+m+'.ko' for m in modules)+'\n'
    if network:
        init+=f'ip addr add {network} dev eth0\nip link set eth0 up\n'
    if driver:
        original=(INIT/'init').read_text()
        init+='for arg in $(cat /proc/cmdline); do case "$arg" in hw_relaxed=*) hw_relaxed=${arg#*=};; esac; done\n'
        setup=original[original.index('insmod /drm.ko'):original.index('echo PERF_DRIVER_READY')]
        init+=setup.replace('NVreg_DynamicPowerManagement=0x00','NVreg_DynamicPowerManagement=0x00 NVreg_EnablePCIERelaxedOrderingMode=${hw_relaxed:-0}')
    init+=f'chroot /sysroot /bin/bash {run}/job.sh\necho HW_EXIT=$?\npoweroff -f\n'
    (root/'init').unlink();(root/'init').write_text(init);(root/'init').chmod(0o755)
    (run/'job.sh').write_text(script)
    with (run/'init.cpio.gz').open('wb')as out:
        subprocess.run(['bash','-c','cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1','bash',str(root)],stdout=out,check=True)

def qemu(run,memory=2048):
    return ['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host','-smp','4','-m',str(memory),'-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-kernel',KERNEL,'-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1','-virtfs',f'local,path={ROOT},mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={run},mount_tag=perflocal,security_model=none']

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    matrix=[('threads','threads',False,256),('native','native',True,1024),('io_uring','io_uring',True,1024),('threads-iothread','threads',True,1024)]
    summary=[]
    for name,aio,thread,queue in matrix:
        run=a.output/name;run.mkdir()
        script='set -eu\nexport LD_LIBRARY_PATH=/workspaces/hw/tools/root/usr/lib/x86_64-linux-gnu:/workspaces/hw/tools/root/usr/lib/x86_64-linux-gnu/ceph\n'
        for jobs,depth in [(1,1),(1,32),(4,32)]:
            script+=f'/workspaces/hw/tools/root/usr/bin/fio --name=read --filename=/dev/vda --readonly --rw=read --direct=1 --ioengine=libaio --bs=1M --iodepth={depth} --numjobs={jobs} --offset_increment=8G --size=8G --time_based=1 --runtime=8 --ramp_time=1 --group_reporting --output-format=json --output={run}/fio-{jobs}-{depth}.json\n'
        initrd(run,script,['virtio_blk'])
        flags=['-drive',f'file={DISK},if=none,id=tier,format=raw,readonly=on,cache=none,aio={aio}']
        if thread:flags+=['-object','iothread,id=diskio']
        flags+=['-device',f'virtio-blk-pci,drive=tier,num-queues=4,queue-size={queue}'+(',iothread=diskio'if thread else'')]
        (run/'flags.json').write_text(json.dumps(flags))
        with (run/'boot.log').open('wb')as log:
            try: subprocess.run(qemu(run)+flags,stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
            except Exception as e:summary.append(dict(name=name,error=repr(e)))
        row=dict(name=name,flags=flags)
        for jobs,depth in [(1,1),(1,32),(4,32)]:
            f=run/f'fio-{jobs}-{depth}.json'
            if f.exists():
                d=json.loads(f.read_text());row[f'jobs={jobs},depth={depth}']=dict(GB_s=d['jobs'][0]['read']['bw_bytes']/1e9,error=d['jobs'][0]['error'])
        summary.append(row);(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
