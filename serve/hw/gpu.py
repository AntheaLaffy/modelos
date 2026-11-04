#!/usr/bin/env python3
"""Queue one short stock-Linux DMA audit. Always emit an end marker."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
from disk import initrd,qemu
HERE=Path(__file__).resolve().parent
GPU=Path('/sys/bus/pci/devices/0000:02:00.0')

def run(job):
    result={'pass':False,'start':time.time()};vm=None;fd=None;saved=None
    try:
        assert(GPU/'vendor').read_text().strip()=='0x10de','GPU vendor invalid'
        assert not Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').exists()
        fd=os.open(GPU/'config',os.O_RDWR);cap=os.pread(fd,1,0x34)[0]
        while cap and os.pread(fd,1,cap)[0]!=0x10:cap=os.pread(fd,1,cap+1)[0]
        assert cap,'Host endpoint has no PCIe capability'
        offset=cap+8;saved=os.pread(fd,2,offset)
        cmd=qemu(job,2048);cmd[cmd.index('-cpu')+1]='host,host-phys-bits=on'
        if(job/'options.json').exists():
            options=json.loads((job/'options.json').read_text())
            cmd[cmd.index('-append')+1]+=' hw_variant='+options['variant']+' hw_relaxed='+str(options['relaxed'])
            if options.get('huge'):
                cmd[cmd.index('-machine')+1]+=',memory-backend=ram'
                cmd+=['-object',f'memory-backend-memfd,id=ram,size=2G,hugetlb=on,hugetlbsize={options["huge"]},prealloc=on']
        cmd+=['-global','q35-pcihost.pci-hole64-size=128G']
        code='/workspaces/serve/toolchain/usr/share/OVMF/OVMF_CODE_4M.fd';vars='/workspaces/serve/toolchain/usr/share/OVMF/OVMF_VARS_4M.fd'
        shutil.copyfile(vars,job/'vars.fd')
        cmd+=['-drive',f'if=pflash,format=raw,unit=0,file={code},readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={job}/vars.fd']
        for pci in ['02:00.0','02:00.1','00:0d.0','00:0d.2']:cmd+=['-device','vfio-pci,host=0000:'+pci]
        (job/'qemu.json').write_text(json.dumps(cmd))
        with(job/'boot.log').open('wb')as log,(job/'host-link.jsonl').open('w')as link:
            vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            deadline=time.monotonic()+150
            while vm.poll()is None:
                request=job/'mrrs-request.json'
                if request.exists():
                    value=json.loads(request.read_text())['mrrs'];request.unlink()
                    assert value in [256,512,1024,2048,4096]
                    ctl=(int.from_bytes(saved,'little')&~0x7000)|((value.bit_length()-8)<<12)
                    os.pwrite(fd,ctl.to_bytes(2,'little'),offset)
                    actual=int.from_bytes(os.pread(fd,2,offset),'little')
                    row={'mrrs_requested':value,'mrrs_readback':128<<((actual>>12)&7),'host_devctl':hex(actual)}
                    tmp=job/'mrrs-ack.next';tmp.write_text(json.dumps(row));tmp.replace(job/'mrrs-ack.json')
                link.write(json.dumps(dict(t_ns=time.time_ns(),speed=(GPU/'current_link_speed').read_text().strip()))+'\n');link.flush()
                if time.monotonic()>deadline:vm.terminate();raise TimeoutError('150s guest limit')
                time.sleep(.1)
            assert vm.returncode==0,vm.returncode
        measured=json.loads((job/'dma.json').read_text())if(job/'dma.json').exists()else{}
        result['pass']=bool(measured.get('complete'))and'HW_EXIT=0'in(job/'boot.log').read_text(errors='replace')
        result['error']=None if result['pass']else'Incomplete DMA guest; see boot.log'
    except BaseException as e:result['error']=repr(e)
    finally:
        if vm and vm.poll()is None:vm.terminate();vm.wait(timeout=20)
        if fd is not None:
            if saved is not None:
                os.pwrite(fd,saved,offset)
                result['devctl_restored']=os.pread(fd,2,offset)==saved
            os.close(fd)
        result['vendor']=(GPU/'vendor').read_text().strip()
        if result['vendor']=='0xffff':
            result['pass']=False
            Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text('GPU vendor 0xffff after hw DMA; stop\n')
        result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['pass']else 1

def submit(job):
    job=job.resolve();assert job.is_relative_to('/workspaces/hw');job.mkdir(parents=True,exist_ok=False)
    with Path('/workspaces/hw/queue.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shutil.copyfile(HERE/'dma.py',job/'dma.py')
        script=f'''set -eu
export LD_LIBRARY_PATH=/usr/lib
export HW_RUN={job}
cat /proc/driver/nvidia/params > {job}/driver-params.txt
nvidia-smi -q -x > {job}/smi-before.xml
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw,power.limit,temperature.gpu,pcie.link.gen.current,clocks_event_reasons.active --format=csv -lms 100 > {job}/gpu.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
/usr/bin/python3 {job}/dma.py
nvidia-smi -q -x > {job}/smi-after.xml
'''
        initrd(job,script,[],driver=True)
        with(job/'job.log').open('wb')as log:
            child=subprocess.Popen(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'gpu.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),))
        marker=job/'done.json';(job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(marker))))
        print(marker)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run']);p.add_argument('job',type=Path);a=p.parse_args()
    if a.action=='run':raise SystemExit(run(a.job))
    submit(a.job)
