#!/usr/bin/env python3
"""One queued lane job, a separate short GPU reservation for each DMA variant."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
from disk import initrd
HERE=Path(__file__).resolve().parent

def run(job):
 result={'start':time.time(),'variants':[]}
 try:
  for name,relaxed,huge in [('baseline',0,None),('relaxed',1,None),('huge2M',0,'2M'),('huge1G',0,'1G')]:
   run=job/name;run.mkdir();row=dict(name=name,relaxed=relaxed,huge=huge);pool=None;original=None
   try:
    if huge:
     pool=Path('/sys/kernel/mm/hugepages')/('hugepages-2048kB'if huge=='2M'else'hugepages-1048576kB')/'nr_hugepages'
     original=int(pool.read_text());count=1024 if huge=='2M'else 2
     # Reserve outside gpu.lock: compaction must not keep another lane's GPU idle.
     pool.write_text(str(original+count));actual=int(pool.read_text());row.update(pool_before=original,pool_reserved=actual)
     if actual<original+count:raise RuntimeError('Huge-page reservation insufficient')
    (run/'options.json').write_text(json.dumps(dict(variant=name,relaxed=relaxed,huge=huge)))
    (run/'init.cpio.gz').symlink_to(job/'init.cpio.gz')
    with(run/'job.log').open('wb')as log:
     subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'gpu.py'),'run',str(run)],stdout=log,stderr=subprocess.STDOUT,check=True)
    row['result']=json.loads((run/'done.json').read_text())
    if(row['result'].get('vendor')=='0xffff'):raise RuntimeError('GPU vendor 0xffff; stop')
   except BaseException as e:row['blocker']=repr(e)
   finally:
    if pool is not None and original is not None:
     pool.write_text(str(original));row['pool_restored']=int(pool.read_text())==original
   result['variants'].append(row);(job/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
   if Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').exists():break
 except BaseException as e:result['error']=repr(e)
 finally:
  result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')

def submit(job):
 job=job.resolve();assert job.is_relative_to('/workspaces/hw');job.mkdir(parents=True,exist_ok=False)
 with Path('/workspaces/hw/queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  subprocess.run(['cc','-shared','-fPIC','-O2','-pthread',str(HERE/'observer.c'),*['-I/workspaces/src/nvidia-stock/'+p for p in ['src/common/sdk/nvidia/inc','kernel-open/common/inc','kernel-open/nvidia-uvm','src/nvidia/arch/nvalloc/unix/include']],'-o',str(job/'observer.so')],check=True)
  shutil.copyfile(HERE/'dma.py',job/'dma.py')
  script=f'''set -eu
for arg in $(cat /proc/cmdline); do case "$arg" in hw_variant=*) variant=${{arg#*=}};; esac; done
export HW_RUN={job}/$variant
export LD_LIBRARY_PATH=/usr/lib HW_MRRS='[256]'
cat /proc/driver/nvidia/params > "$HW_RUN/driver-params.txt"
LD_PRELOAD={job}/observer.so /usr/bin/python3 {job}/dma.py
'''
  initrd(job,script,[],driver=True)
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen([sys.executable,str(HERE/'dma-matrix.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),))
  (job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run']);p.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='run':run(a.job)
 else:submit(a.job)
