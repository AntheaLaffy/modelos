#!/usr/bin/env python3
"""Disposable SLIRP vs tap/vhost-net echo; transport-only, no model or GPU."""
import argparse,json,os,shutil,socket,statistics,subprocess,time
from pathlib import Path
from disk import initrd,qemu
HERE=Path(__file__).resolve().parent

def exact(sock,n):
 while n:
  b=sock.recv(n)
  if not b:raise EOFError()
  n-=len(b)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 results=[]
 try:
  for mode in ['user','tap']:
   run=a.output/mode;run.mkdir();vm=None;tap='hwnet0';created=False;row={'mode':mode,'boundary':'Linux 6.12.113 guest, 4 vCPU unpinned; host↔guest TCP echo; no model, no GPU; decimal GB/s'}
   try:
    initrd(run,f'export HW_RUN={run}\n/usr/bin/python3 {HERE}/net-guest.py\n',['failover','net_failover','virtio_net'],network='10.0.2.15/24'if mode=='user'else'192.0.2.2/30')
    cmd=qemu(run)
    if mode=='user':
     with socket.socket()as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
     endpoint=('127.0.0.1',port);cmd+=['-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:7374']
    else:
     subprocess.run(['ip','tuntap','add','dev',tap,'mode','tap'],check=True);created=True
     subprocess.run(['ip','addr','add','192.0.2.1/30','dev',tap],check=True);subprocess.run(['ip','link','set',tap,'up'],check=True)
     endpoint=('192.0.2.2',7374);cmd+=['-netdev',f'tap,id=n,ifname={tap},script=no,downscript=no,vhost=on']
    cmd+=['-device','virtio-net-pci,netdev=n'];row['flags']=cmd[-4:]
    with(run/'boot.log').open('wb')as log:
     vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
     deadline=time.monotonic()+60
     while not(run/'ready.json').exists():
      assert vm.poll()is None,'Guest exited'
      if time.monotonic()>deadline:raise TimeoutError('Guest readiness')
      time.sleep(.1)
     with socket.create_connection(endpoint,timeout=10)as c:
      c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);sample=[]
      for i in range(1100):
       t=time.perf_counter_ns();c.sendall(b'x'*64);exact(c,64)
       if i>=100:sample.append((time.perf_counter_ns()-t)/1000)
      row['RTT_us_p50']=statistics.median(sample);row['RTT_us_p99']=sorted(sample)[989]
      # Concurrent echo receiver prevents either socket's send window from
      # limiting a 128 MiB bulk transfer. Count one direction, not both.
      from concurrent.futures import ThreadPoolExecutor
      n=128<<20;t=time.perf_counter()
      with ThreadPoolExecutor(max_workers=1)as pool:
       reader=pool.submit(exact,c,n);chunk=b'x'*(1<<20)
       for _ in range(128):c.sendall(chunk)
       reader.result(timeout=20)
      row['echo_oneway_GB_s']=n/(time.perf_counter()-t)/1e9
     vm.wait(timeout=15)
   except BaseException as e:row['error']=repr(e)
   finally:
    if vm and vm.poll()is None:vm.terminate();vm.wait(timeout=10)
    if created:subprocess.run(['ip','link','del',tap],check=True)
    # No subsequent job uses these disposable boot files.
    shutil.rmtree(run/'init-root',ignore_errors=True);(run/'init.cpio.gz').unlink(missing_ok=True)
   results.append(row);(a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
 finally:(a.output/'done.json').write_text(json.dumps(dict(results=results))+'\n')
if __name__=='__main__':main()
