#!/usr/bin/env python3
"""Diagnostic QEMU-to-first-exact-token pair;five fresh guests per Image.

Only read-only per-file DONTNEED is used,never a host cache/governor setting.
mincore verifies the file-page boundary. The shared launcher is unchanged
except for its two clock observations. No throughput measurements.
"""
import argparse,ctypes,hashlib,http.client,json,os,statistics,subprocess,sys,time
from pathlib import Path
from boot_run import BASE,REPO,HERE,submit,save
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP,client_affinity
BUILD=BASE/'m3/generic-boot-build-done.json'
BASELINE=Path('/workspaces/serve/m1-chunk-runtime-r2/owner')
ORACLE=Path('/workspaces/serve/m1-chunk-runtime-r1/image/text-reference.json')
libc=ctypes.CDLL(None,use_errno=True)
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
def resident(fd,size):
 p=libc.mmap(None,size,0,2,fd,0)
 if p==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_errno(),'mmap mincore')
 try:
  n=(size+4095)//4096;v=(ctypes.c_ubyte*n)()
  if libc.mincore(p,size,v):raise OSError(ctypes.get_errno(),'mincore')
  return sum(x&1 for x in v),n
 finally:libc.munmap(p,size)
def evict(path):
 fd=os.open(path,os.O_RDONLY)
 try:
  size=os.fstat(fd).st_size;before,pages=resident(fd,size)
  os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
  after,_=resident(fd,size)
  assert after==0,('File pages still resident;cannot label cold',str(path),after,pages)
  return dict(path=str(path),pages=pages,resident_before=before,resident_after=after)
 finally:os.close(fd)
def digest(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def footprint(kernel,root):
 elf=root/'extracted-vmlinux';original=BASE/'m3/linux/scripts/extract-vmlinux'
 extract=root/'extract-vmlinux';extract.write_text(original.read_text().replace('/tmp/vmlinux-XXX',str(root/'vmlinux-XXX')))
 try:
  with elf.open('wb')as log:subprocess.run(['bash',str(extract),str(kernel)],stdout=log,check=True)
  output=subprocess.check_output(['/workspaces/serve/toolchain/usr/lib/llvm-19/bin/llvm-size','-A',str(elf)],text=True)
  return {line.split()[0]:int(line.split()[1])for line in output.splitlines()if line.startswith(('.text ','.rodata ','.data ','.bss '))}
 finally:elf.unlink(missing_ok=True)
def configuration(job,side):
 if side=='rm':
  b=json.loads((BASELINE/'binding.json').read_text())
  return dict(kernel=str(BASELINE/'bzImage'),payload=str(BASELINE/'memory.bin'),payload_bytes=(BASELINE/'memory.bin').stat().st_size,text_asset=b['text_asset'],text_asset_phys=b['text_asset_phys'],text_asset_bytes=b['text_asset_bytes'],rm_linked=True)
 b=json.loads(BUILD.read_text());assert b['pass_']and b['http'];b['rm_linked']=False;return b

def guest(root,side):
 root.mkdir(exist_ok=True);job=root.parent;c=json.loads((job/'inputs.json').read_text())[side]
 r=dict(pass_=False,diagnostic=True,system=side,start=time.time(),rm_linked=c['rm_linked'],boundary='QEMU Popen to first exact token received via guest text HTTP/SSE;128/1 B1;per-file pages mincore-cold;QEMU init included');text=''
 try:
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 cold text HTTP first-token '+side,time=time.time()))
  reserved=(c['payload_bytes']+4095)//4096*4;text_reserved=(c['text_asset_bytes']+4095)//4096*4
  cmd=['qemu-system-x86_64','-kernel',c['kernel'],'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime memmap={reserved}K$0x100000000 memmap={text_reserved}K$0x{c["text_asset_phys"]:x}','-device',f'loader,file={c["payload"]},addr=0x100000000,force-raw=on','-device',f'loader,file={c["text_asset"]},addr=0x{c["text_asset_phys"]:x},force-raw=on']
  r['files']=[evict(Path(c[key]))for key in ['kernel','payload','text_asset']]
  oracle=next(x for x in json.loads(ORACLE.read_text())if x.get('batch')==1 and len(x['input_ids'])==128 and len(x['output_ids'])==128)
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+45
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    if'SERVE_READY port=8000 owner_http=1'in text:break
    if vm.poll()is not None:raise RuntimeError('Cold guest exited before HTTP readiness')
    if time.monotonic()>deadline:raise TimeoutError('45s cold guest HTTP readiness')
    if'Kernel panic'in text or'M3_BOOT_END status=-'in text:raise RuntimeError('Cold guest boot failed')
    time.sleep(.002)
   vm.verify();conn=http.client.HTTPConnection('10.0.2.15',8000,timeout=15)
   payload=dict(text=[oracle['text']],sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True,stream_interval=1),stream=True)
   first=None;tokens=[]
   with client_affinity():
    try:
     conn.request('POST','/generate',body=json.dumps(payload),headers={'Content-Type':'application/json'})
     response=conn.getresponse();assert response.status==200,response.status
     while line:=response.readline():
      now=time.monotonic_ns()
      if not line.startswith(b'data: '):continue
      if line[6:].strip()==b'[DONE]':break
      row=json.loads(line[6:]);assert 'error'not in row,row
      tokens=row['output_ids']
      if tokens and first is None:first=now
     assert tokens==oracle['output_ids'][:1],('First exact token gate',tokens,oracle['output_ids'][:1])
     assert first is not None
    finally:conn.close()
   r.update(pass_=True,first_token=tokens[0],qemu_to_first_ms=(first-vm.record['qemu_start_monotonic_ns'])/1e6,resume_to_first_ms=(first-vm.record['guest_resume_monotonic_ns'])/1e6,qemu_initialization_ms=(vm.record['guest_resume_monotonic_ns']-vm.record['qemu_start_monotonic_ns'])/1e6,kernel_sha256=c['kernel_sha256'])
 except BaseException as e:r['error']=repr(e)
 finally:
  r.update(vendor_after=hex(vendor()),end=time.time())
  if r['vendor_after']=='0xffff':STOP.write_text('hw M3 cold vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r

def run(job):
 r=dict(pass_=False,diagnostic=True,start=time.time(),boundary='before/after service Images,not an isolated RM timing attribution;host not quieted;no throughput',runs=[])
 try:
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   subprocess.run(['taskset','-c','20-23',sys.executable,str(HERE/'generic_boot_build.py')],env=dict(os.environ,M3_GENERIC_BATCH='1',M3_GENERIC_HTTP='1',M3_SKIP_ID_GATE='1'),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  inputs={side:configuration(job,side)for side in ['rm','no_rm']}
  for side,c in inputs.items():
   c['kernel_sha256']=digest(c['kernel']);c['payload_sha256']=digest(c['payload']);c['sections']=footprint(Path(c['kernel']),job)
  assert inputs['rm']['payload_sha256']==inputs['no_rm']['payload_sha256'],'Different Image payloads;do not report paired cold numbers'
  save(job/'inputs.json',inputs)
  for repeat in range(5):
   for side in (['rm','no_rm']if repeat%2==0 else['no_rm','rm']):
    root=job/f'{repeat}-{side}'
    subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'cold.py'),'guest',str(root),'--side',side],check=True)
    row=json.loads((root/'done.json').read_text());r['runs'].append(row)
    if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor ffff')
    if not row['pass_']:
     sys.path.insert(0,str(REPO/'serve/hw'));import remap
     try:r['health']=remap.health(root)
     except BaseException:
      STOP.write_text('hw M3 cold stock CUDA health failed;last guest '+str(root)+'\n');raise
     raise RuntimeError(row.get('error','Cold gate failed'))
  r['summary']={}
  for side,c in inputs.items():
   r['summary'][side]=dict(sections=c['sections'],kernel_sha256=c['kernel_sha256'],payload_sha256=c['payload_sha256'],samples=5)
   for metric in ['qemu_to_first_ms','resume_to_first_ms','qemu_initialization_ms']:
    xs=[x[metric]for x in r['runs']if x['system']==side];r['summary'][side][metric]=dict(median=statistics.median(xs),min=min(xs),max=max(xs))
  r['pass_']=True
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();save(job/'done.json',r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);p.add_argument('--side',choices=['rm','no_rm']);a=p.parse_args()
 if a.action=='submit':submit(a.job,'cold.py')
 elif a.action=='run':run(a.job)
 else:guest(a.job,a.side)
