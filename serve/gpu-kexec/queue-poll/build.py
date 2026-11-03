#!/usr/bin/env python3
"""Build only the command-polling adapter; retain every prior measured input."""
from pathlib import Path
import hashlib,json,shutil,subprocess,difflib,gzip,os,stat
base=Path('/workspaces/kexec');work=base/'queue-poll';work.mkdir(exist_ok=True)
old=base/'continuation';prior=base/'state-cost';repo=Path(__file__).resolve().parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
provenance=json.loads((repo/'serve/gpu-kexec/experiments/state-cost/provenance.json').read_text())
for key in ['source_bzImage','modelos_bzImage','linux_bzImage','source_initramfs','linux_target_initramfs','cubin']:
 a=provenance['artifacts'][key];assert sha(Path(a['path']))==a['sha256'],key
src=(old/'continuation.cu').read_text()
assert hashlib.sha256(src.encode()).hexdigest()=='14eff1c1e202cc5d2a33c4d0dca7a34e05888fb0b568201348007bde579f71c9'
start=src.index('void qwen_dps_resident(');prefix=src[:start];tail=src[start:]
a='''  unsigned previous = 0;
  for (;;) {
    unsigned serial;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(serial) : "l"(command) : "memory");
    } while (serial == previous);
'''
b='''  __shared__ unsigned accepted_serial;
  unsigned previous = 0;
  for (;;) {
    if (!threadIdx.x) {
      unsigned serial;
      do {
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(serial) : "l"(command) : "memory");
      } while (serial == previous);
      accepted_serial = serial;
    }
    __syncthreads();
    unsigned serial = accepted_serial;
'''
assert tail.count(a)==1;tail=tail.replace(a,b)
a='''    previous = serial;
  }
}''';b='''    previous = serial;
    // All lanes finish consuming this serial before the leader can reuse it.
    __syncthreads();
  }
}'''
assert tail.count(a)==1;tail=tail.replace(a,b)
new=prefix+tail
(work/'leader.cu').write_text(new)
for name in ['dps_arch.cuh','dps_scheduler.cuh','qwen-gpu.h']:shutil.copyfile(old/name,work/name)
cmd=json.loads((old/'compiler.json').read_text())['command']
cmd=[x.replace(str(old),str(work))for x in cmd]
cmd[-3]=str(work/'leader.cu');cmd[-1]=str(work/'leader.cubin')
# The original command ends source,-o,output.
assert cmd[-2]=='-o' and cmd[-3].endswith('leader.cu')
p=subprocess.run(cmd,capture_output=True,text=True);(work/'compiler.log').write_text(p.stdout+p.stderr);p.check_returncode()
(work/'leader.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),new.splitlines(True),fromfile='continuation.cu',tofile='leader.cu')))
# Preserve the idle init behavior, send its diagnostic through the native printk path.
root=work/'linux-log-root';root.mkdir(exist_ok=True)
subprocess.run(['cpio','-idm','--quiet','--unconditional','--no-absolute-filenames'],input=gzip.decompress((prior/'target/linux.cpio.gz').read_bytes()),cwd=root,check=True)
init=(root/'init').read_text();line='/bin/busybox echo KEXEC_TCP_LINUX_INIT'
assert init.count(line)==1
(root/'init').write_text(init.replace(line,line+' > /dev/kmsg'))
node=root/'dev/kmsg'
if not node.exists():os.mknod(node,stat.S_IFCHR|0o600,os.makedev(1,11))
target=work/'target';target.mkdir(exist_ok=True)
for name in ['modelos','linux']:shutil.copyfile(prior/'target'/name,target/name)
with (target/'linux.cpio.gz').open('wb')as f:
 subprocess.run('find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1',shell=True,cwd=root,stdout=f,check=True)
subprocess.run(['truncate','-s','64M',str(work/'target.ext4')],check=True)
subprocess.run(['mkfs.ext4','-q','-F','-d',str(target),str(work/'target.ext4')],check=True)
for variant in ['original','leader']:
 w=work/variant;w.mkdir(exist_ok=True)
 for name in ['init.cpio.gz']:
  if not (w/name).exists():(w/name).symlink_to(prior/name)
 for name in ['target','target.ext4']:
  p=w/name
  if p.is_symlink():p.unlink()
  assert not p.exists(),p
  p.symlink_to(work/name,target_is_directory=(name=='target'))
 if variant=='original':
  if not(w/'data.ext4').exists():(w/'data.ext4').symlink_to(prior/'data.ext4')
 else:
  d=w/'data';d.mkdir(exist_ok=True)
  if not(d/'weights.bin').exists():(d/'weights.bin').hardlink_to('/workspaces/megakernel/qwen3-fp16.bin')
  shutil.copyfile(work/'leader.cubin',d/'tma.cubin')
  subprocess.run(['truncate','-s','1536M',str(w/'data.ext4')],check=True)
  subprocess.run(['mkfs.ext4','-q','-F','-d',str(d),str(w/'data.ext4')],check=True)
(work/'build.json').write_text(json.dumps(dict(command=cmd,original_source_sha256=sha(old/'continuation.cu'),leader_source_sha256=sha(work/'leader.cu'),original_cubin_sha256=sha(old/'continuation.cubin'),leader_cubin_sha256=sha(work/'leader.cubin'),receiver_kernel=provenance['measured_kernel'],linux_target_initramfs_sha256=sha(target/'linux.cpio.gz'),unchanged_inputs=provenance['artifacts']),indent=2)+'\n')
print((work/'build.json').read_text(),flush=True)
