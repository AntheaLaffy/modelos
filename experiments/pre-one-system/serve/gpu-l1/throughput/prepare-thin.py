#!/usr/bin/env python3
"""Small stock-only initrd; driver/libraries are read-only 9p reference inputs."""
from pathlib import Path
import subprocess,shutil
R=Path(__file__).resolve().parents[3];B=Path('/workspaces/build/gpu-serve/throughput');out=B/'thin';out.mkdir(exist_ok=True);root=Path('/workspaces/build/gpu-serve/launch/root')
source=(B/'baseline/reference.c').read_text().replace('int parallel=getenv(', 'int extended=getenv("L1_REFERENCE_EXTENDED")!=NULL,batch_prefill=getenv("L1_BATCH_PREFILL")!=NULL;\n int parallel=getenv(',1)
source=source.replace('parallel?"/parallel.cubin":','parallel?(getenv("L1_REFERENCE_CUBIN")?getenv("L1_REFERENCE_CUBIN"):"/parallel.cubin"):')
source=source.replace('p_cuMemAlloc_v2(&state,64UL<<20)','p_cuMemAlloc_v2(&state,(extended?512UL:64UL)<<20)').replace('logits=state+0x3c00000','logits=state+(extended?0x1e000000:0x3c00000)').replace('state+0x3b10000','state+(extended?0x1d100000:0x3b10000)')
old='q[2]=position<inputs?input[position]:result;q[3]=position;q[0]=++serial;';assert old in source
source=source.replace(old,old+'q[7]=0;q[8]=0;if(batch_prefill&&position<inputs){unsigned count=inputs-position,limit=getenv(\"L1_PREFILL_TILE\")?atoi(getenv(\"L1_PREFILL_TILE\")):16;if(count>limit)count=limit;q[7]=count;q[8]=position+count==inputs;for(unsigned t=0;t<count;t++)q[2048+t]=input[position+t];position+=count-1;}')
old='grid=sms;block=256;';assert old in source
source=source.replace(old,'block=getenv("L1_REFERENCE_BLOCK")?atoi(getenv("L1_REFERENCE_BLOCK")):256;grid=sms*(getenv("L1_REFERENCE_GRID_MULTIPLIER")?atoi(getenv("L1_REFERENCE_GRID_MULTIPLIER")):1);CHECK(p_cuOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel[0],block,0));if(grid>sms*(unsigned)active){fprintf(stderr,"geometry exceeds resident grid: %u > %u\\n",grid,sms*active);return 12;}')
(out/'reference.c').write_text(source)
cuda=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13')
subprocess.run(['gcc','-O2','-Wall','-Wextra','-I'+str(cuda/'include'),'-I'+str(B/'baseline'),str(out/'reference.c'),'-ldl','-o',str(root/'launch-reference.new')],check=True)
(root/'launch-reference.new').replace(root/'launch-reference')
for d in ('workspaces','dev','proc','sys','tmp'): (root/d).mkdir(exist_ok=True)
init=out/'root';(init/'bin').mkdir(parents=True,exist_ok=True)
shutil.copyfile('/workspaces/build/perf/init-root/bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
for name in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:
 p=init/'bin'/name
 if not p.exists():p.symlink_to('busybox')
for name in ['netfs','9pnet','9pnet_virtio','9p']:shutil.copyfile('/workspaces/build/perf/init-root/'+name+'.ko',init/(name+'.ko'))
for d in ['dev','proc','sys','sysroot']:(init/d).mkdir(exist_ok=True)
shutil.copyfile(R/'serve/gpu-l1/throughput/thin-init.sh',init/'init');(init/'init').chmod(0o755)
subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(out/'init.cpio.gz.new')],check=True)
(out/'init.cpio.gz.new').replace(out/'init.cpio.gz')
(out/'SHA256SUMS').write_text(subprocess.check_output(['sha256sum',str(root/'launch-reference'),str(out/'init.cpio.gz'),str(root/'nvidia.ko'),str(root/'recorder.so')],text=True));print(out,flush=True)
