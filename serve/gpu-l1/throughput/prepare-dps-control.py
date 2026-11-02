#!/usr/bin/env python3
"""Read-only consumption of the qualified DPS cubin; new serving-shape goldens."""
import hashlib,json,shutil,subprocess
from pathlib import Path
R=Path('/workspaces/repository');B=Path('/workspaces/build/gpu-serve/throughput/dps-control');B.mkdir(parents=True,exist_ok=True)
qualified=Path('/workspaces/megakernel/dps-l1-native');cubin=qualified/'parallel.cubin'
expected='ceb6c01effa2562cea605c9e64b4b8fbffeddedc2e629d64fda8baef229c02fa'
assert hashlib.file_digest(cubin.open('rb'),'sha256').hexdigest()==expected
gold=json.loads((R/'docs/minimal-serve/reference.json').read_text());shape=json.loads((R/'docs/gpu-serve/l1-throughput-reference.json').read_text())
gold['cases']+= [c|{'outputs':len(c['output_ids'])} for c in shape['cases'] if c['shape'][0]+c['shape'][1]<=256]
assert len(gold['cases'])==37
(B/'golden.json').write_text(json.dumps(gold,indent=2)+'\n')
subprocess.run(['python3',str(R/'serve/gpu-l1/image.py'),'golden',str(B/'golden.json'),str(B/'launch-golden.h')],check=True)
source=(qualified/'reference.c').read_text().replace('samples[4][6]','samples[1][37]').replace('repeat<4','repeat<1').replace('c<6','c<37').replace('DPS_REFERENCE_PASS cases=6 repeats=4','DPS_REFERENCE_PASS cases=37 repeats=1')
source=source.replace('parallel?"/parallel.cubin":','parallel?"/workspaces/build/gpu-serve/throughput/dps-control/parallel.cubin":')
assert 'samples[1][37]' in source and 'c<37' in source
needle='   for(unsigned i=0;i<q[3];i++){\n    samples[repeat][c].ids[i]=q[512+i];'
assert source.count(needle)==1
emit='   printf("DPS_SHAPE_OUTPUT case=%u ids=",c);for(unsigned k=0;k<q[3];k++)printf("%s%u",k?",":"",q[512+k]);puts("");\n'
source=source.replace(needle,emit+needle)
(B/'reference.c').write_text(source);shutil.copyfile(cubin,B/'parallel.cubin')
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
subprocess.run(['gcc','-O2','-Wall','-Wextra','-I'+str(cuda/'include'),'-I'+str(B),str(B/'reference.c'),'-ldl','-o',str(B/'reference')],check=True)
init=B/'root';(init/'bin').mkdir(parents=True,exist_ok=True)
base_init=Path('/workspaces/build/perf/init-root')
shutil.copyfile(base_init/'bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
for name in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:
 target=init/'bin'/name
 if not target.exists() and not target.is_symlink():target.symlink_to('busybox')
for name in ['netfs','9pnet','9pnet_virtio','9p']:shutil.copyfile(base_init/(name+'.ko'),init/(name+'.ko'))
for name in ['dev','proc','sys','sysroot']:(init/name).mkdir(exist_ok=True)
s=(R/'serve/gpu-l1/throughput/thin-init.sh').read_text().replace('export PATH=/bin LD_LIBRARY_PATH=/usr/lib','export PATH=/bin LD_LIBRARY_PATH=/usr/lib MEGA_TIMING=1').replace('/launch-reference','/workspaces/build/gpu-serve/throughput/dps-control/reference')
(init/'init').write_text(s);(init/'init').chmod(0o755)
subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(B/'init.cpio.gz')],check=True)
(B/'SHA256SUMS').write_text(''.join(hashlib.file_digest(p.open('rb'),'sha256').hexdigest()+'  '+str(p)+'\n' for p in [B/'reference',B/'reference.c',B/'launch-golden.h',B/'parallel.cubin',B/'init.cpio.gz']))
(B/'provenance.json').write_text(json.dumps({'qualified_cubin_sha256':expected,'source_reference_sha256':hashlib.sha256((qualified/'reference.c').read_bytes()).hexdigest(),'cases':37,'expected_tokens':sum(len(c['output_ids']) for c in gold['cases']),'max_seq':256,'scope':'new 128/128 and 64/1 CPU-FP32 goldens, original five prompts; 1024/16 unsupported by this qualified 256-context wrapper'},indent=2)+'\n')
print(B,flush=True)
