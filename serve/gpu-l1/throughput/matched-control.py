#!/usr/bin/env python3
"""Stock CUDA control of the exact frozen L1 cubin and actual TCP inputs.

GPU/body control only: no TCP serving or OS speedup is inferred from its rate.
Run the generated initrd through record.py under the shared GPU flock.
"""
import argparse,hashlib,json,re,shutil,statistics,subprocess
from pathlib import Path
R=Path('/workspaces/repository');D=R/'docs/gpu-serve'
p=argparse.ArgumentParser();p.add_argument('action',choices=['build','analyze']);p.add_argument('--frozen',type=Path,default=Path('/workspaces/artifacts/gpu-l1/d6deb5692-clean-public'));p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/throughput/matched-selected'));p.add_argument('--name',default='l1-throughput-matched-selected');a=p.parse_args();B=a.out
sha=lambda f:hashlib.file_digest(Path(f).open('rb'),'sha256').hexdigest()
def write(name,value):(B/name).write_text(json.dumps(value,indent=2)+'\n')
if a.action=='build':
 B.mkdir(parents=True,exist_ok=False)
 model=json.loads((a.frozen/'model.json').read_text());meta=json.loads((a.frozen/'metadata.json').read_text())
 assert sha(a.frozen/'parallel.cubin')==meta['files']['parallel.cubin']
 assert sha(model['original'])==model['original_sha256']
 for v in model['overlays']+[model['gpu_header']]:assert sha(v['file'])==v['sha256']
 gold=json.loads((R/'docs/minimal-serve/reference.json').read_text());gold['cases']+=json.loads((D/'l1-throughput-reference.json').read_text())['cases'];assert len(gold['cases'])==53
 write('golden.json',gold)
 subprocess.run(['python3',str(R/'serve/gpu-l1/image.py'),'golden',str(B/'golden.json'),str(B/'launch-golden.h')],check=True)
 for name in ['parallel.cubin','header.bin','rope.bin']:shutil.copyfile(a.frozen/name,B/name)
 source=(R/'serve/gpu-l1/launch/reference.c').read_text().replace('#include <cuda.h>','#include <cuda.h>\n#include <time.h>\nstatic uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ULL+t.tv_nsec;}')
 source=source.replace('parallel?"/parallel.cubin":','parallel?"'+str(B/'parallel.cubin')+'":')
 source=source.replace('p_cuMemAlloc_v2(&weights,st.st_size)','p_cuMemAlloc_v2(&weights,1193283584UL)')
 needle='munmap(model,st.st_size);close(fd);';assert source.count(needle)==1
 source=source.replace(needle,needle+'\n  {unsigned char header[4096];void *rope=malloc(1048576);FILE *f=fopen("'+str(B/'header.bin')+'","rb");if(!f||fread(header,1,sizeof(header),f)!=sizeof(header))return 30;fclose(f);f=fopen("'+str(B/'rope.bin')+'","rb");if(!f||fread(rope,1,1048576,f)!=1048576)return 31;fclose(f);CHECK(p_cuMemcpyHtoD_v2(weights,header,sizeof(header)));CHECK(p_cuMemcpyHtoD_v2(weights+1192235008UL,rope,1048576));free(rope);}')
 source=source.replace('p_cuMemAlloc_v2(&state,64UL<<20)','p_cuMemAlloc_v2(&state,512UL<<20)').replace('logits=state+0x3c00000','logits=state+0x1e000000').replace('state+0x3b10000','state+0x1d100000')
 start=source.index(' if(qwen){\n  unsigned matched=0');end=source.index('\n CHECK(p_cuGraphExecDestroy',start)
 source=source[:start]+r'''
 if(qwen){
  unsigned matched=0,serial=0;volatile uint32_t *q=host;
  for(unsigned repeat=0;repeat<3;repeat++)for(unsigned c=0;c<sizeof(l1_cases)/sizeof(l1_cases[0]);c++){
   unsigned result=0,inputs=l1_cases[c].inputs,outputs=l1_cases[c].outputs;
   for(unsigned pos=0;pos<inputs+outputs-1;){
    unsigned prefill=pos<inputs,n=prefill?inputs-pos:0;if(n>64)n=64;
    q[0]=++serial;q[2]=prefill?l1_cases[c].input[pos]:result;q[3]=pos;q[7]=n;q[8]=prefill&&pos+n==inputs;q[9]=0;
    if(prefill)for(unsigned t=0;t<n;t++)q[2048+t]=l1_cases[c].input[pos+t];
    unsigned last=pos+(prefill?n:1)-1;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint64_t begin=now();int status=p_cuGraphLaunch(executable,stream);uint64_t submitted=now();if(status)return 32;
    if(p_cuStreamSynchronize(stream))return 33;uint64_t done=now();
    uint64_t work=*(volatile uint64_t *)(q+14)-*(volatile uint64_t *)(q+12);
    printf("CUDA_MATCH_STEP repeat=%u case=%u inputs=%u outputs=%u pos=%u count=%u prefill=%u cpu_ns=%llu submit_ns=%llu gpu_ns=%llu\n",repeat,c,inputs,outputs,pos,prefill?n:1,prefill,(unsigned long long)(done-begin),(unsigned long long)(submitted-begin),(unsigned long long)work);
    result=q[4];if(last+1>=inputs){unsigned index=last+1-inputs;
     printf("CUDA_MATCH_TOKEN repeat=%u case=%u index=%u got=%u expected=%u\n",repeat,c,index,result,l1_cases[c].output[index]);
     if(result!=l1_cases[c].output[index])return 34;matched++;
    }
    pos=last+1;
   }
  }
  printf("CUDA_MATCH_PASS repeats=3 cases=53 tokens=%u steps=%u\n",matched,serial);
 }
'''+source[end:]
 (B/'reference.c').write_text(source)
 cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13');subprocess.run(['gcc','-O2','-Wall','-Wextra','-I'+str(cuda/'include'),'-I'+str(B),str(B/'reference.c'),'-ldl','-o',str(B/'reference')],check=True)
 init=B/'root';(init/'bin').mkdir(parents=True);base=Path('/workspaces/build/perf/init-root')
 shutil.copyfile(base/'bin/busybox',init/'bin/busybox');(init/'bin/busybox').chmod(0o755)
 for name in ['sh','mount','insmod','mknod','awk','cat','poweroff','chroot','mkdir','env']:(init/'bin'/name).symlink_to('busybox')
 for name in ['netfs','9pnet','9pnet_virtio','9p']:shutil.copyfile(base/(name+'.ko'),init/(name+'.ko'))
 for name in ['dev','proc','sys','sysroot']:(init/name).mkdir()
 script=(R/'serve/gpu-l1/throughput/thin-init.sh').read_text().replace('/launch-reference',str(B/'reference'))
 (init/'init').write_text(script);(init/'init').chmod(0o755)
 subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(init),str(B/'init.cpio.gz')],check=True)
 files=['reference.c','reference','parallel.cubin','header.bin','rope.bin','golden.json','launch-golden.h','init.cpio.gz']
 write('provenance.json',{'frozen_native':str(a.frozen),'native_image_sha256':meta['files']['arch/x86/boot/bzImage'],'native_acceptance':'docs/gpu-serve/l1-throughput-tcp-persistent-public-acceptance.json','model_sha256':model['original_sha256'],'files':{n:sha(B/n) for n in files},'cases':53,'repeats':3,'tokens':3*sum(len(c['output_ids']) for c in gold['cases']),'geometry':[170,256],'prefill_tile':64,'scope':'same-cubin exact-input B1 phase control; no networking or host-protocol throughput; no recorder in timed windows'})
 (B/'SHA256SUMS').write_text(''.join(sha(B/n)+'  '+str(B/n)+'\n' for n in files));print(B)
else:
 receipt=json.loads((D/(a.name+'-result.json')).read_text());log=(D/(a.name+'-boot.log')).read_text();gold=json.loads((B/'golden.json').read_text())['cases'];provenance=json.loads((B/'provenance.json').read_text())
 assert receipt['reference_pass'] and receipt['qemu_exit']==0 and not receipt['needs_host_reboot'] and not receipt['recording']
 assert receipt['variant_sha256']==provenance['files']['parallel.cubin']
 assert all(v['vendor']=='0x10de' for k,v in receipt['after'].items() if k.startswith('0000:02:00.'))
 for n,h in provenance['files'].items():assert sha(B/n)==h
 tokens=re.findall(r'CUDA_MATCH_TOKEN repeat=(\d+) case=(\d+) index=(\d+) got=(\d+) expected=(\d+)',log)
 expected=[(rep,c,i,t,t) for rep in range(3) for c,case in enumerate(gold) for i,t in enumerate(case['output_ids'])]
 assert [tuple(map(int,t)) for t in tokens]==expected
 steps=[{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)} for line in re.findall(r'CUDA_MATCH_STEP ([^\n]+)',log)]
 means=[]
 for rep in range(3):
  for cid,case in enumerate(gold):
   values=[v for v in steps if v['repeat']==rep and v['case']==cid];pre=[v for v in values if v['prefill']];dec=[v for v in values if not v['prefill']]
   assert len(pre)==(len(case['input_ids'])+63)//64 and len(dec)==len(case['output_ids'])-1
   assert sum(v['count'] for v in pre)==len(case['input_ids'])
   means.append({'repeat':rep,'case':cid,'shape':[len(case['input_ids']),len(case['output_ids'])],'gpu_prefill_ms':sum(v['gpu_ns'] for v in pre)/1e6,'gpu_decode_ms':sum(v['gpu_ns'] for v in dec)/1e6,'cpu_prefill_ms':sum(v['cpu_ns'] for v in pre)/1e6,'cpu_decode_ms':sum(v['cpu_ns'] for v in dec)/1e6,'cpu_submit_ms':sum(v['submit_ns'] for v in values)/1e6})
 native=json.loads((D/'l1-throughput-tcp-persistent-public-checked.json').read_text());rows=[]
 for shape in [[128,128],[64,1],[1024,16]]:
  stock=[v for v in means if v['shape']==shape];natives=[r for r in native['rows'] if r['batch']==1 and r['shape']==shape]
  mean={k:statistics.mean(v[k] for v in stock) for k in stock[0] if k.endswith('_ms')}
  row={'shape':shape,'stock_requests':len(stock),'stock_mean_ms':mean,'native_mean_ms':{k:statistics.mean(r['request_mean_ms'][k] for r in natives) for k in ['gpu_prefill','gpu_decode','submit','prefill','decode']}}
  if shape[1]>1:row['stock_decode_step_ms']=mean['gpu_decode_ms']/(shape[1]-1);row['native_decode_step_ms']=row['native_mean_ms']['gpu_decode']/(shape[1]-1)
  rows.append(row)
 result={'pass':True,'checked_tokens':len(tokens),'requests':len(means),'steps':len(steps),'provenance':provenance,'rows':rows,'per_request':means,'scope':'identical selected cubin, weights, RoPE, all 53 TCP reference inputs, geometry and prefill tile. Sequential stock/body control; native B1 data includes TCP and scheduling. Body timing is comparable; stock has no TCP, no B4 batching, no OS or whole-path speedup claim; unlocked clocks/sequential boots limit causal attribution.'}
 (D/(a.name+'-checked.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['pass','requests','checked_tokens','steps','rows']},indent=2))
