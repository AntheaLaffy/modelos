#!/usr/bin/env python3
"""Add typed constant-bank-2 binding in the private pinned L1 source export."""
import difflib
from pathlib import Path
import subprocess

repo = Path(__file__).resolve().parents[2]
replay = 'init/modelos_l1/replay.c'
(Path('/workspaces/megakernel/linux') / replay).write_text(subprocess.check_output([
    'git', '-C', '/workspaces/src/linux-serve', 'show',
    '805e7ba2d809bc1d2993153850cbc5ce9868345b:' + replay], text=True))
path = 'init/modelos_l1/launch.c'
original = subprocess.check_output(['git', '-C', '/workspaces/src/linux-serve', 'show',
                                    '805e7ba2d809bc1d2993153850cbc5ce9868345b:' + path], text=True)
source = original.replace('*code,*constant;unsigned code_bytes,constant_bytes,registers,shared_bytes;',
                          '*code,*constant,*constant2;unsigned code_bytes,constant_bytes,constant2_bytes,registers,shared_bytes;')
old = '  memcpy(cb,node->constant,node->constant_bytes);'
assert source.count(old) == 1
source = source.replace(old, '''  NvU64 c2=0;unsigned c2bytes=ALIGN(node->constant2_bytes,16);
  if(c2bytes){
   if(c2bytes>1024||cursor+c2bytes>c->r->local.gpu+0x200000)return NV_ERR_INVALID_ARGUMENT;
   c2=cursor;cursor=ALIGN(cursor+c2bytes,0x100);
   memset_io((void __iomem *)c->r->local.cpu+c2-c->r->local.gpu,0,c2bytes);
   memcpy_toio((void __iomem *)c->r->local.cpu+c2-c->r->local.gpu,node->constant2,node->constant2_bytes);
  }
''' + old)
old = '''   field(q,1375+j*64,1344+j*64,j?0:(NvU32)(ca>>6));field(q,1394+j*64,1376+j*64,j?0:ca>>38);
   field(q,1407+j*64,1395+j*64,j?0:sizeof(cb)/16);field(q,1856+j*4+3,1856+j*4,j?0:1);'''
assert source.count(old) == 1
source = source.replace(old, '''   NvU64 address=j==0?ca:j==2?c2:0;unsigned bytes=j==0?sizeof(cb):j==2?c2bytes:0;
   field(q,1375+j*64,1344+j*64,(NvU32)(address>>6));field(q,1394+j*64,1376+j*64,address>>38);
   field(q,1407+j*64,1395+j*64,bytes/16);field(q,1856+j*4+3,1856+j*4,bytes?1:0);''')
marker = '#if L1_LAUNCH_IS_PARALLEL\n#include "l1-perf-golden.h"'
assert source.count(marker) == 1
framework = r'''
#ifndef L1_LAUNCH_IS_DPS
#define L1_LAUNCH_IS_DPS 0
#endif
#if L1_LAUNCH_IS_DPS
#include "l1-perf-golden.h"
static NV_STATUS dps_qwen(struct executor *c)
{
 struct dps_sample {NvU64 cpu,gpu;NvU32 ids[128];};
 struct dps_sample *samples=kvcalloc(24,sizeof(*samples),GFP_KERNEL);
 NvU32 *q=queue(c);unsigned serial=0,matched=0;NV_STATUS status=NV_OK;char line[1536];
 if(!samples)return NV_ERR_NO_MEMORY;
 memset_io((void __iomem *)c->r->state.cpu+0x3b10000,0,82*4);wmb();
 for(unsigned repeat=0;repeat<4;repeat++)for(unsigned id=0;id<6;id++){
  unsigned inputs=id<5?l1_cases[id].inputs:l1_perf_cases[0].inputs;
  unsigned outputs=id<5?l1_cases[id].outputs:l1_perf_cases[0].outputs;
  const NvU32 *input=id<5?l1_cases[id].input:l1_perf_cases[0].input;
  const NvU32 *expected=id<5?l1_cases[id].output:l1_perf_cases[0].output;
  struct dps_sample *sample=samples+repeat*6+id;
  WRITE_ONCE(q[2],inputs);WRITE_ONCE(q[3],outputs);
  for(unsigned i=0;i<inputs;i++)WRITE_ONCE(q[128+i],input[i]);
  for(unsigned i=0;i<outputs;i++)WRITE_ONCE(q[512+i],0xffffffffU);
  WRITE_ONCE(q[0],++serial);wmb();
  NvU64 begin=ktime_get_ns();NvU32 completion=submit(c,0,true);
  status=wait_counter(release_ptr(c),completion);sample->cpu=ktime_get_ns()-begin;
  if(status!=NV_OK)goto out;
  sample->gpu=counter(q,14)-counter(q,12);
  for(unsigned i=0;i<outputs;i++){
   sample->ids[i]=READ_ONCE(q[512+i]);
   if(sample->ids[i]!=expected[i]){pr_err("L1_DPS_BAD repeat=%u case=%u index=%u got=%u expected=%u\n",repeat,id,i,sample->ids[i],expected[i]);status=NV_ERR_INVALID_DATA;goto out;}
   matched++;
  }
 }
 for(unsigned repeat=0;repeat<4;repeat++)for(unsigned id=0;id<6;id++){
  unsigned inputs=id<5?l1_cases[id].inputs:l1_perf_cases[0].inputs;
  unsigned outputs=id<5?l1_cases[id].outputs:l1_perf_cases[0].outputs;
  struct dps_sample *sample=samples+repeat*6+id;
  pr_info("L1_DPS_CASE repeat=%u case=%u input=%u output=%u request_ns=%llu gpu_ns=%llu\n",repeat,id,inputs,outputs,sample->cpu,sample->gpu);
  unsigned at=scnprintf(line,sizeof(line),"L1_DPS_OUTPUT repeat=%u case=%u ids=",repeat,id);
  for(unsigned i=0;i<outputs;i++)at+=scnprintf(line+at,sizeof(line)-at,"%s%u",i?",":"",sample->ids[i]);
  pr_info("%s\n",line);
 }
 pr_info("L1_DPS_PASS cases=6 repeats=4 tokens=%u requests=%u cpl=0 mm=none no_libcuda=1\n",matched,serial);
out:
 kvfree(samples);return status;
}
#endif
'''
source = source.replace(marker, framework + '\n' + marker)
old = '#if L1_LAUNCH_IS_PARALLEL\n if(s==NV_OK)s=parallel_qwen(c);'
assert source.count(old) == 1
source = source.replace(old, '#if L1_LAUNCH_IS_DPS\n if(s==NV_OK)s=dps_qwen(c);\n#elif L1_LAUNCH_IS_PARALLEL\n if(s==NV_OK)s=parallel_qwen(c);')
assert source != original
(Path('/workspaces/megakernel/linux') / path).write_text(source)
(repo / 'serve/megakernel/linux-constant2.patch').write_text(''.join(
    difflib.unified_diff(original.splitlines(True), source.splitlines(True), fromfile='a/' + path, tofile='b/' + path)))
print('L1_TYPED_CONSTANT2_SOURCE_READY')
