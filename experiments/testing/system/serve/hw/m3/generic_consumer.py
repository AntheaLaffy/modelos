#!/usr/bin/env python3
"""Reuse opaque production programs; replace only live RM resource construction."""
import hashlib,json,struct,shutil
from pathlib import Path
from compile_boot import records
HERE=Path(__file__).resolve().parent

def generate(native,capture,target,reference=None,check_ids=True):
 aliases={};tokens={};context=None
 left=[];right=[]
 for label,rows in [('a',left),('b',right)]:
  for serial,time,address,kind,data in records(capture/label/'tape.bin'):
   if kind not in (39,40):continue
   rows.append((address,kind,data))
   if label!='a':continue
   if kind==39:
    index,offset,bytes_,cls=struct.unpack('<4Q',data)
    # The qualified pair has one physically contiguous alias per allocation.
    # Reject fragmented future inputs rather than silently mis-map them.
    assert offset==0 and index not in aliases,'Fragmented CPU alias needs a run mapper'
    aliases[index]=(address,bytes_,cls)
   elif address==0:context=struct.unpack('<4Q',data)
   else:tokens[address-1]=struct.unpack('<3Q',data)
 assert left==right,'Varying production alias or channel token'
 assert context and len(aliases)==context[2] and len(tokens)==context[3]
 assert sorted(aliases)==list(range(len(aliases)))
 assert sorted(tokens)==list(range(len(tokens)))
 target.mkdir(parents=True,exist_ok=True)
 for name in ['state-data.h','family-data.h','generic-engine.h']:
  shutil.copyfile(native/'init/modelos_l1'/name,target/name)
 # Report the actual completed graph bucket once;this is CPU instrumentation,
 # not a change to a GPU program,argument,dependency or fence.
 engine=target/'generic-engine.h';source=engine.read_text()
 anchor='generic_calls[phase][p->batch]++;';assert source.count(anchor)==1
 source=source.replace(anchor,anchor+'if(generic_calls[phase][p->batch]==1)pr_info("M3_GENERIC_BUCKET phase=%u batch=%u requests=%u\\n",phase,p->batch,count);')
 engine.write_text(source)

 restore=(native/'init/modelos_l1/image-restore.h').read_text()
 # Retain the immutable format, CPU copies, original submission/fences and
 # generic provider. Remove every RM constructor and policy entry point.
 begin=restore.index('struct state_allocation')
 end=restore.index('/* Controlled RM experiments;')
 text=restore[begin:end]
 text+='static NvU32 state_tokens[ARRAY_SIZE(state_resources)];\n'
 text+='''static bool state_queue_allocation(unsigned allocation)
{
 for(unsigned i=0;i<ARRAY_SIZE(state_channels);i++)if(state_channels[i].fifo_allocation==allocation||state_channels[i].userd_allocation==allocation)return true;
 return false;
}
'''
 a=restore.index('static NV_STATUS state_copy_snapshot(')
 b=restore.index('#if STATE_HAS_CHANNELS',a)
 text+=restore[a:b]
 a=restore.index('#if STATE_HAS_SUBMISSIONS\nstatic NvU64 state_output_token(')
 b=restore.index('#include "generic-engine.h"',a)
 text+=restore[a:b]
 assert 'modelos_rm_'not in text
 text+='#include "generic-engine.h"\n'
 reference=reference or Path('/workspaces/serve/m1-chunk-runtime-r1/image/text-reference.json')
 oracle=json.loads(reference.read_text())
 cases=[r for r in oracle if len(r.get('input_ids',[]))==128 and len(r.get('output_ids',[]))==128 and all(isinstance(x,int)for x in r['input_ids']+r['output_ids'])]
 assert len(cases)>=2,'Need two independent original-worker128/128 cases'
 cases=cases[:2]
 fixture='/* Original-worker oracle,input IDs only,no host gateway. */\n'
 for name,key in [('m3_prompts','input_ids'),('m3_expected','output_ids')]:
  fixture+='static const u32 '+name+'[2][128]={'+','.join('{'+','.join(map(str,r[key]))+'}'for r in cases)+'};\n'
 (target/'request-fixture.h').write_text(fixture)
 text+='#include "request-fixture.h"\n'

 rows=',\n'.join('{%dULL,%dULL,%d}'%aliases[i]for i in range(len(aliases)))
 live_tokens=','.join(str(tokens[i][2])+'U'for i in range(len(tokens)))
 pre='''// SPDX-License-Identifier: MIT
// Generated CPU adapter only;GPU code and packet bytes are unmodified.
#include <linux/pci.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/delay.h>
#include <linux/memremap.h>
#include <linux/modelos_m3.h>
typedef u32 NvU32;
typedef u64 NvU64;
typedef u32 NvHandle;
typedef int NV_STATUS;
#define NV_OK 0
#define NV_ERR_TIMEOUT (-ETIMEDOUT)
#define NV_ERR_INVALID_DATA (-EIO)
#define NV_ERR_INVALID_ARGUMENT (-EINVAL)
#define NV_ERR_INVALID_ADDRESS (-EFAULT)
#define NV_ERR_INVALID_OBJECT_HANDLE (-ENOENT)
#define NV_ERR_NO_MEMORY (-ENOMEM)
#define NV_ERR_NOT_SUPPORTED (-EOPNOTSUPP)
struct l1_context {void *doorbell;};
int modelos_l1_release_held(void){return -EOPNOTSUPP;}
int m3_execute_cubin(struct pci_dev *gpu,const u64 *r){return -EOPNOTSUPP;}
'''
 footer='''
struct m3_alias {u64 physical,bytes;unsigned cls;};
static const struct m3_alias m3_aliases[]={'''+rows+'''};
static const NvU32 m3_tokens[]={'''+live_tokens+'''};
static bool m3_bar_range(struct pci_dev *gpu,u64 pa,u64 bytes)
{
 for(unsigned i=0;i<PCI_STD_NUM_BARS;i++){
  u64 base=pci_resource_start(gpu,i),size=pci_resource_len(gpu,i);
  if((pci_resource_flags(gpu,i)&IORESOURCE_MEM)&&pa>=base&&pa-base<=size&&bytes<=size-(pa-base))return true;
 }
 return false;
}
int m3_generic_start(struct pci_dev *gpu)
{
 struct l1_context c={0};void *source;int rc;
 static_assert(ARRAY_SIZE(m3_aliases)==ARRAY_SIZE(state_memory));
 static_assert(ARRAY_SIZE(m3_tokens)==ARRAY_SIZE(state_tokens));
 for(unsigned i=0;i<ARRAY_SIZE(state_memory);i++){
  const struct m3_alias *a=&m3_aliases[i];
  if(a->bytes==0||a->bytes>32ULL<<30)return -EINVAL;
  state_memory[i].bytes=a->bytes;
  if(a->cls==0x40){
   if(!m3_bar_range(gpu,a->physical,a->bytes))return -EINVAL;
   state_memory[i].cpu=ioremap_wc(a->physical,a->bytes);
  }else if(a->cls==0x3e){
   bool low=a->physical>=M3_LOW_BASE&&a->physical-M3_LOW_BASE<=M3_LOW_SIZE&&a->bytes<=M3_LOW_SIZE-(a->physical-M3_LOW_BASE);
   bool high=a->physical>=M3_HIGH_BASE&&a->physical-M3_HIGH_BASE<=M3_HIGH_SIZE&&a->bytes<=M3_HIGH_SIZE-(a->physical-M3_HIGH_BASE);
   if(!low&&!high)return -EINVAL;
   state_memory[i].cpu=__va(a->physical);
  }else return -EINVAL;
  if(!state_memory[i].cpu)return -ENOMEM;
 }
 memcpy(state_tokens,m3_tokens,sizeof(state_tokens));
 u64 doorbell='''+str(context[0])+'''ULL;
 if(!m3_bar_range(gpu,doorbell,65536))return -EINVAL;
 c.doorbell=ioremap(doorbell,65536);if(!c.doorbell)return -ENOMEM;
 source=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);if(!source)return -ENOMEM;
 pr_info("M3_GENERIC_BEGIN allocations=%zu channels=%zu rm_linked=0 token_gate=0\\n",ARRAY_SIZE(state_memory),ARRAY_SIZE(state_channels));
 // Recreate the application contents after the captured bring-up,including
 // fresh empty queues. Firmware/context inputs were replayed in order.
 rc=state_copy_snapshot(source,false);if(rc)return rc;
 rc=generic_attach(&c,source);if(rc)return rc;
 // Diagnostic:use the production Engine entry points,including captured
 // QMD versions and graph-boundary resets. Never flatten a program family.
 // Complete HTTP/tokenization qualification is still a separate gate.
 unsigned matched=0;
 for(unsigned test=0;test<ARRAY_SIZE(m3_prompts);test++){
  struct mos_work work={.handle={.slot=0,.generation=test+1},.request=test+1,.position=0,.count=128};
  u32 value=0;
  rc=mos_engine_reserve(&work,m3_prompts[test]);if(rc)return rc;
  rc=mos_engine_prefill_quantum(128,1,&work);if(rc!=128)return -EINVAL;
  rc=mos_engine_batch(0,1,&work,&value);if(rc)return rc;
  for(unsigned step=0;step<128;step++){
   if(step){work.position=128+step-1;work.token=value;rc=mos_engine_batch(1,1,&work,&value);if(rc)return rc;}
   if(value!=m3_expected[test][step]){pr_err("M3_GENERIC_TOKEN_MISMATCH case=%u step=%u got=%u expected=%u\\n",test,step,value,m3_expected[test][step]);return -EIO;}
   matched++;
  }
  rc=mos_engine_release(&work);if(rc)return rc;
 }
 pr_info("M3_GENERIC_ID_GATE_PASS batch=1 input=128 output=128 cases=2 matched=%u rm_linked=0 http=0\\n",matched);
 return 0;
}
'''
 if not check_ids:
  a=footer.index(' // Diagnostic:use the production Engine entry points')
  b=footer.index(' return 0;\n}',a)
  footer=footer[:a]+' pr_info("M3_GENERIC_SERVICE_READY rm_linked=0 boot_request_fixture=0\\n");\n'+footer[b:]
 (target/'production.c').write_text(pre+text+footer)
 return dict(allocations=len(aliases),resources=len(tokens),physical_aliases_contiguous=True,token_gate=False,id_gate_cases=2,oracle_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
