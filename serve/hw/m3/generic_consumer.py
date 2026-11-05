#!/usr/bin/env python3
"""Reuse opaque production programs; replace only live RM resource construction."""
import hashlib,json,struct,shutil
from pathlib import Path
from compile_boot import records
HERE=Path(__file__).resolve().parent

def generate(native,capture,target):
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
 // Diagnostic only:play the original captured program/input sequence and
 // compare its final sampler output. This is not a full128/128 request gate.
 state_prepare_counters(source);
 for(unsigned i=generic_first;i<ARRAY_SIZE(state_submissions);i++){
  rc=state_replay_submission(&c,source,&state_submissions[i]);if(rc)return rc;
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_plan_reference);i++){
  u64 value=state_output_token(i);
  if(value!=state_plan_reference[i]){pr_err("M3_GENERIC_TOKEN_MISMATCH index=%u got=%llu expected=%llu\\n",i,value,(u64)state_plan_reference[i]);return -EIO;}
 }
 pr_info("M3_GENERIC_CAPTURED_PROGRAM_PASS outputs=%zu allocations=%zu rm_linked=0 token_gate=0\\n",ARRAY_SIZE(state_plan_reference),ARRAY_SIZE(state_memory));
 return 0;
}
'''
 (target/'production.c').write_text(pre+text+footer)
 return dict(allocations=len(aliases),resources=len(tokens),physical_aliases_contiguous=True,token_gate=False)
