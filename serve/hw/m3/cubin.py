#!/usr/bin/env python3
"""Reuse the producer's checked integer cubin launch, without its RM bridges."""
from pathlib import Path
def generate(source,header,dest):
 s=source.read_text();bits=s[s.index('static void l1_bits('):s.index('/* M3 direct-submit resources:')]
 body=s[s.index('static NV_STATUS l1_execute('):s.index('#ifdef CONFIG_MODELOS_L1_QWEN')]
 signature,rest=body.split('{',1);body=signature+'{\n'+rest[rest.index(' NvU32 q[96]'):]
 body=body.replace(' l2_record(11,0,"cubin-complete",14);l2_counts_dump();','')
 body=body.replace('NvU64 code=local->gpu+0x10000,','NvU64 code=m3_code_override?m3_code_override:local->gpu+0x10000,')
 body=body.replace('local->cpu,&entry,sizeof(entry)','local->cpu+(m3_relaunch?8:0),&entry,sizeof(entry)')
 body=body.replace('writel(1,(void __iomem *)local->cpu+0x208c)','writel(m3_relaunch?2:1,(void __iomem *)local->cpu+0x208c)')
 pre='''// SPDX-License-Identifier: MIT
// Launch body reused from the pinned, already checked L1 integer cubin.
#include <linux/pci.h>
#include <linux/ktime.h>
#include <linux/delay.h>
#include <linux/modelos_m3.h>
#include <asm/io.h>
#include "l1-image.h"
#include "runtime.h"
static u64 m3_code_override;
static bool m3_relaunch;
typedef u32 NvU32;
typedef u64 NvU64;
typedef int NV_STATUS;
#define NV_OK 0
#define NV_ERR_TIMEOUT (-ETIMEDOUT)
#define NV_ERR_INVALID_DATA (-EIO)
struct l1_context {void *doorbell;u32 token;};
struct l1_memory {void *cpu;u64 gpu,bytes;};
'''
 footer='''
static bool window(struct pci_dev *gpu,u64 address,u64 bytes)
{
 for(unsigned i=0;i<PCI_STD_NUM_BARS;i++){
  u64 start=pci_resource_start(gpu,i),len=pci_resource_len(gpu,i);
  if((pci_resource_flags(gpu,i)&IORESOURCE_MEM)&&address>=start&&address-start<=len&&bytes<=len-(address-start))return true;
 }
 return false;
}
int m3_execute_cubin(struct pci_dev *gpu,const u64 *r)
{
 struct l1_context c;struct l1_memory local={.gpu=r[0],.bytes=r[1]},host={.gpu=r[3],.bytes=r[4]};int status;
 if(r[1]!=0x200000||r[4]!=0x10000||!window(gpu,r[2],r[1])||!window(gpu,r[6],0x10000))return -EINVAL;
 if(r[5]<M3_HIGH_BASE||r[5]+r[4]>M3_HIGH_BASE+M3_HIGH_SIZE)return -EINVAL;
 for(unsigned i=0;i<16;i++)if(r[8+i]!=r[5]+i*4096)return -EINVAL;
 local.cpu=ioremap(r[2],r[1]);c.doorbell=ioremap(r[6],0x10000);c.token=r[7];host.cpu=__va(r[5]);
 if(!local.cpu||!c.doorbell)return -ENOMEM;
 if(!m3_relaunch)memset_io(local.cpu,0,local.bytes);memset(host.cpu,0,host.bytes);wmb();
 status=l1_execute(&c,&local,&host);
 if(!status)pr_info("M3_CUBIN_PASS words=32 first=7 last=100 rm_linked=0 checkpoint_a=1\\n");
 else pr_err("M3_CUBIN_FAIL status=%d rm_linked=0\\n",status);
 iounmap(c.doorbell);iounmap(local.cpu);return status;
}
int m3_run_relocated_cubin(struct pci_dev *gpu,const u64 *resources,u64 va,u64 physical,u64 bytes)
{
 int rc;if(bytes<sizeof(l1_code)||(physical&7))return -EINVAL;
 for(u64 off=0;off<sizeof(l1_code);off+=8){
  u64 value=0;memcpy(&value,(const u8 *)l1_code+off,min_t(u64,8,sizeof(l1_code)-off));
  rc=m3_gpu_write_u64(physical+off,1,value);if(rc)return rc;
 }
 rc=m3_gpu_flush();if(rc)return rc;
 m3_code_override=va;m3_relaunch=true;rc=m3_execute_cubin(gpu,resources);
 m3_code_override=0;m3_relaunch=false;
 if(!rc)pr_info("M3_RUNTIME_RELOCATED_CUBIN_PASS code_va=%llx words=32 rm_linked=0\\n",va);
 return rc;
}
'''
 dest.write_text(pre+bits+body+footer);(dest.parent/'l1-image.h').write_bytes(header.read_bytes())
