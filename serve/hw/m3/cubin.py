#!/usr/bin/env python3
"""Reuse the producer's checked integer cubin launch, without its RM bridges."""
from pathlib import Path
def generate(source,header,dest):
 s=source.read_text();bits=s[s.index('static void l1_bits('):s.index('/* M3 direct-submit resources:')]
 body=s[s.index('static NV_STATUS l1_execute('):s.index('#ifdef CONFIG_MODELOS_L1_QWEN')]
 signature,rest=body.split('{',1);body=signature+'{\n'+rest[rest.index(' NvU32 q[96]'):]
 body=body.replace(' l2_record(11,0,"cubin-complete",14);l2_counts_dump();','')
 pre='''// SPDX-License-Identifier: MIT
// Launch body reused from the pinned, already checked L1 integer cubin.
#include <linux/pci.h>
#include <linux/ktime.h>
#include <linux/delay.h>
#include <linux/modelos_m3.h>
#include <asm/io.h>
#include "l1-image.h"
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
 memset_io(local.cpu,0,local.bytes);memset(host.cpu,0,host.bytes);wmb();
 status=l1_execute(&c,&local,&host);
 if(!status)pr_info("M3_CUBIN_PASS words=32 first=7 last=100 rm_linked=0 checkpoint_a=1\\n");
 else pr_err("M3_CUBIN_FAIL status=%d rm_linked=0\\n",status);
 iounmap(c.doorbell);iounmap(local.cpu);return status;
}
'''
 dest.write_text(pre+bits+body+footer);(dest.parent/'l1-image.h').write_bytes(header.read_bytes())
