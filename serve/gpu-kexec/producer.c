// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/memblock.h>
#include <linux/kexec_handover.h>
#include <linux/firmware.h>
#include <asm/msr.h>
#include "payload.h"
static uint old_client,old_device,old_subdevice,mode=1;
module_param(old_client,uint,0400);
module_param(old_device,uint,0400);
module_param(old_subdevice,uint,0400);
module_param(mode,uint,0400);
static u32 fnv(const u8 *p,u64 n)
{
 u32 h=2166136261U;
 for(u64 i=0;i<n;i++){h=(h^p[i])*16777619U;if(!(i&0xfffff))cond_resched();}
 return h;
}
static int __init load(void)
{
 phys_addr_t start,size;const struct firmware *f;int ret;
 struct modelos_kho_payload *m;u8 *p;u64 off=ALIGN(KHO_MODEL_BYTES,0x200000);
 if(!kho_is_enabled()||!reserve_mem_find_by_name(KHO_MODEL_NAME,&start,&size))return -ENODEV;
 if(size<off+0x200000)return -ENOSPC;
 if(mode==2&&(!old_client||!old_device))return -EINVAL;
 p=phys_to_virt(start);m=(void *)(p+size-4096);memset(m,0,sizeof(*m));
 ret=request_firmware_direct(&f,"weights.bin",NULL);if(ret)return ret;
 if(f->size!=KHO_MODEL_BYTES){release_firmware(f);return -EINVAL;}
 memcpy(p,f->data,f->size);m->weights_bytes=f->size;release_firmware(f);
 m->weights_fnv=fnv(p,m->weights_bytes);
 ret=request_firmware_direct(&f,"qwen.cubin",NULL);if(ret)return ret;
 if(f->size>size-4096-off){release_firmware(f);return -ENOSPC;}
 memcpy(p+off,f->data,f->size);m->cubin_offset=off;m->cubin_bytes=f->size;release_firmware(f);
 m->cubin_fnv=fnv(p+off,m->cubin_bytes);
 m->old_client=old_client;m->old_device=old_device;m->old_subdevice=old_subdevice;m->mode=mode;
 m->producer_tsc=rdtsc_ordered();memcpy(m->magic,"Q3KHO001",8);
 pr_info("KEXEC_PAYLOAD_READY phys=%pa bytes=%pa weights_fnv=%08x cubin_fnv=%08x old_root=%x mode=%u\n",&start,&size,m->weights_fnv,m->cubin_fnv,old_client,mode);
 return 0;
}
module_init(load);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("KHO weight and cubin producer; guest only");
