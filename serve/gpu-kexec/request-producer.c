// SPDX-License-Identifier: GPL-2.0
/* Guest-only publication adapter; model/image preparation is a separate lifetime. */
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/memblock.h>
#include <linux/kexec_handover.h>
#include <linux/firmware.h>
#include "request.h"
static bool corrupt;
module_param(corrupt,bool,0400);
static int __init publish(void)
{
 phys_addr_t start,bytes;const struct firmware *f;int ret;
 const struct modelos_kho_request *r;u8 *p;
 if(!kho_is_enabled()||!reserve_mem_find_by_name(MODELOS_REQUEST_NAME,&start,&bytes))return -ENODEV;
 ret=request_firmware_direct(&f,"request.state",NULL);if(ret)return ret;
 if(f->size<MODELOS_REQUEST_HEADER||f->size>bytes){ret=-EINVAL;goto out;}
 r=(const void *)f->data;
 if(memcmp(r->magic,MODELOS_REQUEST_MAGIC,8)||r->header_bytes!=MODELOS_REQUEST_HEADER||r->arena_bytes!=f->size-MODELOS_REQUEST_HEADER||r->header_fnv!=modelos_request_header_fnv(f->data)||r->state_fnv!=modelos_request_fnv(f->data+MODELOS_REQUEST_HEADER,r->arena_bytes)){ret=-EINVAL;goto out;}
 p=phys_to_virt(start);memset(p,0,8);memcpy(p+8,f->data+8,f->size-8);wmb();memcpy(p,f->data,8);
 if(corrupt)p[MODELOS_REQUEST_HEADER]^=1;
 pr_info("KEXEC_REQUEST_PUBLISHED phys=%pa bytes=%zu emitted=%u position=%u state_fnv=%08x corrupt=%u\n",&start,f->size,r->emitted,r->position,r->state_fnv,corrupt);
 ret=0;
out:release_firmware(f);return ret;
}
module_init(publish);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Publish a quiescent GPU request checkpoint into named KHO RAM");
