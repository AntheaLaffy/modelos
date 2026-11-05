/* SPDX-License-Identifier: MIT
 * Private audit adapter only; production RM bridges and policies stay intact.
 */
#include <linux/ktime.h>
#include <linux/slab.h>
extern NV_STATUS modelos_rm_map_dma(nvidia_stack_t*,NVOS46_PARAMETERS*);
extern void Nv04UnmapMemoryDmaKernel(NVOS47_PARAMETERS*);
/* This build's existing bridges ignore sp: alternate stacks are disabled and
 * nv_kmem_cache_alloc_stack legitimately returns NULL. Match that compiled ABI.
 * The existing NVIDIA entry point establishes its own RM API/security context.
 * Refuse an enabled alternate-stack build instead of guessing its runtime ABI.
 */
static noinline NV_STATUS hw_native_unmap(nvidia_stack_t*stack,NVOS47_PARAMETERS*p)
{
 if(stack)return NV_ERR_NOT_SUPPORTED;
 Nv04UnmapMemoryDmaKernel(p);
 return p->status;
}
#define HW_ALLOC(parent,h,cls,p,size) modelos_rm_alloc(opaque,client,parent,h,cls,p,size)
#define HW_MAP(p) modelos_rm_map_dma(opaque,p)
#define HW_UNMAP(p) hw_native_unmap(opaque,p)
#define HW_CONTROL(h,cmd,p,size) modelos_rm_control(opaque,client,h,cmd,p,size)
#define HW_NOW() ktime_get_raw_ns()
#define HW_LOG(...) pr_info(__VA_ARGS__)
#define HW_ARRAY(n) kcalloc(n,sizeof(NvU64),GFP_KERNEL)
#define HW_FREE(p) kfree(p)
#include "remap-rm.h"
