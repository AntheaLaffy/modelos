/* SPDX-License-Identifier: MIT
 * Private audit adapter only; production RM bridges and policies stay intact.
 */
#include <linux/ktime.h>
#include <linux/slab.h>
extern NV_STATUS modelos_rm_map_dma(nvidia_stack_t*,NVOS46_PARAMETERS*);
extern void Nv04UnmapMemoryDmaKernel(NVOS47_PARAMETERS*);
/* Identical alternate-stack ABI to modelos-rm.c. This calls the already-built
 * NVIDIA kernel entry point, not an added/modified driver implementation. */
static noinline NV_STATUS hw_native_unmap(nvidia_stack_t*stack,NVOS47_PARAMETERS*p)
{
 void*saved;
 asm volatile("movq %%rbp,%0\n\tmovq %1,%%rbp":"=&r"(saved):"r"(stack->top):"rbp","memory");
 Nv04UnmapMemoryDmaKernel(p);
 asm volatile("movq %0,%%rbp"::"r"(saved):"rbp","memory");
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
