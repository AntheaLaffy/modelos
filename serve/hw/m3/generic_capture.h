/* SPDX-License-Identifier: MIT */
/* Producer-only handoff metadata. Never infer free VRAM from BAR aliases. */
#include <linux/vmalloc.h>
#include <linux/modelos_m3.h>
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "producer-arena.h"
static NV_STATUS m3_generic_allocate(void *context, NvHandle parent, NvHandle *out,
                                    unsigned cls, void *params, unsigned bytes)
{
 return l1_alloc(context, parent, out, cls, params, bytes);
}
static NV_STATUS m3_generic_capacity(void *context,u64 *base,u64 *bytes,u64 *total)
{
 struct l1_context *c=context;
 NV2080_CTRL_FB_GET_INFO_V2_PARAMS info={.fbInfoListSize=3};
 info.fbInfoList[0].index=NV2080_CTRL_FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB;
 info.fbInfoList[1].index=NV2080_CTRL_FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB;
 info.fbInfoList[2].index=NV2080_CTRL_FB_INFO_INDEX_TOTAL_RAM_SIZE;
 NV_STATUS status=modelos_rm_control(c->stack,c->client,c->sub,
  NV2080_CTRL_CMD_FB_GET_INFO_V2,&info,sizeof(info));
 if(status!=NV_OK)return status;
 *base=(u64)info.fbInfoList[0].data<<10;
 *bytes=(u64)info.fbInfoList[1].data<<10;
 *total=(u64)info.fbInfoList[2].data<<10;
 return NV_OK;
}
static u64 m3_generic_physical(void *p)
{
 return is_vmalloc_addr(p)?((u64)vmalloc_to_pfn(p)<<PAGE_SHIFT)|offset_in_page(p):virt_to_phys(p);
}
static NV_STATUS m3_generic_capture(struct l1_context *c)
{
 NvHandle channel=0;
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)
  if(state_resources[i].cls==0xcec0){channel=state_resources[i].parent;break;}
 const struct m3_owner_allocator allocator={c->client,c->device,c->resources[L1_VA].value,
                                           channel,c,m3_generic_allocate,m3_generic_capacity};
 NV_STATUS owner_status=m3_reserve_owner_arena(&allocator);
 if(owner_status!=NV_OK)return owner_status;
 /* CPU aliases can span noncontiguous device or SYS pages. Record runs rather
  * than assuming a large ioremap means contiguous physical backing. */
 for(unsigned i=0;i<ARRAY_SIZE(state_memory);i++){
  u64 start=0,physical=0,bytes=0;
  for(u64 off=0;off<state_memory[i].bytes;off+=PAGE_SIZE){
   u64 pa=m3_generic_physical((char *)state_memory[i].cpu+off);
   u64 n=min_t(u64,PAGE_SIZE,state_memory[i].bytes-off);
   if(bytes&&physical+bytes!=pa){u64 run[4]={i,start,bytes,state_allocations[i].cls};l2_record(39,physical,run,sizeof(run));bytes=0;}
   if(!bytes){start=off;physical=pa;}bytes+=n;
  }
  if(bytes){u64 run[4]={i,start,bytes,state_allocations[i].cls};l2_record(39,physical,run,sizeof(run));}
 }
 {
  u64 context[4]={m3_generic_physical(c->doorbell),c->token,ARRAY_SIZE(state_memory),ARRAY_SIZE(state_resources)};
  l2_record(40,0,context,sizeof(context));
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++){
  u64 resource[3]={state_resources[i].old_handle,state_handles[i],state_tokens[i]};
  l2_record(40,i+1,resource,sizeof(resource));
 }
 /* Owner VA/physical reservation can allocate more RM page-table inputs.
  * Snapshot only after that allocation and all alias metadata are complete. */
 modelos_m3_snapshot_inputs();
 l2_record(11,0,"ready-to-submit",15);
 l2_counts_dump();
 pr_info("M3_GENERIC_LAYOUT allocations=%zu resources=%zu rm_linked=1 no_token_gate=1\n",ARRAY_SIZE(state_memory),ARRAY_SIZE(state_resources));
 return NV_OK;
}
