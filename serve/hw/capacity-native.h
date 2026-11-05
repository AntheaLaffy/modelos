/* SPDX-License-Identifier: GPL-2.0-only
 * Measurement-only early return before any replay/model allocation. */
#include <linux/mm.h>
#include <linux/vmstat.h>
#include <linux/sched/signal.h>
#include <linux/slab.h>
#include "ctrl/ctrl2080/ctrl2080fb.h"
static void hw_capacity_native(nvidia_stack_t*stack,NvHandle client,NvHandle sub)
{
 unsigned users=0,tasks=0;struct task_struct*p,*t;
 rcu_read_lock();for_each_process_thread(p,t){tasks++;if(t->mm)users++;}rcu_read_unlock();
 pr_info("HW_CAPACITY_RAM total=%llu free=%llu available=%llu reserve=%llu page_struct=%zu tasks=%u users=%u no_model_alloc=1\n",
  (u64)totalram_pages()<<PAGE_SHIFT,(u64)global_zone_page_state(NR_FREE_PAGES)<<PAGE_SHIFT,
  (u64)si_mem_available()<<PAGE_SHIFT,(u64)totalreserve_pages<<PAGE_SHIFT,sizeof(struct page),tasks,users);
 pr_info("HW_CAPACITY_RUNTIME slab_unreclaim=%llu slab_reclaim=%llu pagetables=%llu file_pages=%llu kernel_stack_kb=%lu\n",
  (u64)global_node_page_state_pages(NR_SLAB_UNRECLAIMABLE_B)<<PAGE_SHIFT,
  (u64)global_node_page_state_pages(NR_SLAB_RECLAIMABLE_B)<<PAGE_SHIFT,
  (u64)global_node_page_state(NR_PAGETABLE)<<PAGE_SHIFT,
  (u64)global_node_page_state(NR_FILE_PAGES)<<PAGE_SHIFT,
  global_node_page_state(NR_KERNEL_STACK_KB));
 {unsigned indices[]={7,8,9,22,68};
  NV2080_CTRL_FB_GET_INFO_V2_PARAMS*q=kzalloc(sizeof(*q),GFP_KERNEL);
  if(q){for(unsigned i=0;i<ARRAY_SIZE(indices);i++){
    q->fbInfoListSize=1;q->fbInfoList[0].index=indices[i];q->fbInfoList[0].data=0;
    NV_STATUS s=modelos_rm_control(stack,client,sub,NV2080_CTRL_CMD_FB_GET_INFO_V2,q,sizeof(*q));
    pr_info("HW_CAPACITY_FB index=%u status=%x kb=%u\n",indices[i],s,q->fbInfoList[0].data);
   }kfree(q);}
 }
 {NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_PARAMS*q=kzalloc(sizeof(*q),GFP_KERNEL);
  if(q){NV_STATUS s=modelos_rm_control(stack,client,sub,NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO,q,sizeof(*q));
   pr_info("HW_CAPACITY_REGIONS status=%x count=%u\n",s,q->numFBRegions);
   if(!s)for(unsigned i=0;i<min_t(unsigned,q->numFBRegions,16);i++){
    NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO*r=&q->fbRegion[i];
    pr_info("HW_CAPACITY_REGION tag=%u base=%llu limit=%llu reserved=%llu\n",r->regionTag,r->base,r->limit,r->reserved);
   }kfree(q);}
 }
 {NV2080_CTRL_CMD_FB_STATS_GET_PARAMS*q=kzalloc(sizeof(*q),GFP_KERNEL);
  if(q){NV_STATUS s=modelos_rm_control(stack,client,sub,NV2080_CTRL_CMD_FB_STATS_GET,q,sizeof(*q));
   pr_info("HW_CAPACITY_FB_STATS status=%x total=%llu os=%llu gsp_carveout=%llu misc_reserved=%llu\n",s,q->total,q->os,q->gspCarveout,q->miscReserved);
   if(!s){NV2080_CTRL_CMD_RM_FB_STATS_ENTRY*entries[]={&q->cpuFbInfo,&q->gspFbInfo};
    for(unsigned j=0;j<2;j++){
     NV2080_CTRL_CMD_RM_FB_STATS_ENTRY*e=entries[j];
     pr_info("HW_CAPACITY_FB_HEAP side=%u reserved=%llu heap=%llu heap_free=%llu\n",j,e->reserved,e->reservedHeap,e->reservedHeapFree);
     for(unsigned i=0;i<NV2080_CTRL_CMD_FB_STATS_MAX_OWNER;i++){NV2080_CTRL_CMD_FB_STATS_OWNER_INFO*o=&e->fbBlockInfo[i];
      if(o->allocSize||o->rsvdSize)pr_info("HW_CAPACITY_FB_OWNER side=%u index=%u allocated=%llu reserved=%llu blocks=%u\n",j,i,o->allocSize,o->rsvdSize,o->numBlocks);
     }
    }
   }kfree(q);
  }
 }
 show_mem();
 pr_info("HW_CAPACITY_READY no_model_allocation=1 no_userspace=1 no_inference=1\n");
}
