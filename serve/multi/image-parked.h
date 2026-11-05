/* SPDX-License-Identifier: MIT
 * Image retention diagnostic. All GPU work comes from the existing restore
 * and production captured programs. CPU copies are independent Image payloads;
 * two fixed execution address spaces are reused when activating them. */
#include <linux/delay.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/vmstat.h>
#include <linux/vmalloc.h>
#include <linux/sched/signal.h>
#include <linux/netdevice.h>
#include <linux/rtnetlink.h>
#include <net/net_namespace.h>
#include "ctrl/ctrl2080/ctrl2080fb.h"

struct multi_retained_image {
 struct multi_retained_image *next;
 void *payload;
 NvU64 bytes;
 unsigned family;
};
static struct multi_retained_image *multi_retained;
static NvU64 multi_retained_bytes,multi_retained_pages,multi_retained_meta;
static unsigned multi_retained_count;

static void multi_image_profile(struct l1_context *c,unsigned phase)
{
 static NV2080_CTRL_FB_GET_INFO_V2_PARAMS q;
 unsigned users=0,tasks=0;struct task_struct *p,*t;
 NvU64 heap=0,free=0;NV_STATUS hs,fs;
 memset(&q,0,sizeof(q));q.fbInfoListSize=1;
 q.fbInfoList[0].index=NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE;
 hs=modelos_rm_control(c->stack,c->client,c->sub,NV2080_CTRL_CMD_FB_GET_INFO_V2,&q,sizeof(q));
 if(hs==NV_OK)heap=(NvU64)q.fbInfoList[0].data<<10;
 q.fbInfoList[0].index=NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE;
 fs=modelos_rm_control(c->stack,c->client,c->sub,NV2080_CTRL_CMD_FB_GET_INFO_V2,&q,sizeof(q));
 if(fs==NV_OK)free=(NvU64)q.fbInfoList[0].data<<10;
 rcu_read_lock();for_each_process_thread(p,t){tasks++;if(t->mm)users++;}rcu_read_unlock();
 pr_info("MULTI_IMAGE_PARK_BEGIN phase=%u models=%u payload_bytes=%llu payload_pages_bytes=%llu object_bytes=%llu ram_total=%llu ram_free=%llu ram_available=%llu fb_heap=%llu fb_free=%llu fb_heap_status=%x fb_free_status=%x tasks=%u users=%u execution_slots=2 per_image_gpu_contexts=0\n",phase,multi_retained_count,multi_retained_bytes,multi_retained_pages,multi_retained_meta,(u64)totalram_pages()<<PAGE_SHIFT,(u64)global_zone_page_state(NR_FREE_PAGES)<<PAGE_SHIFT,(u64)si_mem_available()<<PAGE_SHIFT,heap,free,hs,fs,tasks,users);
 /* Host samples the middle five seconds. This is an idle observation, not
  * suspension of a lock owner or a stopped CUDA process. */
 msleep(6500);
 pr_info("MULTI_IMAGE_PARK_END phase=%u models=%u\n",phase,multi_retained_count);
}

static NV_STATUS multi_activate_image(struct l1_context *a,struct l1_context *b,struct multi_retained_image *image)
{
 NV_STATUS status;
 if(image->family==0){
  status=m0_state_copy_snapshot(image->payload,true);
  if(status==NV_OK)status=multi_first_0(a,image->payload);
 }else{
  status=m1_state_copy_snapshot(image->payload,true);
  if(status==NV_OK)status=multi_first_1(b,image->payload);
 }
 return status;
}

static NV_STATUS multi_restore(struct l1_context *a)
{
 struct net_device *net=dev_get_by_name(&init_net,"eth0");
 if(!net){pr_err("MULTI_IMAGE_NET device_missing=1\n");return NV_ERR_NOT_READY;}
 rtnl_lock();int net_error=dev_open(net,NULL);rtnl_unlock();dev_put(net);
 if(net_error){pr_err("MULTI_IMAGE_NET error=%d\n",net_error);return NV_ERR_NOT_READY;}
 NV_STATUS status=m0_state_image_restore(a);if(status!=NV_OK)return status;
 struct l1_context b={.stack=a->stack,.client=a->client,.device=a->device,.sub=a->sub};
 status=l1_replay(&b,NULL);if(status!=NV_OK)return status;
 if(a->virt==b.virt)return NV_ERR_INVALID_STATE;
 status=m1_state_image_restore(&b);if(status!=NV_OK)return status;
 void *sources[]={memremap(MULTI_QWEN_PHYS,m0_STATE_IMAGE_BYTES,MEMREMAP_WB),memremap(MULTI_SMOL_PHYS,m1_STATE_IMAGE_BYTES,MEMREMAP_WB)};
 if(!sources[0]||!sources[1])return NV_ERR_NO_MEMORY;
 status=multi_first_0(a,sources[0]);if(status!=NV_OK)return status;
 status=multi_first_1(&b,sources[1]);if(status!=NV_OK)return status;
 multi_image_profile(a,0);
 unsigned failed_family=0;const char *reason="ram_allocation";
 while(true){
  unsigned family=multi_retained_count%2;
  NvU64 bytes=family?m1_STATE_IMAGE_BYTES:m0_STATE_IMAGE_BYTES;
  struct multi_retained_image *image=kzalloc(sizeof(*image),GFP_KERNEL|__GFP_NORETRY|__GFP_NOWARN);
  if(!image){failed_family=family;break;}
  image->payload=__vmalloc(bytes,GFP_KERNEL|__GFP_NORETRY|__GFP_NOWARN);
  if(!image->payload){kfree(image);failed_family=family;break;}
  image->family=family;image->bytes=bytes;
  /* Distinct physical payloads, no aliases or weight deduplication. */
  memcpy(image->payload,sources[family],bytes);
  status=multi_activate_image(a,&b,image);
  if(status!=NV_OK){
   vfree(image->payload);kfree(image);failed_family=family;reason="activation";break;
  }
  image->next=multi_retained;multi_retained=image;
  multi_retained_count++;multi_retained_bytes+=bytes;
  multi_retained_pages+=PAGE_ALIGN(bytes);multi_retained_meta+=ksize(image);
  pr_info("MULTI_IMAGE_ADMIT models=%u family=%u bytes=%llu exact=1\n",multi_retained_count,family,bytes);
  if(multi_retained_count<=2)multi_image_profile(a,multi_retained_count);
 }
 pr_info("MULTI_IMAGE_LIMIT models=%u failed_family=%u reason=%s status=%x\n",multi_retained_count,failed_family,reason,status);
 unsigned checked=0;
 for(struct multi_retained_image *image=multi_retained;image;image=image->next){
  status=multi_activate_image(a,&b,image);
  if(status!=NV_OK){pr_err("MULTI_IMAGE_CAPACITY_GATE checked=%u family=%u status=%x\n",checked,image->family,status);return status;}
  checked++;
 }
 multi_image_profile(a,3);
 pr_info("MULTI_IMAGE_PARK_PASS models=%u checked_at_capacity=%u payload_bytes=%llu reason=%s source_payload_bytes=%llu native_captured_prefix=1 text_http=0 same_kernel_control_pending=1\n",multi_retained_count,checked,multi_retained_bytes,reason,(NvU64)m0_STATE_IMAGE_BYTES+(NvU64)m1_STATE_IMAGE_BYTES);
 while(multi_retained){struct multi_retained_image *next=multi_retained->next;vfree(multi_retained->payload);kfree(multi_retained);multi_retained=next;}
 memunmap(sources[0]);memunmap(sources[1]);return NV_OK;
}
