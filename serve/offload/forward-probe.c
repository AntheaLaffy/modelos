/* SPDX-License-Identifier: MIT */
/* Same-image first full Flash Step. All model state is owned by a real RAM
 * Object and retired after its graph/CPU fences. Device execution backing is
 * shared scratch, retained for later native contexts until device shutdown. */
#include "instance.h"
#include "model.h"
#include "../core/core.h"
#include "../cpu-text/bridge.h"
void get_random_bytes(void *,size_t);
struct joint_object {struct mos_object_id id;u64 bytes,va,lease,map;u32 tier;void *cpu;};
static struct {struct joint_object local,valid,headers,samplers;bool ready;} joint_device;
struct joint_owner {
 struct mos_object_id id;
 struct mos_program_image programs;
 struct mos_program_resident program_banks[MOS_STRATA_PROGRAM_BANKS];
 struct mos_program_mapping program_maps[MOS_STRATA_PROGRAM_MAPS];
 struct mos_data_image controls;
 struct mos_program_resident control_banks[MOS_STRATA_CONTROL_BANKS];
 struct mos_program_mapping control_maps[MOS_STRATA_CONTROL_MAPS];
 struct mos_strata_instance instance;
 struct mos_data_image *load_data;const void *load_raw;u64 load_raw_bytes,load_ticket;
 u32 load_phase,reset_phase,close_phase;int load_error,reset_error,close_error;u64 reset_ticket,close_ticket;
 struct mos_strata_residency residency[ARRAY_SIZE(strata_image_initial)];
 int selected[ARRAY_SIZE(strata_image_initial)];
 /* Metadata describes the actual bank; physical tier budgets choose how
  * many typed views are resident. They do not allocate one Object per key. */
 struct mos_expert_entry entries[ARRAY_SIZE(strata_image_initial)];struct mos_expert_layer layers[ARRAY_SIZE(strata_image_formats)];
 struct mos_data_view views[MOS_STRATA_LIVE_ROLES],plans[8],slots;
 struct joint_object arena,frame;
 /* One mapping contains the Model's typed Expert slots. Independent copies
  * outlive RAM-cache eviction; all mutations happen after the MODEL fence. */
 struct joint_object expert_pool,expert_stage,expert_ram;
 u32 expert_keys[ARRAY_SIZE(strata_image_initial)],expert_targets[ARRAY_SIZE(strata_image_initial)];
 u32 expert_layers[ARRAY_SIZE(strata_image_initial)],expert_profile[ARRAY_SIZE(strata_image_initial)];
 u64 expert_offsets[ARRAY_SIZE(strata_image_initial)];
 u32 gpu_layer_slots[ARRAY_SIZE(strata_image_formats)],warm_cursor,warm_layer,placement_key;
 struct mos_expert_input warm_input;
 u64 expert_stride,placement_cpu_ticket,placement_dma_ticket;
 u32 expert_slots,placement_phase,placement_entry,placement_slot;
 int placement_error;
 u64 arena_used,qb,channel_lease,window_lease;
 u32 trace_qmd[64],trace_count;
 u64 context_ticket,step_began,context_began;
 u32 step_phase,prefix_words,step_position,completed_layers,steps_done,last_output;int step_token;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 struct joint_object text_meta,text_linear,text_table;
 struct mos_text_model *text;const void *text_json;
 u32 text_phase;int text_result;
#endif
 struct mos_native_channel channel;
 struct mos_strata_graph_submission submissions[MOS_STRATA_GRAPH_PUBLICATIONS_MAX];
 struct mos_strata_graph_fence fences[MOS_STRATA_GRAPH_COUNTERS_MAX];
};
static int joint_wait_map(u64 ticket) {
 int rc;u64 end=role_now_ns()+5000000000ULL;
 do{rc=mos_role_gpu_poll(ticket);if(!rc){if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}}while(!rc);
 return rc==1?0:rc;
}
static int joint_object_new(struct joint_object *o,u32 tier,u64 bytes,u64 alignment) {
 int rc=tier?mos_role_vram_alloc(4,bytes,alignment,&o->id):mos_role_ram_alloc(4,bytes,alignment,&o->id);if(rc)return rc;
 u64 physical;rc=mos_role_object_location(o->id,&physical,&o->bytes,&o->tier);if(rc)return rc;
 if(o->tier!=tier||o->bytes<bytes)return -EINVAL;
 if(!tier){o->cpu=mos_owner_ram_address(o->id,o->bytes);if(!o->cpu)return -EINVAL;memset(o->cpu,0,o->bytes);}
 rc=mos_role_gpu_va_acquire(o->bytes,alignment,&o->lease,&o->va);if(rc)return rc;
 rc=mos_role_gpu_map(o->id,o->va,&o->map);return rc?rc:joint_wait_map(o->map);
}
static int joint_object_retire(struct joint_object *o) {
 if(o->map){int rc=mos_role_gpu_unmap(o->map);if(rc)return rc;rc=joint_wait_map(o->map);if(rc)return rc;o->map=0;}
 if(o->lease){int rc=mos_role_gpu_va_release(o->lease);if(rc)return rc;o->lease=0;}
 if(o->bytes){int rc=mos_role_object_free(o->id);if(rc)return rc;o->bytes=0;}
 return 0;
}
/* Activation posts one map at a time. The pool is bounded by the actual
 * admitted physical VRAM and this Image's complete bank, never its VA
 * cache span. A zero-slot pool simply has no placement work. */
static int expert_rank_compare(u32 x,u32 y,const void *opaque) {
 const struct mos_strata_tier_image *image=opaque;
 x--;y--;
 int sx=image->initial[x].slot,sy=image->initial[y].slot;
 u32 rx=sx<0?~0U:(u32)sx,ry=sy<0?~0U:(u32)sy;
 return rx==ry?(x>y)-(x<y):(rx>ry)-(rx<ry);
}
static int expert_pool_start(struct joint_owner *o) {
 const struct mos_strata_tier_image *image=o->instance.binding.image;
 u64 bank=0;u32 ranked=0;
 for(u32 n=0;n<image->layers;n++) {
  o->expert_stride=max_t(u64,o->expert_stride,o->layers[n].format->blob_bytes);
  bank+=ALIGN(o->layers[n].format->blob_bytes,4096)*(u64)image->experts;
 }
 o->expert_stride=ALIGN(o->expert_stride,4096);
 /* Preserve the captured bank's ranked profile as a placement starting point.
  * Unranked keys follow it; every count and blob size comes from this Image. */
 ranked=ARRAY_SIZE(o->residency);
 for(u32 key=0;key<ranked;key++)o->expert_profile[key]=key+1;
 int order=mos_role_sort_u32(o->expert_profile,ranked,expert_rank_compare,image);if(order)return order;
 u64 budget=min_t(u64,bank,(mos_role_memory_largest_vram_bytes(2ULL<<20)&~((2ULL<<20)-1)));
 struct joint_object *pool=&o->expert_pool;
 for(u32 n=0;n<ranked;n++) {
  if(!o->expert_profile[n])continue;
  u32 key=o->expert_profile[n]-1,layer=key/image->experts;
  u64 bytes=ALIGN(o->layers[layer].format->blob_bytes,4096);
  if(bytes>budget-pool->bytes)continue;
  u32 slot=o->expert_slots++;
  o->expert_targets[slot]=key;o->expert_layers[slot]=layer;o->expert_offsets[slot]=pool->bytes;
  pool->bytes+=bytes;o->gpu_layer_slots[layer]++;
 }
 if(!pool->bytes)return 0;
 pool->bytes=ALIGN(pool->bytes,2ULL<<20);
 int rc=mos_role_vram_alloc(2,pool->bytes,2ULL<<20,&pool->id);if(rc)return rc;pool->tier=1;
 rc=mos_role_gpu_va_acquire(pool->bytes,2ULL<<20,&pool->lease,&pool->va);if(rc)return rc;
 o->instance.binding.plan.cache_base=pool->va;
 return mos_role_gpu_map(pool->id,pool->va,&pool->map);
}
/* Immutable upload/download descriptors never rewrite fetched commands. */
static u64 expert_copy_stride(void) {return ALIGN(17*sizeof(u32),sizeof(u64));}

static int expert_stage_start(struct joint_owner *o) {
 struct joint_object *stage=&o->expert_stage;
 stage->bytes=2*o->expert_stride+ALIGN((u64)o->expert_slots*2*expert_copy_stride(),4096);
 int rc=mos_role_ram_alloc(2,stage->bytes,4096,&stage->id);if(rc)return rc;
 stage->cpu=mos_owner_ram_address(stage->id,stage->bytes);
 if(!stage->cpu)return -EINVAL;
 rc=mos_role_gpu_va_acquire(stage->bytes,4096,&stage->lease,&stage->va);if(rc)return rc;
 for(u32 slot=0;slot<o->expert_slots;slot++)for(u32 direction=0;direction<2;direction++) {
  u64 gpu=o->expert_pool.va+o->expert_offsets[slot];
  u64 bytes=ALIGN(o->layers[o->expert_layers[slot]].format->blob_bytes,4096);
  struct mos_native_dma copy={direction?gpu:stage->va,direction?stage->va+o->expert_stride:gpu,
   o->frame.va+o->frame.bytes-4096+256,bytes,direction+1};
  u32 *commands=(void *)((u8 *)stage->cpu+2*o->expert_stride+((u64)slot*2+direction)*expert_copy_stride());
  rc=mos_native_dma_pushbuffer(&copy,commands);if(rc)return rc;
 }
 return mos_role_gpu_map(stage->id,stage->va,&stage->map);
}
static int expert_ram_start(struct joint_owner *o) {
 u64 headroom[2];int rc=mos_request_memory_headroom(headroom);if(rc)return rc;
#if defined(MOS_MODEL_DESCRIPTION)
 headroom[0]+=offload_image_description.context*sizeof(u32);
#endif
 u64 free=mos_role_memory_largest_ram_bytes(64),budget=free>headroom[0]?free-headroom[0]:0;
 const struct mos_strata_tier_image *image=o->instance.binding.image;
 bool progress;
 do {
  progress=false;
  for(u32 l=0;l<image->layers;l++) {
   u64 bytes=o->layers[l].format->blob_bytes;
   if(o->layers[l].ram_slots+o->gpu_layer_slots[l]<image->experts&&bytes<=budget) {
    o->layers[l].ram_slots++;o->expert_ram.bytes+=bytes;budget-=bytes;progress=true;
   }
  }
 }while(progress);
 if(!o->expert_ram.bytes)return mos_expert_set_backing(&o->instance.experts,(struct mos_object_id){0},NULL,0);
 rc=mos_role_ram_alloc(2,o->expert_ram.bytes,64,&o->expert_ram.id);if(rc)return rc;
 o->expert_ram.cpu=mos_owner_ram_address(o->expert_ram.id,o->expert_ram.bytes);if(!o->expert_ram.cpu)return -EINVAL;
 return mos_expert_set_backing(&o->instance.experts,o->expert_ram.id,o->expert_ram.cpu,o->expert_ram.bytes);
}
static u64 expert_copy_push(struct joint_owner *o,u32 slot,u32 direction) {
 return o->expert_stage.va+2*o->expert_stride+((u64)slot*2+direction)*expert_copy_stride();
}
static void expert_publish(struct joint_owner *o,u32 slot,u32 key) {
 struct mos_strata_residency *r=o->residency+key;
 r->flags=MOS_STRATA_GPU;r->slot=slot;r->gpu_va=o->expert_pool.va+o->expert_offsets[slot];
 r->gpu_offset=o->expert_offsets[slot];r->gpu_allocation=o->expert_pool.id.slot;o->expert_keys[slot]=key+1;
}
static int expert_placement_cpu(void *opaque,mos_u32 child) {
 struct joint_owner *o=opaque;if(child)return -EINVAL;
 if(o->placement_phase==8) {
  struct mos_expert_entry *entry=o->entries+o->placement_entry;
  u32 old=o->expert_keys[o->placement_slot]-1;
  memcpy(entry->ram,(u8 *)o->expert_stage.cpu+o->expert_stride,entry->bytes);
  entry->expert=old%o->instance.binding.image->experts;entry->age=0;entry->selected=0;
  return o->placement_error=0;
 }
 if(o->placement_phase==1) {
  const struct mos_expert_entry *entry=o->entries+o->placement_entry;
  memcpy(o->expert_stage.cpu,entry->ram,entry->bytes);
  memset((u8 *)o->expert_stage.cpu+entry->bytes,0,o->expert_stride-entry->bytes);
  return o->placement_error=0;
 }
 return o->placement_error=mos_strata_tier_slots(&o->instance.tier,
  o->instance.binding.io.gpu_slots,o->instance.binding.io.slot_bytes);
}
/* CPU staging and real CE copies share the same owner ports as the graph.
 * The channel/frame, source Expert and both mappings remain owned on errors.
 * GPU residency is published only after every copy's observed release. */
static int expert_placement_poll(struct joint_owner *o) {
 int rc;u8 *release=(u8 *)o->frame.cpu+o->frame.bytes-4096;
 if(!o->expert_slots)return 1;
 switch(o->placement_phase) {
 case 0: {
  u32 candidate=o->instance.experts.capacity,chosen=0;u64 gain=0;
  u32 cold_slots[ARRAY_SIZE(o->layers)];u64 cold_ages[ARRAY_SIZE(o->layers)];
  for(u32 l=0;l<ARRAY_SIZE(o->layers);l++){cold_slots[l]=o->expert_slots;cold_ages[l]=~0ULL;}
  for(u32 k=0;k<o->expert_slots;k++) {
   u32 l=o->expert_layers[k],old=o->expert_keys[k];u64 age=old?o->residency[old-1].last_used:0;
   if(cold_slots[l]==o->expert_slots||age<cold_ages[l]){cold_slots[l]=k;cold_ages[l]=age;}
  }
  for(u32 n=0;n<o->instance.experts.capacity;n++) {
   const struct mos_expert_entry *entry=o->entries+n;if(entry->state!=MOS_EXPERT_ENTRY_READY)continue;
   u32 key=entry->layer*o->instance.binding.image->experts+entry->expert;
   const struct mos_strata_residency *r=o->residency+key;if(r->flags&MOS_STRATA_GPU)continue;
   u32 slot=cold_slots[entry->layer];u64 cold=cold_ages[entry->layer];
   if(slot<o->expert_slots&&r->last_used>cold&&r->last_used-cold>gain) {
    gain=r->last_used-cold;candidate=n;chosen=slot;o->placement_key=key;
   }
  }
  if(candidate==o->instance.experts.capacity){o->placement_phase=5;return 0;}
  o->placement_entry=candidate;o->placement_slot=chosen;o->placement_phase=1;return 0;
 }
 case 1:case 5:case 8:
  o->placement_error=0;o->placement_cpu_ticket=0;
  rc=mos_offload_coordinator_post(expert_placement_cpu,o,&o->placement_cpu_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_cpu_ticket)return 0;
  if(rc)return rc;o->placement_phase++;return 0;
 case 2:case 6:case 9:
  rc=mos_offload_coordinator_poll(o->placement_cpu_ticket);if(!rc)return 0;
  if(rc!=1)return rc;if(o->placement_error)return o->placement_error;
  o->placement_cpu_ticket=0;
  if(o->placement_phase==6){o->placement_phase=0;return 1;}
  if(o->placement_phase==9){o->placement_phase=10;return 0;}
  o->placement_phase=3;return 0;
 case 3:case 10: {
  u32 download=o->placement_phase==3&&o->expert_keys[o->placement_slot];
  u64 push=expert_copy_push(o,o->placement_slot,download);
  o->placement_dma_ticket=0;
  rc=mos_native_post(&o->channel,push,17,(u32 *)(release+256),download+1,&o->placement_dma_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_dma_ticket)return 0;
  if(rc)return rc;o->placement_phase=download?7:4;return 0;
 }
 case 7:
  rc=mos_native_poll(&o->channel,o->placement_dma_ticket);if(rc!=1)return rc;
  o->placement_dma_ticket=0;o->placement_phase=8;return 0;
 case 4: {
  rc=mos_native_poll(&o->channel,o->placement_dma_ticket);if(rc!=1)return rc;
  o->placement_dma_ticket=0;
  u32 slot=o->placement_slot,old=o->expert_keys[slot];
  if(old){struct mos_strata_residency *r=o->residency+old-1;r->flags=MOS_STRATA_RAM;r->slot=-1;r->gpu_va=0;}
  struct mos_expert_entry *entry=o->entries+o->placement_entry;
  if(!old){entry->state=MOS_EXPERT_ENTRY_EMPTY;entry->age=0;entry->selected=0;}
  expert_publish(o,slot,o->placement_key);o->placement_phase=0;return 0;
 }
 default:return -EINVAL;
 }
}
/* Unmap/MMU retirement is polled before releasing either object's backing. */
static int expert_pool_retire(struct joint_owner *o) {
 struct joint_object *objects[]={&o->expert_pool,&o->expert_stage,&o->expert_ram};
 for(u32 n=0;n<ARRAY_SIZE(objects);n++) {
  struct joint_object *object=objects[n];if(!object->bytes)continue;
  if(object->map) {
   if(!o->placement_phase){int rc=mos_role_gpu_unmap(object->map);
    if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;o->placement_phase=1;return 0;}
   int rc=mos_role_gpu_poll(object->map);if(rc!=1)return rc;
   object->map=0;o->placement_phase=0;return 0;
  }
  int rc=joint_object_retire(object);return rc?rc:0;
 }
 return 1;
}
static int joint_native_wait(struct joint_owner *o,u64 ticket,u64 timeout) {
 u64 end=role_now_ns()+timeout;int rc;
 do{rc=mos_native_poll(&o->channel,ticket);if(!rc){if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}}while(!rc);
 return rc==1?0:rc;
}
static int joint_program_start(struct joint_owner **out) {
 struct mos_object_id id;u64 bytes=ALIGN(sizeof(struct joint_owner),4096);
 int rc=mos_role_ram_alloc(4,bytes,4096,&id);if(rc)return rc;
 struct joint_owner *o=mos_owner_ram_address(id,bytes);if(!o)return -EINVAL;memset(o,0,sizeof(*o));o->id=id;*out=o;
 u32 slot;rc=role_image_source_find(7,&slot);if(rc)return rc;
 rc=mos_program_image_start(&o->programs,&strata_program_source,slot,o->program_banks,ARRAY_SIZE(o->program_banks),o->program_maps,ARRAY_SIZE(o->program_maps));if(rc)return rc;
 return 0;
}
static int joint_program_poll(struct joint_owner *o) {
 if(o->arena.cpu)return 1;
 int rc=mos_program_image_poll(&o->programs);if(rc!=1)return rc;
 rc=mos_role_ram_alloc(4,64ULL<<20,4096,&o->arena.id);if(rc)return rc;o->arena.bytes=64ULL<<20;
 o->arena.cpu=mos_owner_ram_address(o->arena.id,o->arena.bytes);return o->arena.cpu?1:-EINVAL;
}
static void *joint_allocate(void *opaque,mos_u64 bytes,mos_u64 alignment) {
 struct joint_owner *o=opaque;if(!alignment||(alignment&(alignment-1))||alignment>4096)return NULL;
 u64 at=ALIGN(o->arena_used,alignment);if(at>o->arena.bytes||bytes>o->arena.bytes-at)return NULL;
 o->arena_used=at+bytes;return (u8 *)o->arena.cpu+at;
}
static void joint_release(void *opaque,void *p) { /* Model arena retires after its CPU destructor fence. */ }
static mos_u64 joint_now(void *opaque){return role_now_ns();}
static void joint_fatal(void *opaque,const char *message){pr_err("ROLE_STRATA_JOINT_CPU_FATAL %s\n",message);role_panic("STRATA joint CPU ownership retained\n");}
static int joint_batch(void *owner,const struct mos_strata_dispatch_job *jobs,mos_u32 count){return -EINVAL;}
static int joint_tasks(void *owner,void *context,mos_u32 count,int (*fn)(void *,mos_u32)) {
 u32 available=2,workers=mos_strata_dispatch_phase_rows(context)>2048?available:1;
 if(mos_offload_workers(workers,role_next_boundary()))return -117;
 int rc=mos_offload_tasks(owner,context,count,fn);if(rc==-117)return rc;
 return mos_offload_workers(0,role_next_boundary())?-117:rc;
}
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
static int joint_text_entropy(unsigned char *p,size_t n) {get_random_bytes(p,n);return 0;}
static unsigned long long joint_text_clock(void) {return role_now_ns();}
static int joint_text_ram(struct joint_object *o,u64 bytes,u64 alignment) {
 int rc=mos_role_ram_alloc(4,bytes,alignment,&o->id);if(rc)return rc;
 o->bytes=bytes;o->cpu=mos_owner_ram_address(o->id,bytes);return o->cpu?0:-EINVAL;
}
static int joint_text_cpu(void *opaque,mos_u32 child) {
 struct joint_owner *o=opaque;int rc=0;if(child)return -EINVAL;
 if(o->text_phase==1) {
  struct mos_text_model_memory memory={.linear=o->text_linear.cpu,.table=o->text_table.cpu,
   .linear_bytes=o->text_linear.bytes,.table_bytes=o->text_table.bytes};
  mos_text_set_entropy(joint_text_entropy);mos_text_set_clock(joint_text_clock);
  rc=mos_text_model_init(o->text,o->text_meta.bytes,&memory,o->text_json,MOS_STRATA_TEXT_BYTES,1);
 } else if(o->text_phase==3)rc=mos_text_model_close(o->text);
 else rc=-EINVAL;
 o->text_result=rc;return rc;
}
/* The boot probe drives existing CPU Ops; the model text metadata and both
 * Wasm regions remain pinned through their actual coordinator completion. */
static int joint_text_allocate(struct joint_owner *o,const void *raw,u64 bytes) {
 if(MOS_STRATA_TEXT_OFFSET>bytes||MOS_STRATA_TEXT_BYTES>bytes-MOS_STRATA_TEXT_OFFSET)return -EINVAL;
 int rc=joint_text_ram(&o->text_meta,ALIGN(mos_text_model_bytes(),64),64);if(rc)return rc;
 memset(o->text_meta.cpu,0,o->text_meta.bytes);o->text=o->text_meta.cpu;
 rc=joint_text_ram(&o->text_linear,MOS_TEXT_LINEAR_BYTES,65536);if(rc)return rc;
 rc=joint_text_ram(&o->text_table,MOS_TEXT_TABLE_BYTES,64);if(rc)return rc;
 o->text_json=(const u8 *)raw+MOS_STRATA_TEXT_OFFSET;return 0;
}
static void joint_text_ready(struct joint_owner *o) {
 pr_info("ROLE_STRATA_TEXT_READY vocab=%u source_bytes=%llu model_owned_ram=%llu cpu_op=1 model2_http=0\n",
  offload_image_description.vocab,(u64)MOS_STRATA_TEXT_BYTES,o->text_meta.bytes+o->text_linear.bytes+o->text_table.bytes);
}
#endif
static int joint_device_initialize(struct joint_owner *o) {
 if(joint_device.ready)return 0;int rc;
 rc=joint_object_new(&joint_device.local,1,strata_graph_context.local_bytes,2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.valid,1,ALIGN(strata_graph_context.valid_bytes,2ULL<<20),2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.headers,0,strata_graph_context.pool_bytes,2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.samplers,0,strata_graph_context.pool_bytes,2ULL<<20);if(rc)return rc;
 struct joint_object zero={0};rc=joint_object_new(&zero,0,4ULL<<20,2ULL<<20);if(rc)return rc;
 /* Keep the already fetched CE pushbuffer away from the later CPU-written
  * model/context commands. A completed CE release does not invalidate GPU
  * command/L2 fetch state for an overlapping RAM address. No extra object. */
 u32 *commands=(void *)((u8 *)o->frame.cpu+o->qb+49152);u32 words=0,value=0;u64 signal=o->frame.va+o->frame.bytes-4096;
 struct joint_object *objects[]={&joint_device.local,&joint_device.valid};
 for(unsigned k=0;k<2;k++)for(u64 at=0;at<objects[k]->bytes;) {
  u32 n=min_t(u64,zero.bytes,objects[k]->bytes-at);if(words+17>16384/4)return -ENOSPC;
  struct mos_native_dma copy={zero.va,objects[k]->va+at,signal,n,++value};
  rc=mos_native_dma_pushbuffer(&copy,commands+words);if(rc)return rc;words+=17;at+=n;
 }
 u64 ticket;rc=mos_native_post(&o->channel,o->frame.va+o->qb+49152,words,(u32 *)((u8 *)o->frame.cpu+o->frame.bytes-4096),value,&ticket);if(rc)return rc;
 rc=joint_native_wait(o,ticket,10000000000ULL);if(rc)return rc;
 rc=joint_object_retire(&zero);if(rc)return rc;joint_device.ready=true;
 pr_info("ROLE_STRATA_JOINT_DEVICE local_bytes=%llu valid_bytes=%llu texture_bytes=%llu zero_copy_ops=%u fenced=1 device_owned=1\n",
  joint_device.local.bytes,joint_device.valid.bytes,joint_device.headers.bytes+joint_device.samplers.bytes,value);
 return 0;
}
static u32 joint_context_prefix(struct joint_owner *o,u32 *p) {
 u32 at=0;u64 checkpoint=o->frame.va+o->frame.bytes-4096+128;
#define JOINT_REG(m,v) do{p[at++]=0x20012000U|((m)/4);p[at++]=(u32)(v);}while(0)
 /* Disjoint16B SYS releases record context progress, never model readiness. */
#define JOINT_MARK(n) do{u64 dest=checkpoint+(n)*16;p[at++]=0x200426c0U;p[at++]=dest>>32;p[at++]=dest;p[at++]=(n)?0x4a430000U|(n):0x4a434f4eU;p[at++]=(n)?4:0;}while(0)
 JOINT_REG(0,0xcec0);JOINT_REG(0x288,strata_graph_context.qmd_version);JOINT_REG(0x310,strata_graph_context.spa_version);
 JOINT_REG(0x7ac,strata_graph_context.texture_version);JOINT_MARK(1);
 JOINT_REG(0x2a0,strata_graph_context.shared_window>>32);JOINT_REG(0x2a4,strata_graph_context.shared_window);
 JOINT_REG(0x7b0,strata_graph_context.local_window>>32);JOINT_REG(0x7b4,strata_graph_context.local_window);JOINT_MARK(2);
 JOINT_REG(0x790,joint_device.local.va>>32);JOINT_REG(0x794,joint_device.local.va);JOINT_MARK(3);
 JOINT_REG(0x2e4,strata_graph_context.local_size_hi);JOINT_REG(0x2e8,strata_graph_context.local_size_lo);JOINT_REG(0x2ec,strata_graph_context.local_count);JOINT_MARK(4);
 JOINT_REG(0x200,joint_device.valid.va>>32);JOINT_REG(0x204,joint_device.valid.va);JOINT_REG(0x208,strata_graph_context.valid_bytes);JOINT_MARK(5);
 JOINT_REG(0x1574,joint_device.headers.va>>32);JOINT_REG(0x1578,joint_device.headers.va);JOINT_REG(0x157c,strata_graph_context.header_limit);
 JOINT_REG(0x155c,joint_device.samplers.va>>32);JOINT_REG(0x1560,joint_device.samplers.va);JOINT_REG(0x1564,strata_graph_context.sampler_limit);JOINT_MARK(6);
 /* CWD reference counters belong to the adopted device context, not this
  * model. Native fixtures/Steps already used group63; a model binding
  * must not rewind another context's scheduler initialization.
  * Keep inherited scheduler accounting while rebinding model storage. */
 JOINT_MARK(7);
 /* NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT is bit12.
  * Bit2 is reserved, not the report semaphore FLUSH_DISABLE flag. The
  * retained source prefill also emits 0x1000 for this method. */
 JOINT_REG(0x1698,1U<<12);
 /* These QMD addresses now name freshly prepared model frames and program
  * backing, rather than the previous channel borrower's descriptors. Drop
  * SKED's old QMD cache and use the canonical native-launch WFI cache
  * invalidation for instruction/data/constants before publishing the graph.
  * Neither operation rewinds device-owned CWD reference counters. */
 JOINT_REG(0x298,0);
 /* A transplanted graph has no source-channel SKED residency. Prime the
  * actual PCAS roots from our prepared work, using PREFETCH only (8).
  * Work retains its DECREMENT_DEPENDENCE(7) commands and all dependencies;
  * prefetch neither executes a model node nor consumes a dependence. */
 const u32 *work=(const void *)((const u8 *)o->frame.cpu+o->qb+4096);
 u32 words=o->submissions[0].words,roots=0;
 for(u32 cursor=0;cursor<words;){
  u32 h=work[cursor],op=h>>29,sub=(h>>13)&7,method=(h&0x1fff)*4,n=(h>>16)&0x1fff;
  if(!h){cursor++;continue;}
  if(op==4){
   if(sub==1&&method==0x2b4){JOINT_REG(0x2b4,n);JOINT_REG(0x2c0,8);roots++;}
   cursor++;continue;
  }
  for(u32 k=0;k<n;k++){
   u32 m=method+4*(op==1?k:op==5?(k?1:0):0);
   if(sub==1&&m==0x2b4){JOINT_REG(0x2b4,work[cursor+1+k]);JOINT_REG(0x2c0,8);roots++;}
  }
  cursor+=n+1;
 }
 pr_info("ROLE_STRATA_JOINT_GRAPH_BIND prefetch_roots=%u action=8 model_nodes_executed=0 dependencies_preserved=1\n",roots);
 JOINT_REG(0x21c,0x1011);JOINT_MARK(0);
#undef JOINT_MARK
#undef JOINT_REG
 return at;
}
/* Observe the first dependent chain in the actual graph, without changing
 * any arithmetic, dependency, existing release, or acceptance condition. */
static void joint_trace_prepare(struct joint_owner *o) {
 o->trace_count=0;
 memset((u8 *)o->frame.cpu+o->frame.bytes-4096+2048,0,sizeof(o->trace_qmd));
 u32 *work=(void *)((u8 *)o->frame.cpu+o->qb+4096);
 if(work[0]!=0x206220c6U)return;
 u64 root=(((u64)(work[1]&0x1ff)<<32)|work[2])<<8;
 u32 index=(root-o->frame.va)/512;
 while(o->trace_count<ARRAY_SIZE(o->trace_qmd)&&index<strata_graph_decode_source.qmd_count){
  u32 *q=(void *)((u8 *)o->frame.cpu+(u64)index*512);
  /* Release2 is otherwise disabled in this chain; leave existing MODEL
   * releases alone. One-word SYS reports occupy disjoint private words. */
  if(q[10]&1)break;
  u32 n=o->trace_count++;o->trace_qmd[n]=index;
  u64 report=o->frame.va+o->frame.bytes-4096+2048+n*4;
  q[10]=(q[10]&0xffff0000U)|11U;
  q[28]=report;q[29]=(q[29]&~0x1ffffffU)|(report>>32);q[30]=n+1;q[31]=0;
  if(root==o->frame.va+(u64)index*512)memcpy(work+3,q,384);
  u32 enabled=q[10]>>16;u64 next;
  if(enabled&1)next=(u64)q[12]<<8;
  else if(enabled&256)next=(u64)q[13]<<8;
  else break;
  index=(next-o->frame.va)/512;
 }
 pr_info("ROLE_STRATA_JOINT_TRACE_BIND nodes=%u one_word_sys_reports=1 diagnostic_only=1\n",o->trace_count);
}
/* Rebuild only after the prior MODEL, native tail and CPU window fences.
 * The GPU mutates dependency state in QMDs; a Request's next Step receives
 * fresh descriptors while its Tensor, KV, programs and PLE history stay owned. */
static int joint_frame_prepare(struct joint_owner *o) {
 const struct mos_strata_frame_source *source=&strata_graph_decode_source;
 u64 signal=o->frame.va+o->frame.bytes-4096;u8 *cpu=o->frame.cpu,*release=cpu+o->frame.bytes-4096;
 struct mos_strata_frame_target target={.qmds=cpu,.commands=cpu+o->qb+4096,.releases=release+64,.qmd_va=o->frame.va,.command_va=o->frame.va+o->qb+4096,.release_va=signal+64,
  .qmd_bytes=o->qb,.command_bytes=49152-4096,.release_bytes=256,.channel=&o->channel,.submissions=o->submissions,.capacity=ARRAY_SIZE(o->submissions)};
 if(ARRAY_SIZE(strata_graph_decode_counters)!=1)return -EINVAL;
 struct mos_strata_counter_binding counter=strata_graph_decode_counters[0];counter.target=signal+1024;
 int rc=mos_strata_frame_prepare_counters(source,&target,&counter,1);if(rc)return rc;
 joint_trace_prepare(o);
 o->fences[0]=strata_graph_decode_fences[0];o->fences[0].cpu=release+1024;
 return 0;
}
/* Owner-facing post/poll: no wait loop crosses a context/GPU/CPU Op.
 * A fresh descriptor set and SKED/cache bind precede every model Step,
 * including after another Instance has borrowed the device. */
static int joint_channel_get(struct joint_owner *o) {
 if(o->channel_lease)return 0;
 struct mos_native_aliases aliases;int rc=m3_native_channel_acquire(&aliases,&o->channel_lease);if(rc)return rc;
 struct mos_native_channel_aliases native_aliases;memcpy(&native_aliases,&aliases,sizeof(aliases));
 return mos_native_channel_init(&o->channel,&native_aliases);
}
static int joint_channel_put(struct joint_owner *o) {
 if(!o->channel_lease)return 0;
 int rc=m3_native_channel_release(o->channel_lease,mos_native_put(&o->channel));
 if(!rc)o->channel_lease=0;return rc;
}
static int joint_step_start(struct joint_owner *o,int token,u32 position) {
 if(o->step_phase||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 int rc=joint_channel_get(o);if(rc)return rc;
 rc=joint_frame_prepare(o);if(rc)return rc;
 u32 prefix[256];o->prefix_words=joint_context_prefix(o,prefix);
 if(o->prefix_words*sizeof(u32)>4096)return -E2BIG;
 memcpy((u8 *)o->frame.cpu+o->qb,prefix,o->prefix_words*sizeof(u32));
 memset((u8 *)o->frame.cpu+o->frame.bytes-4096+128,0,128);
 o->step_token=token;o->step_position=position;o->context_ticket=0;
 o->step_began=role_now_ns();o->instance.binding.io.output[0]=-1;o->step_phase=1;return 0;
}
static int joint_step_poll(struct joint_owner *o) {
 int rc;u8 *release=(u8 *)o->frame.cpu+o->frame.bytes-4096;
 switch(o->step_phase) {
 case 1:
  rc=mos_native_post(&o->channel,o->frame.va+o->qb,o->prefix_words,
   (u32 *)(release+128),0x4a434f4eU,&o->context_ticket);
  if((rc==-EAGAIN||rc==-EBUSY)&&!o->context_ticket)return 0;
  if(rc)return rc;
  o->context_began=role_now_ns();o->step_phase=2;
  pr_info("ROLE_STRATA_JOINT_CONTEXT_POST ticket=%llu words=%u separate_op=1 flush_enabled=1\n",o->context_ticket,o->prefix_words);
  return 0;
 case 2:
  rc=mos_native_poll(&o->channel,o->context_ticket);if(rc!=1)return rc;
  pr_info("ROLE_STRATA_JOINT_CONTEXT_PASS ticket=%llu elapsed_ns=%llu separate_op=1 before_model_publication=1\n",o->context_ticket,role_now_ns()-o->context_began);
  o->context_ticket=0;o->step_phase=3;return 0;
 case 3: {
  struct mos_strata_instance_step step={.submissions=o->submissions,.count=1,
   .fences=o->fences,.fence_count=1,.forward_fence=0};
  rc=mos_strata_instance_start(&o->instance,&step,&o->step_token,1,o->step_position);
  if(rc)return rc;o->step_phase=4;return 0;
 }
 case 4:
  rc=mos_strata_instance_poll(&o->instance);if(rc!=1)return rc;
  o->step_phase=6;return 0;
 case 6:
  rc=expert_placement_poll(o);if(rc!=1)return rc;o->step_phase=5;return 1;
 case 5:return 1;
 default:return -EINVAL;
 }
}
static int joint_step_retire(struct joint_owner *o) {
 if(o->step_phase!=5)return -EBUSY;
 int rc=mos_strata_instance_retire_step(&o->instance);if(rc)return rc;
 rc=joint_channel_put(o);if(rc)return rc;
 o->step_phase=0;return 0;
}
/* Activation is polled by the owner. Bulk control initialization, dispatch
 * construction and text parsing never wait inside a provider bind call. */
static int joint_bind_poll(struct joint_owner *o) {
 int rc=0;struct mos_data_image *data=o->load_data;
 if(o->load_error)return o->load_error;
#define JOINT_CHECK(expr) do{rc=(expr);if(rc)goto failed;}while(0)
 switch(o->load_phase) {
 case 1:
  JOINT_CHECK(mos_data_image_start(&o->controls,&strata_control_decode_source,o->load_raw,o->load_raw_bytes,
   MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,o->control_banks,ARRAY_SIZE(o->control_banks),o->control_maps,ARRAY_SIZE(o->control_maps)));
  o->load_phase=2;return 0;
 case 2:
  rc=mos_data_image_poll(&o->controls);if(!rc)return 0;if(rc!=1)goto failed;
  o->load_phase=3;return 0;
 case 3: {

 for(unsigned n=0;n<MOS_STRATA_LIVE_ROLES;n++)JOINT_CHECK(mos_data_image_view(data,strata_live_roles[n].va,strata_live_roles[n].bytes,&o->views[n]));
 for(unsigned n=0;n<8;n++)JOINT_CHECK(mos_data_image_view(data,strata_live_plan.arrays[n],strata_live_plan.sizes[n],&o->plans[n]));
 JOINT_CHECK(mos_data_image_view(data,strata_live_residency.va,strata_live_residency.bytes,&o->slots));
 const struct mos_strata_tier_image *image=mos_strata_initial_tier_image();
 for(unsigned l=0;l<ARRAY_SIZE(o->layers);l++) {
  o->layers[l].format=&image->formats[l];o->layers[l].experts=image->experts;
  for(unsigned k=0;k<3;k++){o->layers[l].tensors[k]=mos_source_object_find(offload_source,mos_offload_expert_source_keys[l][k]);if(!o->layers[l].tensors[k]){rc=-ENODATA;goto failed;}}
 }
 const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);if(!ple){rc=-ENODATA;goto failed;}
 const struct mos_strata_frame_source *source=&strata_graph_decode_source;
 o->qb=ALIGN((u64)source->qmd_count*512,4096);JOINT_CHECK(joint_object_new(&o->frame,0,o->qb+65536+4096,4096));
  o->load_phase=4;return 0;
 }
 case 4:
  rc=joint_channel_get(o);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)goto failed;
  JOINT_CHECK(joint_device_initialize(o));
  if(strata_graph_context.local_window>=strata_graph_context.shared_window){rc=-EINVAL;goto failed;}
  JOINT_CHECK(mos_role_gpu_va_acquire_at(strata_graph_context.local_window,strata_graph_context.shared_window-strata_graph_context.local_window+(1ULL<<32),&o->window_lease));
  /* CPU setup and tokenizer parsing do not own a GPU execution interval. */
  JOINT_CHECK(joint_channel_put(o));o->load_phase=5;return 0;
 case 5: {
  const struct mos_strata_tier_image *image=mos_strata_initial_tier_image();
  const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);
#define JV(n) (o->views[MOS_STRATA_ROLE_##n].cpu)
 struct mos_strata_instance_binding binding={.image=image,.residency=o->residency,.residency_bytes=sizeof(o->residency),.layers=o->layers,.entries=o->entries,.entry_count=ARRAY_SIZE(o->entries),.selected=o->selected,.selected_capacity=ARRAY_SIZE(o->selected),.scratch_slot=MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,.ple_source=ple,
  .io={.tokens=JV(TOK),.steps=JV(STEP),.positions=JV(POS),.commit=JV(COMMIT),.output=JV(OUT),.ids=JV(IDS),.gpu_slots=o->slots.cpu,
   .input=JV(X),.cpu_output=JV(YMISS),.ple=JV(PLE),.seq=JV(SEQ),.flag=JV(FLAG),.a=JV(FLAGA),.b=JV(FLAGB),.slot_bytes=o->slots.bytes,.ple_bytes=o->views[MOS_STRATA_ROLE_PLE].bytes,.max_tokens=MOS_STRATA_LIVE_MAX_T,.top_k=MOS_IMAGE_ROUTE_TOP_K},
  .plan={.counts=o->plans[0].cpu,.start=o->plans[1].cpu,.dst=o->plans[2].cpu,.tok=o->plans[3].cpu,.ptr=o->plans[4].cpu,.ptr2=o->plans[5].cpu,.start2=o->plans[6].cpu,.dst2=o->plans[7].cpu,
   .staging=strata_live_plan.staging,.cache_base=strata_live_plan.cache_base,.cache_blob=strata_live_plan.cache_blob,.staging_cap=strata_live_plan.staging_cap,.cap=strata_live_plan.cap,.pcie_mode=strata_live_plan.pcie_mode,.pcie_num=strata_live_plan.pcie_num},
  .ops={o,joint_allocate,joint_release,joint_now,joint_fatal,joint_batch,joint_tasks,2}};
#undef JV
 memcpy(binding.io.shape,strata_live_shape,sizeof(binding.io.shape));
 JOINT_CHECK(mos_offload_bind(binding.ops.workers));JOINT_CHECK(mos_strata_instance_open(&o->instance,&binding));
  o->load_phase=6;return 0;
 }
 case 6:
  rc=mos_strata_instance_poll(&o->instance);if(!rc)return 0;if(rc!=1)goto failed;
  o->load_phase=7;return 0;
 case 7:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  JOINT_CHECK(joint_text_allocate(o,o->load_raw,o->load_raw_bytes));o->text_phase=1;o->load_phase=8;return 0;
#else
  o->load_phase=11;return 0;
#endif
 case 8:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  o->load_ticket=0;rc=mos_offload_coordinator_post(joint_text_cpu,o,&o->load_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->load_ticket)return 0;
  if(rc)goto failed;o->load_phase=9;return 0;
#else
  return -EINVAL;
#endif
 case 9:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  rc=mos_offload_coordinator_poll(o->load_ticket);if(!rc)return 0;if(rc!=1)goto failed;
  o->load_ticket=0;rc=o->text_result;if(rc)goto failed;joint_text_ready(o);
  o->load_phase=11;return 0;
#else
  return -EINVAL;
#endif
 case 11:
  JOINT_CHECK(expert_pool_start(o));
  if(!o->expert_slots){JOINT_CHECK(expert_ram_start(o));o->load_phase=18;return 0;}
  o->load_phase=12;return 0;
 case 12:
  rc=mos_role_gpu_poll(o->expert_pool.map);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(expert_stage_start(o));o->load_phase=13;return 0;
 case 13:
  rc=mos_role_gpu_poll(o->expert_stage.map);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(expert_ram_start(o));o->load_phase=14;return 0;
 case 14: {
  if(o->warm_cursor==o->expert_slots){o->load_phase=18;return 0;}
  u32 key=o->expert_targets[o->warm_cursor],layer=o->expert_layers[o->warm_cursor];
  JOINT_CHECK(mos_expert_input_start(&o->warm_input,o->layers[layer].tensors,o->layers[layer].format,
   key%o->instance.binding.image->experts,MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,o->expert_stage.cpu,o->expert_stride));
  o->load_phase=15;return 0;
 }
 case 15:
  rc=mos_expert_input_poll(&o->warm_input);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(mos_expert_input_retire(&o->warm_input));
  o->instance.experts.loads++;
  o->instance.experts.source_bytes+=o->layers[o->expert_layers[o->warm_cursor]].format->blob_bytes;
  {u64 bytes=o->layers[o->expert_layers[o->warm_cursor]].format->blob_bytes;
   memset((u8 *)o->expert_stage.cpu+bytes,0,ALIGN(bytes,4096)-bytes);}
  o->load_phase=16;return 0;
 case 16:
  rc=joint_channel_get(o);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)goto failed;
  o->placement_dma_ticket=0;
  rc=mos_native_post(&o->channel,expert_copy_push(o,o->warm_cursor,0),17,
   (u32 *)((u8 *)o->frame.cpu+o->frame.bytes-4096+256),1,&o->placement_dma_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_dma_ticket)return 0;if(rc)goto failed;
  o->load_phase=17;return 0;
 case 17:
  rc=mos_native_poll(&o->channel,o->placement_dma_ticket);if(rc!=1){if(rc<0)goto failed;return 0;}
  o->placement_dma_ticket=0;expert_publish(o,o->warm_cursor,o->expert_targets[o->warm_cursor]);
  JOINT_CHECK(joint_channel_put(o));o->warm_cursor++;o->load_phase=14;return 0;
 case 18: {
  if(o->warm_layer==o->instance.binding.image->layers) {
   o->placement_phase=5;o->load_ticket=0;
   rc=mos_offload_coordinator_post(expert_placement_cpu,o,&o->load_ticket);
   if((rc==-EBUSY||rc==-EAGAIN)&&!o->load_ticket)return 0;if(rc)goto failed;
   o->load_phase=20;return 0;
  }
  u32 n=0,layer=o->warm_layer;
  for(u32 id=0;id<o->instance.binding.image->experts&&n<o->layers[layer].ram_slots;id++)
   if(!(o->residency[(u64)layer*o->instance.binding.image->experts+id].flags&MOS_STRATA_GPU))o->selected[n++]=id;
  JOINT_CHECK(mos_expert_set_post(&o->instance.experts,layer,o->selected,n));o->load_phase=19;return 0;
 }
 case 19:
  rc=mos_expert_set_poll(&o->instance.experts);if(rc!=1){if(rc<0)goto failed;return 0;}
  o->warm_layer++;o->load_phase=18;return 0;
 case 20:
  rc=mos_offload_coordinator_poll(o->load_ticket);if(rc!=1){if(rc<0)goto failed;return 0;}
  o->load_ticket=0;if(o->placement_error){rc=o->placement_error;goto failed;}
  o->placement_phase=0;o->load_phase=10;return 1;
 case 10:return 1;
 default:return -EBUSY;
 }
failed:
 o->load_error=rc<0?rc:-EIO;
 pr_err("ROLE_STRATA_JOINT_ERROR stage=bind phase=%u status=%d model_objects_retained=1\n",o->load_phase,o->load_error);
 return o->load_error;
#undef JOINT_CHECK
}
/* A caller retains this owner until1. Each poll posts or observes one CPU,
 * unmap/MMU or object-retirement action; no long owner-side fence loop. */
static int joint_close_poll(struct joint_owner *o) {
 int rc;
 if(o->close_error)return o->close_error;
 switch(o->close_phase) {
 case 0:
  if(o->step_phase||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
  o->close_phase=1;return 0;
 case 1:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  if(o->text) {
   o->text_phase=3;
   rc=mos_offload_coordinator_post(joint_text_cpu,o,&o->close_ticket);
   if((rc==-EBUSY||rc==-EAGAIN)&&!o->close_ticket)return 0;
   if(rc)break;o->close_phase=2;return 0;
  }
#endif
  o->close_phase=4;return 0;
 case 2:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  rc=mos_offload_coordinator_poll(o->close_ticket);if(!rc)return 0;
  if(rc!=1)break;o->close_ticket=0;
  if(o->text_result){rc=o->text_result;break;}
  o->close_phase=3;return 0;
#else
  rc=-EINVAL;break;
#endif
 case 3:
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  {struct joint_object *objects[]={&o->text_table,&o->text_linear,&o->text_meta};
   for(unsigned i=0;i<ARRAY_SIZE(objects);i++)if(objects[i]->bytes) {
    rc=mos_role_object_free(objects[i]->id);if(rc)goto failed;
    objects[i]->bytes=0;return 0;
   }
  }
  o->text=NULL;
  pr_info("ROLE_STRATA_TEXT_RETIRE_PASS cpu_fenced=1 model2_http=0\n");
#endif
  o->close_phase=4;return 0;
 case 4:
  rc=mos_strata_instance_close(&o->instance);if(rc)break;
  o->close_phase=5;return 0;
 case 5:
  rc=mos_strata_instance_poll(&o->instance);if(!rc)return 0;
  if(rc!=1)break;o->close_phase=6;return 0;
 case 6:
  rc=mos_offload_stop();if(rc)break;o->close_phase=7;return 0;
 case 7:
  rc=expert_pool_retire(o);if(!rc)return 0;if(rc!=1)break;
  rc=joint_channel_put(o);if(rc)break;
  if(o->window_lease){rc=mos_role_gpu_va_release(o->window_lease);if(rc)break;o->window_lease=0;}
  o->close_phase=8;return 0;
 case 8:
  if(o->frame.map) {
   rc=mos_role_gpu_unmap(o->frame.map);if(rc==-EBUSY||rc==-EAGAIN)return 0;
   if(rc)break;o->close_phase=9;return 0;
  }
  o->close_phase=10;return 0;
 case 9:
  rc=mos_role_gpu_poll(o->frame.map);if(!rc)return 0;
  if(rc!=1)break;o->frame.map=0;o->close_phase=10;return 0;
 case 10:
  rc=joint_object_retire(&o->frame);if(rc)break;
  o->close_phase=11;return 0;
 case 11:
  rc=mos_data_image_retire(&o->controls);if(!rc)return 0;
  if(rc!=1)break;o->close_phase=12;return 0;
 case 12:
  rc=mos_program_image_retire(&o->programs);if(!rc)return 0;
  if(rc!=1)break;o->close_phase=13;return 0;
 case 13:
  if(o->arena.bytes){rc=mos_role_object_free(o->arena.id);if(rc)break;o->arena.bytes=0;return 0;}
  {struct mos_object_id id=o->id;rc=mos_role_object_free(id);if(rc)break;}
  pr_info("ROLE_STRATA_JOINT_RETIRE_PASS model_objects_fenced=1 device_execution_storage_retained=1\n");return 1;
 default:rc=-EINVAL;break;
 }
failed:
 o->close_error=rc<0?rc:-EIO;
 pr_err("ROLE_STRATA_JOINT_ERROR stage=retire phase=%u status=%d model_objects_retained=1\n",o->close_phase,o->close_error);
 return o->close_error;
}
static int joint_close(struct joint_owner *o) {
 int rc;do{rc=joint_close_poll(o);if(!rc)role_pause();}while(!rc);
 return rc==1?0:rc;
}
/* New-sequence state is restored only with every previous user fenced.
 * Fresh Image ZERO spans own the sequence caches/scratch; weight and raw
 * constant spans are never reloaded or overwritten by this CPU Op. */
static int joint_reset_cpu(void *opaque,mos_u32 child) {
 struct joint_owner *o=opaque;if(child)return -EINVAL;
 struct mos_data_image *data=o->load_data;const struct mos_data_source *source=data->source;
 for(u32 n=0;n<source->count;n++) {
  const struct mos_data_bank *bank=source->banks+n;
  u8 *target=mos_owner_ram_address(data->banks[n].object,bank->bytes);
  if(!target)return o->reset_error=-EINVAL;
  for(u32 k=bank->first;k<bank->first+bank->count;k++) {
   const struct mos_data_span *span=source->spans+k;
   if(span->kind==MOS_DATA_ZERO)memset(target+span->offset,0,span->bytes);
  }
 }
 /* The slot table is live placement, not sequence state. Restore its current
  * tier bindings after clearing any overlapping initial ZERO interval. */
 int rc=mos_strata_tier_slots(&o->instance.tier,o->instance.binding.io.gpu_slots,o->instance.binding.io.slot_bytes);
 o->instance.history[0]=o->instance.history[1]=-1;
 __atomic_thread_fence(__ATOMIC_RELEASE);return o->reset_error=rc;
}
#define FLASH_API __attribute__((used,retain,visibility("default")))
FLASH_API int mos_strata_model_create(void **out) {
 if(!out||*out)return -EINVAL;
 struct joint_owner *o=NULL;int rc=joint_program_start(&o);*out=o;return rc;
}
FLASH_API int mos_offload_image_describe(struct mos_model_description *description) {
 if(!description)return -EINVAL;
#if defined(MOS_MODEL_DESCRIPTION)
 *description=offload_image_description;return 0;
#else
 return -ENODATA;
#endif
}
FLASH_API int mos_strata_model_prepare_poll(void *model) {return model?joint_program_poll(model):-EINVAL;}
FLASH_API int mos_strata_model_bind(void *model,struct mos_data_image *data,const void *raw,mos_u64 raw_bytes) {
 if(!model||!data||data->phase!=MOS_DATA_IMAGE_READY)return -EINVAL;
 struct joint_owner *o=model;if(!o->arena.cpu||o->load_phase)return -EBUSY;
 o->load_data=data;o->load_raw=raw;o->load_raw_bytes=raw_bytes;o->load_phase=1;return 0;
}
FLASH_API int mos_strata_model_bind_poll(void *model) {return model?joint_bind_poll(model):-EINVAL;}

FLASH_API int mos_strata_model_reset_post(void *model) {
 struct joint_owner *o=model;
 if(!o||o->load_phase!=10)return -EINVAL;
 if(o->step_phase||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 o->reset_error=0;o->reset_ticket=0;o->reset_phase=1;return 0;
}
FLASH_API int mos_strata_model_reset_poll(void *model) {
 struct joint_owner *o=model;if(!o)return -EINVAL;int rc;
 if(o->reset_error)return o->reset_error;
 if(o->reset_phase==1) {
  rc=mos_offload_coordinator_post(joint_reset_cpu,o,&o->reset_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->reset_ticket)return 0;
  if(rc)return o->reset_error=rc;o->reset_phase=2;return 0;
 }
 if(o->reset_phase!=2)return -EINVAL;
 rc=mos_offload_coordinator_poll(o->reset_ticket);if(!rc)return 0;
 if(rc!=1)return o->reset_error=rc;
 if(o->reset_error)return o->reset_error;
 o->reset_ticket=0;o->reset_phase=0;return 1;
}
FLASH_API int mos_strata_model_post(void *model,mos_u32 token,mos_u32 position) {
 if(!model||token>2147483646U)return -EINVAL;
 return joint_step_start(model,token,position);
}
FLASH_API int mos_strata_model_poll(void *model,mos_u32 *output) {
 if(!model||!output)return -EINVAL;struct joint_owner *o=model;
 int rc=joint_step_poll(o);if(rc!=1)return rc;
 int token=READ_ONCE(o->instance.binding.io.output[0]);if(token<0)return -EIO;
 o->completed_layers=o->instance.graph.window.served;
 rc=joint_step_retire(o);if(rc)return rc;o->steps_done++;o->last_output=token;*output=token;return 1;
}
FLASH_API int mos_strata_model_close_poll(void *model) {return model?joint_close_poll(model):-EINVAL;}
FLASH_API int mos_strata_model_close(void *model) {return model?joint_close(model):-EINVAL;}
FLASH_API int mos_strata_model_stats(void *model,mos_u64 out[16]) {
 if(!model||!out)return -EINVAL;struct joint_owner *o=model;if(o->close_phase)return -EBUSY;memset(out,0,16*sizeof(*out));
 out[0]=o->steps_done;out[1]=o->completed_layers;out[2]=o->instance.experts.loads;
 out[3]=o->instance.experts.source_bytes;out[4]=strata_graph_decode_source.qmd_count;
 out[5]=o->step_position;out[6]=o->step_token;out[7]=o->last_output;
 if(o->instance.binding.io.seq)out[8]=READ_ONCE(*o->instance.binding.io.seq);
 if(o->instance.binding.io.flag)out[9]=READ_ONCE(*o->instance.binding.io.flag);
 if(o->fences[0].cpu)out[10]=READ_ONCE(*(const u32 *)o->fences[0].cpu);
 out[11]=o->instance.state;out[12]=o->instance.graph.state;out[13]=o->instance.graph.window.state;
 out[14]=o->reset_phase;out[15]=o->load_phase;return 0;
}
FLASH_API int mos_strata_model_memory(void *model,mos_u64 out[3]) {
 struct joint_owner *o=model;if(!o||!out||o->load_phase!=10)return -EINVAL;if(o->close_phase)return -EBUSY;
 out[0]=ALIGN(sizeof(*o),4096)+o->arena.bytes+o->frame.bytes+strata_program_source.bytes;
 for(u32 n=0;n<strata_control_decode_source.count;n++)out[0]+=strata_control_decode_source.banks[n].bytes;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 out[0]+=o->text_meta.bytes+o->text_linear.bytes+o->text_table.bytes;
#endif
 out[0]+=joint_device.headers.bytes+joint_device.samplers.bytes;
 out[0]+=o->expert_stage.bytes+o->expert_ram.bytes;
 out[1]=joint_device.local.bytes+joint_device.valid.bytes+o->expert_pool.bytes;out[2]=0;
 for(u32 n=0;n<ARRAY_SIZE(o->layers);n++)if(o->layers[n].format->blob_bytes>out[2])out[2]=o->layers[n].format->blob_bytes;
 out[2]=0;
#if defined(MOS_MODEL_DESCRIPTION)
 out[2]+=offload_image_description.context*sizeof(mos_u32);
#endif
 return 0;
}
FLASH_API struct mos_text_model *mos_strata_model_text(void *model) {
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 return model&&!((struct joint_owner *)model)->close_phase?((struct joint_owner *)model)->text:NULL;
#else
 return NULL;
#endif
}
#undef FLASH_API
/* Existing same-image boot driver now exercises the public engine Instance
 * ABI. Its Request text/workspaces are owned separately from the model. */
struct flash_driver {
 struct mos_text_model *text;u32 phase,token,final,emitted,event_bytes;
 int result;u32 wire[1024];char output[4096];
};
static int flash_driver_text_cpu(void *opaque,mos_u32 child) {
 struct flash_driver *d=opaque;int rc;if(child)return -EINVAL;
 if(d->phase==1) {
  static const char body[]="{\"text\":\"hello world\",\"stream\":true,\"sampling_params\":{\"temperature\":0,\"max_new_tokens\":2,\"ignore_eos\":true}}";
  rc=mos_text_model_http_open(d->text,body,sizeof(body)-1,d->wire,sizeof(d->wire));
  d->result=rc<0?rc:0;return d->result;
 }
 rc=mos_text_model_http_event(d->text,d->wire[4],16,d->token,d->output,sizeof(d->output));
 if(rc>=0) {
  d->event_bytes+=rc;d->emitted++;rc=0;
  if(d->final) {
   rc=mos_text_model_http_event(d->text,d->wire[4],17,0,d->output,sizeof(d->output));
   if(rc>=0){d->event_bytes+=rc;mos_text_model_http_drop(d->text,d->wire[4]);rc=0;}
  }
 }
 return d->result=rc;
}
static int flash_driver_text(struct flash_driver *d,u32 phase) {
 d->phase=phase;u64 ticket=0;int rc;
 do{rc=mos_offload_coordinator_post(flash_driver_text_cpu,d,&ticket);if(rc==-EBUSY&&!ticket)role_pause();}while(rc==-EBUSY&&!ticket);
 if(rc)return rc;
 do{rc=mos_offload_coordinator_poll(ticket);if(!rc)role_pause();}while(!rc);
 return rc==1?d->result:rc;
}
static int strata_joint_engine(void) {
 struct engine_instance *engine=NULL;int rc=mos_engine_image_post(2,&engine);const char *stage="activate";
 if(rc)goto failed;
 do{rc=mos_engine_image_poll(engine);if(!rc)role_pause();}while(!rc);if(rc!=1)goto failed;
 struct mos_object_id request_owner;rc=mos_role_ram_alloc(4,sizeof(struct flash_driver),64,&request_owner);if(rc)goto failed;
 struct flash_driver *d=mos_owner_ram_address(request_owner,sizeof(*d));if(!d){rc=-EINVAL;goto failed;}
 memset(d,0,sizeof(*d));d->text=mos_engine_instance_text(engine);
 stage="text-request";rc=flash_driver_text(d,1);if(rc)goto failed;
 u32 prompt=d->wire[5],budget=d->wire[6];
 if(!prompt||prompt>ARRAY_SIZE(d->wire)-7||!budget){rc=-EINVAL;goto failed;}
 pr_info("ROLE_STRATA_TEXT_REQUEST prompt_tokens=%u output_budget=%u engine_instance=1 model2_http=0\n",prompt,budget);
 struct mos_work work={.handle={.slot=0,.generation=1},.request=d->wire[4],.position=0,.token=d->wire[7],.count=prompt};
 stage="reserve";rc=mos_engine_instance_reserve_budget(engine,&work,d->wire+7,budget);if(rc)goto failed;
 u32 output=0;
 for(u32 position=0;position<prompt+budget-1;position++) {
  work.position=position;work.token=output;
  stage="submit";rc=mos_engine_instance_submit(engine,position<prompt?0:1,1,&work);if(rc)goto failed;
  u64 began=role_now_ns(),report=began;
  stage="forward";
  do {
   rc=mos_engine_instance_poll(engine,&output);
   if(!rc) {
    u64 now=role_now_ns();
    if(now>=report) {
     u64 stats[16];mos_engine_instance_profile(engine,2,stats);
     pr_info("ROLE_STRATA_ENGINE_PROGRESS position=%u elapsed_ns=%llu steps=%llu seq=%llu flag=%llu model=%llu reset=%llu\n",
      position,now-began,stats[0],stats[8],stats[9],stats[10],stats[14]);report=now+1000000000ULL;
    }
    if(now-began>=90000000000ULL){rc=-ETIMEDOUT;goto failed;}role_pause();
   }
  }while(!rc);
  if(rc!=1)goto failed;
  u64 stats[16];rc=mos_engine_instance_profile(engine,2,stats);if(rc)goto failed;
  pr_info("ROLE_STRATA_JOINT_FORWARD_PASS input_token=%llu position=%u output_token=%u layers=%llu expert_loads=%llu expert_bytes=%llu actual_model_qmds=%llu engine_instance=1 exact_oracle=0 model2_http=0\n",
   stats[6],position,output,stats[1],stats[2],stats[3],stats[4]);
  if(position+1>=prompt) {
   d->token=output;d->final=position+1==prompt+budget-1;
   stage="text-event";rc=flash_driver_text(d,2);if(rc)goto failed;
  }
 }
 stage="release";rc=mos_engine_instance_release(engine,&work);if(rc)goto failed;
 pr_info("ROLE_STRATA_TEXT_REQUEST_PASS generated_tokens=%u text_event_bytes=%u engine_instance=1 model2_http=0\n",d->emitted,d->event_bytes);
 stage="unload";
 do{rc=mos_engine_instance_unload(engine);if(rc==-EBUSY)role_pause();}while(rc==-EBUSY);
 if(rc)goto failed;
 return mos_role_object_free(request_owner);
failed:
 pr_err("ROLE_STRATA_JOINT_ERROR stage=%s status=%d engine_objects_retained=1\n",stage,rc);
 return rc<0?rc:-EIO;
}
