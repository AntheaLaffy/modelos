/* SPDX-License-Identifier: MIT */
/* Same-image first full Flash Step. All model state is owned by a real RAM
 * Object and retired after its graph/CPU fences. Device execution backing is
 * shared scratch, retained for later native contexts until device shutdown. */
#include "instance.h"
#include "model.h"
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
 u32 load_phase,reset_phase;int load_error,reset_error;u64 reset_ticket;
 struct mos_strata_residency residency[48*512];
 struct mos_expert_entry entries[80];struct mos_expert_layer layers[48];
 struct mos_data_view views[MOS_STRATA_LIVE_ROLES],plans[8],slots;
 struct joint_object arena,frame;
 u64 arena_used,qb,channel_lease,window_lease;
 u32 trace_qmd[64],trace_count;
 u64 context_ticket,step_began,context_began;
 u32 step_phase,prefix_words,step_position,completed_layers;int step_token;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 struct joint_object text_meta,text_linear,text_table;
 struct mos_text_model *text;const void *text_json;
 u32 text_wire[1024],text_prompt[128],text_prompt_count,text_id,text_budget;
 u32 text_phase,text_token,text_final,text_emitted,text_output_bytes;
 int text_result;char text_output[4096];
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
 } else if(o->text_phase==4) {
   static const char body[]="{\"text\":\"hello world\",\"stream\":true,\"sampling_params\":{\"temperature\":0,\"max_new_tokens\":2,\"ignore_eos\":true}}";
   rc=mos_text_model_http_open(o->text,body,sizeof(body)-1,o->text_wire,sizeof(o->text_wire));
   if(rc>=0) {
    o->text_id=o->text_wire[4];o->text_prompt_count=o->text_wire[5];o->text_budget=o->text_wire[6];
    if(!o->text_prompt_count||o->text_prompt_count>ARRAY_SIZE(o->text_prompt))rc=-E2BIG;
    else {memcpy(o->text_prompt,o->text_wire+7,o->text_prompt_count*sizeof(u32));rc=0;}
   }
 } else if(o->text_phase==2) {
  rc=mos_text_model_http_event(o->text,o->text_id,16,o->text_token,o->text_output,sizeof(o->text_output));
  if(rc>=0) {
   o->text_output_bytes+=rc;o->text_emitted++;rc=0;
   if(o->text_final) {
    rc=mos_text_model_http_event(o->text,o->text_id,17,0,o->text_output,sizeof(o->text_output));
    if(rc>=0){o->text_output_bytes+=rc;mos_text_model_http_drop(o->text,o->text_id);o->text_id=0;rc=0;}
   }
  }
 } else if(o->text_phase==3)rc=mos_text_model_close(o->text);
 else rc=-EINVAL;
 o->text_result=rc;return rc;
}
/* The boot probe drives existing CPU Ops; the model text metadata and both
 * Wasm regions remain pinned through their actual coordinator completion. */
static int joint_text_call(struct joint_owner *o,u32 phase) {
 o->text_phase=phase;u64 ticket=0;int rc;
 do{rc=mos_offload_coordinator_post(joint_text_cpu,o,&ticket);if(rc==-EBUSY&&!ticket)role_pause();}while(rc==-EBUSY&&!ticket);
 if(rc)return rc;
 do{rc=mos_offload_coordinator_poll(ticket);if(!rc)role_pause();}while(!rc);
 return rc==1?o->text_result:rc;
}
static int joint_text_allocate(struct joint_owner *o,const void *raw,u64 bytes) {
 if(MOS_STRATA_TEXT_OFFSET>bytes||MOS_STRATA_TEXT_BYTES>bytes-MOS_STRATA_TEXT_OFFSET)return -EINVAL;
 int rc=joint_text_ram(&o->text_meta,ALIGN(mos_text_model_bytes(),64),64);if(rc)return rc;
 memset(o->text_meta.cpu,0,o->text_meta.bytes);o->text=o->text_meta.cpu;
 rc=joint_text_ram(&o->text_linear,MOS_TEXT_LINEAR_BYTES,65536);if(rc)return rc;
 rc=joint_text_ram(&o->text_table,MOS_TEXT_TABLE_BYTES,64);if(rc)return rc;
 o->text_json=(const u8 *)raw+MOS_STRATA_TEXT_OFFSET;return 0;
}
static void joint_text_ready(struct joint_owner *o) {
 pr_info("ROLE_STRATA_TEXT_READY vocab=248320 source_bytes=%llu model_owned_ram=%llu cpu_op=1 model2_http=0\n",
  (u64)MOS_STRATA_TEXT_BYTES,o->text_meta.bytes+o->text_linear.bytes+o->text_table.bytes);
}
static int joint_text_retire(struct joint_owner *o) {
 int rc=joint_text_call(o,3);if(rc)return rc;
 rc=mos_role_object_free(o->text_table.id);if(rc)return rc;o->text_table.bytes=0;
 rc=mos_role_object_free(o->text_linear.id);if(rc)return rc;o->text_linear.bytes=0;
 rc=mos_role_object_free(o->text_meta.id);if(rc)return rc;o->text_meta.bytes=0;o->text=NULL;
 pr_info("ROLE_STRATA_TEXT_RETIRE_PASS generated_tokens=%u text_event_bytes=%u cpu_fenced=1 request_dropped=1 model2_http=0\n",
  o->text_emitted,o->text_output_bytes);return 0;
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
 if(o->step_phase||o->reset_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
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
  rc=mos_strata_instance_poll(&o->instance);if(rc==1)o->step_phase=5;return rc;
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
static void joint_progress(struct joint_owner *o,u64 began) {
 struct mos_strata_instance *m=&o->instance;struct mos_strata_live_io *io=&m->binding.io;
 const u32 *trace=(void *)((const u8 *)o->frame.cpu+o->frame.bytes-4096+2048);
 u64 trace_mask=0;u32 last=~0U;
 for(u32 k=0;k<o->trace_count;k++)if(READ_ONCE(trace[k])==k+1){trace_mask|=1ULL<<k;last=k;}
 pr_info("ROLE_STRATA_JOINT_TRACE completed=%016llx nodes=%u last_chain_index=%u last_qmd=%u diagnostic_only=1\n",trace_mask,o->trace_count,last,last==~0U?~0U:o->trace_qmd[last]);
 struct m3_native_context n;u32 errors[4]={0};
 u32 faults[5]={0};int fault_rc=m3_gpu_fault_snapshot(faults);
 const u32 *checkpoint=(void *)((u8 *)o->frame.cpu+o->frame.bytes-4096+128);
 u32 prefix_mask=0;
 for(unsigned k=0;k<8;k++)if(READ_ONCE(checkpoint[k*4])==(k?0x4a430000U|k:0x4a434f4eU))prefix_mask|=1U<<k;
 u32 changed=0,first=~0U,first_words[4]={0};
 for(unsigned i=0;i<strata_graph_decode_source.qmd_count;i++){
  const u32 *q=(void *)((u8 *)o->frame.cpu+(u64)i*512),*src=strata_graph_decode_source.qmds[i].words;
  u32 observed[4]={READ_ONCE(q[0]),READ_ONCE(q[1]),READ_ONCE(q[4]),READ_ONCE(q[6])};
  if(observed[0]!=src[0]||observed[1]!=src[1]||observed[2]!=src[4]||observed[3]!=src[6]){
   changed++;if(first==~0U){first=i;memcpy(first_words,observed,sizeof(first_words));}
  }
 }
 pr_info("ROLE_STRATA_JOINT_DEVICE_PROGRESS prefix=%08x prefix_mask=%02x qmd_changed=%u first=%u hw=%08x:%08x:%08x:%08x fault_rc=%d fault=%08x:%08x:%08x:%08x:%08x put=%u get_observation=%u\n",
  READ_ONCE(*checkpoint),prefix_mask,changed,first,first_words[0],first_words[1],first_words[2],first_words[3],fault_rc,faults[0],faults[1],faults[2],faults[3],faults[4],
  READ_ONCE(o->channel.aliases.userd[0x8c/4]),READ_ONCE(o->channel.aliases.userd[0x88/4]));
 if(!m3_gpu_native_context(&n)){
  const u32 *p=role_va(n.error_physical);
  for(unsigned k=0;k<4;k++)errors[k]=READ_ONCE(p[k]);
 }
 pr_info("ROLE_STRATA_JOINT_PROGRESS elapsed_ns=%llu instance=%u graph=%u window=%u served=%u cursor=%u cpu_ticket=%llu gpu_ticket=%llu seq=%u flag=%u a=%u b=%u model=%u native=%u expert_state=%u expert_cursor=%u arena_used=%llu notifier=%08x:%08x:%08x:%08x\n",
  role_now_ns()-began,m->state,m->graph.state,m->graph.window.state,m->graph.window.served,m->graph.cursor,m->ticket,m->graph.ticket,
  READ_ONCE(*io->seq),READ_ONCE(*io->flag),READ_ONCE(*io->a),READ_ONCE(*io->b),READ_ONCE(*(const u32 *)o->fences[0].cpu),
  READ_ONCE(*o->submissions[0].release),m->experts.state,m->experts.cursor,o->arena_used,errors[0],errors[1],errors[2],errors[3]);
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
 for(unsigned l=0;l<48;l++) {
  o->layers[l].format=&image->formats[l];o->layers[l].experts=512;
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
 struct mos_strata_instance_binding binding={.image=image,.residency=o->residency,.residency_bytes=sizeof(o->residency),.layers=o->layers,.entries=o->entries,.entry_count=ARRAY_SIZE(o->entries),.scratch_slot=MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,.ple_source=ple,
  .io={.tokens=JV(TOK),.steps=JV(STEP),.positions=JV(POS),.commit=JV(COMMIT),.output=JV(OUT),.ids=JV(IDS),.gpu_slots=o->slots.cpu,
   .input=JV(X),.cpu_output=JV(YMISS),.ple=JV(PLE),.seq=JV(SEQ),.flag=JV(FLAG),.a=JV(FLAGA),.b=JV(FLAGB),.slot_bytes=o->slots.bytes,.ple_bytes=o->views[MOS_STRATA_ROLE_PLE].bytes,.max_tokens=MOS_STRATA_LIVE_MAX_T},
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
  o->load_phase=10;return 1;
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
  o->load_phase=10;return 1;
#else
  return -EINVAL;
#endif
 case 10:return 1;
 default:return -EBUSY;
 }
failed:
 o->load_error=rc<0?rc:-EIO;
 pr_err("ROLE_STRATA_JOINT_ERROR stage=bind phase=%u status=%d model_objects_retained=1\n",o->load_phase,o->load_error);
 return o->load_error;
#undef JOINT_CHECK
}
static int joint_close(struct joint_owner *o) {
 int rc;const char *stage="retire";
 if(o->step_phase||o->reset_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
#define JOINT_CHECK(expr) do{rc=(expr);if(rc)goto failed;}while(0)
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 stage="text-retire";if(o->text)JOINT_CHECK(joint_text_retire(o));
#endif
 stage="retire";JOINT_CHECK(mos_strata_instance_close(&o->instance));
 do{rc=mos_strata_instance_poll(&o->instance);if(!rc)role_pause();}while(!rc);if(rc!=1)goto failed;
 JOINT_CHECK(mos_offload_stop());JOINT_CHECK(joint_channel_put(o));
 JOINT_CHECK(mos_role_gpu_va_release(o->window_lease));o->window_lease=0;JOINT_CHECK(joint_object_retire(&o->frame));
 do{rc=mos_data_image_retire(&o->controls);if(!rc)role_pause();}while(!rc);if(rc!=1)goto failed;
 do{rc=mos_program_image_retire(&o->programs);if(!rc)role_pause();}while(!rc);if(rc!=1)goto failed;
 JOINT_CHECK(mos_role_object_free(o->arena.id));struct mos_object_id id=o->id;JOINT_CHECK(mos_role_object_free(id));
 pr_info("ROLE_STRATA_JOINT_RETIRE_PASS model_objects_fenced=1 device_execution_storage_retained=1\n");return 0;
failed:
 pr_err("ROLE_STRATA_JOINT_ERROR stage=%s status=%d model_objects_retained=1\n",stage,rc);
 return rc<0?rc:-EIO;
#undef JOINT_CHECK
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
 if(o->step_phase||o->reset_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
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
 rc=joint_step_retire(o);if(rc)return rc;*output=token;return 1;
}
FLASH_API int mos_strata_model_close(void *model) {return model?joint_close(model):-EINVAL;}
FLASH_API struct mos_text_model *mos_strata_model_text(void *model) {
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 return model?((struct joint_owner *)model)->text:NULL;
#else
 return NULL;
#endif
}
#undef FLASH_API
static int strata_joint_forward(void *model,struct mos_data_image *data,const void *raw,u64 raw_bytes) {
 int rc=mos_strata_model_bind(model,data,raw,raw_bytes);
 if(rc)return rc;
 do{rc=mos_strata_model_bind_poll(model);if(!rc)role_pause();}while(!rc);if(rc!=1)return rc;
 struct joint_owner *o=model;const char *stage="forward";
#define JOINT_CHECK(expr) do{rc=(expr);if(rc)goto failed;}while(0)
 int token=248045;u32 positions=2;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 stage="text-request";JOINT_CHECK(joint_text_call(o,4));
 pr_info("ROLE_STRATA_TEXT_REQUEST prompt_tokens=%u output_budget=%u model2_http=0\n",o->text_prompt_count,o->text_budget);
 positions=o->text_prompt_count+o->text_budget-1;token=o->text_prompt[0];
#endif
 /* Exercise the same live Instance across consecutive autoregressive Steps.
  * These are actual generated tokens, not repeated cold first-token probes. */
 for(u32 position=0;position<positions;position++) {
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  if(position<o->text_prompt_count)token=o->text_prompt[position];
#endif
 stage="forward";JOINT_CHECK(mos_strata_model_post(o,token,position));
 u64 began=role_now_ns(),end=began+90000000000ULL,report=began;u32 served=~0U,state=~0U,actual_output=0;
 do{
  rc=mos_strata_model_poll(o,&actual_output);
  u32 phase_state=o->instance.state|(o->instance.graph.state<<8)|(o->instance.graph.window.state<<16);
  if(phase_state!=state||role_now_ns()>=report){joint_progress(o,began);state=phase_state;report=role_now_ns()+1000000000ULL;}
  if(o->instance.graph.window.served!=served){served=o->instance.graph.window.served;pr_info("ROLE_STRATA_JOINT_LAYER served=%u seq=%u flag=%u graph=%u cpu=%u\n",served,READ_ONCE(*o->instance.binding.io.seq),READ_ONCE(*o->instance.binding.io.flag),o->instance.graph.state,o->instance.graph.window.state);}
  if(!rc){if(role_now_ns()>=end){rc=-ETIMEDOUT;goto failed;}role_pause();}
 }while(!rc);
 if(rc!=1)goto failed;
 int output=actual_output;
 pr_info("ROLE_STRATA_JOINT_FORWARD_PASS input_token=%u position=%u output_token=%u layers=%u expert_loads=%llu expert_bytes=%llu live_graph_steps=1 native_graphs=1 actual_model_qmds=%u exact_oracle=0 model2_http=0\n",
  token,position,output,o->completed_layers,o->instance.experts.loads,o->instance.experts.source_bytes,strata_graph_decode_source.qmd_count);
  token=output;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
  if(position+1>=o->text_prompt_count) {
   o->text_token=output;o->text_final=position+1==positions;stage="text-event";
   JOINT_CHECK(joint_text_call(o,2));
  }
#endif
 }
 stage="retire";return mos_strata_model_close(o);
failed:
 pr_err("ROLE_STRATA_JOINT_ERROR stage=%s status=%d instance=%u graph=%u window=%u served=%u cpu_error=%d expert_state=%u\n",
  stage,rc,o->instance.state,o->instance.graph.state,o->instance.graph.window.state,o->instance.graph.window.served,o->instance.cpu_error,o->instance.experts.state);
 return rc<0?rc:-EIO;
#undef JOINT_CHECK
}
