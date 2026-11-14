/* SPDX-License-Identifier: MIT */
/* Same-image first full Flash Step. All model state is owned by a real RAM
 * Object and retired after its graph/CPU fences. Device execution backing is
 * shared scratch, retained for later native contexts until device shutdown. */
#include "instance.h"
#include "model.h"
#include "../memory/move.h"
#include "../memory/policy.h"
#include "../platform/profile.h"
#include "../platform/native.h"
#include "../image/policy.h"
#include "../core/core.h"
#include "../core/strata-mtp.h"
#include "../cpu-text/bridge.h"
#define FLASH_API __attribute__((used,retain,visibility("default")))
void get_random_bytes(void *,size_t);
extern int mos_owner_peer_requests(void) __attribute__((weak));
struct joint_object {struct mos_object_id id;u64 bytes,va,lease,map,physical;u32 tier;void *cpu;};
#include "prefill.h"
static struct {struct joint_object local,valid,headers,samplers,zero,zero_dev;bool ready;} joint_device;
enum expert_placement_state {EXPERT_PLACE_SELECT,EXPERT_PLACE_POST,EXPERT_PLACE_POLL,
 EXPERT_PLACE_COMMIT,EXPERT_PLACE_REFRESH,EXPERT_PLACE_REFRESH_POLL};
struct expert_placement_pair {u32 candidate,slot,key,old;};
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
 struct joint_owner *idle_next;bool reset_clean,reset_background;u64 reset_background_at;
 struct mos_strata_residency residency[ARRAY_SIZE(strata_image_initial)];
 int selected[ARRAY_SIZE(strata_image_initial)];
 /* Metadata describes the actual bank; physical tier budgets choose how
  * many typed views are resident. They do not allocate one Object per key. */
 struct mos_expert_entry entries[ARRAY_SIZE(strata_image_initial)];struct mos_expert_layer layers[ARRAY_SIZE(strata_image_formats)];
 struct mos_data_view views[MOS_STRATA_LIVE_ROLES],plans[8],slots;
 struct joint_object arena,frame;
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
 struct prefill_path prefill;
#endif
 /* One mapping contains the Model's typed Expert slots. Independent copies
  * outlive RAM-cache eviction; all mutations happen after the MODEL fence. */
 struct joint_object expert_pool,expert_stage,expert_ram[ARRAY_SIZE(strata_image_initial)];
 /* Physical VRAM pieces mapped into the pool's one VA range before its own
  * last piece; another model's held Objects can split the free VRAM. */
 struct joint_object pool_pieces[8];u32 pool_piece_count;
 struct mos_expert_backing expert_backing[ARRAY_SIZE(strata_image_initial)];
 struct mos_expert_backing expert_spare[ARRAY_SIZE(strata_image_formats)];
 u32 ram_cursor,ram_banks;struct mos_expert_cursor ram_layout;
 u64 ram_remaining,ram_request;
 u32 expert_keys[ARRAY_SIZE(strata_image_initial)],expert_targets[ARRAY_SIZE(strata_image_initial)];
 u32 expert_layers[ARRAY_SIZE(strata_image_initial)],expert_profile[ARRAY_SIZE(strata_image_initial)];
 u64 expert_offsets[ARRAY_SIZE(strata_image_initial)];
 u32 gpu_layer_slots[ARRAY_SIZE(strata_image_formats)],warm_cursor,warm_layer;
 struct mos_expert_input warm_input;
 u64 expert_stride,expert_command_offset,placement_cpu_ticket,placement_dma_ticket;
 u32 expert_slots,placement_phase;
 /* The positions the next prompt will use, for a reset that zeroes only those
  * cells. Recorded but not yet applied: a state span carries {offset,bytes},
  * with no per-cell stride, so the span -> cells mapping has to come from the
  * capture that produced it (tools/offload/prefill_state.py's `spans`), and
  * until then the reset zeroes whole spans: 464.5 MB, 57 ms, 6.6% of the
  * first token for a 158-token prompt in an 8192-cell window. */
 u32 reset_length;
 size_t expert_batch_words;
 int placement_error;
 struct mos_move_op placement_move;
 struct mos_move_item placement_items[2*ARRAY_SIZE(strata_image_formats)];
 struct expert_placement_pair placement_pairs[ARRAY_SIZE(strata_image_formats)];
 struct mos_native_dma placement_copies[2*ARRAY_SIZE(strata_image_formats)];
 struct mos_policy_move placement_pending;bool placement_has_pending;
 u32 placement_count,placement_batch_max;u64 placement_command_offset;
 /* One policy table per Instance (serve/memory/policy.h): the hooks, their
  * state and the knobs the mechanisms below read. Never branched on by kind. */
 struct mos_policy_table policy;
 struct mos_frequency_state frequency;
 struct mos_strata_policy_state strata_policy;
 mos_mem_u64 priorities[ARRAY_SIZE(strata_image_initial)];
 mos_mem_u32 strata_candidates[ARRAY_SIZE(strata_image_initial)],strata_candidate_indices[ARRAY_SIZE(strata_image_initial)],
 strata_victims[ARRAY_SIZE(strata_image_initial)];
 mos_mem_u32 strata_order[ARRAY_SIZE(strata_image_initial)];
 struct mos_strata_pair strata_pairs[ARRAY_SIZE(strata_image_initial)],strata_chosen[ARRAY_SIZE(strata_image_initial)];
 struct mos_policy_observation observations[ARRAY_SIZE(strata_image_initial)];
 u32 policy_moves;
 /* Expert tier moves committed since open: promotions, bytes copied RAM to
  * VRAM, and bytes of displaced Experts copied back VRAM to RAM. */
 u64 tier_moves,tier_bytes_in,tier_bytes_out;
 /* Host elapsed placement phases, cumulative since open. DMA/refresh waits
  * include owner scheduling; they are not device-only execution durations. */
 u64 placement_observe_ns,placement_plan_ns,placement_dma_ns,placement_refresh_ns,placement_commit_ns;
 u64 placement_dma_begin,placement_refresh_begin,placement_rounds,placement_posts;
 u64 times[MOS_PROFILE_WORDS],step_begin,phase_at,step_source_bytes;u32 phase_kind,step_kind;
 u64 arena_used,qb,command_bytes,init_command_bytes,release_offset,copy_release_offset,counter_offset;
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
 u64 wait_offset,wait_windows,wait_gates,wait_declined;
 struct mos_native_wait_cut wait_cuts[MOS_STRATA_WAIT_MAX];
 struct mos_native_wait_cut wait_selected[MOS_STRATA_WAIT_MAX];
#endif
 u64 channel_lease,window_lease,context_epoch;
 struct joint_object qmds,ple_rows;u64 qmd_copy_offset,qmd_copy_ticket;
 u64 tensor_command_offset,tensor_alias,tensor_alias_span,tensor_alias_lease,tensor_ticket,tensor_dma_ticket;
 u32 tensor_bank,tensor_phase;
 u64 reset_copies_offset,reset_command_offset,reset_copies;size_t reset_words;
 bool context_bound,context_current;
 u32 step_phase,step_position,completed_layers,steps_done,last_output,workers_active;
 const int *step_tokens;u32 step_rows,step_commit,step_publications,step_fences;
 const struct strata_graph_template *step_template;
 struct mos_speculation *step_verify;
 /* The chosen Program's rows: the Step's rows, then the last one repeated at
  * the following positions. Commit and acceptance read only the Step's rows. */
 int step_window[MOS_STRATA_LIVE_MAX_T];
 bool step_slots;mos_u64 step_row_positions[MOS_STRATA_LIVE_MAX_T];int slot_hist[2*MOS_STRATA_LIVE_MAX_T];struct mos_data_view slot_ports;
#if MOS_STRATA_DRAFT_HEAD
 struct mos_data_view draft_views[6];struct mos_mtp_inputs draft_inputs;
 int draft_tokens[MOS_STRATA_DRAFT_ROWS],draft_out[MOS_STRATA_DRAFT_ROWS];
 /* draft_sure: the leading drafts at or above min_p, the ones a window takes. */
 u32 slot_current,slot_bank[MOS_STRATA_SLOT_RANGES][MOS_STRATA_SLOTS];int slot_history[MOS_STRATA_SLOTS][2];bool slot_ready;
 u64 task_calls,task_ns,task_rows,task_max_ns,task_hist[6];  /* measurement: CPU row phases (joint_tasks) */
 u32 draft_phase,draft_kind,draft_rows,draft_kept,draft_position,draft_steps,draft_posts,draft_cursor,draft_sure;
 int draft_error;u64 draft_ticket;
#endif
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 struct joint_object text_meta,text_linear,text_table;
 struct mos_text_model *text;const void *text_json;
 u32 text_phase;int text_result;
#endif
 struct mos_native_channel channel,copy_channel;u64 copy_lease;
 /* Standing measurement: GPU completion timestamps of decode window kernels;
 * totals go to the unified counters, the per-program split to the log. */
 struct joint_object kprof;u32 kprof_qmds,kstat_count;u64 kprof_windows,kprof_kernels,kprof_span;
 struct {u64 program,launches,ns;} kstat[256];
 struct mos_strata_graph_submission submissions[MOS_STRATA_GRAPH_PUBLICATIONS_MAX];
 struct mos_strata_graph_fence fences[MOS_STRATA_GRAPH_COUNTERS_MAX];
};
/* The serialized owner polls idle cleanup; this list owns no second model
 * reference and is unlinked only after all close fences and a successful free. */
static struct joint_owner *joint_owners;
static int joint_owner_free(struct joint_owner *o) {
 struct joint_owner **at=&joint_owners;
 while(*at&&*at!=o)at=&(*at)->idle_next;
 struct joint_owner *next=o->idle_next;
 int rc=mos_role_object_free(o->id);if(!rc&&*at==o)*at=next;return rc;
}
static bool joint_drafting(const struct joint_owner *o) {
#if MOS_STRATA_DRAFT_HEAD
 return o->draft_phase;
#else
 return false;
#endif
}
static int joint_wait_map(u64 ticket) {
 int rc;u64 end=role_now_ns()+5000000000ULL;
 do{rc=mos_role_gpu_poll(ticket);if(!rc){if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}}while(!rc);
 return rc==1?0:rc;
}
static int joint_object_new(struct joint_object *o,u32 tier,u64 bytes,u64 alignment) {
 int rc=tier?mos_role_vram_alloc(4,bytes,alignment,&o->id):mos_role_ram_alloc(4,bytes,alignment,&o->id);if(rc)return rc;
 rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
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
 /* Resident Instances' request headroom stays free in VRAM too, as in RAM
  * (expert_ram_start). The pool is one VA range over as many free VRAM
  * regions as it needs: another model's held Objects (per-model budget,
  * quote 186) split VRAM, and one region would shrink the pool to the
  * largest of them. Each piece leaves a granule for its page tables. */
 /* This activation is an admission: VRAM an unloaded model holds comes back
  * to the pool first (a resident model's growth never takes it). */
 extern int mos_native_release_held(void) __attribute__((weak));
 if(mos_native_release_held){int held=mos_native_release_held();if(held)return held;}
 u64 headroom[2];int rc=mos_request_memory_headroom(headroom);if(rc)return rc;
 const u64 granule=2ULL<<20,pieces=ARRAY_SIZE(o->pool_pieces)+1;
 u64 free=mos_role_memory_free_vram_bytes()&~(granule-1),reserve=headroom[1]+pieces*granule;
 u64 target=min_t(u64,ALIGN(bank,granule),free>reserve?(free-reserve)&~(granule-1):0);
 pr_info("ROLE_FLASH_VRAM_BUDGET free=%llu largest=%llu request_headroom=%llu bank=%llu\n",
  free,mos_role_memory_largest_vram_bytes(granule),headroom[1],bank);
 struct joint_object *pool=&o->expert_pool;
 if(!target)return 0;
 rc=mos_role_gpu_va_acquire(target,granule,&pool->lease,&pool->va);
 if(rc){pr_err("MODEL_POOL_ERROR operation=reserve_va bytes=%llu status=%d\n",target,rc);return rc;}
 /* Earlier pieces map synchronously; the last is the pool's own Object,
  * whose map the activation polls. */
 u64 placed=0;
 while(placed<target&&o->pool_piece_count<pieces-1) {
  u64 piece=min_t(u64,target-placed,mos_role_memory_largest_vram_bytes(granule)&~(granule-1));
  if(!piece)break;
  struct mos_object_id id;u64 map;
  rc=mos_role_vram_alloc(2,piece,granule,&id);
  if(rc){pr_err("MODEL_POOL_ERROR operation=allocate bytes=%llu status=%d\n",piece,rc);return rc;}
  rc=mos_role_gpu_map(id,pool->va+placed,&map);
  if(rc){pr_err("MODEL_POOL_ERROR operation=map bytes=%llu va=%llx status=%d\n",piece,pool->va+placed,rc);
   if(mos_role_object_free(id))role_runtime_fault();return rc;}
  struct joint_object *p=&o->pool_pieces[o->pool_piece_count++];
  *p=(struct joint_object){.id=id,.bytes=piece,.va=pool->va+placed,.map=map,.tier=1};
  placed+=piece;
 }
 /* The last piece becomes the pool's own Object. */
 if(o->pool_piece_count) {
  struct joint_object *last=&o->pool_pieces[--o->pool_piece_count];
  pool->id=last->id;pool->map=last->map;pool->tier=1;
  for(u32 n=0;n<o->pool_piece_count;n++){rc=joint_wait_map(o->pool_pieces[n].map);if(rc)return rc;}
 }
 u64 budget=placed;
 for(u32 n=0;n<ranked;n++) {
  if(!o->expert_profile[n])continue;
  u32 key=o->expert_profile[n]-1,layer=key/image->experts;
  u64 bytes=ALIGN(o->layers[layer].format->blob_bytes,4096);
  if(bytes>budget-pool->bytes)continue;
  u32 slot=o->expert_slots++;
  o->expert_targets[slot]=key;o->expert_layers[slot]=layer;o->expert_offsets[slot]=pool->bytes;
  pool->bytes+=bytes;o->gpu_layer_slots[layer]++;
 }
 pr_info("ROLE_FLASH_VRAM_POOL bytes=%llu slots_bytes=%llu pieces=%u\n",placed,pool->bytes,o->pool_piece_count+(placed?1:0));
 /* bytes is the mapped span: every piece is freed through the pool. */
 pool->bytes=placed;
 if(!placed){int rc2=mos_role_gpu_va_release(pool->lease);pool->lease=0;pool->va=0;return rc2;}
 o->instance.binding.plan.cache_base=pool->va;
 return 0;
}
/* Immutable upload/download descriptors never rewrite fetched commands. */
static u64 expert_copy_stride(void) {return ALIGN(17*sizeof(u32),sizeof(u64));}

static int expert_stage_start(struct joint_owner *o) {
 struct joint_object *stage=&o->expert_stage;
 o->expert_command_offset=o->expert_stride;
 for(u32 layer=0;o->expert_slots&&layer<ARRAY_SIZE(o->layers);layer++)
  o->expert_command_offset+=ALIGN(o->layers[layer].format->blob_bytes,4096);
 o->placement_command_offset=o->expert_command_offset+ALIGN((u64)o->expert_slots*3*expert_copy_stride(),4096);
 /* A batch's mutable commands never overwrite the immutable warm uploads.
  * This same owner-held RAM object outlives every exact placement ticket. */
 stage->bytes=o->placement_command_offset+ALIGN((ARRAY_SIZE(o->placement_copies)*11+6)*sizeof(u32),4096);
 int rc=mos_role_ram_alloc(2,stage->bytes,4096,&stage->id);if(rc)return rc;
 stage->cpu=mos_owner_ram_address(stage->id,stage->bytes);
 if(!stage->cpu)return -EINVAL;
 rc=mos_role_gpu_va_acquire(stage->bytes,4096,&stage->lease,&stage->va);if(rc)return rc;
 u64 offset=o->expert_stride;
 for(u32 layer=0;o->expert_slots&&layer<ARRAY_SIZE(o->layers);layer++) {
  u64 bytes=o->layers[layer].format->blob_bytes;
  o->expert_spare[layer]=(struct mos_expert_backing){stage->id,(u8 *)stage->cpu+offset,bytes,stage->va+offset,offset};
  offset+=ALIGN(bytes,4096);
 }
 for(u32 slot=0;slot<o->expert_slots;slot++) {
  u64 gpu=o->expert_pool.va+o->expert_offsets[slot];
  u64 bytes=ALIGN(o->layers[o->expert_layers[slot]].format->blob_bytes,4096);
  u64 release=o->frame.va+o->release_offset+o->copy_release_offset;
  struct mos_native_dma copy={stage->va,gpu,release,bytes,1};
  u32 *commands=(void *)((u8 *)stage->cpu+o->expert_command_offset+(u64)slot*3*expert_copy_stride());
  rc=mos_native_dma_pushbuffer(&copy,commands);if(rc)return rc;
 }
 return mos_role_gpu_map(stage->id,stage->va,&stage->map);
}
static int expert_ram_start(struct joint_owner *o) {
 u64 headroom[2];int rc=mos_request_memory_headroom(headroom);if(rc)return rc;
#if defined(MOS_MODEL_DESCRIPTION)
 headroom[0]+=offload_image_description.context*sizeof(u32);
#endif
 /* Per-model budget (quote 186): leave other models' pending whole-Image
  * materialization. Streamed disk length is not RAM; live activation objects
  * are already reflected in the allocator's free extents below. */
 u64 others=role_image_activation_ram_bytes();
 u64 alignment=2ULL<<20,free=mos_role_memory_aligned_ram_bytes(alignment);
 u64 budget=free>headroom[0]+others?free-headroom[0]-others:0;
 o->instance.experts.group=&o->instance.tier.group;
 const struct mos_strata_tier_image *image=o->instance.binding.image;
 bool progress;
 do {
  progress=false;
  for(u32 l=0;l<image->layers;l++) {
   u64 n=o->layers[l].format->blob_bytes,slots=o->layers[l].ram_slots;
   u64 bytes=ALIGN((slots+1)*n,alignment)-ALIGN(slots*n,alignment);
   if(slots+o->gpu_layer_slots[l]<image->experts&&bytes<=budget) {
    o->layers[l].ram_slots++;budget-=bytes;progress=true;
   }
  }
 }while(progress);
 for(u32 l=0;l<image->layers;l++)o->ram_remaining+=(u64)o->layers[l].ram_slots*o->layers[l].format->blob_bytes;
 pr_info("ROLE_FLASH_RAM_BUDGET free=%llu request_headroom=%llu other_models=%llu experts=%llu\n",
  free,headroom[0],others,o->ram_remaining);
 return 0;
}
/* Bind typed views over actual physical extents. Large free regions contribute
 * together; no single physical extent has to hold the entire RAM tier. */
static int expert_ram_error(struct joint_owner *o,const char *operation,int rc) {
 pr_err("MODEL_POOL_ERROR tier=ram bank=%u operation=%s bytes_requested=%llu largest_free=%llu status=%d\n",
  o->ram_cursor,operation,o->ram_request,mos_role_memory_largest_ram_bytes(2ULL<<20),rc);return rc;
}
static int expert_ram_poll(struct joint_owner *o) {
 if(!o->ram_remaining) {
  int rc=mos_expert_set_backing(&o->instance.experts,o->expert_backing,o->ram_banks);
  return rc?rc:1;
 }
 if(o->ram_cursor>=ARRAY_SIZE(o->expert_ram))return expert_ram_error(o,"metadata",-ENOSPC);
 struct joint_object *pool=o->expert_ram+o->ram_cursor;
 int rc;
 if(!pool->bytes) {
  u64 largest=mos_role_memory_largest_ram_bytes(2ULL<<20)&~((2ULL<<20)-1);
  u64 bytes=min_t(u64,ALIGN(o->ram_remaining,2ULL<<20),largest);o->ram_request=bytes;
  if(!bytes)return expert_ram_error(o,"physical_extent",-ENOSPC);
  const struct mos_expert_backing extent={.bytes=bytes};
  struct mos_expert_cursor planned=o->ram_layout;
  if(!mos_expert_set_pack(&o->instance.experts,&planned,&extent,0))return expert_ram_error(o,"member_extent",-ENOSPC);
  rc=mos_role_ram_alloc(2,bytes,2ULL<<20,&pool->id);if(rc)return expert_ram_error(o,"allocate",rc);
  pool->bytes=bytes;o->ram_banks=o->ram_cursor+1;
  pool->cpu=mos_owner_ram_address(pool->id,pool->bytes);if(!pool->cpu)return expert_ram_error(o,"cpu_view",-EINVAL);
  rc=mos_role_gpu_va_acquire(pool->bytes,2ULL<<20,&pool->lease,&pool->va);if(rc)return expert_ram_error(o,"reserve_va",rc);
  rc=mos_role_gpu_map(pool->id,pool->va,&pool->map);
  return rc?expert_ram_error(o,"map",rc):0;
 }
 rc=mos_role_gpu_poll(pool->map);if(rc!=1)return rc<0?expert_ram_error(o,"map_fence",rc):0;
 pr_info("ROLE_FLASH_RAM_MAPPING bank=%u bytes=%llu granule=%d\n",o->ram_cursor,pool->bytes,mos_role_gpu_mapping_granule(pool->map));
 struct mos_expert_backing *backing=o->expert_backing+o->ram_cursor;
 *backing=(struct mos_expert_backing){pool->id,pool->cpu,pool->bytes,pool->va,0};
 o->ram_remaining-=mos_expert_set_pack(&o->instance.experts,&o->ram_layout,backing,0);
 o->ram_cursor++;return 0;
}
static u64 expert_copy_push(struct joint_owner *o,u32 slot,u32 direction) {
 return o->expert_stage.va+o->expert_command_offset+((u64)slot*3+direction)*expert_copy_stride();
}
static void expert_publish(struct joint_owner *o,u32 slot,u32 key) {
 struct mos_strata_residency *r=o->residency+key;
 r->flags=MOS_MEMORY_GPU|MOS_MEMORY_DISK;r->slot=slot;r->gpu_va=o->expert_pool.va+o->expert_offsets[slot];
 r->gpu_offset=o->expert_offsets[slot];r->gpu_allocation=o->expert_pool.id.slot;o->expert_keys[slot]=key+1;
}
static int expert_placement_cpu(void *opaque,mos_u32 child) {
 struct joint_owner *o=opaque;if(child)return -EINVAL;
 int rc=mos_strata_tier_slots(&o->instance.tier,
  o->instance.binding.io.gpu_slots,o->instance.binding.io.slot_bytes);
 if(!rc)rc=mos_dispatch_publish_placement(o->instance.dispatch,o->instance.binding.plan.cache_base);
 return o->placement_error=rc;
}
static int expert_policy_candidate(const void *context,mos_mem_u32 index,mos_mem_u64 *key) {
 const struct joint_owner *o=context;const struct mos_expert_entry *entry=o->entries+index;
 if(entry->state!=MOS_EXPERT_ENTRY_READY)return 0;
 *key=(u64)entry->layer*o->instance.binding.image->experts+entry->expert;return 1;
}
/* Owner changes only policy data between device/Move windows. The policy's
 * knobs come from the Image's table for that kind; every field the caller
 * then sets through the control path stays set until the next change. */
static const char *const joint_policy_names[]={"frequency","lru","static","strata"};
static void joint_policy_adopt(struct joint_owner *o,mos_u32 kind) {
 const struct mos_policy_hooks *hooks=mos_policy_find(kind);
 struct mos_policy_table *t=&o->policy;
 t->hooks=hooks;t->name=hooks?joint_policy_names[kind]:"static";t->windows=0;t->slot_windows=false;
 t->state=0;t->score_context=0;t->score=0;t->min_gain=0;t->move_limit=0;t->observe_each_step=false;
 if(kind==MOS_POLICY_STRATA) {
  o->strata_policy=(struct mos_strata_policy_state){&mos_image_strata_policy,o->priorities,ARRAY_SIZE(o->priorities),
   o->strata_candidates,o->strata_candidate_indices,o->strata_victims,o->strata_order,
   ARRAY_SIZE(o->strata_candidates),ARRAY_SIZE(o->strata_victims),
   o->strata_pairs,o->strata_chosen,ARRAY_SIZE(o->strata_pairs),0,0,0,false};
  o->strata_policy.config=&mos_image_strata_policy;
  /* The tier's own defaults apply where the caller left a knob unset (0); a
   * knob already set survives a policy change, so the control path can state
   * the policy and its fields in either order. */
  t->state=&o->strata_policy;t->min_gain=mos_image_strata_policy.min_gain;t->observe_each_step=true;
 } else if(kind!=MOS_POLICY_STATIC) {
  t->state=&o->frequency;t->score=kind==MOS_POLICY_LRU?mos_policy_recency_score:mos_policy_frequency_score;
  t->score_context=kind==MOS_POLICY_LRU?(const void *)&o->instance.tier.group:(const void *)&o->frequency;
  t->min_gain=kind==MOS_POLICY_LRU?0:o->frequency.config->min_gain;
  if(!t->move_limit)t->move_limit=o->frequency.config->move_limit;
 } else {
  /* Static keeps the current profile: no plan, no moves. */
  t->min_gain=0;
 }
}
FLASH_API const char *mos_strata_model_policy_name(void *model) {
 const struct joint_owner *o=model;return o&&o->policy.name?o->policy.name:"static";
}
FLASH_API int mos_strata_model_policy_get(void *model,mos_u64 *out,u32 count) {
 const struct joint_owner *o=model;if(!o||!out||count<8)return -EINVAL;
 out[0]=o->policy.cpu_share_permille;out[1]=o->policy.cpu_task_wave;out[2]=o->policy.use_copy_channel;
 out[3]=o->policy.tier_interval;out[4]=o->policy.tier_interval_slots;out[5]=o->policy.swap_budget;
 out[6]=o->policy.move_limit;out[7]=o->policy.tier_floor;
 if(count>8)out[8]=o->policy.prefill_resident_prefix;
 if(count>9)out[9]=o->policy.device_wait_mode;
 return 0;
}
FLASH_API int mos_strata_model_policy(void *model,mos_u32 kind) {
 struct joint_owner *o=model;if(!o)return -EINVAL;
 if(kind>MOS_POLICY_STRATA||!mos_policy_find(kind))return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->placement_move.active)return -EBUSY;
 joint_policy_adopt(o,kind);return 0;
}
/* Set one knob of the Instance's policy table (the control path's form of
 * item 3b): the mechanism below reads the field, never a kind. */
FLASH_API int mos_strata_model_policy_knob(void *model,mos_u32 knob,mos_u64 value) {
 struct joint_owner *o=model;if(!o)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->placement_move.active)return -EBUSY;
 switch(knob) {
 case MOS_POLICY_KNOB_INTERVAL:o->policy.tier_interval=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_INTERVAL_SLOTS:o->policy.tier_interval_slots=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_SWAP_BUDGET:o->policy.swap_budget=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_MOVE_LIMIT:o->policy.move_limit=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_TIER_FLOOR:o->policy.tier_floor=value;break;
 case MOS_POLICY_KNOB_CPU_SHARE:o->policy.cpu_share_permille=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_CPU_WAVE:o->policy.cpu_task_wave=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_COPY_CHANNEL:o->policy.use_copy_channel=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_RESIDENT_PREFIX:
  if(value>1)return -EINVAL;
  o->policy.prefill_resident_prefix=(mos_mem_u32)value;break;
 case MOS_POLICY_KNOB_DEVICE_WAIT_MODE:
  if(value>2)return -EINVAL;
  o->policy.device_wait_mode=(mos_mem_u32)value;break;
 default:return -EINVAL;
 }
 return 0;
}
/* Strata's adaptive tier (generate.cpp adapt(), expert_source.cpp usage):
 * every routed entry of every window adds one to its Expert's usage; after
 * every 4th window, in each layer the non-resident Experts with usage >= 2,
 * best first, replace the layer's least used resident ones while the gain
 * stays >= 1.5; the 96 largest gains across layers run, then usage decays
 * by 0.7. Usage is Q32 like the frequency scores; counts are never reset. */
#define STRATA_ADAPT_EVERY 4U
#define STRATA_ADAPT_EVERY_SLOTS 2U   /* slot windows (several requests): the Expert set moves faster, every 4 rows route more Experts */
#define STRATA_ADAPT_FLOOR_SLOTS (1ULL<<32)
#define STRATA_ADAPT_SWAPS 96U
#define STRATA_ADAPT_FLOOR (2ULL<<32)
#define STRATA_ADAPT_MIN_GAIN (3ULL<<31)
/* The policy view of this Instance's tier: the mechanism supplies the
 * geometry and the candidate walk; the policy owns every decision. */
static void joint_policy_view(struct joint_owner *o,struct mos_policy_view *v) {
 *v=(struct mos_policy_view){.group=&o->instance.tier.group,.slot_keys=o->expert_keys,
  .slot_rows=o->expert_layers,.slot_count=o->expert_slots,.candidate_count=o->instance.experts.capacity,
  .context=o,.candidate=expert_policy_candidate,
  .score_context=o->policy.score_context,.score=o->policy.score,.min_gain=o->policy.min_gain};
}
/* The mechanism: hand this Step's routed counts to the policy table and report
 * whether a plan is due. A table that observes every Step (the adaptive tier)
 * folds fresh counts into its scores; the others are handed the accumulated
 * counts only when their interval comes up. Each handoff drains the pending
 * residency counters, while the policy keeps its own decaying history. */
static int joint_policy_observe(struct joint_owner *o) {
 struct mos_policy_table *t=&o->policy;
 const struct mos_frequency_config *config=o->frequency.config;
 mos_mem_u32 interval=t->tier_interval?t->tier_interval:config->interval;
 struct mos_policy_view view;o->policy_moves=0;
 joint_policy_view(o,&view);
 u64 begin=role_now_ns();
 int rc=mos_policy_observe_group(t,&view,o->observations,ARRAY_SIZE(o->observations),interval);
 o->placement_observe_ns+=role_now_ns()-begin;
 if(rc>0)o->placement_rounds++;
 return rc;
}
/* A layer's spare RAM view rotates with its cache entry after the CE fence.
 * Download the victim into the spare, then upload directly from the pinned
 * candidate alias. Only descriptors exchange; no CPU payload staging/copy.
 * Every parent Object/mapping remains owned until cache/graph retirement. */
static int expert_placement_poll(struct joint_owner *o) {
 int rc;u8 *release=(u8 *)o->frame.cpu+o->release_offset;
 if(!o->expert_slots)return 1;
 switch(o->placement_phase) {
 case EXPERT_PLACE_SELECT: {
  struct mos_policy_row rows[ARRAY_SIZE(o->layers)];struct mos_policy_view view;
  u32 limit=o->policy.move_limit?o->policy.move_limit:o->frequency.config->move_limit;
  u32 items=0;o->placement_count=0;joint_policy_view(o,&view);
  while(o->policy_moves+o->placement_count<limit&&o->placement_count<ARRAY_SIZE(o->placement_pairs)) {
   struct mos_policy_move move;
   if(o->placement_has_pending){move=o->placement_pending;o->placement_has_pending=false;rc=1;}
   else {
    u64 begin=role_now_ns();
    rc=o->policy.hooks->plan(&o->policy,&view,~0ULL,rows,ARRAY_SIZE(o->layers),&move);
    o->placement_plan_ns+=role_now_ns()-begin;
   }
   if(rc<0)return rc;if(!rc)break;
   /* Re-check each policy pair against the live tier, as before. */
   if(move.candidate>=o->instance.experts.capacity||move.key>=ARRAY_SIZE(o->residency)||move.slot>=o->expert_slots||
      o->entries[move.candidate].state!=MOS_EXPERT_ENTRY_READY||
      (u64)o->entries[move.candidate].layer*o->instance.binding.image->experts+o->entries[move.candidate].expert!=move.key||
      (o->residency[move.key].flags&MOS_STRATA_GPU)||o->residency[move.key].readers||
      o->residency[move.key].moving){if(o->placement_count)break;return 0;}
   u32 layer=o->entries[move.candidate].layer;bool repeated=false;
   for(u32 n=0;n<o->placement_count;n++)
    if(o->entries[o->placement_pairs[n].candidate].layer==layer){repeated=true;break;}
   /* A layer has ONE spare. Preserve policy order and rotate that spare only
    * after this fence; never batch two downloads into the same RAM view. */
   if(repeated){o->placement_pending=move;o->placement_has_pending=true;break;}
   u32 old=o->expert_keys[move.slot];
   o->placement_pairs[o->placement_count++]=(struct expert_placement_pair){move.candidate,move.slot,move.key,old};
   struct mos_group *group=&o->instance.tier.group;
   struct mos_move_item *item=o->placement_items+items++;
   *item=(struct mos_move_item){.group=group,.key=move.key,.target=o->residency[move.key]};
   struct mos_residency *target=&item->target;
   target->flags=MOS_MEMORY_GPU|MOS_MEMORY_DISK;target->slot=move.slot;
   target->gpu_va=o->expert_pool.va+o->expert_offsets[move.slot];
   target->gpu_offset=o->expert_offsets[move.slot];target->gpu_allocation=o->expert_pool.id.slot;
   target->cpu=0;target->ram_gpu_va=0;target->ram_allocation=0;target->ram_offset=0;
   if(old) {
    item=o->placement_items+items++;
    *item=(struct mos_move_item){.group=group,.key=old-1,.target=o->residency[old-1]};
    target=&item->target;target->flags=MOS_MEMORY_RAM|MOS_MEMORY_DISK;target->slot=-1;target->gpu_va=0;
    const struct mos_expert_backing *spare=o->expert_spare+layer;
    target->cpu=(u64)(unsigned long)spare->ram;target->ram_allocation=spare->object.slot;
    target->ram_offset=spare->offset;target->ram_gpu_va=spare->gpu;
   }
  }
  if(!o->placement_count){o->placement_phase=EXPERT_PLACE_REFRESH;return 0;}
  rc=mos_move_begin(&o->placement_move,o->placement_items,items);if(rc)return rc;
  o->placement_batch_max=max_t(u32,o->placement_batch_max,o->placement_count);
  o->placement_phase=EXPERT_PLACE_POST;return 0;
 }
 case EXPERT_PLACE_REFRESH:
  o->placement_error=0;o->placement_cpu_ticket=0;
  o->placement_refresh_begin=role_now_ns();
  rc=mos_offload_coordinator_post(expert_placement_cpu,o,&o->placement_cpu_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_cpu_ticket)return 0;
  if(rc)return rc;o->placement_phase=EXPERT_PLACE_REFRESH_POLL;return 0;
 case EXPERT_PLACE_REFRESH_POLL:
  rc=mos_offload_coordinator_poll(o->placement_cpu_ticket);if(!rc)return 0;
  if(rc!=1)return rc;if(o->placement_error)return o->placement_error;
  o->placement_refresh_ns+=role_now_ns()-o->placement_refresh_begin;
  o->placement_cpu_ticket=0;o->placement_phase=EXPERT_PLACE_SELECT;return 1;
 case EXPERT_PLACE_POST: {
  u32 count=0;u64 tail=o->frame.va+o->release_offset+o->copy_release_offset;
  for(u32 n=0;n<o->placement_count;n++) {
   const struct expert_placement_pair *pair=o->placement_pairs+n;
   const struct mos_expert_entry *entry=o->entries+pair->candidate;
   const struct mos_expert_backing *spare=o->expert_spare+entry->layer;
   u64 gpu=o->expert_pool.va+o->expert_offsets[pair->slot];
   if(entry->bytes>~(u32)0)return -E2BIG;
   if(pair->old)o->placement_copies[count++]=(struct mos_native_dma){gpu,spare->gpu,tail,entry->bytes,1};
   o->placement_copies[count++]=(struct mos_native_dma){entry->gpu,gpu,tail,entry->bytes,1};
  }
  u64 push=o->expert_stage.va+o->placement_command_offset;
  u32 *commands=(void *)((u8 *)o->expert_stage.cpu+o->placement_command_offset);
  /* Ordered, NOT pipelined: a victim download must complete before its GPU
   * source is overwritten. Only the complete batch emits the SYS release. */
  rc=mos_native_dma_batch_pushbuffer(o->placement_copies,count,commands,
   (o->expert_stage.bytes-o->placement_command_offset)/sizeof(*commands),&o->expert_batch_words);if(rc)return rc;
  o->placement_dma_ticket=0;o->placement_dma_begin=role_now_ns();
  rc=mos_native_post(&o->channel,push,o->expert_batch_words,(u32 *)(release+o->copy_release_offset),1,&o->placement_dma_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_dma_ticket)return 0;
  if(rc){if(o->placement_dma_ticket)o->placement_phase=EXPERT_PLACE_POLL;return rc;}o->placement_posts++;o->placement_phase=EXPERT_PLACE_POLL;return 0;
 }
 case EXPERT_PLACE_POLL:
  rc=mos_native_poll(&o->channel,o->placement_dma_ticket);if(rc!=1)return rc;
  o->placement_dma_ns+=role_now_ns()-o->placement_dma_begin;
  o->placement_dma_ticket=0;o->placement_phase=EXPERT_PLACE_COMMIT;return 0;
 case EXPERT_PLACE_COMMIT: {
  u64 begin=role_now_ns();
  for(u32 n=0;n<o->placement_count;n++) {
   const struct expert_placement_pair *pair=o->placement_pairs+n;
   struct mos_expert_entry *entry=o->entries+pair->candidate;
   if(pair->old) {
    rc=mos_expert_set_exchange(&o->instance.experts,pair->candidate,
     (pair->old-1)%o->instance.binding.image->experts,o->expert_spare+entry->layer);if(rc)return rc;
   } else {entry->state=MOS_EXPERT_ENTRY_EMPTY;entry->age=0;entry->selected=0;}
  }
  /* No reader resumes between entry exchange and this complete publication. */
  rc=mos_move_finish(&o->placement_move,0);if(rc)return rc;
  for(u32 n=0;n<o->placement_count;n++) {
   const struct expert_placement_pair *pair=o->placement_pairs+n;
   u64 bytes=o->entries[pair->candidate].bytes;
   o->tier_moves++;o->tier_bytes_in+=bytes;if(pair->old)o->tier_bytes_out+=bytes;
   o->expert_keys[pair->slot]=pair->key+1;
  }
  o->placement_commit_ns+=role_now_ns()-begin;
  o->policy_moves+=o->placement_count;o->placement_count=0;
  o->placement_phase=EXPERT_PLACE_SELECT;return 0;
 }
 default:return -EINVAL;
 }
}
/* Unmap/MMU retirement is polled before releasing either object's backing. */
static int expert_pool_retire(struct joint_owner *o) {
 /* Extra pool pieces first, inside the pool's still-held VA lease. */
 while(o->pool_piece_count) {
  int rc=joint_object_retire(&o->pool_pieces[o->pool_piece_count-1]);if(rc)return rc;
  o->pool_piece_count--;
 }
 for(u32 n=0;n<2+o->ram_banks;n++) {
  struct joint_object *object=n==0?&o->expert_pool:n==1?&o->expert_stage:o->expert_ram+n-2;if(!object->bytes)continue;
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
 struct joint_owner *o=mos_owner_ram_address(id,bytes);if(!o)return -EINVAL;memset(o,0,sizeof(*o));o->id=id;
 o->frequency=(struct mos_frequency_state){&mos_image_frequency_policy,o->priorities,ARRAY_SIZE(o->priorities)};
 o->policy=(struct mos_policy_table){.cpu_share_permille=mos_image_policy_knobs.cpu_share_permille,
  .cpu_task_wave=mos_image_policy_knobs.cpu_task_wave,.use_copy_channel=mos_image_policy_knobs.use_copy_channel,
  .prefill_resident_prefix=mos_image_policy_knobs.prefill_resident_prefix};
 joint_policy_adopt(o,mos_image_policy_knobs.kind);*out=o;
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
 struct joint_owner *o=owner;
 u32 workers=o->instance.binding.ops.workers;
 if(!count)return 0;
 /* Row workers stay up for the whole Step: each layer has several row phases. */
 if(o->workers_active!=workers) {
  if(mos_offload_workers(workers,role_next_boundary()))return -117;
  o->workers_active=workers;
 }
 u64 t0=role_now_ns();
 int rc=mos_offload_tasks(owner,context,count,fn);
 u64 dt=role_now_ns()-t0;
 o->task_calls++;o->task_ns+=dt;o->task_rows+=count;if(dt>o->task_max_ns)o->task_max_ns=dt;
 o->task_hist[dt<10000?0:dt<20000?1:dt<50000?2:dt<100000?3:dt<200000?4:5]++;
 return rc;
}
static int joint_workers_park(struct joint_owner *o) {
 if(!o->workers_active)return 0;
 if(mos_offload_workers(0,role_next_boundary()))return -117;
 o->workers_active=0;return 0;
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
  rc=mos_text_model_init(o->text,o->text_meta.bytes,&memory,o->text_json,MOS_STRATA_TEXT_BYTES,4);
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
/* Bounded zero source reused by device-initialization copy Ops. */
static u64 joint_zero_chunk_bytes(void) {return 4ULL<<20;}
static int joint_device_initialize(struct joint_owner *o) {
 if(joint_device.ready)return 0;int rc;
 rc=joint_object_new(&joint_device.local,1,strata_graph_context.local_bytes,2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.valid,1,ALIGN(strata_graph_context.valid_bytes,2ULL<<20),2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.headers,0,strata_graph_context.pool_bytes,2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&joint_device.samplers,0,strata_graph_context.pool_bytes,2ULL<<20);if(rc)return rc;
 struct joint_object *zero=&joint_device.zero;
 rc=joint_object_new(zero,0,joint_zero_chunk_bytes(),2ULL<<20);if(rc)return rc;
 /* The reset's zero source in VRAM: a session reset then copies device to device, not over PCIe. */
 rc=joint_object_new(&joint_device.zero_dev,1,joint_zero_chunk_bytes(),2ULL<<20);if(rc)return rc;
 /* Keep the already fetched CE pushbuffer away from the later CPU-written
  * model/context commands. A completed CE release does not invalidate GPU
  * command/L2 fetch state for an overlapping RAM address. No extra object. */
 u32 *commands=(void *)((u8 *)o->frame.cpu+o->qb+o->command_bytes);u32 words=0,value=0;u64 signal=o->frame.va+o->release_offset;
 struct joint_object *objects[]={&joint_device.local,&joint_device.valid,&joint_device.zero_dev};
 for(unsigned k=0;k<3;k++)for(u64 at=0;at<objects[k]->bytes;) {
  u32 n=min_t(u64,zero->bytes,objects[k]->bytes-at);if(words+17>o->init_command_bytes/sizeof(*commands))return -ENOSPC;
  struct mos_native_dma copy={zero->va,objects[k]->va+at,signal,n,++value};
  rc=mos_native_dma_pushbuffer(&copy,commands+words);if(rc)return rc;words+=17;at+=n;
 }
 u64 ticket;rc=mos_native_post(&o->channel,o->frame.va+o->qb+o->command_bytes,words,(u32 *)((u8 *)o->frame.cpu+o->release_offset),value,&ticket);if(rc)return rc;
 rc=joint_native_wait(o,ticket,10000000000ULL);if(rc)return rc;
 joint_device.ready=true;
 pr_info("ROLE_STRATA_JOINT_DEVICE local_bytes=%llu valid_bytes=%llu texture_bytes=%llu zero_copy_ops=%u fenced=1 device_owned=1\n",
  joint_device.local.bytes,joint_device.valid.bytes,joint_device.headers.bytes+joint_device.samplers.bytes,value);
 return 0;
}
#define JOINT_SPACE(n) do{if((n)>capacity-at)return -ENOSPC;}while(0)
#define JOINT_REG(m,v) do{JOINT_SPACE(2);p[at++]=0x20012000U|((m)/4);p[at++]=(u32)(v);}while(0)
/* Register state belongs to the GPU context. Retain it across consecutive
 * Programs and prompt launches from this Model; another producer
 * invalidates the provenance. Returns the words written. */
static int joint_context_registers(struct joint_owner *o,u32 *p,u32 capacity) {
 u32 at=0;
 if(!o->context_current) {
 JOINT_REG(0,0xcec0);JOINT_REG(0x288,strata_graph_context.qmd_version);JOINT_REG(0x310,strata_graph_context.spa_version);
 JOINT_REG(0x7ac,strata_graph_context.texture_version);
 JOINT_REG(0x2a0,strata_graph_context.shared_window>>32);JOINT_REG(0x2a4,strata_graph_context.shared_window);
 JOINT_REG(0x7b0,strata_graph_context.local_window>>32);JOINT_REG(0x7b4,strata_graph_context.local_window);
 JOINT_REG(0x790,joint_device.local.va>>32);JOINT_REG(0x794,joint_device.local.va);
 JOINT_REG(0x2e4,strata_graph_context.local_size_hi);JOINT_REG(0x2e8,strata_graph_context.local_size_lo);JOINT_REG(0x2ec,strata_graph_context.local_count);
 JOINT_REG(0x200,joint_device.valid.va>>32);JOINT_REG(0x204,joint_device.valid.va);JOINT_REG(0x208,strata_graph_context.valid_bytes);
 JOINT_REG(0x1574,joint_device.headers.va>>32);JOINT_REG(0x1578,joint_device.headers.va);JOINT_REG(0x157c,strata_graph_context.header_limit);
 JOINT_REG(0x155c,joint_device.samplers.va>>32);JOINT_REG(0x1560,joint_device.samplers.va);JOINT_REG(0x1564,strata_graph_context.sampler_limit);
 /* CWD reference counters belong to the adopted device context, not this
  * model. Native fixtures/Steps already used group63; a model binding
  * must not rewind another context's scheduler initialization.
  * Keep inherited scheduler accounting while rebinding model storage. */
 
 /* NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT is bit12.
  * Bit2 is reserved, not the report semaphore FLUSH_DISABLE flag. The
  * retained source prefill also emits 0x1000 for this method. */
 JOINT_REG(0x1698,1U<<12);
 }
 return at;
}
static int joint_context_prefix(struct joint_owner *o,u32 *p,u32 capacity) {
 int head=joint_context_registers(o,p,capacity);if(head<0)return head;
 u32 at=head;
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
 u32 words=o->submissions[0].words;
 for(u32 cursor=0;cursor<words;){
  u32 h=work[cursor],op=h>>29,sub=(h>>13)&7,method=(h&0x1fff)*4,n=(h>>16)&0x1fff;
  if(!h){cursor++;continue;}
  if(op==4){
   if(sub==1&&method==0x2b4){JOINT_REG(0x2b4,n);JOINT_REG(0x2c0,8);}
   cursor++;continue;
  }
  for(u32 k=0;k<n;k++){
   u32 m=method+4*(op==1?k:op==5?(k?1:0):0);
   if(sub==1&&m==0x2b4){JOINT_REG(0x2b4,work[cursor+1+k]);JOINT_REG(0x2c0,8);}
  }
  cursor+=n+1;
 }
 JOINT_REG(0x21c,0x1011);
#undef JOINT_REG
#undef JOINT_SPACE
 return at;
}
/* Rebuild only after the prior MODEL, native tail and CPU window fences.
 * The GPU mutates dependency state in QMDs; a Request's next Step receives
 * fresh descriptors while its Tensor, KV, programs and PLE history stay owned. */
/* The Image's Program of this kind with the fewest rows that still holds the
 * Step's rows. Row count selects the template; no shape is assumed. */
static const struct strata_graph_template *joint_template(u32 kind,u32 rows) {
 const struct strata_graph_template *best=NULL;
 for(u32 n=0;n<ARRAY_SIZE(strata_graph_templates);n++) {
  const struct strata_graph_template *t=strata_graph_templates+n;
  if(t->kind==kind&&t->rows>=rows&&(!best||t->rows<best->rows))best=t;
 }
 return best;
}
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
static int joint_wait_prepare(struct joint_owner *o,const struct strata_graph_template *t) {
 if(!t->wait_count || !mos_policy_device_wait(&o->policy,
    mos_owner_peer_requests && mos_owner_peer_requests()))return 0;
 if(t->wait_count>ARRAY_SIZE(o->wait_cuts))return -ENOSPC;
 /* Only the bounded 0..layers handshake owned by window.c is admitted.
  * Live CB values follow slot switching; no captured flag address is copied
  * into a runtime wait. These Images and mappings outlive the MODEL fence. */
 const struct mos_strata_live_io *io=&o->instance.binding.io;
 for(u32 n=0;n<t->wait_count;n++) {
  const struct strata_wait_source *w=t->waits+n;
  struct mos_data_view args,flag;
  if(mos_data_image_view(&o->controls,w->parameters,12,&args))goto declined;
  u64 address;u32 value;memcpy(&address,args.cpu,8);memcpy(&value,(u8 *)args.cpu+8,4);
  if(mos_data_image_view(o->load_data,address,4,&flag) ||
     (flag.cpu!=(const void *)io->flag && flag.cpu!=(const void *)io->a && flag.cpu!=(const void *)io->b) ||
     !value || value>o->instance.binding.image->layers ||
     o->instance.binding.image->layers>=1U<<31 ||
     READ_ONCE(*(volatile u32 *)flag.cpu)>o->instance.binding.image->layers)goto declined;
  /* The owner advances these three handshake flags one layer at a time.
   * A later layer's host wait must not block publication of an earlier one. */
  if(n && o->wait_cuts[n-1].value>value)goto declined;
  o->wait_cuts[n]=(struct mos_native_wait_cut){w->producer,w->consumer,address,value,w->mode};
 }
 /* Make room backwards, preserving all original publications and tails.
  * Every cut's complete ancestry was assigned to this publication at build. */
 u64 bytes=0;
 for(u32 p=0;p<t->source->count;p++) {
  u32 count=0;for(u32 n=0;n<t->wait_count;n++)count+=t->waits[n].publication==p;
  bytes+=ALIGN((u64)o->submissions[p].words*4+(u64)count*80,8);
 }
 if(bytes>o->command_bytes-4096)return -ENOSPC;
 u8 *commands=(u8 *)o->frame.cpu+o->qb+4096;
 for(u32 p=t->source->count;p--;) {
  struct mos_strata_graph_submission *s=o->submissions+p;
  u32 count=0;for(u32 n=0;n<t->wait_count;n++)count+=t->waits[n].publication==p;
  bytes-=ALIGN((u64)s->words*4+(u64)count*80,8);
  memmove(commands+bytes,(u8 *)o->frame.cpu+(s->push-o->frame.va),(u64)s->words*4);
  s->push=o->frame.va+o->qb+4096+bytes;
 }
 u32 signal_index=0;
 for(u32 p=0;p<t->source->count;p++) {
  u32 count=0;
  /* Metadata is topological; compact this publication's live operands. */
  struct mos_native_wait_cut *selected=o->wait_selected;
  for(u32 n=0;n<t->wait_count;n++)if(t->waits[n].publication==p)selected[count++]=o->wait_cuts[n];
  if(!count)continue;
  struct mos_strata_graph_submission *s=o->submissions+p;size_t words;
  u64 signal=o->frame.va+o->release_offset+o->wait_offset+(u64)signal_index*16;
  int rc=mos_native_wait_chain_ranked(o->frame.cpu,t->source->qmd_count,o->qmds.va,
   (void *)((u8 *)o->frame.cpu+(s->push-o->frame.va)),s->words,s->words+(size_t)count*20,
   (u8 *)o->frame.cpu+(signal-o->frame.va),(size_t)count*16,signal,t->ranks,selected,count,&words);
  if(rc)return rc;s->words=words;signal_index+=count;
 }
 o->wait_windows++;o->wait_gates+=signal_index;
 return 0;
declined:
 o->wait_declined++;return 0;
}
#endif
static int joint_frame_prepare(struct joint_owner *o,const struct strata_graph_template *t) {
 const struct mos_strata_frame_source *source=t->source;
 const struct mos_strata_counter_binding *input=t->counter;
 const struct mos_strata_graph_fence *fences=t->fence;
 u32 count=t->counters;
 u64 signal=o->frame.va+o->release_offset;u8 *cpu=o->frame.cpu,*release=cpu+o->release_offset;
 struct mos_strata_frame_target target={.qmds=cpu,.commands=cpu+o->qb+4096,.releases=release+16,.qmd_va=o->qmds.va,.command_va=o->frame.va+o->qb+4096,.release_va=signal+16,
  .qmd_bytes=o->qb,.command_bytes=o->command_bytes-4096,.release_bytes=ARRAY_SIZE(o->submissions)*16,.channel=&o->channel,.submissions=o->submissions,.capacity=ARRAY_SIZE(o->submissions)};
 struct mos_strata_counter_binding counters[MOS_STRATA_GRAPH_COUNTERS_MAX];
 for(u32 n=0;n<count;n++) {
  counters[n]=input[n];counters[n].target=signal+o->counter_offset+n*16;
  o->fences[n]=fences[n];o->fences[n].cpu=release+o->counter_offset+n*16;
 }
 int rc=mos_strata_frame_prepare_counters(source,&target,counters,count);if(rc)return rc;
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
 rc=joint_wait_prepare(o,t);if(rc)return rc;
#endif
 o->step_publications=source->count;o->step_fences=count;return 0;
}
/* Owner-facing post/poll. Context binding, descriptor invalidation and the
 * graph form one Program publication; there is no extra bind Op or fence. */
static int joint_channel_get(struct joint_owner *o) {
 if(o->channel_lease)return 0;
 struct mos_native_aliases aliases;int rc=m3_native_channel_acquire(&aliases,&o->channel_lease);if(rc)return rc;
 struct mos_native_channel_aliases native_aliases;memcpy(&native_aliases,&aliases,sizeof(aliases));
 /* Flash keeps the first channel; another Instance's work on its own
  * channel leaves this channel's bindings in place. */
 u64 epoch=m3_gpu_context_epoch_on(0);
 o->context_current=o->context_bound&&epoch!=~0ULL&&o->context_epoch==epoch;
 return mos_native_channel_init(&o->channel,&native_aliases);
}
/* The copy-engine channel (the boot's third recorded context), leased for the prompt path only: its Expert copies run on their
 * own copy engine while the compute channel works. Best effort: without the context, or when it is busy, the copies stay on
 * the compute channel. */
static int joint_copy_get(struct joint_owner *o) {
 o->prefill.use_cc=false;
 u32 index=m3_native_copy_channel();
 if(!o->policy.use_copy_channel||index==~0U)return 0;
 if(!o->copy_lease) {
  struct mos_native_aliases aliases;
  if(m3_native_channel_acquire_on(index,&aliases,&o->copy_lease)){o->copy_lease=0;return 0;}
  struct mos_native_channel_aliases native_aliases;memcpy(&native_aliases,&aliases,sizeof(aliases));
  if(mos_native_channel_init(&o->copy_channel,&native_aliases)){m3_native_channel_release(o->copy_lease,0);o->copy_lease=0;return 0;}
 }
 o->prefill.use_cc=true;return 0;
}
static int joint_copy_put(struct joint_owner *o) {
 if(o->prefill.cticket||(o->prefill.disk_ticket&&o->prefill.disk_cc))return -EBUSY;
 o->prefill.use_cc=false;
 if(!o->copy_lease)return 0;
 int rc=m3_native_channel_release(o->copy_lease,mos_native_put(&o->copy_channel));
 if(!rc)o->copy_lease=0;
 return rc;
}
static int joint_channel_put(struct joint_owner *o) {
 if(o->prefill.ticket||o->prefill.d2h_wait||(o->prefill.disk_ticket&&!o->prefill.disk_cc))return -EBUSY;
 if(!o->channel_lease)return 0;
 int rc=m3_native_channel_release(o->channel_lease,mos_native_put(&o->channel));
 if(!rc){
  o->channel_lease=0;o->context_bound=o->context_current;
  if(o->context_bound)o->context_epoch=m3_gpu_context_epoch_on(0);
 }
 return rc;
}
/* Owner progress for one Program publication sequence: post, its native
 * tail, then its own MODEL fence, before the next publication is posted. */
static int joint_context_prefix(struct joint_owner *o,u32 *p,u32 capacity);
/* Measurement: each window QMD without a release of its own writes a
 * four-word semaphore (payload, GPU timestamp) when its grid completes.
 * Sorted by completion, each kernel is charged the time since the previous
 * completion; the window span runs from the first to the last. */
static void joint_kprof_arm(struct joint_owner *o,const struct strata_graph_template *t) {
 u32 n=min_t(u32,t->source->qmd_count,o->kprof_qmds);
 memset(o->kprof.cpu,0,(u64)n*16);
 for(u32 k=0;k<n;k++) {
  u32 *w=(u32 *)((u8 *)o->frame.cpu+(u64)k*512);u64 at=o->kprof.va+(u64)k*16;
  if(w[9]||w[15]||w[16]||w[17])continue;
  w[9]=1;w[15]=(u32)at;w[16]=(u32)(at>>32);w[17]=1;
 }
}
static int kprof_completion(u32 x,u32 y,const void *c) {
 const u8 *p=c;u64 a=*(const u64 *)(p+(u64)x*16+8),b=*(const u64 *)(p+(u64)y*16+8);
 return a<b?-1:a>b?1:(x>y)-(x<y);
}
static void joint_kprof_collect(struct joint_owner *o) {
 u32 n=min_t(u32,o->step_template->source->qmd_count,o->kprof_qmds),m=0;
 const u8 *slots=o->kprof.cpu;u32 *order=(u32 *)((u8 *)o->kprof.cpu+(u64)o->kprof_qmds*16);
 for(u32 k=0;k<n;k++)if(READ_ONCE(*(const u64 *)(slots+(u64)k*16+8)))order[m++]=k;
 if(m<2||mos_role_sort_u32(order,m,kprof_completion,slots))return;
 for(u32 i=1;i<m;i++) {
  const u32 *w=(const u32 *)((const u8 *)o->frame.cpu+(u64)order[i]*512);
  u64 program=((u64)(w[33]&0x1fffff)<<32|w[32])<<4;
  u64 delta=*(const u64 *)(slots+(u64)order[i]*16+8)-*(const u64 *)(slots+(u64)order[i-1]*16+8);
  u32 s=0;while(s<o->kstat_count&&o->kstat[s].program!=program)s++;
  if(s==o->kstat_count){if(s==ARRAY_SIZE(o->kstat))continue;o->kstat[o->kstat_count++]=(typeof(o->kstat[0])){program,0,0};}
  o->kstat[s].launches++;o->kstat[s].ns+=delta;
 }
 u64 span=*(const u64 *)(slots+(u64)order[m-1]*16+8)-*(const u64 *)(slots+(u64)order[0]*16+8);
 o->kprof_windows++;o->kprof_kernels+=m;o->kprof_span+=span;
 /* Unified counters: timed kernels, decode windows, and the GPU span from a
  * window's first to its last kernel completion (CPU waits included). */
 o->times[MOS_PROFILE_KERNELS]+=m;o->times[MOS_PROFILE_DEVICE_INTERVALS]++;
 o->times[MOS_PROFILE_DEVICE_NS]+=span;o->times[MOS_PROFILE_DECODE_DEVICE_NS]+=span;
}
static int joint_program_bind(struct joint_owner *o,const struct strata_graph_template *t) {
 int rc=joint_channel_get(o);if(rc)return rc;
 rc=joint_frame_prepare(o,t);if(rc)return rc;
 if(t->kind==STRATA_PROGRAM_WINDOW)joint_kprof_arm(o,t);
 int words=joint_context_prefix(o,(void *)((u8 *)o->frame.cpu+o->qb),4096/sizeof(u32));
 if(words<0)return words;
 return mos_program_prepend(o->submissions,o->frame.va+o->qb,(u8 *)o->frame.cpu+o->qb,
  o->command_bytes,(u8 *)o->frame.cpu+o->qb,words);
}
static int joint_step_start(struct joint_owner *o,const int *tokens,u32 rows,u32 position,struct mos_speculation *verify) {
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 const struct strata_graph_template *t=joint_template(STRATA_PROGRAM_WINDOW,rows);
 if(!tokens||!rows||!t||t->rows>o->instance.binding.io.max_tokens)return -EINVAL;
 for(u32 n=0;n<t->rows;n++)o->step_window[n]=tokens[n<rows?n:rows-1];
 o->step_tokens=o->step_window;o->step_rows=t->rows;o->step_commit=rows;o->step_verify=verify;o->step_template=t;
 int rc=joint_program_bind(o,t);if(rc)return rc;
 o->step_position=position;
 for(u32 n=0;n<t->rows;n++)o->instance.binding.io.output[n]=-1;
 o->step_phase=1;return 0;
}
/* A slot window: row s = slot s's next token at positions[s] (g4x1 template: no drafts, no verification). */
static int joint_step_start_slots(struct joint_owner *o,const int *tokens,u32 rows,const u64 *positions) {
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
#if defined(MOS_STRATA_SLOT_PORTS)&&MOS_STRATA_SLOT_PORTS
 const struct strata_graph_template *t=joint_template(STRATA_PROGRAM_WINDOW_SLOTS,rows);
 if(!tokens||!rows||!positions||!t||!o->slot_ports.cpu||t->rows>o->instance.binding.io.max_tokens){
  pr_err("ROLE_FLASH_SLOT_START_FAIL tokens=%d rows=%u positions=%d template=%d ports_cpu=%d template_rows=%u max_tokens=%u\n",!!tokens,rows,!!positions,!!t,!!o->slot_ports.cpu,t?t->rows:0,o->instance.binding.io.max_tokens);return -EINVAL;}
 for(u32 n=0;n<t->rows;n++){o->step_window[n]=tokens[n<rows?n:rows-1];o->step_row_positions[n]=positions[n<rows?n:rows-1];}
 o->step_tokens=o->step_window;o->step_rows=t->rows;o->step_commit=rows;o->step_verify=NULL;o->step_template=t;o->step_slots=true;o->policy.slot_windows=true;
 int rc=joint_program_bind(o,t);if(rc){o->step_slots=false;return rc;}
 o->step_position=positions[0];
 for(u32 n=0;n<t->rows;n++)o->instance.binding.io.output[n]=-1;
 o->step_phase=1;return 0;
#else
 return -ENOSYS;
#endif
}
static int joint_step_poll(struct joint_owner *o) {
 int rc;
 switch(o->step_phase) {
 case 1:
  o->qmd_copy_ticket=0;
  rc=mos_native_post(&o->channel,o->frame.va+o->qmd_copy_offset,17,(u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&o->qmd_copy_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->qmd_copy_ticket)return 0;
  if(rc)return rc;o->step_phase=2;return 0;
 case 2:
  rc=mos_native_poll(&o->channel,o->qmd_copy_ticket);if(rc!=1)return rc;
  o->qmd_copy_ticket=0;o->step_phase=3;return 0;
 case 3: {
  struct mos_strata_instance_step step={.submissions=o->submissions,.count=o->step_publications,
   .fences=o->fences,.fence_count=o->step_fences,.verify=o->step_verify,.rows=o->step_commit};
  rc=o->step_slots?mos_strata_instance_start_slots(&o->instance,&step,o->step_tokens,o->step_commit,o->step_row_positions,o->slot_hist,(int *)o->slot_ports.cpu)
   :mos_strata_instance_start(&o->instance,&step,o->step_tokens,o->step_rows,o->step_position);
  if(rc)return rc;o->step_phase=4;return 0;
 }
 case 4:
  rc=mos_strata_instance_poll(&o->instance);if(rc!=1)return rc;
  o->context_current=true;
  if(o->step_kind)joint_kprof_collect(o);
  rc=joint_policy_observe(o);if(rc<0)return rc;
  o->step_phase=rc?6:5;return rc?0:1;
 case 6:
  rc=expert_placement_poll(o);if(rc!=1)return rc;o->step_phase=5;return 1;
 case 5:return 1;
 default:return -EINVAL;
 }
}
static int joint_step_retire(struct joint_owner *o) {
 if(o->step_phase!=5)return -EBUSY;
 int rc=mos_strata_instance_retire_step(&o->instance);if(rc)return rc;
 /* The row workers stay up between Steps (parked at close): starting 18 workers
  * every window cost ~80 us per row phase, ~1.9 ms a window (g56: phases 178 ms against 52 ms
  * inside the mailbox call). */
 rc=joint_channel_put(o);if(rc)return rc;
 o->step_slots=false;o->step_phase=0;return 0;
}
#if MOS_STRATA_DRAFT_HEAD
/* Strata's MtpDrafter on the draft-head Programs. The coordinator stages the
 * ports exactly as MtpDrafter::prefill/draft do. Each publication completes
 * on its own MODEL fence before the next is posted: a chain step reads the
 * token and residual the previous step left. No CPU window takes part. */
static int joint_draft_cpu(void *opaque,mos_u32 child) {
 struct joint_owner *o=opaque;if(child)return -EINVAL;
 int rc=o->draft_kind==STRATA_PROGRAM_DRAFT_PROMPT?
  mos_mtp_prompt_stage(&o->draft_inputs,o->draft_tokens,o->draft_rows,o->draft_position):
  mos_mtp_stage(&o->draft_inputs,o->draft_tokens,o->draft_rows,o->draft_kept,o->draft_position,o->draft_steps);
 for(u32 n=0;n<o->step_fences;n++) {
  const struct mos_strata_graph_fence *f=o->fences+n;
  if(f->width==4)__atomic_store_n((volatile u32 *)f->cpu,0,__ATOMIC_RELEASE);
  else __atomic_store_n((volatile u64 *)f->cpu,0,__ATOMIC_RELEASE);
 }
 return o->draft_error=rc;
}
static int joint_draft_start(struct joint_owner *o,u32 kind,const int *tokens,u32 rows,u32 position) {
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 const struct strata_graph_template *t=joint_template(kind,rows);
 if(!tokens||!rows||!t||t->rows>ARRAY_SIZE(o->draft_tokens))return -EINVAL;
 for(u32 n=0;n<t->rows;n++)o->draft_tokens[n]=tokens[n<rows?n:rows-1];
 o->draft_kind=kind;o->draft_rows=t->rows;o->draft_kept=rows;o->draft_position=position;
 o->draft_posts=t->source->count;o->draft_steps=0;
 if(kind==STRATA_PROGRAM_DRAFT) {
  /* MtpDrafter::draft: min(max_t-1, max_drafts) chain steps, none past the context. */
  u64 last=(u64)position+rows-1;
  if(last>=strata_draft_head.context)return -EINVAL;
  o->draft_steps=min_t(u64,min_t(u32,strata_draft_head.max_rows-1,strata_draft_head.max_drafts),strata_draft_head.context-last);
  if(!o->draft_steps||o->draft_steps>o->draft_posts)return -EINVAL;
  o->draft_posts=o->draft_steps;
 }
 o->step_template=t;
 int rc=joint_program_bind(o,t);if(rc)return rc;
 o->draft_cursor=o->draft_sure=0;o->draft_error=0;o->draft_phase=1;return 0;
}
static int joint_draft_poll(struct joint_owner *o) {
 int rc;
 switch(o->draft_phase) {
 case 1:
  o->qmd_copy_ticket=0;
  rc=mos_native_post(&o->channel,o->frame.va+o->qmd_copy_offset,17,(u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&o->qmd_copy_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->qmd_copy_ticket)return 0;
  if(rc)return rc;o->draft_phase=2;return 0;
 case 2:
  rc=mos_native_poll(&o->channel,o->qmd_copy_ticket);if(rc!=1)return rc;
  o->qmd_copy_ticket=0;o->draft_phase=3;return 0;
 case 3:
  o->draft_ticket=0;rc=mos_offload_coordinator_post(joint_draft_cpu,o,&o->draft_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->draft_ticket)return 0;
  if(rc)return rc;o->draft_phase=4;return 0;
 case 4:
  rc=mos_offload_coordinator_poll(o->draft_ticket);if(!rc)return 0;
  if(rc!=1)return rc;o->draft_ticket=0;if(o->draft_error)return o->draft_error;
  o->draft_phase=5;return 0;
 case 5: {
  const struct mos_strata_graph_submission *s=o->submissions+o->draft_cursor;
  o->draft_ticket=0;rc=mos_native_post(s->channel,s->push,s->words,s->release,s->value,&o->draft_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->draft_ticket)return 0;
  if(rc)return rc;o->draft_phase=6;return 0;
 }
 case 6:
  rc=mos_native_poll(&o->channel,o->draft_ticket);if(rc!=1)return rc;
  o->draft_ticket=0;o->draft_phase=7;return 0;
 case 7: {
  const struct mos_strata_graph_fence *f=o->fences+o->step_template->fence_of[o->draft_cursor];
  u64 value=f->width==4?__atomic_load_n((const volatile u32 *)f->cpu,__ATOMIC_ACQUIRE):
   __atomic_load_n((const volatile u64 *)f->cpu,__ATOMIC_ACQUIRE);
  if(value!=f->value)return 0;
  /* MtpDrafter::draft with min_p: the chain goes on while the newest draft's
   * probability reaches min_p, and the next window takes those drafts only. */
  if(o->draft_kind==STRATA_PROGRAM_DRAFT) {
   u32 p=READ_ONCE(((const u32 *)o->draft_views[5].cpu)[o->draft_cursor]);
   if(p<strata_draft_head.min_p_bits)o->draft_posts=o->draft_cursor+1;
   else o->draft_sure=o->draft_cursor+1;
  }
  if(++o->draft_cursor<o->draft_posts){o->draft_phase=5;return 0;}
  o->context_current=true;o->draft_phase=8;return 1;
 }
 case 8:return 1;
 default:return -EINVAL;
 }
}
#endif
/* Host ports are the Image's explicit CPU/GPU exchange views. Their
 * backing stays RAM; moving any other device bank leaves its stable VA. */
static bool joint_cpu_bank(const struct joint_owner *o,u32 bank) {
 for(u32 n=0;n<ARRAY_SIZE(o->views);n++)if(o->views[n].bank==bank)return true;
 for(u32 n=0;n<ARRAY_SIZE(o->plans);n++)if(o->plans[n].bank==bank)return true;
#if MOS_STRATA_DRAFT_HEAD
 for(u32 n=0;n<ARRAY_SIZE(o->draft_views);n++)if(o->draft_views[n].bank==bank)return true;
#endif
 return o->slots.bank==bank;
}
static bool joint_device_bank(const struct joint_owner *o,u32 bank) {
 return o->load_data->source->banks[bank].tier&&!joint_cpu_bank(o,bank);
}
/* Banks restored to VRAM: device data, every Program bank, then the driver
 * controls the producer placed in video memory. */
static bool joint_moved_bank(const struct joint_owner *o,u32 n) {
 u32 data=o->load_data->source->count,programs=o->programs.source->count;
 if(n<data)return joint_device_bank(o,n);
 /* Driver controls (the Programs' parameter blocks) are read-only once
  * bound, and every launch reads its block: all of them live in VRAM. */
 return true;
}
/* One immutable reset Program clears the Image's device ZERO spans in a
 * single CE submission. CPU ports and constants are not destinations. */
enum {JOINT_WARM_COPIES=0};   /* a 96 x 4 MiB warm-up burst cost 118 ms of reset and saved ~35 ms of prompt (g48): off */
static int joint_reset_prepare(struct joint_owner *o) {
 const struct mos_data_source *source=o->load_data->source;
 struct mos_native_dma *copies=(void *)((u8 *)o->frame.cpu+o->reset_copies_offset);
 u64 count=0,reset_bytes=0,signal=o->frame.va+o->release_offset+o->copy_release_offset;
 /* After an idle second the GPU's PCIe link and memory clock are down (3.2 GB/s for the first ~100 ms of
  * traffic, measured by ROLE_FLASH_RAMP_COPY_BENCH); a burst of RAM-to-VRAM copies of the zero chunk
  * (onto the VRAM zero chunk, which holds zeros) ahead of the reset raises them before the prompt needs them. */
 for(u32 i=0;i<JOINT_WARM_COPIES;i++)copies[count++]=(struct mos_native_dma){joint_device.zero.va,joint_device.zero_dev.va,signal,joint_device.zero.bytes,1};
 for(u32 n=0;n<source->count;n++) {
  const struct mos_data_bank *bank=source->banks+n;
  if(!o->load_data->banks[n].tier)continue;
  u64 va=source->aliases[bank->alias].va;
  if(bank->no_reset)continue;   /* another session or scratch: not sequence state */
  for(u32 k=bank->first;k<bank->first+bank->count;k++) {
   const struct mos_data_span *span=source->spans+k;
   if(span->kind!=MOS_DATA_ZERO)continue;
   /* A ZERO run is a compression extent, not a token-major state region.
    * Even one whole ZERO bank divisible by max_cells can contain several
    * layer/head planes: a short byte prefix misses the later planes' cells.
    * Keep every byte until the producer supplies actual region geometry.
    * The span's reserved field is not a validated per-cell layout. */
   u64 span_end=span->bytes;
   for(u64 at=0;at<span_end;) {
    u32 bytes=min_t(u64,joint_device.zero_dev.bytes,span_end-at);
    copies[count++]=(struct mos_native_dma){joint_device.zero_dev.va,va+span->offset+at,signal,bytes,1};reset_bytes+=bytes;at+=bytes;
   }
  }
 }
 pr_info("ROLE_FLASH_RESET_COPIES copies=%llu bytes=%llu\n",count,reset_bytes);
 if(!count)return 0;
 return mos_native_dma_batch_pushbuffer(copies,count,(void *)((u8 *)o->frame.cpu+o->reset_command_offset),
  o->reset_copies*17,&o->reset_words);
}
/* Restore the Image's device Programs, weights and sequence workspace.
 * ObjectMemory Move retains RAM until both CE and MMU fences complete. */
static int joint_device_banks_poll(struct joint_owner *o) {
 struct mos_data_image *data=o->load_data;const struct mos_data_source *source=data->source;
 const struct mos_program_source *programs=o->programs.source;const struct mos_data_source *controls=o->controls.source;
 u32 count=source->count+programs->count+controls->count;int rc;
 if(!o->tensor_phase) {
  while(o->tensor_bank<count&&!joint_moved_bank(o,o->tensor_bank))o->tensor_bank++;
  if(o->tensor_bank==count) {
   if(o->tensor_alias_lease){rc=mos_role_gpu_va_release(o->tensor_alias_lease);if(rc)return rc;o->tensor_alias_lease=0;}
   return 1;
  }
  if(!o->tensor_alias_lease) {
   u64 bytes=0;for(u32 n=0;n<source->count;n++)if(joint_device_bank(o,n))bytes=max_t(u64,bytes,source->banks[n].bytes);
   for(u32 n=0;n<programs->count;n++)bytes=max_t(u64,bytes,programs->banks[n].bytes);
   for(u32 n=0;n<controls->count;n++)bytes=max_t(u64,bytes,controls->banks[n].bytes);
   o->tensor_alias_span=ALIGN(bytes,2ULL<<20);
   rc=mos_role_gpu_va_acquire(2*o->tensor_alias_span,2ULL<<20,&o->tensor_alias_lease,&o->tensor_alias);if(rc)return rc;
  }
  u64 *mapping;u32 tier;
  if(o->tensor_bank<source->count) {
   const struct mos_data_bank *bank=source->banks+o->tensor_bank;
   mapping=&data->maps[bank->alias].ticket;tier=bank->tier;
  } else if(o->tensor_bank<source->count+programs->count) {
   const struct mos_program_bank *bank=programs->banks+o->tensor_bank-source->count;
   mapping=&o->programs.maps[bank->first].ticket;tier=1;
  } else {
   const struct mos_data_bank *bank=controls->banks+o->tensor_bank-source->count-programs->count;
   mapping=&o->controls.maps[bank->alias].ticket;tier=1;
  }
  /* Reuse the native owner's granule-separated alias layout. An empty
   *4KiB directory remains a directory after unmap; it cannot become a2MiB
   *leaf merely because the next Object has a different physical alignment. */
  int granule=mos_role_gpu_mapping_granule(*mapping);if(granule<0)return granule;
  u64 alias=o->tensor_alias+(granule==4096?o->tensor_alias_span:0);
  rc=mos_role_gpu_move_post(*mapping,tier,alias,&o->tensor_ticket);if(rc)return rc;
  *mapping=o->tensor_ticket;o->tensor_phase=1;return 0;
 }
 if(o->tensor_phase==1) {
  rc=mos_role_gpu_poll(o->tensor_ticket);if(rc!=1)return rc;
  u64 from,to,bytes;rc=mos_role_gpu_move_copy(o->tensor_ticket,&from,&to,&bytes);if(rc)return rc;
  if(bytes>~(u32)0)return -E2BIG; /* CE transfer field capacity. */
  u64 push=o->frame.va+o->tensor_command_offset+(u64)o->tensor_bank*expert_copy_stride();
  u32 *commands=(void *)((u8 *)o->frame.cpu+push-o->frame.va);
  struct mos_native_dma copy={from,to,o->frame.va+o->release_offset+o->copy_release_offset,bytes,1};
  rc=mos_native_dma_pushbuffer(&copy,commands);if(rc)return rc;
  o->tensor_dma_ticket=0;
  rc=mos_native_post(&o->channel,push,17,(u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&o->tensor_dma_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->tensor_dma_ticket)return 0;
  if(rc)return rc;o->tensor_phase=2;return 0;
 }
 if(o->tensor_phase==2) {
  rc=mos_native_poll(&o->channel,o->tensor_dma_ticket);if(rc!=1)return rc;
  o->tensor_dma_ticket=0;rc=mos_role_gpu_move_commit(o->tensor_ticket);if(rc)return rc;
  o->tensor_phase=3;return 0;
 }
 rc=mos_role_gpu_poll(o->tensor_ticket);if(rc!=1)return rc;
 if(o->tensor_bank<source->count)data->banks[o->tensor_bank].tier=source->banks[o->tensor_bank].tier;
 else if(o->tensor_bank<source->count+programs->count)o->programs.banks[o->tensor_bank-source->count].tier=1;
 else o->controls.banks[o->tensor_bank-source->count-programs->count].tier=1;
 o->tensor_ticket=0;o->tensor_phase=0;o->tensor_bank++;return 0;
}
/* Activation is polled by the owner. Bulk control initialization, dispatch
 * construction and text parsing never wait inside a provider bind call. */
#include "prefill.c"
static int joint_bind_poll(struct joint_owner *o) {
 int rc=0;struct mos_data_image *data=o->load_data;
 if(o->load_error)return o->load_error;
#define JOINT_CHECK(expr) do{rc=(expr);if(rc)goto failed;}while(0)
 switch(o->load_phase) {
 case 1:
  JOINT_CHECK(mos_data_image_start(&o->controls,&strata_control_source,o->load_raw,o->load_raw_bytes,
   MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,o->control_banks,ARRAY_SIZE(o->control_banks),o->control_maps,ARRAY_SIZE(o->control_maps)));
  o->load_phase=2;return 0;
 case 2:
  rc=mos_data_image_poll(&o->controls);if(!rc)return 0;if(rc!=1)goto failed;
  o->load_phase=3;return 0;
 case 3: {

 for(unsigned n=0;n<MOS_STRATA_LIVE_ROLES;n++)JOINT_CHECK(mos_data_image_view(data,strata_live_roles[n].va,strata_live_roles[n].bytes,&o->views[n]));
 for(unsigned n=0;n<8;n++)JOINT_CHECK(mos_data_image_view(data,strata_live_plan.arrays[n],strata_live_plan.sizes[n],&o->plans[n]));
 JOINT_CHECK(mos_data_image_view(data,strata_live_residency.va,strata_live_residency.bytes,&o->slots));
#if defined(MOS_STRATA_SLOT_PORTS)&&MOS_STRATA_SLOT_PORTS
 /* the slot commit ports sit in the commit live role (CPU-written, GPU-visible), MOS_STRATA_SLOT_PORTS bytes past io.commit */
 JOINT_CHECK(mos_data_image_view(data,strata_live_roles[MOS_STRATA_ROLE_COMMIT].va+MOS_STRATA_SLOT_PORTS,MOS_STRATA_SLOT_PORTS_BYTES,&o->slot_ports));
 for(unsigned n=0;n<ARRAY_SIZE(o->slot_hist);n++)o->slot_hist[n]=-1;
#endif
#if MOS_STRATA_DRAFT_HEAD
 {
  const struct strata_draft_port *ports[]={&strata_draft_head.tokens,&strata_draft_head.steps,&strata_draft_head.positions,
   &strata_draft_head.row,&strata_draft_head.drafts,&strata_draft_head.probabilities};
  for(unsigned n=0;n<ARRAY_SIZE(ports);n++)JOINT_CHECK(mos_data_image_view(data,ports[n]->va,ports[n]->bytes,&o->draft_views[n]));
  struct mos_data_view *v=o->draft_views;
  o->draft_inputs=(struct mos_mtp_inputs){.tokens=v[0].cpu,.steps=v[1].cpu,.positions=v[2].cpu,.row=v[3].cpu,.drafts=v[4].cpu,
   .token_bytes=v[0].bytes,.step_bytes=v[1].bytes,.position_bytes=v[2].bytes,.row_bytes=v[3].bytes,.draft_bytes=v[4].bytes,
   .context=strata_draft_head.context,.max_rows=strata_draft_head.max_rows,.heads=strata_draft_head.heads};
 }
#endif
 const struct mos_strata_tier_image *image=mos_strata_initial_tier_image();
 for(unsigned l=0;l<ARRAY_SIZE(o->layers);l++) {
  o->layers[l].format=&image->formats[l];o->layers[l].experts=image->experts;
  for(unsigned k=0;k<3;k++){o->layers[l].tensors[k]=mos_source_object_find(offload_source,mos_offload_expert_source_keys[l][k]);if(!o->layers[l].tensors[k]){rc=-ENODATA;goto failed;}}
 }
 const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);if(!ple){rc=-ENODATA;goto failed;}
 /* Each publication receives aligned command storage and its native tail.
  * Work and the binding prefix share this region; CE initialization has a
  * separate region so fetched copy commands are never overwritten. One
  * Program is prepared at a time, so the largest template sizes both. */
 u32 qmds=0;
 for(u32 n=0;n<ARRAY_SIZE(strata_graph_templates);n++) {
  const struct mos_strata_frame_source *source=strata_graph_templates[n].source;
  u64 bytes=4096; /* Context prefix occupies its own aligned page. */
  for(u32 k=0;k<source->count;k++)bytes+=ALIGN((u64)source->publications[k].bytes,8);
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
  bytes+=(u64)strata_graph_templates[n].wait_count*80+8*source->count;
#endif
  o->command_bytes=max_t(u64,o->command_bytes,ALIGN(bytes,4096));
  qmds=max_t(u32,qmds,source->qmd_count);
 }
 o->qb=ALIGN((u64)qmds*512,4096);
 /* Native REPORT_SEMAPHORE owns16 bytes including its timestamp. Keep
  * initialization, publication tails, Expert copies and MODEL counters in
  * separate extents sized from this Program family, not fixed offsets. */
 u64 copies=DIV_ROUND_UP_ULL(strata_graph_context.local_bytes,joint_zero_chunk_bytes())+
            DIV_ROUND_UP_ULL(ALIGN(strata_graph_context.valid_bytes,2ULL<<20),joint_zero_chunk_bytes());
 o->init_command_bytes=ALIGN(copies*17*sizeof(u32),4096);
 o->tensor_command_offset=o->qb+o->command_bytes+o->init_command_bytes;
 o->qmd_copy_offset=o->tensor_command_offset+(u64)(data->source->count+o->programs.source->count+o->controls.source->count)*expert_copy_stride();
 o->reset_copies_offset=ALIGN(o->qmd_copy_offset+expert_copy_stride(),4096);
 for(u32 n=0;n<data->source->count;n++)if(joint_device_bank(o,n)) {
  const struct mos_data_bank *bank=data->source->banks+n;
  for(u32 k=bank->first;k<bank->first+bank->count;k++)if(data->source->spans[k].kind==MOS_DATA_ZERO)
   o->reset_copies+=DIV_ROUND_UP_ULL(data->source->spans[k].bytes,joint_zero_chunk_bytes());
 }
 o->reset_copies+=JOINT_WARM_COPIES;   /* the reset's warm-up burst, ahead of its zero copies */
 o->reset_command_offset=o->reset_copies_offset+ALIGN(o->reset_copies*sizeof(struct mos_native_dma),4096);
 o->release_offset=o->reset_command_offset+ALIGN(o->reset_copies*17*sizeof(u32),4096);
 o->copy_release_offset=16+ARRAY_SIZE(o->submissions)*16;
 o->counter_offset=o->copy_release_offset+16;
 u64 releases=ALIGN(o->counter_offset+ARRAY_SIZE(o->fences)*16,4096);
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
 o->wait_offset=o->counter_offset+ARRAY_SIZE(o->fences)*16;
 releases=ALIGN(o->wait_offset+(u64)MOS_STRATA_WAIT_MAX*16,4096);
#endif
 JOINT_CHECK(joint_object_new(&o->frame,0,o->release_offset+releases,4096));
 /* SKED chases every QMD pointer, so QMDs live in VRAM as in the source
  * engine; commands and fences stay in RAM. One CE copy per Step publishes
  * the descriptors prepared in the RAM frame. */
 JOINT_CHECK(joint_object_new(&o->qmds,1,o->qb,4096));
 JOINT_CHECK(joint_object_new(&o->kprof,0,ALIGN((u64)qmds*20,4096),4096));o->kprof_qmds=qmds;
 JOINT_CHECK(joint_object_new(&o->ple_rows,0,(u64)MOS_PLE_ROWS*MOS_PLE_ROW_STRIDE,4096));
 {
  struct mos_native_dma copy={o->frame.va,o->qmds.va,o->frame.va+o->release_offset+o->copy_release_offset,o->qb,1};
  JOINT_CHECK(mos_native_dma_pushbuffer(&copy,(u32 *)((u8 *)o->frame.cpu+o->qmd_copy_offset)));
 }
  o->load_phase=4;return 0;
 }
 case 4:
  rc=joint_channel_get(o);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)goto failed;
  JOINT_CHECK(joint_device_initialize(o));
  if(strata_graph_context.local_window>=strata_graph_context.shared_window){rc=-EINVAL;goto failed;}
  JOINT_CHECK(mos_role_gpu_va_acquire_at(strata_graph_context.local_window,strata_graph_context.shared_window-strata_graph_context.local_window+(1ULL<<32),&o->window_lease));
  /* CPU setup and tokenizer parsing do not own a GPU execution interval. */
  o->load_phase=22;return 0;
 case 22:
  rc=joint_device_banks_poll(o);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(joint_reset_prepare(o));
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
  JOINT_CHECK(prefill_load(o));
#endif
  JOINT_CHECK(joint_channel_put(o));o->load_phase=5;return 0;
 case 5: {
  const struct mos_strata_tier_image *image=mos_strata_initial_tier_image();
  const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);
#define JV(n) (o->views[MOS_STRATA_ROLE_##n].cpu)
 struct mos_strata_instance_binding binding={.image=image,.ple_buffer=o->ple_rows.cpu,.ple_buffer_physical=o->ple_rows.physical,.residency=o->residency,.residency_bytes=sizeof(o->residency),.layers=o->layers,.entries=o->entries,.entry_count=ARRAY_SIZE(o->entries),.selected=o->selected,.selected_capacity=ARRAY_SIZE(o->selected),.scratch_slot=MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,.ple_source=ple,
  .io={.tokens=JV(TOK),.steps=JV(STEP),.positions=JV(POS),.commit=JV(COMMIT),.output=JV(OUT),.ids=JV(IDS),.gpu_slots=o->slots.cpu,
   .input=JV(X),.cpu_output=JV(YMISS),.ple=JV(PLE),.seq=JV(SEQ),.flag=JV(FLAG),.a=JV(FLAGA),.b=JV(FLAGB),.slot_bytes=o->slots.bytes,.ple_bytes=o->views[MOS_STRATA_ROLE_PLE].bytes,.max_tokens=MOS_STRATA_LIVE_MAX_T,.top_k=MOS_IMAGE_ROUTE_TOP_K},
  .plan={.counts=o->plans[0].cpu,.start=o->plans[1].cpu,.dst=o->plans[2].cpu,.tok=o->plans[3].cpu,.ptr=o->plans[4].cpu,.ptr2=o->plans[5].cpu,.start2=o->plans[6].cpu,.dst2=o->plans[7].cpu,
   .staging=strata_live_plan.staging,.cache_base=strata_live_plan.cache_base,.cache_blob=strata_live_plan.cache_blob,.staging_cap=strata_live_plan.staging_cap,.cap=strata_live_plan.cap,.pcie_mode=strata_live_plan.pcie_mode,.pcie_num=strata_live_plan.pcie_num},
  .ops={o,joint_allocate,joint_release,joint_now,joint_fatal,joint_batch,joint_tasks,mos_offload_capacity()}};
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
  if(!o->expert_slots){JOINT_CHECK(expert_stage_start(o));o->load_phase=13;return 0;}
  o->load_phase=12;return 0;
 case 12:
  rc=mos_role_gpu_poll(o->expert_pool.map);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(expert_stage_start(o));o->load_phase=13;return 0;
 case 13:
  rc=mos_role_gpu_poll(o->expert_stage.map);if(rc!=1){if(rc<0)goto failed;return 0;}
  JOINT_CHECK(expert_ram_start(o));o->load_phase=21;return 0;
 case 21:
  rc=expert_ram_poll(o);if(rc!=1){if(rc<0)goto failed;return 0;}
  o->load_phase=o->expert_slots?14:18;return 0;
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
   (u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&o->placement_dma_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->placement_dma_ticket)return 0;if(rc)goto failed;
  o->load_phase=17;return 0;
 case 17:
  rc=mos_native_poll(&o->channel,o->placement_dma_ticket);if(rc!=1){if(rc<0)goto failed;return 0;}
  o->placement_dma_ticket=0;expert_publish(o,o->warm_cursor,o->expert_targets[o->warm_cursor]);
  JOINT_CHECK(joint_channel_put(o));o->warm_cursor++;o->load_phase=14;return 0;
 case 18: {
  if(o->warm_layer==o->instance.binding.image->layers) {
   o->placement_phase=EXPERT_PLACE_REFRESH;o->load_ticket=0;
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
  if(o->reset_background){rc=mos_strata_model_reset_poll(o);if(rc!=1)return rc;}
  if(o->placement_move.active||o->placement_dma_ticket||o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
  rc=prefill_drain(o);if(rc!=1)return rc?rc:-EBUSY;
#endif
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
  rc=joint_object_retire(&o->qmds);if(rc)break;
  rc=joint_object_retire(&o->ple_rows);if(rc)break;
  rc=joint_object_retire(&o->frame);if(rc)break;
  rc=joint_object_retire(&o->kprof);if(rc)break;
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
  rc=prefill_retire(o);if(rc)break;
#endif
  o->close_phase=11;return 0;
 case 11:
  rc=mos_data_image_retire(&o->controls);if(!rc)return 0;
  if(rc!=1)break;o->close_phase=12;return 0;
 case 12:
  rc=mos_program_image_retire(&o->programs);if(!rc)return 0;
  if(rc!=1)break;o->close_phase=13;return 0;
 case 13:
  if(o->arena.bytes){rc=mos_role_object_free(o->arena.id);if(rc)break;o->arena.bytes=0;return 0;}
  {rc=joint_owner_free(o);if(rc)break;}
  pr_info("ROLE_STRATA_JOINT_RETIRE_PASS model_objects_fenced=1 device_execution_storage_retained=1\n");return 1;
 default:rc=-EINVAL;break;
 }
failed:
 o->close_error=rc<0?rc:-EIO;
 pr_err("ROLE_STRATA_JOINT_ERROR stage=retire phase=%u status=%d model_objects_retained=1\n",o->close_phase,o->close_error);
 return o->close_error;
}
static int joint_slot_switch(struct joint_owner *o,u32 to);
static int joint_close(struct joint_owner *o) {
 int rc=joint_workers_park(o);if(rc)return rc;
 if(o->slot_ready&&o->slot_current){rc=joint_slot_switch(o,0);if(rc)return rc;}
 do{rc=joint_close_poll(o);if(!rc)role_pause();}while(!rc);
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
  if(data->banks[n].tier||bank->no_reset)continue; /* Device state is cleared by its CE Program */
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
FLASH_API int mos_strata_model_create(void **out) {
 if(!out||*out)return -EINVAL;
 struct joint_owner *o=NULL;int rc=joint_program_start(&o);
 if(o){o->idle_next=joint_owners;joint_owners=o;}*out=o;return rc;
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

/* Slots (Strata's slot sessions): the Image holds MOS_STRATA_SLOTS identical sets of per-session state
 * banks (strata_slot_ranges: the first member is the one every captured Program names). A slot is
 * selected by mapping that slot's member banks at the first member's addresses, so Programs, the
 * prompt path and the reset all keep using one set of addresses. GPU idle: nothing posted. */
static int joint_slot_bank(const struct mos_data_source *source,mos_u64 va) {
 for(u32 n=0;n<source->maps;n++)if(source->aliases[n].va==va)return source->aliases[n].bank;
 return -1;
}
static int joint_slot_prepare(struct joint_owner *o) {
 const struct mos_data_source *source=o->load_data->source;
 for(u32 r=0;r<MOS_STRATA_SLOT_RANGES;r++)for(u32 k=0;k<MOS_STRATA_SLOTS;k++) {
  int b=joint_slot_bank(source,k?strata_slot_ranges[r].destination[k-1]:strata_slot_ranges[r].source);
  if(b<0)return -ENODEV;o->slot_bank[r][k]=b;
 }
 for(u32 k=0;k<MOS_STRATA_SLOTS;k++)o->slot_history[k][0]=o->slot_history[k][1]=-1;
 o->slot_current=0;o->slot_ready=true;return 0;
}
static int joint_slot_switch(struct joint_owner *o,u32 to) {
 struct mos_data_image *data=o->load_data;const struct mos_data_source *source=data->source;
 if(to>=MOS_STRATA_SLOTS||!o->slot_ready)return -EINVAL;
 if(to==o->slot_current)return 0;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 o->reset_clean=false;
 u64 begin=role_now_ns();
 /* All unmaps are issued, then polled; then all maps: the ranges' RM work overlaps. */
 for(u32 r=0;r<MOS_STRATA_SLOT_RANGES;r++) {
  struct mos_program_mapping *map=&data->maps[source->banks[o->slot_bank[r][0]].alias];int rc;
  if(!map->ticket||!map->lease)return -EIO;
  do{rc=mos_role_gpu_unmap(map->ticket);if(rc==-11||rc==-16)role_pause();}while(rc==-11||rc==-16);
  if(rc)return rc;
 }
 for(u32 r=0;r<MOS_STRATA_SLOT_RANGES;r++) {
  struct mos_program_mapping *map=&data->maps[source->banks[o->slot_bank[r][0]].alias];int rc;
  do{rc=mos_role_gpu_poll(map->ticket);if(!rc)role_pause();}while(!rc);
  if(rc<0)return rc;
  map->ticket=0;
  rc=mos_role_gpu_map(data->banks[o->slot_bank[r][to]].object,strata_slot_ranges[r].source,&map->ticket);if(rc)return rc;
 }
 for(u32 r=0;r<MOS_STRATA_SLOT_RANGES;r++) {
  struct mos_program_mapping *map=&data->maps[source->banks[o->slot_bank[r][0]].alias];int rc;
  do{rc=mos_role_gpu_poll(map->ticket);if(!rc)role_pause();}while(!rc);
  if(rc<0)return rc;
 }
 memcpy(o->slot_history[o->slot_current],o->instance.history,sizeof(o->instance.history));
 memcpy(o->instance.history,o->slot_history[to],sizeof(o->instance.history));
 o->slot_current=to;o->context_current=false;
 pr_info("ROLE_FLASH_SLOT_SWITCH slot=%u ranges=%u ns=%llu\n",to,(unsigned)MOS_STRATA_SLOT_RANGES,role_now_ns()-begin);
 return 0;
}
FLASH_API int mos_strata_model_slot(void *model,mos_u32 slot) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10)return -EINVAL;
 if(!o->slot_ready){int rc=joint_slot_prepare(o);if(rc)return rc;}
 return joint_slot_switch(o,slot);
}
/* Compatibility hint only: absent producer cell geometry, clear FULL spans. */
FLASH_API int mos_strata_model_reset_length(void *model,mos_u32 count) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10)return -EINVAL;
 o->reset_length=count;return 0;
}
FLASH_API int mos_strata_model_reset_post(void *model) {
 struct joint_owner *o=model;
 if(!o||o->load_phase!=10)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 if(o->reset_background)return o->reset_error?o->reset_error:0; /* a new Request joins the same real fence */
 if(o->reset_phase)return -EBUSY;
 o->policy.slot_windows=false;
 if(o->reset_clean){pr_info("ROLE_FLASH_RESET_REUSE prepared=1\n");return 0;}
 o->reset_error=0;o->reset_ticket=0;o->reset_phase=1;return 0;
}
static int joint_reset_complete(struct joint_owner *o) {
 if(o->reset_background)pr_info("ROLE_FLASH_RESET_IDLE ready=1 elapsed_ns=%llu\n",role_now_ns()-o->reset_background_at);
 o->reset_ticket=0;o->reset_phase=0;o->reset_background=false;o->reset_clean=true;return 1;
}
/* The engine calls this only after its LAST Request/transport reference has
 * retired. Merely posting cleanup never blocks HTTP or releases its objects. */
FLASH_API int mos_strata_model_reset_idle_post(void *model) {
 struct joint_owner *o=model;int rc=mos_strata_model_reset_post(model);if(rc)return rc;
 if(o->reset_phase&&!o->reset_background){o->reset_background=true;o->reset_background_at=role_now_ns();}
 return 0;
}
FLASH_API int mos_strata_models_idle_poll(void) {
 int pending=0;
 for(struct joint_owner *o=joint_owners;o;o=o->idle_next)if(o->reset_background){
  int rc=mos_strata_model_reset_poll(o);if(rc<0)return rc;if(!rc)pending++;
 }
 return pending; /* CE has no completion IRQ; pending cleanup must stay pollable. */
}
FLASH_API int mos_strata_model_reset_poll(void *model) {
 struct joint_owner *o=model;if(!o)return -EINVAL;int rc;
 if(o->reset_error)return o->reset_error;
 if(!o->reset_phase)return o->reset_clean?1:-EINVAL;
 if(o->reset_phase==1) {
  /* Refresh FULL-span descriptors before publication. No cell layout is inferred. */
  rc=joint_reset_prepare(o);if(rc)return o->reset_error=rc;
  rc=mos_offload_coordinator_post(joint_reset_cpu,o,&o->reset_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->reset_ticket)return 0;
  if(rc)return o->reset_error=rc;o->reset_phase=2;return 0;
 }
 if(o->reset_phase==2) {
  rc=mos_offload_coordinator_poll(o->reset_ticket);if(!rc)return 0;
  if(rc!=1)return o->reset_error=rc;
  if(o->reset_error)return o->reset_error;
  o->reset_ticket=0;
  if(!o->reset_words)return joint_reset_complete(o);
  o->reset_phase=3;return 0;
 }
 if(o->reset_phase==3) {
  rc=joint_channel_get(o);if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)return o->reset_error=rc;o->reset_phase=4;return 0;
 }
 if(o->reset_phase==4) {
  rc=mos_native_post(&o->channel,o->frame.va+o->reset_command_offset,o->reset_words,
   (u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&o->reset_ticket);
  if((rc==-EBUSY||rc==-EAGAIN)&&!o->reset_ticket)return 0;
  if(rc)return o->reset_error=rc;o->reset_phase=5;return 0;
 }
 if(o->reset_phase!=5)return -EINVAL;
 rc=mos_native_poll(&o->channel,o->reset_ticket);if(!rc)return 0;
 if(rc!=1)return o->reset_error=rc;
 rc=joint_channel_put(o);if(rc)return o->reset_error=rc;
 return joint_reset_complete(o);
}
FLASH_API mos_u32 mos_strata_model_capacity(void *model) {
 struct joint_owner *o=model;return o?o->instance.binding.io.max_tokens:0;
}
/* Wall intervals between owner progress events. Router waits include device
 * execution and owner scheduling; CPU phases include their mailbox waits.
 * They are not device-active time and must not be summed with that counter. */
static u32 joint_profile_phase(const struct joint_owner *o) {
 if(o->step_phase==6)return MOS_PROFILE_POLICY_NS;
 if(o->instance.state!=MOS_STRATA_INSTANCE_GRAPH)return MOS_PROFILE_METADATA_NS;
 if(o->instance.graph.cpu_complete)return MOS_PROFILE_COMMIT_NS;
 switch(o->instance.graph.window.state) {
 case MOS_WINDOW_INPUT_POST:case MOS_WINDOW_INPUT_POLL:return MOS_PROFILE_EXPERT_INPUT_NS;
 case MOS_WINDOW_CPU_POST:case MOS_WINDOW_CPU_POLL:case MOS_WINDOW_INPUT_PUT:return MOS_PROFILE_EXPERT_CPU_NS;
 case MOS_WINDOW_PLE_POST:case MOS_WINDOW_PLE_POLL:return MOS_PROFILE_PLE_NS;
 default:return MOS_PROFILE_ROUTER_WAIT_NS;
 }
}
FLASH_API int mos_strata_model_post(void *model,mos_u32 phase,const int *tokens,mos_u32 rows,mos_u32 position,struct mos_speculation *verify) {
 if(!model)return -EINVAL;struct joint_owner *o=model;u64 begin=role_now_ns();
 o->reset_clean=false;
 int rc=joint_step_start(o,tokens,rows,position,verify);if(rc)return rc;
 o->phase_at=role_now_ns();o->step_begin=begin;o->step_kind=phase;
 o->times[MOS_PROFILE_COMPOSE_NS]+=o->phase_at-begin;
 o->step_source_bytes=o->instance.experts.source_bytes;o->phase_kind=MOS_PROFILE_METADATA_NS;return 0;
}
/* Park the session sequence in slot bank `slot` (1..3): copy the session bank there and give the slot the PLE token history;
 * slot 0 only takes the history (the session bank IS bank 0). Between Steps. */
FLASH_API int mos_strata_model_slot_park(void *model,mos_u32 slot) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10||slot>=MOS_STRATA_SLOTS)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase)return -EBUSY;
 int rc=0;
 if(slot) {
  rc=joint_channel_get(o);if(rc)return rc;
  rc=prefill_slot_clone(o,slot);
  int put=joint_channel_put(o);if(!rc)rc=put;
 }
 if(!rc)memcpy(o->slot_hist+2*slot,o->instance.history,2*sizeof(int));
 return rc;
}
/* A slot-mode request sits in bank 0 and a prompt is about to overwrite it: copy bank 0 to slot bank `to` (1..3); its PLE token
 * history is slot 0's slot_hist (the slot windows keep it), not the session's. */
FLASH_API int mos_strata_model_slot_move(void *model,mos_u32 to) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10||to==0||to>=MOS_STRATA_SLOTS)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase)return -EBUSY;
 int rc=joint_channel_get(o);if(rc)return rc;
 rc=prefill_slot_clone(o,to);
 int put=joint_channel_put(o);if(!rc)rc=put;
 if(!rc)memcpy(o->slot_hist+2*to,o->slot_hist,2*sizeof(int));
 return rc;
}
FLASH_API int mos_strata_model_slot_clone(void *model) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase)return -EBUSY;
 int rc=joint_channel_get(o);if(rc)return rc;
 rc=prefill_slot_clone(o,0);
 for(u32 k=0;k<MOS_STRATA_LIVE_MAX_T;k++)memcpy(o->slot_hist+2*k,o->instance.history,2*sizeof(int));   /* every slot's PLE token history = the sequence's */
 int put=joint_channel_put(o);return rc?rc:put;
}
FLASH_API int mos_strata_model_slot_diff(void *model,mos_u32 slot,mos_u32 tag) {
 struct joint_owner *o=model;if(!o||o->load_phase!=10)return -EINVAL;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase)return -EBUSY;
 int rc=joint_channel_get(o);if(rc)return rc;
 {const int *st=o->views[MOS_STRATA_ROLE_STEP].cpu;for(u32 r=0;st&&r<8;r++)pr_info("ROLE_FLASH_SLOT_STEPS tag=%u row=%u pos=%d nkv=%d nbid=%d width=%d\n",tag,r,st[4*r],st[4*r+1],st[4*r+2],st[4*r+3]);}
 rc=prefill_slot_diff(o,slot,tag);
 int put=joint_channel_put(o);return rc?rc:put;
}
FLASH_API int mos_strata_model_post_slots(void *model,const int *tokens,mos_u32 rows,const mos_u64 *positions) {
 if(!model)return -EINVAL;struct joint_owner *o=model;u64 begin=role_now_ns();
 o->reset_clean=false;
 int rc=joint_step_start_slots(o,tokens,rows,positions);if(rc)return rc;
 o->phase_at=role_now_ns();o->step_begin=begin;o->step_kind=1;
 o->times[MOS_PROFILE_COMPOSE_NS]+=o->phase_at-begin;
 o->step_source_bytes=o->instance.experts.source_bytes;o->phase_kind=MOS_PROFILE_METADATA_NS;return 0;
}
/* Strata's batched prompt path (prefill.c): `count` prompt tokens at
 * positions from `position`, read in chunks, the Instance's Programs not
 * posted. Blocks the owner until the last chunk's run completed. */
/* The prompt path's knobs live in the Instance's policy table: copy them
 * into the path's own fields, which the launch code reads. */
static void joint_prefill_knobs(struct joint_owner *o) {
 o->prefill.cpu_wave=o->policy.cpu_task_wave;
 o->prefill.resident_prefix=!!o->policy.prefill_resident_prefix;
}
FLASH_API int mos_strata_model_prompt(void *model,const int *tokens,mos_u32 count,mos_u32 position) {
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
 if(!model||!tokens||!count)return -EINVAL;struct joint_owner *o=model;
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 o->reset_clean=false;
 joint_prefill_knobs(o);
 u64 begin=role_now_ns();
 int rc=joint_channel_get(o);if(rc)return rc;
 joint_copy_get(o);
 rc=prefill_prompt(o,tokens,count,position);
 if(!rc)o->context_current=true;
 int cput=joint_copy_put(o);
 int put=joint_channel_put(o);if(!put)put=cput;
 u64 elapsed=role_now_ns()-begin;
 o->times[MOS_PROFILE_PREFILL_STEP_NS]+=elapsed;o->times[MOS_PROFILE_PREFILL_STEPS]++;
 return rc?rc:put;
#else
 return -ENOSYS;
#endif
}
/* Several fresh prompts in one read (prefill.c): sequence i = counts[i] tokens (one after another in `tokens`) into slot bank
 * banks[i]. The session bank was reset and copied to the banks (mos_strata_model_slot_park) first. The sequences' PLE token
 * histories become slot_hist[bank]. */
FLASH_API int mos_strata_model_prompt_multi(void *model,const int *tokens,const mos_u32 *counts,const mos_u32 *banks,mos_u32 n) {
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES && defined(MOS_STRATA_SLOT_PORTS) && MOS_STRATA_SLOT_PORTS
 if(!model||!tokens||!counts||!banks||!n||n>MOS_STRATA_SLOTS)return -EINVAL;struct joint_owner *o=model;int hist[MOS_STRATA_SLOTS][2];
 if(o->step_phase||joint_drafting(o)||o->reset_phase||o->close_phase||o->instance.state!=MOS_STRATA_INSTANCE_READY)return -EBUSY;
 o->reset_clean=false;
 joint_prefill_knobs(o);
 u64 begin=role_now_ns();
 int rc=joint_channel_get(o);if(rc)return rc;
 joint_copy_get(o);
 rc=prefill_prompt_multi(o,tokens,counts,banks,n,hist);
 if(!rc){o->context_current=true;for(u32 i=0;i<n;i++)memcpy(o->slot_hist+2*banks[i],hist[i],sizeof(hist[i]));}
 int cput=joint_copy_put(o);
 int put=joint_channel_put(o);if(!put)put=cput;
 o->times[MOS_PROFILE_PREFILL_STEP_NS]+=role_now_ns()-begin;o->times[MOS_PROFILE_PREFILL_STEPS]++;
 return rc?rc:put;
#else
 return -ENOSYS;
#endif
}
FLASH_API int mos_strata_model_poll(void *model,const int **output,mos_u32 *rows) {
 if(!model||!output||!rows)return -EINVAL;struct joint_owner *o=model;
 u64 begin=role_now_ns();
 if(o->phase_at)o->times[o->phase_kind]+=begin-o->phase_at;
 int rc=joint_step_poll(o);
 if(rc==0&&o->step_begin&&role_now_ns()-o->step_begin>4000000000ULL){
  /* a step that does not finish: say how far it got, then fail it (never loop forever) */
  pr_err("ROLE_FLASH_STEP_STUCK slots=%d step_phase=%u inst_state=%d graph_state=%d window_state=%d served=%u layers=%u cpu_complete=%d seq=%u flag=%u a=%u b=%u\n",(int)o->step_slots,o->step_phase,(int)o->instance.state,(int)o->instance.graph.state,
   (int)o->instance.graph.window.state,o->instance.graph.window.served,o->instance.binding.image->layers,(int)o->instance.graph.cpu_complete,
   READ_ONCE(*o->instance.binding.io.seq),READ_ONCE(*o->instance.binding.io.flag),READ_ONCE(*o->instance.binding.io.a),READ_ONCE(*o->instance.binding.io.b));
  return -ETIMEDOUT;
 }
 if(rc<0)pr_err("ROLE_FLASH_STEP_FAIL rc=%d slots=%d step_phase=%u inst_state=%d cpu_error=%d result=%d graph_state=%d window_state=%d window_result=%d served=%u ple_cursor=%u rows=%u\n",rc,(int)o->step_slots,o->step_phase,(int)o->instance.state,o->instance.cpu_error,o->instance.result,(int)o->instance.graph.state,(int)o->instance.graph.window.state,o->instance.graph.window.result,o->instance.graph.window.served,o->instance.ple_cursor,o->instance.rows);
 o->phase_at=role_now_ns();o->times[MOS_PROFILE_POLL_NS]+=o->phase_at-begin;
 o->phase_kind=joint_profile_phase(o);if(rc!=1)return rc;
 const int *tokens=o->instance.binding.io.output;u32 kept=o->instance.kept;
 for(u32 n=0;n<kept;n++)if(READ_ONCE(tokens[n])<0)return -EIO;
 o->completed_layers=o->instance.graph.window.served;
 rc=joint_step_retire(o);if(rc)return rc;
 u64 elapsed=role_now_ns()-o->step_begin;
 o->times[MOS_PROFILE_STEP_NS]+=elapsed;
 o->times[o->step_kind?MOS_PROFILE_DECODE_STEP_NS:MOS_PROFILE_PREFILL_STEP_NS]+=elapsed;
 o->times[o->step_kind?MOS_PROFILE_DECODE_STEPS:MOS_PROFILE_PREFILL_STEPS]++;
 o->times[MOS_PROFILE_STEPS]++;
 o->times[MOS_PROFILE_MOVE_BYTES]+=o->instance.experts.source_bytes-o->step_source_bytes;
 o->phase_at=0;o->steps_done++;o->last_output=tokens[kept-1];*output=tokens;*rows=kept;return 1;
}
/* Measurement: the decode windows' kernels since the previous report. */
FLASH_API int mos_strata_model_kernel_report(void *model) {
 struct joint_owner *o=model;if(!o)return -EINVAL;
 pr_info("ROLE_FLASH_KERNELS windows=%llu kernels=%llu span_ns=%llu programs=%u\n",
  o->kprof_windows,o->kprof_kernels,o->kprof_span,o->kstat_count);
 for(u32 s=0;s<o->kstat_count;s++)
  pr_info("ROLE_FLASH_KERNEL program=%llx launches=%llu ns=%llu\n",o->kstat[s].program,o->kstat[s].launches,o->kstat[s].ns);
 o->kstat_count=0;o->kprof_windows=o->kprof_kernels=o->kprof_span=0;return 0;
}
FLASH_API int mos_strata_model_windows(void *model,mos_u64 out[12]) {
 struct joint_owner *o=model;if(!o||!out)return -EINVAL;
 const struct mos_strata_instance *m=&o->instance;
 out[0]=m->routed_rows;out[1]=m->cpu_rows;out[2]=m->cpu_experts;out[3]=m->hop_in_ns;out[4]=m->plan_ns;
 out[5]=m->expert_ns;out[6]=m->hop_out_ns;out[7]=m->device_ns;out[8]=m->resident_layers;out[9]=m->resident_ns;
 out[10]=m->waits;out[11]=m->gap_max;
 {extern void mos_strata_dispatch_marks(mos_u64 *);mos_u64 k[8];mos_strata_dispatch_marks(k);
  pr_info("ROLE_FLASH_CPU_RUNS runs=%llu pre_ns=%llu phases_ns=%llu mid_ns=%llu post_ns=%llu nophase_ns=%llu phases=%llu\n",k[0],k[1],k[2],k[3],k[4],k[5],k[6]);}
 pr_info("ROLE_FLASH_CPU_PHASES calls=%llu ns=%llu tasks=%llu max_ns=%llu lt10us=%llu lt20us=%llu lt50us=%llu lt100us=%llu lt200us=%llu ge200us=%llu\n",o->task_calls,o->task_ns,o->task_rows,o->task_max_ns,o->task_hist[0],o->task_hist[1],o->task_hist[2],o->task_hist[3],o->task_hist[4],o->task_hist[5]);
 pr_info("ROLE_FLASH_PLACEMENT rounds=%llu posts=%llu moves=%llu observe_ns=%llu plan_ns=%llu dma_host_ns=%llu refresh_host_ns=%llu commit_ns=%llu batch_max=%u\n",
  o->placement_rounds,o->placement_posts,o->tier_moves,o->placement_observe_ns,o->placement_plan_ns,o->placement_dma_ns,o->placement_refresh_ns,o->placement_commit_ns,o->placement_batch_max);
 return 0;
}
FLASH_API int mos_strata_model_layer_routes(void *model,mos_u64 *routed,mos_u64 *cpu,mos_u32 n,mos_u64 *moves) {
 struct joint_owner *o=model;if(!o||!routed||!cpu||!moves)return -EINVAL;
 moves[0]=o->tier_moves;moves[1]=o->tier_bytes_in;moves[2]=o->tier_bytes_out;
 const struct mos_strata_instance *m=&o->instance;
 mos_u32 layers=min_t(u32,min_t(u32,m->binding.image->layers,MOS_STRATA_ROUTE_LAYERS),n);
 for(mos_u32 i=0;i<layers;i++){routed[i]=m->layer_routed[i];cpu[i]=m->layer_cpu[i];}
 return (int)layers;
}
FLASH_API mos_u32 mos_strata_model_drafts(void *model) {
#if MOS_STRATA_DRAFT_HEAD
 return model?min_t(u32,strata_draft_head.max_rows-1,strata_draft_head.max_drafts):0;
#else
 return 0;
#endif
}
FLASH_API int mos_strata_model_draft_post(void *model,mos_u32 kind,const int *tokens,mos_u32 rows,mos_u32 position) {
#if MOS_STRATA_DRAFT_HEAD
 if(!model||kind>1)return -EINVAL;
 ((struct joint_owner *)model)->reset_clean=false;
 return joint_draft_start(model,kind?STRATA_PROGRAM_DRAFT:STRATA_PROGRAM_DRAFT_PROMPT,tokens,rows,position);
#else
 return -EOPNOTSUPP;
#endif
}
FLASH_API int mos_strata_model_draft_poll(void *model,const int **drafts,mos_u32 *count) {
#if MOS_STRATA_DRAFT_HEAD
 struct joint_owner *o=model;if(!o||!drafts||!count)return -EINVAL;
 int rc=joint_draft_poll(o);if(rc!=1)return rc;
 for(u32 n=0;n<o->draft_sure;n++)if((o->draft_out[n]=READ_ONCE(o->draft_inputs.drafts[n]))<0)return -EIO;
 rc=joint_channel_put(o);if(rc)return rc;
 o->draft_phase=0;
 *drafts=o->draft_out;*count=o->draft_sure;return 1;
#else
 return -EOPNOTSUPP;
#endif
}
FLASH_API int mos_strata_model_close_poll(void *model) {return model?joint_close_poll(model):-EINVAL;}
FLASH_API int mos_strata_model_close(void *model) {return model?joint_close(model):-EINVAL;}
FLASH_API int mos_strata_model_profile(void *model,mos_u32 op,mos_u64 *out) {
 struct joint_owner *o=model;if(!o)return -EINVAL;
#if defined(MOS_STRATA_WAIT_MAX) && MOS_STRATA_WAIT_MAX
 if(!op && (o->wait_windows||o->wait_declined))
  pr_info("ROLE_FLASH_DEVICE_WAITS windows=%llu gates=%llu declined=%llu mode=%u scope=since_open\n",
   o->wait_windows,o->wait_gates,o->wait_declined,o->policy.device_wait_mode);
#endif
 if(op==1)memset(o->times,0,sizeof(o->times));
 if(out) {
  memcpy(out,o->times,sizeof(o->times));out[MOS_PROFILE_FORMAT]=MOS_PROFILE_VERSION;
  out[MOS_PROFILE_AVAILABLE]=MOS_PROFILE_BIT(STEPS)|MOS_PROFILE_BIT(STEP_NS)|MOS_PROFILE_BIT(COMPOSE_NS)|
   MOS_PROFILE_BIT(POLL_NS)|MOS_PROFILE_BIT(METADATA_NS)|MOS_PROFILE_BIT(MOVE_BYTES)|
   MOS_PROFILE_BIT(ROUTER_WAIT_NS)|MOS_PROFILE_BIT(EXPERT_INPUT_NS)|MOS_PROFILE_BIT(EXPERT_CPU_NS)|
   MOS_PROFILE_BIT(PLE_NS)|MOS_PROFILE_BIT(COMMIT_NS)|MOS_PROFILE_BIT(POLICY_NS)|
   MOS_PROFILE_BIT(PREFILL_STEPS)|MOS_PROFILE_BIT(DECODE_STEPS)|
   MOS_PROFILE_BIT(PREFILL_STEP_NS)|MOS_PROFILE_BIT(DECODE_STEP_NS)|
   MOS_PROFILE_BIT(KERNELS)|MOS_PROFILE_BIT(DEVICE_INTERVALS)|MOS_PROFILE_BIT(DEVICE_NS)|MOS_PROFILE_BIT(DECODE_DEVICE_NS);
 }
 return 0;
}
FLASH_API int mos_strata_model_memory(void *model,mos_u64 out[3]) {
 struct joint_owner *o=model;if(!o||!out||o->load_phase!=10)return -EINVAL;if(o->close_phase)return -EBUSY;
 out[0]=ALIGN(sizeof(*o),4096)+o->arena.bytes+o->frame.bytes;
#if defined(MOS_STRATA_TEXT_BYTES) && MOS_STRATA_TEXT_BYTES
 out[0]+=o->text_meta.bytes+o->text_linear.bytes+o->text_table.bytes;
#endif
 out[0]+=joint_device.headers.bytes+joint_device.samplers.bytes+joint_device.zero.bytes+joint_device.zero_dev.bytes;
 out[0]+=o->expert_stage.bytes;
 for(u32 l=0;l<o->ram_banks;l++)out[0]+=o->expert_ram[l].bytes;
 out[1]=joint_device.local.bytes+joint_device.valid.bytes+o->expert_pool.bytes+strata_program_source.bytes;out[2]=0;
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
 out[1]+=o->prefill.code.bytes;
#endif
 for(u32 n=0;n<strata_control_source.count;n++)out[1]+=strata_control_source.banks[n].bytes;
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
