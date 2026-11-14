/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OBJECT_CORE_H
#define MODELOS_OBJECT_CORE_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdint.h>
#include <stdbool.h>
typedef uint32_t u32;
typedef uint64_t u64;
#endif
#define MOS_REQUEST_CAPACITY 128U
struct mos_handle {u32 slot,generation;};
struct mos_work {struct mos_handle handle;u32 request,position,token,count;};
struct mos_event {struct mos_handle handle;u32 request;u64 session;u32 token,sequence;bool terminal,cancelled;};
struct mos_accounting {u64 live,host,device,admitted,released,peak,steps;};
int mos_engine_load(void);
int mos_engine_path(u32 mode); /* 0=auto,1=captured,2=native; fenced owner only */
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt);
int mos_engine_reserve_budget(const struct mos_work *w,const u32 *prompt,u32 output_budget);
int mos_engine_batch(u32 phase,u32 count,const struct mos_work *w,u32 *out);
int mos_engine_release(const struct mos_work *w);
int mos_engine_unload(void);
void mos_panic(void);
#ifdef __KERNEL__
int modelos_serve_prepare(void);
int modelos_serve_worker(unsigned int cpu);
int modelos_serve_network(void *unused);
#endif
#include "../../os/mem/prefix/prefix-cache.h"
#include "../../os/mem/prefix/snapshot.h"
int mos_prefix_configure(u32 enabled);
int mos_prefix_flush(void);
int mos_engine_prefix_start(void) __attribute__((weak));
int mos_prefix_layout(u32 enabled,u32 tokens,u32 max_prompt,u64 host,u64 device);
void mos_prefix_stats(struct mos_prefix_stats *out);
int mos_prefix_stats_for(u64 instance,struct mos_prefix_stats *,u64 sources[3]);

int mos_engine_prefix(u32 op,const struct mos_work *w);
int mos_init(u32 round_robin);
int mos_admit(u64 session,u32 id,const u32 *prompt,u32 count,u32 budget,u64 now,struct mos_handle *h);
struct mos_submission {const u32 *prompt;u32 id,count,budget;};
int mos_engine_admit_check(u32 count,const struct mos_submission *items);
/* Owner execution carries private model state. The unscoped declarations
 * above also name the captured-provider template's generated bindings. */
#include "../../os/image/image.h"
struct engine_instance;
u64 mos_engine_instance_prefix_publications(struct engine_instance *);
struct mos_object_id;
void *mos_owner_ram_address(struct mos_object_id id,u64 need);
int mos_engine_instance_select(struct engine_instance *context);
/* Provider representation is independent of the model's catalogue key. */
u32 mos_engine_instance_format(struct engine_instance *);
bool mos_instance_is_native(u64);
struct mos_instance_info {u64 id,image,state,live;};
/* Zero selects the default source; prepared contexts retain their admitted
 * catalogue identity. Instance IDs are never reused. */
int mos_instance_create(u64 image,u32 round_robin,u64 *id);
int mos_instance_adopt(u64 image,struct engine_instance *context,u32 round_robin,u64 *id);
/* Allocated physical backing plus explicitly named KV sizing metadata.
 * OWNER is a source-load generation, not a reusable VA lease or registry ID.
 * Failure/pending leaves the caller array unchanged. */
enum mos_storage_word {MOS_STORAGE_OWNER,MOS_STORAGE_WEIGHTS_RAM,MOS_STORAGE_WEIGHTS_VRAM,
 MOS_STORAGE_WORK_RAM,MOS_STORAGE_WORK_VRAM,MOS_STORAGE_KV_RAM,MOS_STORAGE_KV_VRAM,
 MOS_STORAGE_FRAMES_RAM,MOS_STORAGE_FRAMES_VRAM,MOS_STORAGE_KV_IDLE_VRAM,
 MOS_STORAGE_KV_RESERVED_VA,MOS_STORAGE_WORDS};
int mos_instance_storage(u64 instance,u64 out[MOS_STORAGE_WORDS]);
int mos_engine_instance_storage(struct engine_instance *context,u64 out[MOS_STORAGE_WORDS]);
int mos_instance_profile(u64 instance,u32 op,u64 *out);
int mos_instance_policy(u64 instance,u32 policy);
int mos_instance_policy_get(u64 instance,u64 *out,u32 count);
const char *mos_instance_policy_name(u64 instance);
int mos_instance_policy_knob(u64 instance,u32 knob,u64 value);
int mos_engine_instance_policy(struct engine_instance *context,u32 policy);
int mos_engine_instance_policy_get(struct engine_instance *context,u64 *out,u32 count);
const char *mos_engine_instance_policy_name(struct engine_instance *context);
int mos_engine_instance_policy_knob(struct engine_instance *context,u32 knob,u64 value);
/* Expert-routed Models: routed and CPU-served row-Experts per layer; layers
 * written. moves[3]: Expert tier promotions, bytes RAM->VRAM, bytes VRAM->RAM. */
int mos_instance_layer_routes(u64 instance,u64 *routed,u64 *cpu,u32 n,u64 *moves);
/* The device channel an Instance's Steps use; -1 when it may share one. */
int mos_instance_channel(u64 instance);
u64 mos_instance_gather_ns(u64 instance);
int mos_engine_instance_channel(struct engine_instance *context);
int mos_engine_instance_layer_routes(struct engine_instance *context,u64 *routed,u64 *cpu,u32 n,u64 *moves);
struct mos_text_model *mos_instance_text(u64 instance);
u64 mos_instance_default(void);
int mos_instance_next(u64 after,struct mos_instance_info *out);
int mos_instance_destroy(u64 id);
int mos_admit_for(u64 instance,u64 session,u32 id,const u32 *prompt,u32 count,u32 budget,u64 now,struct mos_handle *out);
int mos_advance_for(u64 instance,struct mos_event *out);
int mos_submit_for(u64 instance);
int mos_in_flight_for(u64 instance);
int mos_poll_for(u64 instance,struct mos_event *out);
int mos_cancel_for(u64 instance,u64 session,struct mos_handle handle);
int mos_ack_for(u64 instance,u64 session,struct mos_handle handle,u64 now);
int mos_stats_for(u64 instance,struct mos_accounting *out);
/* State, queued, running for this Instance. Failure leaves output unchanged. */
int mos_management_for(u64 instance,u64 out[3]);
int mos_quiesce_for(u64 instance);
int mos_park_for(u64 instance);
int mos_activate_for(u64 instance);
int mos_placement_poll_for(u64 instance);
int mos_reload_for(u64 instance);
int mos_stop_for(u64 instance);
int mos_engine_instance_create(struct engine_instance **context);
/* The owner polls native/Flash Image activation while existing Instances
 * keep serving; only a READY context may enter the registry. */
int mos_engine_image_post(enum mos_image_format format,struct engine_instance **context);
int mos_engine_native_copy_post(struct engine_instance **context);
int mos_engine_native_copy_from_post(u32 source_slot,struct engine_instance **context);
int mos_engine_native_copy(struct engine_instance **context);
u64 mos_engine_native_model_key(void);
int mos_engine_image_poll(struct engine_instance *context);
u64 mos_engine_instance_image(struct engine_instance *context);
/* The activation phase a Graph load reached when it failed. */
u32 mos_engine_image_phase(struct engine_instance *context);
const char *mos_engine_instance_name(struct engine_instance *context);
const char *mos_instance_model_name(u64 instance);
u64 mos_instance_image_key(u64 instance); /* stable until logical Instance destroy */
int mos_engine_instance_identity(struct engine_instance *context,u64 output[11]);
int mos_engine_instance_bounds(struct engine_instance *context,u64 output[12]);
struct mos_text_model *mos_engine_instance_text(struct engine_instance *context);
int mos_engine_instance_load(struct engine_instance *context);
int mos_engine_instance_path(struct engine_instance *context,u32 mode);
bool mos_engine_instance_ready(struct engine_instance *context);
int mos_engine_instance_profile(struct engine_instance *context,u32 op,u64 *out);
int mos_engine_instance_reserve_budget(struct engine_instance *context,const struct mos_work *work,const u32 *prompt,u32 budget);
int mos_engine_instance_admit_check(struct engine_instance *context,u32 count,const struct mos_submission *items);
int mos_engine_instance_release(struct engine_instance *context,const struct mos_work *work);
u64 mos_engine_instance_gather_ns(struct engine_instance *context);
int mos_engine_instance_prefix(struct engine_instance *context,u32 op,const struct mos_work *work);
long long mos_engine_instance_prefix_lookup(struct engine_instance *,const struct mos_work *,const u32 *,u64 scope);
int mos_engine_instance_prefix_publish(struct engine_instance *,const struct mos_work *,u64 scope);
int mos_engine_instance_prefix_restore_start(struct engine_instance *,const struct mos_work *,const u32 *,u64,
 struct mos_prefix_restore_receipt *);
int mos_engine_instance_prefix_restore_cancel(struct engine_instance *,u64);
int mos_engine_instance_prefix_restore_poll(struct engine_instance *,u64,struct mos_prefix_restore_receipt *);

int mos_engine_instance_prefix_invalidate(struct engine_instance *);
int mos_engine_instance_prefill_quantum(struct engine_instance *context,u32 requested,u32 count,const struct mos_work *work);
int mos_engine_instance_submit(struct engine_instance *context,u32 phase,u32 count,const struct mos_work *work);
int mos_engine_instance_poll(struct engine_instance *context,u32 *out);
int mos_engine_instance_batch(struct engine_instance *context,u32 phase,u32 count,const struct mos_work *work,u32 *out);
int mos_engine_instance_placement_post(struct engine_instance *context,u32 resident,u64 step);
int mos_engine_instance_placement_poll(struct engine_instance *context,u64 step);
int mos_engine_instance_unload(struct engine_instance *context);
int mos_admit_batch_for(u64 instance,u64 session,u32 count,const struct mos_submission *items,u64 now,struct mos_handle *handles);
u32 mos_admission_capacity_for(u64 instance);
int mos_admit_batch(u64 session,u32 count,const struct mos_submission *items,u64 now,struct mos_handle *handles);
u32 mos_admission_capacity(void);
int mos_advance(struct mos_event *event);
int mos_submit(void);
int mos_in_flight(void);
int mos_request_memory_headroom(u64 out[2]);
struct mos_ready_work {u32 prefill,decode;};
/* 0: keep gathering this Instance's prompts; 1: eligible to post. */
int mos_instance_gather_ready(u64 instance,const struct mos_ready_work *ready,u64 now);
int mos_ready_work_for(u64 instance,struct mos_ready_work *out);
int mos_step_budget_for(u64 instance,u32 prefill_tokens,u32 prefill_batch,u32 decode_batch);
void mos_ready_work(struct mos_ready_work *out);
int mos_step_budget(u32 prefill_tokens,u32 prefill_batch,u32 decode_batch);
int mos_poll(struct mos_event *events);
int mos_cancel(u64 session,struct mos_handle h);
int mos_ack(u64 session,struct mos_handle h,u64 now);
void mos_stats(struct mos_accounting *out);
int mos_stop(void);
int mos_quiesce(void);
int mos_reload(void);
int mos_park(void), mos_activate(void), mos_placement_poll(void);
void mos_management(u64 out[3]);
#endif
