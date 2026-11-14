/* SPDX-License-Identifier: MIT */
/* One owner ABI. The absent-device backend is only the CPU suite's checked
 * fixture; it never claims model arithmetic or a GPU completion. */
#include "platform.h"
#include "../../os/engine/rows.h"
extern bool mos_gpu_ready(void);
extern int mos_gpu_load(void),mos_gpu_reserve(const struct mos_work *,const u32 *),mos_gpu_release(const struct mos_work *);
extern int mos_gpu_prefill_quantum(u32,u32,const struct mos_work *),mos_gpu_submit(u32,u32,const struct mos_work *),mos_gpu_poll(u32 *);
extern u32 mos_gpu_request_capacity(void);
extern int mos_gpu_request_supported(u32,u32);
extern int mos_gpu_bind_slots(const struct mos_work *,const u32 *,u32);
extern int mos_gpu_profile(u32,u64 *),mos_gpu_supports(u32,u32,const struct mos_work *),mos_gpu_resume(void);
#include "../engine/native-owner.c"
#include "../offload/sequence.h"
#include "../../os/image/image.h"
/* Component controls may omit the offload Image; actual serving links these
 * provider ports from the same canonical Image translation unit. */
struct mos_data_image;struct mos_text_model;
extern int mos_strata_model_create(void **,const void *,u64) __attribute__((weak));
extern int mos_strata_model_describe(void *,struct mos_model_description *) __attribute__((weak));
extern int mos_strata_model_prepare_poll(void *) __attribute__((weak));
extern int mos_strata_model_bind(void *,struct mos_data_image *,const void *,u64) __attribute__((weak));
extern int mos_strata_model_bind_poll(void *) __attribute__((weak));
extern int mos_strata_model_state_post(void *) __attribute__((weak));
extern int mos_strata_model_state_poll(void *) __attribute__((weak));
extern u32 mos_strata_model_capacity(void *) __attribute__((weak));
extern int mos_strata_model_prefix_open(void *,const struct mos_object_id *,void **) __attribute__((weak));
extern int mos_strata_model_prefix_rebind(void *,const struct mos_object_id *,void *) __attribute__((weak));
extern int mos_strata_model_prefix_budget(void *,u64 *) __attribute__((weak));
extern int mos_strata_model_post(void *,u32,const int *,u32,u32,struct mos_speculation *) __attribute__((weak));
extern int mos_strata_model_poll(void *,const int **,u32 *) __attribute__((weak));
extern int mos_strata_model_prompt(void *,const int *,u32,u32) __attribute__((weak));
extern u32 mos_strata_model_drafts(void *) __attribute__((weak));
extern int mos_strata_model_draft_post(void *,u32,const int *,u32,u32) __attribute__((weak));
extern int mos_strata_model_draft_poll(void *,const int **,u32 *) __attribute__((weak));
extern int mos_strata_model_windows(void *,u64 *) __attribute__((weak));
extern int mos_strata_model_kernel_report(void *) __attribute__((weak));
extern int mos_strata_model_close(void *) __attribute__((weak));
extern int mos_strata_model_close_poll(void *) __attribute__((weak));
extern struct mos_text_model *mos_strata_model_text(void *) __attribute__((weak));
extern int mos_strata_model_profile(void *,u32,u64 *) __attribute__((weak));
extern int mos_strata_model_policy(void *,u32) __attribute__((weak));
extern const char *mos_strata_model_policy_name(void *) __attribute__((weak));
extern int mos_strata_model_policy_get(void *,u64 *,u32) __attribute__((weak));
extern int mos_strata_model_policy_knob(void *,u32,u64) __attribute__((weak));
/* The cores the row workers actually run on, as the role runtime counted them. */
extern u32 mos_offload_capacity(void) __attribute__((weak));
extern int mos_strata_model_layer_routes(void *,u64 *,u64 *,u32,u64 *) __attribute__((weak));
extern int mos_strata_model_memory(void *,u64 *) __attribute__((weak));
extern int mos_strata_image_memory(void *,u64 *) __attribute__((weak));
extern int mos_strata_model_post_slots(void *,const int *,u32,const u64 *) __attribute__((weak));
extern int mos_strata_model_slot_park(void *,u32) __attribute__((weak));
extern int mos_strata_model_slot_move(void *,u32) __attribute__((weak));
extern int mos_strata_model_prompt_multi(void *,const int *,const u32 *,const u32 *,u32) __attribute__((weak));
extern int mos_strata_image_post(void **) __attribute__((weak));
extern int mos_strata_image_poll(void *) __attribute__((weak));
extern int mos_strata_image_view(void *,struct mos_data_image **,const void **,u64 *) __attribute__((weak));
extern int mos_strata_image_retire(void *) __attribute__((weak));
/* Mutable state belongs to the Rust Gpu's owned RAM object. The compatibility
 * pointer identifies the current public service; it owns no model storage. */
enum {FLASH_REQS=4,FLASH_QUEUE=160};
enum {FLASH_MULTI=1,FLASH_MULTI_ROWS=512,FLASH_GATHER_NS=2000000};
struct flash_req {
    struct mos_request_row row;bool frozen;u32 prompt_count,budget,position,produced,next_pos,qhead,qtail;int next_token;
    u64 scope,restore_ticket;u32 restored;
    struct mos_work request;struct mos_object_id prompt_owner;u32 *prompt;int *window;int queue[FLASH_QUEUE];
};
struct engine_instance {
    enum mos_image_format format;
    struct mos_object_id owner;
    struct source_instance model;
    struct source_image copy_image; /* immutable checkpoint descriptor, private KV/backend */
    u64 image_key;struct mos_model_description description;void *flash,*flash_image,*flash_prefix;
    u32 load_phase,flash_phase,flash_position,flash_prompt_count,flash_quantum,flash_step_rows,flash_step_kind;int load_error;
    u64 flash_placement;u32 flash_placement_mode,flash_placement_phase;
    struct mos_object_id flash_prompt_owner;u32 *flash_prompt;
    struct mos_work flash_work,flash_request;
    bool flash_owned,flash_new,flash_batched,flash_nodraft;
    struct flash_req reqs[FLASH_REQS];int cur;
    struct mos_work fb_work[FLASH_REQS];u32 fb_kind,fb_n,fb_i;u64 fs_t,fs_ns,fs_windows,fs_rows;bool fs_base,fb_multi;u64 fs_prev_cpu,fs_mv0[3];u32 mb_bank[FLASH_REQS],mb_i;u64 fs_prof0[MOS_PROFILE_WORDS],fs_routes0[12];
    /* Strata's speculative loop (generate.cpp): each window verifies the
     * last emitted token plus the draft head's proposals; the committed
     * outputs are handed out one per decode Step before the next window. */
    int *flash_window;const int *flash_drafts,*flash_emitted;struct mos_speculation flash_verify;
    u32 flash_budget,flash_produced,flash_draft_count,flash_emit_cursor,flash_emit_count;
    u32 flash_windows,flash_rounds;u64 flash_draft_ns,flash_draft_begin,flash_t_submit,flash_t_reset,flash_t_prompt,flash_t_post;
    /* Decode-phase split: Model profile and routing counters when the first
     * emitting window is posted, and the rows those windows carried. */
    u64 flash_decode_profile[MOS_PROFILE_WORDS],flash_decode_routes[12],flash_decode_rows;bool flash_decoding;
    u32 gpu_path; /* 0=qualified capture/native fallback,1=captured,2=native. */
    u64 captured_epoch;
    u32 captured_rows[MOS_REQUEST_CAPACITY]; /* provider row+1; zero means native-only */
    bool captured_pending,last_captured,fixture_slots[MOS_REQUEST_CAPACITY],fixture_pending;
    struct mos_work fixture_work[MOS_REQUEST_CAPACITY];
    unsigned fixture_count,fixture_phase;
};
static struct engine_instance *service_engine;
int mos_engine_instance_create(struct engine_instance **out) {
    if(!out || *out)return -EINVAL;
    struct mos_object_id id;int rc=mos_role_ram_alloc(4,sizeof(struct engine_instance),64,&id);if(rc)return rc;
    u64 physical,bytes;u32 tier;
    rc=mos_role_object_location(id,&physical,&bytes,&tier);
    if(rc || tier || bytes<sizeof(struct engine_instance)) {
        int drop=mos_role_object_free(id);return drop?drop:rc?rc:-EINVAL;
    }
    struct engine_instance *c=role_va(physical);memset(c,0,sizeof(*c));c->owner=id;c->cur=-1;
    c->format=MOS_IMAGE_NATIVE;c->image_key=source_default_image.key;
    if(!role_has_gpu&&!c->image_key)c->image_key=1; /* independent CPU fixture identity */
    if(!service_engine)service_engine=c;
    *out=c;return 0;
}
int mos_engine_image_post(enum mos_image_format format,struct engine_instance **out) {
 if(format==MOS_IMAGE_NATIVE && role_has_gpu) {
  int rc=mos_engine_instance_create(out);if(rc)return rc;
  rc=source_load_post(&(*out)->model,&source_default_image);
  if(rc)(*out)->load_error=rc;return rc;
 }
 if(format!=MOS_IMAGE_GRAPH||!role_has_gpu||!mos_strata_model_create||!mos_strata_image_post||!mos_strata_model_describe)return -ENODEV;
 int rc=mos_engine_instance_create(out);if(rc)return rc;
 struct engine_instance *c=*out;c->format=MOS_IMAGE_GRAPH;c->image_key=0;
 rc=mos_strata_image_post(&c->flash_image);
 if(rc){c->load_error=rc;return rc;}c->load_phase=1;return 0;
}
/* A native copy owns its weights, KV and execution metadata. The captured
 * provider has one qualified KV arena, so copies always use native Ops with
 * private KV instead of borrowing that arena or its global owner. */
int mos_engine_native_copy_post(struct engine_instance **out) {
 if(!role_has_gpu)return -ENODEV;
 int rc=mos_engine_instance_create(out);if(rc)return rc;
 struct engine_instance *c=*out;
 c->copy_image=source_default_image;c->copy_image.captured_kv=false;c->gpu_path=2;
 rc=source_load_post(&c->model,&c->copy_image);
 if(rc)c->load_error=rc;
 return rc;
}
/* The selected disk is probed by the owner before any Program publication.
 * Its directory supplies identity/geometry and is checked against the owner ABI. */
int mos_engine_native_copy_from_post(u32 slot,struct engine_instance **out) {
 if(!role_has_gpu)return -ENODEV;
 u64 descriptor[3];int rc=role_native_image_source_next(slot,descriptor);
 if(rc<=0 || descriptor[0]!=slot)return rc<0?rc:-ENODEV;
 rc=mos_engine_instance_create(out);if(rc)return rc;
 struct engine_instance *c=*out;
 c->copy_image=source_default_image;c->copy_image.captured_kv=false;c->gpu_path=2;
 c->image_key=0; /* selected disk identity is unknown until its directory */
 c->copy_image.bytes=descriptor[2];
 c->copy_image.disk_slot=slot;c->copy_image.disk_slot_valid=true;
 rc=source_load_post(&c->model,&c->copy_image);if(rc)c->load_error=rc;return rc;
}
int mos_engine_image_poll(struct engine_instance *c) {
 if(!c)return -EINVAL;if(c->load_error)return c->load_error;
 if(c->format==MOS_IMAGE_NATIVE) {
  if(!role_has_gpu)return -ENODEV;
  int rc=source_load_poll(&c->model);
  if(c->model.descriptor_bound)c->image_key=c->model.input->key;
  if(rc<0)c->load_error=rc;return rc;
 }
 if(c->format!=MOS_IMAGE_GRAPH)return -EINVAL;
 struct mos_image_activation_step activation={c->load_phase,c->load_error,c->flash,c->flash_image,c->description};
 const struct mos_image_activation_step_ports ports={
  mos_strata_image_poll,mos_strata_image_view,mos_strata_model_create,
  mos_strata_model_prepare_poll,mos_strata_model_bind,mos_strata_model_bind_poll,
  mos_strata_model_describe,mos_strata_model_state_post,mos_strata_model_state_poll};
 int rc=mos_image_activate_poll(&activation,&ports);
 c->load_phase=activation.phase;c->load_error=activation.error;
 c->flash=activation.model;c->flash_image=activation.image;c->description=activation.description;
 if(rc==1)c->image_key=c->description.key;
 return rc;
}
/* Compatibility control; new owner operations use copy_post/image_poll. */
int mos_engine_native_copy(struct engine_instance **out) {
 int rc=mos_engine_native_copy_post(out);if(rc)return rc;
 while((rc=mos_engine_image_poll(*out))==0)role_pause();
 return rc==1?0:rc;
}
u32 mos_engine_instance_format(struct engine_instance *c) {return c?c->format:MOS_IMAGE_UNKNOWN;}
/* The activation phase a Graph load reached, so a failure names where it
 * stopped instead of only the errno. */
u32 mos_engine_image_phase(struct engine_instance *c) {return c?c->load_phase:0;}
u64 mos_engine_instance_image(struct engine_instance *c) {return c?c->image_key:0;}
const char *mos_engine_instance_name(struct engine_instance *c) {
 if(!c)return NULL;
 if(c->format==MOS_IMAGE_GRAPH)return c->load_phase==4&&c->flash?c->description.name:NULL;
 if(c->model.input)return c->model.input->name;
 return !role_has_gpu&&role_fixture_inputs&&role_fixture_outputs?"checked-CPU-fixture":NULL;
}
const char *mos_engine_native_model_name(void) {
 extern u64 mos_instance_default(void) __attribute__((weak));
 extern const char *mos_instance_model_name(u64) __attribute__((weak));
 if(mos_instance_default && mos_instance_model_name) {
  u64 id=mos_instance_default();const char *owned=id?mos_instance_model_name(id):NULL;
  if(owned)return owned;
 }
 const char *name=mos_engine_instance_name(service_engine);
 return name&&(service_engine->format==MOS_IMAGE_NATIVE)?name:
     !role_has_gpu?"checked-CPU-fixture":source_default_image.name;
}
u64 mos_engine_native_model_key(void) {
 extern u64 mos_instance_default(void) __attribute__((weak));
 extern u64 mos_instance_image_key(u64) __attribute__((weak));
 if(mos_instance_default && mos_instance_image_key) {
  u64 id=mos_instance_default(),key=id?mos_instance_image_key(id):0;if(key)return key;
 }
 return service_engine&&(service_engine->format==MOS_IMAGE_NATIVE)?service_engine->image_key:
     source_default_image.key?source_default_image.key:!role_has_gpu?1:0;
}
/* Explicit semantic catalogue/provider labels, not a payload digest. The
 * directory/role/ABI checks admit the input; these labels scope core objects.
 * Copy the complete output only after readiness so rejected/pending callers
 * never see a mixture of bootstrap and loaded Image identity. */
int mos_engine_instance_identity(struct engine_instance *c,u64 out[11]) {
 if(!c || !out)return -EINVAL;
 if(!mos_engine_instance_ready(c))return -EBUSY;
 u64 words[11]={0};words[0]=words[8]=c->image_key;words[9]=120;words[10]=3;
 if(c->format==MOS_IMAGE_GRAPH) {
  words[1]=c->description.context;words[2]=c->description.vocab;
  words[4]=2; /* distinct provider, independent of a native family number */
 } else if(!role_has_gpu && !c->model.live) {
  words[1]=role_fixture_inputs;words[2]=role_fixture_outputs;
  words[4]=0;words[9]=words[10]=0; /* explicit CPU protocol fixture */
 } else {
  const struct source_image *in=c->model.input;
  if(!(c->format==MOS_IMAGE_NATIVE) || !in || in->key!=c->image_key)return -EINVAL;
  words[1]=in->bytes;words[2]=((u64)in->layer_count<<32)|in->hidden_size;
  words[3]=((u64)in->kv_heads<<32)|in->vocab_size;
  words[4]=1;words[5]=in->program_family;words[6]=in->program_count;
  words[7]=((u64)in->sequence<<32)|in->rows;
 }
 memcpy(out,words,sizeof(words));return 0;
}
int mos_engine_instance_storage(struct engine_instance *c,u64 out[MOS_STORAGE_WORDS]) {
 if(!c || !out)return -EINVAL;
 if(!role_has_gpu || !(c->format==MOS_IMAGE_NATIVE))return -EOPNOTSUPP;
 return source_storage_snapshot(&c->model,out);
}
int mos_engine_instance_bounds(struct engine_instance *c,u64 out[12]) {
 if(c && out && !role_has_gpu && (c->format==MOS_IMAGE_NATIVE) && !c->model.live) {
  if(!role_fixture_inputs || !role_fixture_outputs)return -ENODEV;
  u32 vocab=1;
  for(u32 i=0;i<role_fixture_inputs;i++)vocab=max_t(u32,vocab,role_fixture_input[i]+1);
  for(u32 i=0;i<role_fixture_outputs;i++)vocab=max_t(u32,vocab,role_fixture_output[i]+1);
  u64 fixture[12]={sizeof(*c),0,sizeof(*c),0,0,0,role_fixture_inputs,role_fixture_outputs,
      (u64)role_fixture_inputs+role_fixture_outputs,vocab,MOS_REQUEST_CAPACITY,role_fixture_inputs};
  memcpy(out,fixture,sizeof(fixture));return 0;
 }
 if(c && out && (c->format==MOS_IMAGE_NATIVE) && c->model.live && c->model.input) {
  struct source_instance *m=&c->model;
  u64 host=sizeof(*c)+m->metadata.bytes+m->frame_input.bytes+m->descriptor.bytes+m->weight_storage.bytes;
  u64 device=m->kv.bytes+m->scratch.bytes+m->frames.bytes+m->local.bytes;
  for(unsigned i=0;i<ARRAY_SIZE(m->program);i++) {
   const struct source_object *o=&m->program[i].object;
   // Immutable code can occupy either tier on a later load. This is the
   // declared capacity envelope, not the current physical inventory.
   host+=o->bytes;device+=o->bytes;
  }
  const struct source_layout *l=source_layout_for(m);
  // Request metadata is allocated lazily: at most one u32 prompt and one
  // u32 KV-cell index per sequence token, rounded to its actual RAM pages.
  // Backend-owned metadata is not free capacity for fictitious1MiB Requests.
  u64 request=ALIGN((u64)l->sequence*2*sizeof(u32),4096);
  out[2]=host+source_weight_bytes(m);out[3]=device+source_weight_bytes(m);
  out[0]=out[2]+request*l->batch;out[1]=out[3];
  out[4]=request;out[5]=0;
  /* A prompt may span fenced Steps; rows bounds each Step, not admission. */
  out[6]=l->sequence-1;
  out[7]=m->input->output?m->input->output:l->sequence-1;out[8]=l->sequence;
  out[9]=m->input->vocab_size;out[10]=l->batch;out[11]=l->rows;
  return 0;
 }
 if(!c||!out||c->format!=MOS_IMAGE_GRAPH||c->load_phase!=4)return -EINVAL;
 u64 model[3],image[2];int rc=mos_strata_model_memory(c->flash,model);if(rc)return rc;
 rc=mos_strata_image_memory(c->flash_image,image);if(rc)return rc;
 u64 prefix_budget=0;if(mos_strata_model_prefix_budget){rc=mos_strata_model_prefix_budget(c->flash,&prefix_budget);if(rc)return rc;}
 out[0]=model[0]+image[0]+prefix_budget+FLASH_REQS*model[2];out[1]=model[1]+image[1];   /* host room for FLASH_REQS requests */
 out[2]=model[0]+image[0]+prefix_budget;out[3]=model[1]+image[1];
 out[4]=model[2];out[5]=0;
 out[6]=c->description.context-1;out[7]=c->description.context-1;
 out[8]=c->description.context;out[9]=c->description.vocab;
 /* This provider posts one token/sequence through its single Work port. */
 out[10]=FLASH_REQS;out[11]=1;   /* up to four requests share the slot windows */
 return 0;
}
struct mos_text_model *mos_engine_instance_text(struct engine_instance *c) {
 return c&&c->format==MOS_IMAGE_GRAPH&&c->load_phase==4?mos_strata_model_text(c->flash):NULL;
}
/* Strata's short_read: a prompt of at most this many tokens is read in verify
 * windows; a longer one by the batched prompt path, up to its last token. */
enum {FLASH_SHORT_READ=64};
/* Several requests (docs/proposals/flash-batch-window.md): bank 0 is the session bank the prompt path writes; banks 1..3 are slot
 * banks. A request lives in reqs[]; cur is the one whose context is loaded in the singular flash_* fields (the prompt in
 * progress, or a lone request decoding with drafts). Any other live request is in slot mode: one row of the 4-row slot window,
 * advanced in lockstep with the others (every window moves every live request one token; the outputs wait in its queue). */
static int flash_find(const struct engine_instance *c,const struct mos_work *w) {
 return w?mos_request_rows_find(c->reqs,sizeof(c->reqs[0]),ARRAY_SIZE(c->reqs),
  w->handle.slot,w->handle.generation,w->request):-1;
}
static bool flash_any(const struct engine_instance *c) {
 return mos_request_rows_any(c->reqs,sizeof(c->reqs[0]),ARRAY_SIZE(c->reqs))>0;
}
/* Release itself stays infallible once its Request storage is gone. Cleanup
 * is a bounded provider post, progressed by the serialized HTTP owner. */
/* GSP/PMU reads are synchronous diagnostics, not serving Ops. Keep them
 * in existing instrumented builds; PF0 must not block unrelated Requests
 * after one stream completes merely to collect a clock observation. */
static void flash_clock_report(void) {
#if defined(MOS_PREFILL_PROFILE) && MOS_PREFILL_PROFILE
    u32 k[12];int clocks=m3_gpu_clock_samples(k);
    if(clocks)pr_info("ROLE_FLASH_CLOCKS status=%d\n",clocks);
    else pr_info("ROLE_FLASH_CLOCKS samples=%u span_us=%u gpc_khz=%u/%u/%u active_gpc_khz=%u/%u/%u dram_khz=%u/%u/%u other_frames=%u\n",
        k[0],k[10],k[1],k[2],k[3],k[4],k[5],k[6],k[7],k[8],k[9],k[11]);
#endif
}
static bool flash_others_live(const struct engine_instance *c) {
 return mos_request_rows_live(c->reqs,sizeof(c->reqs[0]),ARRAY_SIZE(c->reqs))>0;
}
static int flash_free_bank(const struct engine_instance *c) {
 return mos_request_rows_bank(c->reqs,sizeof(c->reqs[0]),ARRAY_SIZE(c->reqs),ARRAY_SIZE(c->reqs));
}
/* The never-started request i becomes the singular context. */
static void flash_load(struct engine_instance *c,u32 i) {
 struct flash_req *r=&c->reqs[i];
 c->flash_prompt_owner=r->prompt_owner;c->flash_prompt=r->prompt;c->flash_window=r->window;c->flash_prompt_count=r->prompt_count;
 c->flash_request=r->request;c->flash_owned=true;c->flash_new=!r->restored;c->flash_batched=false;c->flash_position=r->restored;c->flash_quantum=1;
 c->flash_budget=r->budget;c->flash_produced=c->flash_draft_count=c->flash_emit_cursor=c->flash_emit_count=0;
 c->flash_windows=c->flash_rounds=0;c->flash_draft_ns=0;c->flash_drafts=c->flash_emitted=NULL;c->cur=(int)i;
}
static bool flash_request_matches(struct engine_instance *c,const struct mos_work *w) {
 return c->cur>=0 && flash_find(c,w)==c->cur;
}
static int flash_reserve(struct engine_instance *c,const struct mos_work *w,const u32 *prompt,u32 budget) {
 if(c->load_phase!=4||!w||!prompt||!w->count||!budget||w->count>=c->description.context||budget>c->description.context-w->count)return -EINVAL;
 if(flash_find(c,w)>=0)return -EINVAL;
 int i=mos_request_rows_empty(c->reqs,sizeof(c->reqs[0]),ARRAY_SIZE(c->reqs));
 if(i<0)return -ENOSPC;
 /* The prompt copy, then one window of rows for the speculative loop. */
 u64 bytes=((u64)w->count+mos_strata_model_capacity(c->flash))*4;
 struct mos_object_id owner;int rc=mos_role_ram_alloc(4,bytes,64,&owner);if(rc)return rc;
 u32 *copy=mos_owner_ram_address(owner,bytes);
 if(!copy){int drop=mos_role_object_free(owner);return drop?drop:-EINVAL;}
 memcpy(copy,prompt,(u64)w->count*4);
 struct flash_req *r=&c->reqs[i];memset(r,0,sizeof(*r));
 r->row=(struct mos_request_row){.used=1,.slot=w->handle.slot,.generation=w->handle.generation,.request=w->request};r->request=*w;r->prompt_owner=owner;r->prompt=copy;r->window=(int *)copy+w->count;r->prompt_count=w->count;r->budget=budget;
 if(c->cur<0)flash_load(c,(u32)i);
 return 0;
}
/* The lone decoding request in cur becomes a slot-mode request in `bank` (its undelivered outputs go to its queue). */
static void flash_slotify(struct engine_instance *c,u32 bank) {
 struct flash_req *r=&c->reqs[c->cur];
 u32 left=c->flash_emit_count-min(c->flash_emit_cursor,c->flash_emit_count);
 r->qhead=r->qtail=0;
 for(u32 j=c->flash_emit_cursor;j<c->flash_emit_count;j++)r->queue[r->qtail++]=c->flash_emitted[j];
 r->next_token=c->flash_emit_count?c->flash_emitted[c->flash_emit_count-1]:(int)c->flash_work.token;
 r->next_pos=c->flash_position+left;r->position=c->flash_position;r->produced=c->flash_produced;r->budget=c->flash_budget;
 r->row.live=r->row.slotted=true;r->frozen=r->produced>=r->budget||r->next_pos+1>=c->description.context;r->row.bank=bank;
 c->cur=-1;c->flash_owned=false;c->flash_prompt=NULL;c->flash_window=NULL;c->flash_drafts=c->flash_emitted=NULL;
 c->flash_draft_count=c->flash_emit_count=c->flash_emit_cursor=0;c->flash_decoding=false;
}
/* Position the singular context at the next prompt segment: the batched path up to the last token, or windows. */
static void flash_segment(struct engine_instance *c) {
 u32 pos=c->flash_position,count=c->flash_prompt_count;struct mos_prompt_span span;
 int rc=mos_prompt_span((const int *)c->flash_prompt,count,pos,mos_strata_model_capacity(c->flash),pos,&span);
 c->flash_quantum=rc>0?span.rows:1;c->flash_batched=false;
 if(mos_strata_model_prompt&&count>FLASH_SHORT_READ&&pos+1<count){c->flash_quantum=count-1-pos;c->flash_batched=true;}
 c->flash_work.position=pos;c->flash_step_kind=0;c->flash_step_rows=min(c->flash_quantum,count-pos);
}
/* A prompt starts: park a live lone request, load the request, reset, first segment. Retried while -EBUSY. */
static int flash_begin_item(struct engine_instance *c) {
 struct mos_work *w=&c->fb_work[c->fb_i];int idx=flash_find(c,w),rc;
 if(idx<0||c->reqs[idx].row.live||c->reqs[idx].position)return -EINVAL;
 if(c->cur>=0&&c->cur!=idx) {
  if(c->reqs[c->cur].row.live) {
   int bank=flash_free_bank(c);if(bank<0)return -ENOSPC;
   if(!mos_strata_model_slot_park)return -EOPNOTSUPP;
   rc=mos_strata_model_slot_park(c->flash,(u32)bank);if(rc)return rc;
   flash_slotify(c,(u32)bank);
  } else {c->cur=-1;c->flash_owned=false;}   /* an unstarted request: its data stays in reqs[] */
 }
 for(u32 i=0;i<FLASH_REQS;i++) {   /* a slot-mode request in bank 0 makes room for the prompt */
  struct flash_req *o=&c->reqs[i];
  if(o->row.used&&o->row.slotted&&o->row.bank==0&&(int)i!=idx) {
   int bank=flash_free_bank(c);if(bank<0)return -ENOSPC;
   if(!mos_strata_model_slot_move)return -EOPNOTSUPP;
   rc=mos_strata_model_slot_move(c->flash,(u32)bank);if(rc)return rc;
   o->row.bank=(u32)bank;
  }
 }
 if(c->cur<0)flash_load(c,(u32)idx);
 c->flash_nodraft=flash_others_live(c);
 c->flash_work=*w;flash_segment(c);
 pr_info("ROLE_FLASH_PROMPT idx=%d request=%llu count=%u tokens=%u %u %u %u last=%u\n",idx,(u64)w->request,c->flash_prompt_count,c->flash_prompt[0],c->flash_prompt[1],c->flash_prompt[2],c->flash_prompt[3],c->flash_prompt[c->flash_prompt_count-1]);
 c->flash_t_submit=role_now_ns();c->flash_t_reset=c->flash_t_prompt=0;
 if(c->reqs[idx].restored) {
  c->flash_new=false;c->flash_t_reset=role_now_ns();c->flash_phase=2;
  c->reqs[idx].restored=0;return 0;
 }
 rc=mos_strata_model_state_post(c->flash);if(rc)return rc;
 c->flash_phase=1;return 0;
}
static int flash_submit_core(struct engine_instance *c,u32 phase,u32 count,const struct mos_work *w) {
 if(!w||count!=1||phase>1||!flash_request_matches(c,w)||c->load_phase!=4)return -EINVAL;
 if(c->flash_phase)return -EBUSY;
 if(w->position!=c->flash_position||w->position>=c->description.context||
  (!phase&&w->position>=c->flash_prompt_count)||(phase&&w->position<c->flash_prompt_count))return -EINVAL;
 c->flash_work=*w;c->flash_step_kind=phase;
 /* A window committed this position already: hand out its next output. */
 if(phase&&c->flash_emit_cursor<c->flash_emit_count){c->flash_phase=6;return 0;}
 c->flash_step_rows=phase?1:min(c->flash_quantum,c->flash_prompt_count-w->position);
 if(c->flash_new) {
  c->flash_t_submit=role_now_ns();c->flash_t_reset=c->flash_t_prompt=0;
  int rc=mos_strata_model_state_post(c->flash);if(rc)return rc;c->flash_phase=1;
 } else c->flash_phase=2;
 return 0;
}
static int flash_submit(struct engine_instance *c,u32 phase,u32 count,const struct mos_work *w) {
 if(!w||!count||count>FLASH_REQS||phase>1||c->load_phase!=4)return -EINVAL;
 if(c->flash_phase||c->fb_kind)return -EBUSY;

 if(phase&&count==1) {
  int idx=flash_find(c,w);if(idx<0)return -EINVAL;
  if(idx==c->cur&&!c->reqs[idx].row.slotted)return flash_submit_core(c,phase,count,w);
 }
 for(u32 i=0;i<count;i++) {
  int idx=flash_find(c,w+i);if(idx<0)return -EINVAL;
  const struct flash_req *r=&c->reqs[idx];
  if(phase&&(!r->row.live||!r->row.slotted||w[i].position!=r->position))return -EINVAL;
  if(!phase&&(r->row.live||r->position||w[i].position!=r->restored)) {
   pr_err("ROLE_FLASH_SUBMIT_REJECT idx=%d live=%d rpos=%u wpos=%u count=%u\n",idx,(int)r->row.live,r->position,w[i].position,count);
   return -EINVAL;
  }
 }
 memcpy(c->fb_work,w,count*sizeof(*w));c->fb_n=count;c->fb_i=0;
 if(!phase) {
  c->fb_kind=1;c->fb_multi=false;c->flash_phase=10;
  /* several prompts in one read: needs a bank for each and every prompt above the short read, all rows in one chunk */
  if(FLASH_MULTI&&count>=2&&mos_strata_model_prompt_multi&&mos_strata_model_slot_park&&mos_strata_model_slot_move) {
   u32 live=0,rows=0;bool ok=true;
   for(u32 i=0;i<FLASH_REQS;i++)if(c->reqs[i].row.used&&c->reqs[i].row.live)live++;
   for(u32 i=0;i<count;i++){const struct flash_req *r=&c->reqs[flash_find(c,w+i)];
    if(w[i].position||r->restored||r->prompt_count<=FLASH_SHORT_READ||r->prompt_count-1>FLASH_MULTI_ROWS){ok=false;break;}rows+=r->prompt_count-1;}
   if(ok&&live+count<=FLASH_REQS){c->fb_multi=true;c->flash_phase=15;}
  }
  return 0;
 }
 c->fb_kind=2;c->flash_phase=8;
 for(u32 i=0;i<count;i++){const struct flash_req *r=&c->reqs[flash_find(c,w+i)];if(r->qhead==r->qtail)c->flash_phase=9;}
 return 0;
}
/* Strata generate.cpp: prompt windows each followed by the draft head's
 * prompt pass; the last prompt token is a one-row window; afterwards every
 * window holds the last emitted token and the drafts, commits the accepted
 * prefix plus the target's next token, and one draft round follows. */
static bool flash_conditioning(const struct engine_instance *c) {
 return !c->flash_step_kind&&c->flash_work.position+c->flash_step_rows<c->flash_prompt_count;
}
static int flash_poll_core(struct engine_instance *c,u32 *out) {
 int rc;if(!out)return -EINVAL;
 bool drafting=!c->flash_nodraft&&mos_strata_model_drafts&&mos_strata_model_drafts(c->flash);
 switch(c->flash_phase) {
 case 12:
  rc=mos_prefix_snapshot_save_poll(c->flash_prefix);if(!rc)return 0;
  if(rc!=1&&rc!=2)return rc;
  pr_info("ROLE_FLASH_PREFIX_SAVE published=%u consumed=%u dependencies=%u tier=0\n",rc==1,c->flash_position,c->flash_prompt_count);
  *out=0;c->flash_phase=0;return 1;
 case 1:
  rc=mos_strata_model_state_poll(c->flash);if(rc!=1)return rc;
  c->flash_new=false;c->flash_t_reset=role_now_ns();c->flash_phase=2;return 0;
 case 2: {
  u32 position=c->flash_work.position,rows=c->flash_step_rows;
  const int *tokens=(const int *)c->flash_prompt+position;struct mos_speculation *verify=NULL;
  if(!c->flash_step_kind&&c->flash_batched&&mos_strata_model_prompt) {
   rc=mos_strata_model_prompt(c->flash,tokens,rows,position);
   if(rc==-EBUSY||rc==-EAGAIN)return 0;
   if(rc)return rc;
   c->flash_t_prompt=role_now_ns();
   *out=0;c->flash_position+=rows;
   if(c->flash_prefix&&!c->flash_nodraft&&c->cur>=0&&c->reqs[c->cur].scope&&
      c->flash_position+1==c->flash_prompt_count) {
    rc=mos_prefix_snapshot_save(c->flash_prefix,c->flash_prompt,c->flash_prompt_count,c->reqs[c->cur].scope);
    if(rc)return rc;c->flash_phase=12;return 0;
   }
   c->flash_phase=0;return 1;
  }
  if(c->flash_step_kind) {
   rc=mos_speculation_pack(c->flash_window,mos_strata_model_capacity(c->flash),(int)c->flash_work.token,
    c->flash_drafts,c->flash_draft_count,position,c->description.context,c->flash_budget-c->flash_produced,&rows);
   if(rc)return rc;
   tokens=c->flash_window;
   if(rows>1){c->flash_verify=(struct mos_speculation){.remaining=c->flash_budget-c->flash_produced};verify=&c->flash_verify;}
  }
  bool emitting=c->flash_step_kind||position+rows>=c->flash_prompt_count;
  if(emitting&&!c->flash_decoding&&mos_strata_model_windows) {
   rc=mos_strata_model_profile(c->flash,0,c->flash_decode_profile);if(rc)return rc;
   rc=mos_strata_model_windows(c->flash,c->flash_decode_routes);if(rc)return rc;
   c->flash_decoding=true;c->flash_decode_rows=0;
  }
  c->flash_t_post=role_now_ns();
  rc=mos_strata_model_post(c->flash,c->flash_step_kind,tokens,rows,position,verify);
  if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)return rc;c->flash_step_rows=rows;c->flash_phase=3;
  if(emitting)c->flash_decode_rows+=rows;
  return 0;
 }
 case 3: {
  const int *tokens;u32 rows;
  rc=mos_strata_model_poll(c->flash,&tokens,&rows);if(rc!=1)return rc;
  c->flash_emitted=tokens;c->flash_emit_count=rows;c->flash_emit_cursor=0;
  if(c->flash_t_submit&&!c->flash_step_kind&&c->flash_work.position+rows>=c->flash_prompt_count){
   u64 now=role_now_ns();
   pr_info("ROLE_FLASH_FIRST_TOKEN_PHASES reset_ns=%llu prompt_path_ns=%llu final_window_ns=%llu\n",c->flash_t_reset-c->flash_t_submit,c->flash_t_prompt?c->flash_t_prompt-c->flash_t_reset:0,now-c->flash_t_post);c->flash_t_submit=0;}
  if(!flash_conditioning(c)){c->flash_produced+=rows;c->flash_windows++;c->flash_draft_count=0;}
  c->flash_phase=drafting&&c->flash_produced<c->flash_budget?7:5;return 0;
 }
 case 7: {
  /* Draft-head prompt pass over the window's cells, or one draft round
   * from the window's committed outputs. */
  bool conditioning=flash_conditioning(c);u32 position=c->flash_work.position;
  rc=mos_strata_model_draft_post(c->flash,!conditioning,conditioning?(const int *)c->flash_prompt+position+1:c->flash_emitted,
   c->flash_emit_count,position);
  if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)return rc;c->flash_draft_begin=role_now_ns();c->flash_phase=4;return 0;
 }
 case 4: {
  const int *drafts;u32 count;
  rc=mos_strata_model_draft_poll(c->flash,&drafts,&count);if(rc!=1)return rc;
  c->flash_draft_ns+=role_now_ns()-c->flash_draft_begin;
  if(!flash_conditioning(c)){c->flash_drafts=drafts;c->flash_draft_count=count;c->flash_rounds++;}
  c->flash_phase=5;return 0;
 }
 case 5:
  if(flash_conditioning(c)) {
   *out=c->flash_emitted[c->flash_emit_count-1];c->flash_emit_count=0;
   c->flash_position+=c->flash_step_rows;c->flash_phase=0;return 1;
  }
  /* The window's first committed output answers this Step. */
  fallthrough;
 case 6:
  *out=c->flash_emitted[c->flash_emit_cursor++];c->flash_position++;c->flash_phase=0;return 1;
 default:return 0;
 }
}
static int flash_poll(struct engine_instance *c,u32 *out) {
 int rc;if(!out)return -EINVAL;
 if(!c->fb_kind)return flash_poll_core(c,out);
 if(c->fb_kind==1&&c->fb_multi) {   /* several prompts in one read, then one slot window for their last tokens */
  if(c->flash_phase==15) {   /* room: park a live lone request, move a bank-0 occupant, assign banks, reset */
   if(c->cur>=0) {
    if(c->reqs[c->cur].row.live) {
     int bank=flash_free_bank(c);if(bank<0)return -ENOSPC;
     rc=mos_strata_model_slot_park(c->flash,(u32)bank);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;
     flash_slotify(c,(u32)bank);
    } else {c->cur=-1;c->flash_owned=false;}
   }
   for(u32 i=0;i<FLASH_REQS;i++) {
    struct flash_req *o=&c->reqs[i];
    if(o->row.used&&o->row.live&&o->row.slotted&&o->row.bank==0) {
     int bank=flash_free_bank(c);if(bank<0)return -ENOSPC;
     rc=mos_strata_model_slot_move(c->flash,(u32)bank);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;
     o->row.bank=(u32)bank;
    }
   }
   /* seq 0 takes bank 0, the others the lowest banks no live request holds */
   u32 taken=0;for(u32 i=0;i<FLASH_REQS;i++)if(c->reqs[i].row.used&&c->reqs[i].row.live&&c->reqs[i].row.slotted)taken|=1u<<c->reqs[i].row.bank;
   for(u32 i=0,b=0;i<c->fb_n;i++){while(taken&(1u<<b))b++;c->mb_bank[i]=b;taken|=1u<<b;}
   c->flash_t_submit=role_now_ns();
   rc=mos_strata_model_state_post(c->flash);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;
   c->flash_phase=16;return 0;
  }
  if(c->flash_phase==16) {rc=mos_strata_model_state_poll(c->flash);if(rc!=1)return rc;c->flash_t_reset=role_now_ns();c->mb_i=1;c->flash_phase=17;return 0;}
  if(c->flash_phase==17) {   /* the reset session copied to the other sequences' banks */
   while(c->mb_i<c->fb_n) {
    rc=mos_strata_model_slot_park(c->flash,c->mb_bank[c->mb_i]);if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;c->mb_i++;
   }
   c->mb_i=0;c->flash_phase=18;return 0;
  }
  if(c->flash_phase==18) {   /* every prompt but its last token, in reads of at most one chunk of rows; the last tokens go through one slot window */
   while(c->mb_i<c->fb_n) {
    int tok[FLASH_MULTI_ROWS];u32 counts[FLASH_REQS],first=c->mb_i,rows=0,n=0;
    while(first+n<c->fb_n) {
     const struct flash_req *r=&c->reqs[flash_find(c,c->fb_work+first+n)];u32 k=r->prompt_count-1;
     if(rows+k>FLASH_MULTI_ROWS)break;
     memcpy(tok+rows,r->prompt,(u64)k*4);counts[n]=k;rows+=k;n++;
    }
    if(!n)return -EINVAL;
    rc=mos_strata_model_prompt_multi(c->flash,tok,counts,c->mb_bank+first,n);
    if(rc==-EBUSY||rc==-EAGAIN)return 0;if(rc)return rc;
    c->mb_i=first+n;
   }
   c->flash_t_prompt=role_now_ns();
   for(u32 i=0;i<c->fb_n;i++){struct flash_req *r=&c->reqs[flash_find(c,c->fb_work+i)];
    r->row.live=r->row.slotted=true;r->frozen=false;r->row.bank=c->mb_bank[i];r->next_token=(int)r->prompt[r->prompt_count-1];
    r->next_pos=r->prompt_count-1;r->position=r->prompt_count-1;r->produced=0;r->qhead=r->qtail=0;}
   pr_info("ROLE_FLASH_MULTI_PROMPT seqs=%u reset_ns=%llu prompt_ns=%llu\n",c->fb_n,c->flash_t_reset-c->flash_t_submit,c->flash_t_prompt-c->flash_t_reset);
   c->fb_kind=2;c->fb_multi=false;c->flash_phase=9;return 0;   /* the window delivers the first tokens like a decode Step */
  }
  return 0;
 }
 if(c->fb_kind==1) {   /* prompts, one after another: each runs to its first token inside this one Step */
  if(c->flash_phase==10) {rc=flash_begin_item(c);if(rc==-EBUSY||rc==-EAGAIN)return 0;return rc;}
  u32 tok=0;rc=flash_poll_core(c,&tok);if(rc!=1)return rc;
  if(c->flash_position<c->flash_prompt_count) {flash_segment(c);if(!c->flash_new)c->flash_phase=2;return 0;}
  out[c->fb_i]=tok;pr_info("ROLE_FLASH_FIRST idx=%u first_token=%u position=%u\n",c->fb_i,tok,c->flash_position);
  struct flash_req *r=&c->reqs[c->cur];r->row.live=true;r->position=c->flash_position;
  if(flash_others_live(c)) {   /* the new request joins the slot windows in bank 0 */
   rc=mos_strata_model_slot_park(c->flash,0);if(rc)return rc;
   flash_slotify(c,0);
  }
  if(++c->fb_i<c->fb_n){c->flash_phase=10;return 0;}
  c->fb_kind=0;return 1;
 }
 if(c->flash_phase==9) {   /* one slot window: every live request advances one token */
  int tokens[4]={0,0,0,0};u64 pos[4]={0,0,0,0};u32 rows=0;
  for(u32 i=0;i<FLASH_REQS;i++){struct flash_req *r=&c->reqs[i];if(r->row.used&&r->row.live&&r->row.slotted&&!r->frozen){tokens[r->row.bank]=r->next_token;pos[r->row.bank]=r->next_pos;rows++;}}
  if(!c->fs_base&&mos_strata_model_profile&&mos_strata_model_windows&&!mos_strata_model_profile(c->flash,0,c->fs_prof0)&&!mos_strata_model_windows(c->flash,c->fs_routes0)){u64 rr[48],cc[48];if(mos_strata_model_layer_routes)mos_strata_model_layer_routes(c->flash,rr,cc,48,c->fs_mv0);c->fs_base=true;}
  c->fs_t=role_now_ns();c->fs_rows+=rows;
  rc=mos_strata_model_post_slots(c->flash,tokens,4,pos);if(rc==-EBUSY||rc==-EAGAIN)return 0;
  if(rc)return rc;
  c->flash_phase=11;return 0;
 }
 if(c->flash_phase==11) {
  const int *t;u32 rows;rc=mos_strata_model_poll(c->flash,&t,&rows);if(rc!=1)return rc;
  if(rows<4)return -EIO;
  c->fs_windows++;c->fs_ns+=role_now_ns()-c->fs_t;
  if(!(c->fs_windows%8)&&mos_strata_model_windows){u64 q[12];if(!mos_strata_model_windows(c->flash,q)){pr_info("ROLE_FLASH_SLOT_TREND window=%llu cpu_experts_in_last_8=%llu\n",c->fs_windows,q[2]-c->fs_prev_cpu);c->fs_prev_cpu=q[2];}}
  if(c->fs_windows<6)pr_info("ROLE_FLASH_SLOT_WINDOW n=%llu ns=%llu tokens=%d %d %d %d\n",c->fs_windows,role_now_ns()-c->fs_t,t[0],t[1],t[2],t[3]);
  for(u32 i=0;i<FLASH_REQS;i++){struct flash_req *r=&c->reqs[i];
   if(!(r->row.used&&r->row.live&&r->row.slotted&&!r->frozen))continue;
   if(r->qtail>=FLASH_QUEUE)return -ENOSPC;
   r->queue[r->qtail++]=t[r->row.bank];r->next_token=t[r->row.bank];r->next_pos++;r->produced++;
   if(r->produced>=r->budget||r->next_pos+1>=c->description.context)r->frozen=true;}
  c->flash_phase=8;
 }
 /* phase 8: each work takes the next token of its queue */
 for(u32 i=0;i<c->fb_n;i++){int k=flash_find(c,c->fb_work+i);if(k<0){out[i]=0;continue;}   /* released meanwhile */
  struct flash_req *r=&c->reqs[k];
  if(r->qhead==r->qtail)return -EIO;
  out[i]=(u32)r->queue[r->qhead++];r->position++;}
 c->fb_kind=0;c->flash_phase=0;return 1;
}
void *mos_owner_ram_address(struct mos_object_id id,u64 need) {
    u64 physical,bytes;u32 tier;
    if(!need || mos_role_object_location(id,&physical,&bytes,&tier) || tier || bytes<need)return NULL;
    return role_va(physical);
}
int mos_engine_instance_select(struct engine_instance *c) {
    if(service_engine==c)return 0;
    if(service_engine) {
        struct engine_instance *old=service_engine;
        if(old->format==MOS_IMAGE_GRAPH&&(flash_any(old)||old->flash_phase||old->load_phase!=4))return -EBUSY;
        if(old->fixture_pending || old->model.pending || old->model.step_queued ||
           old->model.move_stage || old->model.placement_queued)return -EBUSY;
        for(unsigned i=0;i<MOS_REQUEST_CAPACITY;i++)if(old->fixture_slots[i] || old->model.owners[i])return -EBUSY;
    }
    service_engine=c;return 0;
}
int mos_engine_instance_path(struct engine_instance *c,u32 mode) {
    if(!c)return -ENODEV;
    if(mode>2)return -EINVAL;
    if(c->format==MOS_IMAGE_GRAPH)return mode==1?-EOPNOTSUPP:0;
    if(c->captured_pending || c->model.step_queued)return -EBUSY;
    c->gpu_path=mode;return 0;
}
/* Request handles name scheduler slots, not rows in a captured input table.
 * Lease the actual provider rows independently and keep source KV ownership. */
static u32 engine_captured_free_row(const struct engine_instance *c,u32 capacity) {
    for(u32 row=1;row<=capacity;row++) {
        bool used=false;
        for(unsigned owner=0;owner<ARRAY_SIZE(c->captured_rows);owner++)
            if(c->captured_rows[owner]==row){used=true;break;}
        if(!used)return row;
    }
    return 0;
}
static bool engine_captured_work(const struct engine_instance *c,u32 count,
    const struct mos_work *work,struct mos_work *captured) {
    if(!work || count>MOS_REQUEST_CAPACITY)return false;
    for(u32 i=0;i<count;i++) {
        u32 owner=work[i].handle.slot;
        if(owner>=ARRAY_SIZE(c->captured_rows) || !c->captured_rows[owner])return false;
        captured[i]=work[i];captured[i].handle.slot=c->captured_rows[owner]-1;
    }
    return true;
}
static int reserve_both(struct engine_instance *c,const struct mos_work *w,const u32 *prompt,u32 budget) {
    int rc=source_reserve_budget(&c->model,w,prompt,budget);if(rc)return rc;
    if(!source_uses_captured_kv(&c->model) || w->position ||
       !mos_gpu_request_supported(w->count,c->model.credits[w->handle.slot]))return 0;
    u32 row=engine_captured_free_row(c,mos_gpu_request_capacity());
    if(!row)return 0;
    struct mos_work captured=*w;captured.handle.slot=row-1;
    rc=mos_gpu_reserve(&captured,prompt);
    if(!rc) {
        rc=mos_gpu_bind_slots(&captured,c->model.slot[w->handle.slot],c->model.credits[w->handle.slot]);
        if(rc){int release=mos_gpu_release(&captured);if(release)return release;}
    }
    if(rc){int release=source_release(&c->model,w);return release?release:rc;}
    c->captured_rows[w->handle.slot]=row;
    return 0;
}
int mos_native_model_input_present(void) {return source_image_present();}
int mos_engine_async(void) { return 1; }
bool mos_engine_instance_ready(struct engine_instance *c) {
    if(!c)return false;if(c->format==MOS_IMAGE_GRAPH)return c->load_phase==4&&!c->load_error;
    return role_has_gpu ? c->model.live && (!source_uses_captured_kv(&c->model)||mos_gpu_ready()) : role_fixture_outputs != 0; }
int mos_engine_instance_load(struct engine_instance *c) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH)return c->load_phase==4?0:-EBUSY;
    if(role_has_gpu){int rc=0;
        if(c->model.live)return source_training_probe(&c->model);
        if(source_default_image.captured_kv){rc=mos_gpu_load();if(rc)return source_activation_error("captured_load",__LINE__,rc);}
        c->last_captured=false;
        rc=source_load(&c->model,&source_default_image);
        if(c->model.descriptor_bound)c->image_key=c->model.input->key;
        return rc?rc:source_training_probe(&c->model);}
    return role_fixture_inputs && role_fixture_outputs ? 0 : -ENODEV;
}
int mos_engine_prefix_start(void) {
    if(!role_has_gpu)return 0;
    /* The provider owns one scoped key and its physical block references.
     * Charge both its exact token copy and slot metadata in the same Object. */
    if(!service_engine || !service_engine->model.live || !service_engine->model.input)return -ENODEV;
    if(service_engine->model.input->program_family)return 0;
    return mos_prefix_layout(1,1024,source_layout_for(&service_engine->model)->sequence-1,2*1024*sizeof(u32),0);
}
int mos_engine_instance_policy(struct engine_instance *c,u32 kind) {
    if(!c)return -ENODEV;
    return c->format==MOS_IMAGE_GRAPH&&mos_strata_model_policy?mos_strata_model_policy(c->flash,kind):-EOPNOTSUPP;
}
int mos_engine_instance_policy_get(struct engine_instance *c,u64 *out,u32 count) {
    if(!c)return -ENODEV;
    return c->format==MOS_IMAGE_GRAPH&&mos_strata_model_policy_get?mos_strata_model_policy_get(c->flash,out,count):-EOPNOTSUPP;
}
const char *mos_engine_instance_policy_name(struct engine_instance *c) {
    if(!c||c->format!=MOS_IMAGE_GRAPH||!mos_strata_model_policy_name)return 0;
    return mos_strata_model_policy_name(c->flash);
}
int mos_engine_instance_policy_knob(struct engine_instance *c,u32 knob,u64 value) {
    if(!c)return -ENODEV;
    return c->format==MOS_IMAGE_GRAPH&&mos_strata_model_policy_knob?mos_strata_model_policy_knob(c->flash,knob,value):-EOPNOTSUPP;
}
/* The device channel this Instance's Steps run on: Flash keeps the producer's
 * first idle channel and a native Instance its last; -1 when a Step may take
 * the captured path, which borrows the one channel every path can reach. */
int mos_engine_instance_channel(struct engine_instance *c) {
    if(!c || !role_has_gpu)return -1;
    if(c->format==MOS_IMAGE_GRAPH)return 0;
    if(source_uses_captured_kv(&c->model) && c->gpu_path!=2)return -1;
    u32 channels=m3_native_channel_count();
    return channels?(int)channels-1:-1;
}
int mos_engine_instance_layer_routes(struct engine_instance *c,u64 *routed,u64 *cpu,u32 n,u64 *moves) {
    if(!c)return -ENODEV;
    if(c->format!=MOS_IMAGE_GRAPH||!c->flash||!mos_strata_model_layer_routes)return 0;
    return mos_strata_model_layer_routes(c->flash,routed,cpu,n,moves);
}
int mos_engine_instance_profile(struct engine_instance *c,u32 op, u64 *out) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        if(!c->flash){if(out)mos_profile_reset(out,0);return 0;}
        int rc=mos_strata_model_profile(c->flash,op==3?1:op,out);
        if(rc || !out || !mos_strata_model_windows)return rc;
        u64 windows[12];rc=mos_strata_model_windows(c->flash,windows);if(rc)return rc;
        out[MOS_PROFILE_ROUTED_EXPERT_ROWS_TOTAL]=windows[0];
        out[MOS_PROFILE_CPU_EXPERT_ROWS_TOTAL]=windows[1];
        out[MOS_PROFILE_AVAILABLE]|=MOS_PROFILE_BIT(ROUTED_EXPERT_ROWS_TOTAL)|MOS_PROFILE_BIT(CPU_EXPERT_ROWS_TOTAL);
        return 0;
    }
    if(role_has_gpu) {
        /* op 3 is op 1 plus native kernel completion times. */
        mos_gpu_profile(op==3?1:op,NULL);
        source_profile_control(&c->model,op);
        if(op<=1 || op==3) {
            if(op)mos_profile_reset(c->model.times,MOS_PROFILE_NATIVE_FIELDS);
            c->model.profiling=op!=0;
            c->model.kernel_times=op==3;
            c->model.profile_step=false;
        }
        if(out) {
            u64 captured[MOS_PROFILE_WORDS]={};
            int rc=mos_gpu_profile(2,captured);if(rc)return rc;
            memcpy(out,c->model.times,sizeof(c->model.times));
            out[MOS_PROFILE_FORMAT]=MOS_PROFILE_VERSION;
            mos_profile_merge(out,captured);
        }
        return 0;
    }
    if (out)
        memset(out, 0, MOS_PROFILE_WORDS * sizeof(*out));
    return 0;
}
static int fixture_reserve(struct engine_instance *c,const struct mos_work *w,const u32 *prompt) {
    if (w->handle.slot >= ARRAY_SIZE(c->fixture_slots) || c->fixture_slots[w->handle.slot] || w->count != role_fixture_inputs ||
        memcmp(prompt, role_fixture_input, w->count * 4))
        return -EINVAL;
    c->fixture_slots[w->handle.slot] = true;
    return 0;
}
int mos_engine_instance_reserve_budget(struct engine_instance *c,const struct mos_work *w,const u32 *prompt,u32 budget) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH)return flash_reserve(c,w,prompt,budget);
    return role_has_gpu?reserve_both(c,w,prompt,budget):fixture_reserve(c,w,prompt);
}
int mos_engine_instance_admit_check(struct engine_instance *c,u32 count,const struct mos_submission *items) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        if(!count||count>FLASH_REQS||!items)return -EMSGSIZE;
        for(u32 i=0;i<count;i++)if(!(items[i].count<c->description.context&&items[i].budget<=c->description.context-items[i].count))return -EMSGSIZE;
        return 0;
    }
    return role_has_gpu?source_admit_check(&c->model,count,items):0;
}
u64 mos_engine_instance_gather_ns(struct engine_instance *c) {return c&&c->format==MOS_IMAGE_GRAPH&&FLASH_MULTI?FLASH_GATHER_NS:0;}
int mos_engine_instance_release(struct engine_instance *c,const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        int idx=w?flash_find(c,w):-1;
        pr_info("ROLE_FLASH_RELEASE request=%llu idx=%d cur=%d phase=%u fb=%u\n",w?(u64)w->request:0,idx,c->cur,c->flash_phase,c->fb_kind);
        if(!w||idx<0)return -EINVAL;
        if((c->flash_phase||c->fb_kind)&&(idx==c->cur||!c->reqs[idx].row.slotted))return -EBUSY;   /* a slot-mode request may leave while a window of the others runs */
        if(idx!=c->cur) {   /* a slot-mode or never-started request: nothing loaded, only its prompt copy */
            struct flash_req *r=&c->reqs[idx];
            if(r->row.slotted)pr_info("ROLE_FLASH_SLOT_REQUEST bank=%u produced=%u position=%u engine_windows=%llu window_ns=%llu avg_rows_x100=%llu\n",
                r->row.bank,r->produced,r->position,c->fs_windows,c->fs_ns,c->fs_windows?c->fs_rows*100/c->fs_windows:0);
            int rc=mos_role_object_free(r->prompt_owner);if(rc)return rc;
            memset(r,0,sizeof(*r));
            if(!flash_any(c)&&c->fs_base) {   /* the last slot-mode request left: what the slot windows cost */
                u64 p[MOS_PROFILE_WORDS],q[12];const u64 *b=c->fs_prof0,*g=c->fs_routes0;
                if(!mos_strata_model_profile(c->flash,0,p)&&!mos_strata_model_windows(c->flash,q))
                    pr_info("ROLE_FLASH_SLOT_DECODE windows=%llu rows=%llu routed=%llu cpu_rows=%llu cpu_experts=%llu step_ns=%llu router_wait_ns=%llu expert_input_ns=%llu expert_cpu_ns=%llu ple_ns=%llu commit_ns=%llu policy_ns=%llu metadata_ns=%llu poll_ns=%llu hop_in_ns=%llu plan_ns=%llu cpu_expert_ns=%llu hop_out_ns=%llu device_ns=%llu resident_layers=%llu resident_ns=%llu waits=%llu gap_max_ns=%llu\n",
                        c->fs_windows,c->fs_rows,q[0]-g[0],q[1]-g[1],q[2]-g[2],
                        p[MOS_PROFILE_STEP_NS]-b[MOS_PROFILE_STEP_NS],p[MOS_PROFILE_ROUTER_WAIT_NS]-b[MOS_PROFILE_ROUTER_WAIT_NS],
                        p[MOS_PROFILE_EXPERT_INPUT_NS]-b[MOS_PROFILE_EXPERT_INPUT_NS],p[MOS_PROFILE_EXPERT_CPU_NS]-b[MOS_PROFILE_EXPERT_CPU_NS],
                        p[MOS_PROFILE_PLE_NS]-b[MOS_PROFILE_PLE_NS],p[MOS_PROFILE_COMMIT_NS]-b[MOS_PROFILE_COMMIT_NS],
                        p[MOS_PROFILE_POLICY_NS]-b[MOS_PROFILE_POLICY_NS],p[MOS_PROFILE_METADATA_NS]-b[MOS_PROFILE_METADATA_NS],
                        p[MOS_PROFILE_POLL_NS]-b[MOS_PROFILE_POLL_NS],q[3]-g[3],q[4]-g[4],q[5]-g[5],q[6]-g[6],q[7]-g[7],q[8]-g[8],q[9]-g[9],q[10]-g[10],q[11]);
                {u64 rr[48],cc[48],mv[3]={0,0,0};if(mos_strata_model_layer_routes&&mos_strata_model_layer_routes(c->flash,rr,cc,48,mv)>=0)
                    pr_info("ROLE_FLASH_SLOT_TIER swaps=%llu bytes_in=%llu bytes_out=%llu windows=%llu\n",mv[0]-c->fs_mv0[0],mv[1]-c->fs_mv0[1],mv[2]-c->fs_mv0[2],c->fs_windows);}
                c->fs_base=false;c->fs_windows=c->fs_ns=c->fs_rows=0;
            }
            return 0;
        }
        pr_info("ROLE_FLASH_SPECULATION windows=%u emitted=%u draft_rounds=%u draft_ns=%llu\n",
            c->flash_windows,c->flash_produced,c->flash_rounds,c->flash_draft_ns);
        flash_clock_report();
        if(mos_strata_model_kernel_report)mos_strata_model_kernel_report(c->flash);
        if(c->flash_decoding) {
            u64 p[MOS_PROFILE_WORDS],r[12];const u64 *q=c->flash_decode_profile,*s=c->flash_decode_routes;
            if(!mos_strata_model_profile(c->flash,0,p)&&!mos_strata_model_windows(c->flash,r))
                pr_info("ROLE_FLASH_DECODE policy=%s workers=%u windows=%u rows=%llu routed=%llu cpu_rows=%llu cpu_experts=%llu step_ns=%llu "
                    "router_wait_ns=%llu expert_input_ns=%llu expert_cpu_ns=%llu ple_ns=%llu commit_ns=%llu policy_ns=%llu "
                    "metadata_ns=%llu poll_ns=%llu draft_ns=%llu hop_in_ns=%llu plan_ns=%llu cpu_expert_ns=%llu hop_out_ns=%llu device_ns=%llu resident_layers=%llu resident_ns=%llu waits=%llu gap_max_ns=%llu\n",
                    mos_strata_model_policy_name?mos_strata_model_policy_name(c->flash):"static",
                    mos_offload_capacity?mos_offload_capacity():0,
                    c->flash_windows,c->flash_decode_rows,r[0]-s[0],r[1]-s[1],r[2]-s[2],
                    p[MOS_PROFILE_STEP_NS]-q[MOS_PROFILE_STEP_NS],p[MOS_PROFILE_ROUTER_WAIT_NS]-q[MOS_PROFILE_ROUTER_WAIT_NS],
                    p[MOS_PROFILE_EXPERT_INPUT_NS]-q[MOS_PROFILE_EXPERT_INPUT_NS],p[MOS_PROFILE_EXPERT_CPU_NS]-q[MOS_PROFILE_EXPERT_CPU_NS],
                    p[MOS_PROFILE_PLE_NS]-q[MOS_PROFILE_PLE_NS],p[MOS_PROFILE_COMMIT_NS]-q[MOS_PROFILE_COMMIT_NS],
                    p[MOS_PROFILE_POLICY_NS]-q[MOS_PROFILE_POLICY_NS],p[MOS_PROFILE_METADATA_NS]-q[MOS_PROFILE_METADATA_NS],
                    p[MOS_PROFILE_POLL_NS]-q[MOS_PROFILE_POLL_NS],c->flash_draft_ns,r[3]-s[3],r[4]-s[4],r[5]-s[5],r[6]-s[6],r[7]-s[7],r[8]-s[8],r[9]-s[9],r[10]-s[10],r[11]);
            c->flash_decoding=false;
        }
        int rc=mos_role_object_free(c->flash_prompt_owner);if(rc)return rc;
        c->flash_prompt=NULL;c->flash_window=NULL;c->flash_drafts=c->flash_emitted=NULL;
        c->flash_draft_count=c->flash_emit_count=c->flash_emit_cursor=0;c->flash_owned=false;memset(&c->reqs[c->cur],0,sizeof(c->reqs[0]));c->cur=-1;return 0;
    }
    if(role_has_gpu) {
        int rc=source_release(&c->model,w);if(rc)return rc;
        u32 row=c->captured_rows[w->handle.slot];if(!row)return 0;
        struct mos_work captured=*w;captured.handle.slot=row-1;
        rc=mos_gpu_release(&captured);if(!rc)c->captured_rows[w->handle.slot]=0;
        return rc;
    }
    if (w->handle.slot >= MOS_REQUEST_CAPACITY || !c->fixture_slots[w->handle.slot])
        return -EINVAL;
    c->fixture_slots[w->handle.slot] = false;
    return 0;
}
static int engine_prefix(struct engine_instance *c,u32 op,const struct mos_work *w) {
    if(!w || w->handle.slot>MOS_REQUEST_CAPACITY ||
       (w->handle.slot==MOS_REQUEST_CAPACITY && op!=0 && op!=3))return -EINVAL;
    if(c->captured_pending || c->model.step_queued)return -EBUSY;
    u32 owner=w->handle.slot,row=owner<MOS_REQUEST_CAPACITY?c->captured_rows[owner]:0;
    if(op==2 && row) {
        /* The native block cache shares immutable cells. A captured input
         * row must not later write the restored prefix as a whole prefill. */
        struct mos_work captured=*w;captured.handle.slot=row-1;
        int rc=mos_gpu_release(&captured);if(rc)return rc;
        c->captured_rows[owner]=0;
    }
    return source_prefix(&c->model,op,w);
}
int mos_engine_instance_prefix(struct engine_instance *c,u32 op, const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH)return op==1?1:-EOPNOTSUPP;
    if(role_has_gpu && c->model.input && c->model.input->program_family)return op==1?1:-EOPNOTSUPP;
    if(role_has_gpu)return engine_prefix(c,op,w);
    return op == 1 ? 1 : 0;
}
/* Prefix matching is provider-owned. A positive receipt follows the complete
 * data/mapping fence, including any partial-block private copy. Miss preserves
 * the reserved version-zero destination. No prompt slice is retained here. */
long long mos_engine_instance_prefix_lookup(struct engine_instance *c,const struct mos_work *w,
 const u32 *prompt,u64 scope) {
    if(!c || !w || !prompt || !scope)return -EINVAL;
    if(c->format==MOS_IMAGE_GRAPH || !role_has_gpu || !c->model.live ||
       (c->model.input && c->model.input->program_family))return 0;
    if(c->captured_pending || c->model.pending || c->model.step_queued ||
       c->model.placement_queued || c->model.retained)return 0;
    u32 tokens=source_prefix_match(&c->model,prompt,w->count,scope);if(!tokens)return 0;
    struct mos_work restore=*w;restore.position=tokens;
    int rc=engine_prefix(c,2,&restore);if(rc)return rc;return (long long)tokens;
}
/* Same Core restore contract for both providers. Flash's candidate remains
 * leased through current-table readback, full payload restore and Commit. */
int mos_engine_instance_prefix_restore_start(struct engine_instance *c,const struct mos_work *w,
 const u32 *prompt,u64 scope,struct mos_prefix_restore_receipt *out) {
 if(!c||!w||!prompt||!scope||!out)return -EINVAL;
 if(c->format!=MOS_IMAGE_GRAPH) {
  long long n=mos_engine_instance_prefix_lookup(c,w,prompt,scope);if(n<0)return (int)n;
  if(!n)return 2;*out=(struct mos_prefix_restore_receipt){0,(u32)n,MOS_TIER_VRAM};return 1;
 }
 int idx=flash_find(c,w);if(idx<0)return -EINVAL;
 struct flash_req *r=&c->reqs[idx];r->scope=scope;
 /* Only the typed exclusive session bank is supported by StateCopy. */
 if(c->load_phase!=4||idx!=c->cur||c->flash_phase||c->fb_kind||flash_others_live(c)||!mos_strata_model_prefix_open)return 2;
 if(!c->flash_prefix) {
  int rc=mos_strata_model_prefix_open(c->flash,&c->owner,&c->flash_prefix);
  if(rc==-ENOSPC||rc==-ENOMEM||rc==-EOPNOTSUPP)return 2;if(rc)return rc;
 }
 int rc=mos_prefix_snapshot_restore(c->flash_prefix,prompt,w->count,scope,out);
 if(!rc)r->restore_ticket=out->ticket;return rc;
}
int mos_engine_instance_prefix_restore_poll(struct engine_instance *c,u64 ticket,struct mos_prefix_restore_receipt *out) {
 if(!c||!out||c->format!=MOS_IMAGE_GRAPH||!c->flash_prefix||c->cur<0)return -EINVAL;
 struct flash_req *r=&c->reqs[c->cur];if(!ticket||r->restore_ticket!=ticket)return -ESTALE;
 int rc=mos_prefix_snapshot_restore_poll(c->flash_prefix,ticket,out);
 if(rc==1) {
  if(!out->consumed||out->consumed>=r->prompt_count)return -EIO;
  r->restore_ticket=0;r->restored=out->consumed;c->flash_position=out->consumed;c->flash_new=false;
  pr_info("ROLE_FLASH_PREFIX_RESTORE consumed=%u dependencies=%u tier=%u ticket=%llu fenced=1\n",out->consumed,r->prompt_count,out->tier,ticket);
 }
 return rc;
}
int mos_engine_instance_prefix_restore_cancel(struct engine_instance *c,u64 ticket) {
 if(!c||c->format!=MOS_IMAGE_GRAPH||c->cur<0||!ticket||c->reqs[c->cur].restore_ticket!=ticket)return -ESTALE;
 /* Drain accepted data and mapping work through the same poll. Core keeps
  * the Request and suppresses a serving hit/output after cancellation. */
 return 0;
}
u64 mos_engine_instance_prefix_publications(struct engine_instance *c) {
 return c&&c->format==MOS_IMAGE_GRAPH&&c->flash_prefix?mos_prefix_snapshot_publications(c->flash_prefix):0;
}
int mos_engine_instance_prefix_publish(struct engine_instance *c,const struct mos_work *w,u64 scope) {
    if(!c || !w || !scope)return -EINVAL;
    if(c->format==MOS_IMAGE_GRAPH || !role_has_gpu ||
       (c->model.input && c->model.input->program_family))return 1;
    int rc=engine_prefix(c,1,w);if(rc)return rc;
    return source_prefix_publish_key(&c->model,w,scope);
}
int mos_engine_instance_prefix_invalidate(struct engine_instance *c) {
    if(!c)return -EINVAL;
    if(c->format!=MOS_IMAGE_GRAPH)source_prefix_invalidate(&c->model);
    return 0;
}
/* The native owner runs ready prompts and decode rows in one extend Step.
 * Flash keeps its own joint owner's Steps; the CPU fixture has no GPU rows. */
int mos_engine_instance_mixed(struct engine_instance *c) {
    return c && c->format!=MOS_IMAGE_GRAPH && role_has_gpu;
}
static bool engine_mixed_batch(u32 count,const struct mos_work *w) {
    for(u32 i=0;i<count;i++)if(w[i].position>=w[i].count)return true;
    return false;
}
int mos_engine_instance_prefill_quantum(struct engine_instance *c,u32 requested, u32 count, const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        /* Every prompt of the Step runs to its first token inside it, so the
         * quantum is the whole remaining prompt (the driver reads its own
         * chunk sizes; the owner only has to see the Step end at the first
         * generated token). */
        if(!requested||!count||count>FLASH_REQS||!w)return -EINVAL;
        u32 q=0;
        for(u32 i=0;i<count;i++) {
            int idx=flash_find(c,w+i);
            if(idx<0||w[i].position>=c->reqs[idx].prompt_count)return -EINVAL;
            u32 left=c->reqs[idx].prompt_count-w[i].position;
            if(left>q)q=left;
        }
        return (int)q;
    }
    if(role_has_gpu) {
        int q=source_prefill_quantum(&c->model,requested,count,w);if(q<0)return q;
        /* Captured graphs hold whole-prompt prefill frames only. */
        if(c->gpu_path==2 || engine_mixed_batch(count,w))return q;
        struct mos_work captured_work[MOS_REQUEST_CAPACITY];
        if(!engine_captured_work(c,count,w,captured_work))return c->gpu_path==1?-EOPNOTSUPP:q;
        int captured=mos_gpu_prefill_quantum(q,count,captured_work);
        if(captured<0)return c->gpu_path==1?captured:q;
        c->model.quantum=captured;return captured;
    }
    return w->position == 0 && requested >= role_fixture_inputs ? (int)role_fixture_inputs : -EINVAL;
}
/* The device, not an individual Instance's last-path flag, decides whether
 * its captured compute register state still belongs to this execution. */
static int engine_restore_captured(struct engine_instance *c) {
    u64 epoch=m3_native_channel_epoch();
    if(c->last_captured && epoch!=~0ULL && c->captured_epoch==epoch)return 0;
    int rc=mos_gpu_resume();if(!rc)c->captured_epoch=epoch;return rc;
}
static int engine_submit(struct engine_instance *c,u32 phase,u32 count,const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH)return flash_submit(c,phase,count,w);
    if(role_has_gpu) {
        if(c->captured_pending || c->model.step_queued)return -EBUSY;
        struct mos_work captured_work[MOS_REQUEST_CAPACITY];
        bool captured=source_uses_captured_kv(&c->model) && c->gpu_path!=2 &&
            !(phase==0 && engine_mixed_batch(count,w)) &&
            engine_captured_work(c,count,w,captured_work) && mos_gpu_supports(phase,count,captured_work);
        if(!captured) {
            if(c->gpu_path==1)return -EOPNOTSUPP;
            c->last_captured=false;return source_submit(&c->model,phase,count,w);
        }
        int rc=source_drop_channel(&c->model);if(rc)return rc;
        rc=engine_restore_captured(c);if(rc)return rc;
        rc=mos_gpu_submit(phase,count,captured_work);if(rc)return rc;
        memcpy(c->model.work,w,count*sizeof(*w));c->model.count=count;
        for(unsigned i=0;i<count;i++)c->model.ends[i]=w[i].position+(phase?1:min(w[i].count-w[i].position,c->model.quantum));
        c->model.step_queued=c->captured_pending=c->last_captured=true;return 0;
    }
    if (c->fixture_pending || !count || count > MOS_REQUEST_CAPACITY || phase > 1)
        return -EINVAL;
    memcpy(c->fixture_work, w, count * sizeof(*w));
    c->fixture_count = count;
    c->fixture_phase = phase;
    c->fixture_pending = true;
    return 0;
}
int mos_engine_instance_submit(struct engine_instance *c,u32 phase,u32 count,const struct mos_work *w) {
    int rc=engine_submit(c,phase,count,w);
    if(rc<0&&rc!=-EBUSY&&rc!=-EAGAIN)
        pr_err("MODEL_STEP_ERROR image=%llu stage=post status=%d phase=%u count=%u\n",c?c->image_key:0,rc,phase,count);
    return rc;
}
static int engine_poll(struct engine_instance *c,u32 *out) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH)return flash_poll(c,out);
    if(role_has_gpu) {
        if(!c->captured_pending)return source_poll(&c->model,out);
        int rc=mos_gpu_poll(out);if(rc!=1)return rc;
        for(unsigned i=0;i<c->model.count;i++)c->model.positions[c->model.work[i].handle.slot]=c->model.ends[i];
        c->model.step_queued=c->captured_pending=false;return 1;
    }
    if (!c->fixture_pending)
        return 0;
    for (unsigned i = 0; i < c->fixture_count; i++) {
        const struct mos_work *w = &c->fixture_work[i];
        unsigned index = c->fixture_phase ? w->position - role_fixture_inputs + 1 : 0;
        if (w->handle.slot >= MOS_REQUEST_CAPACITY || !c->fixture_slots[w->handle.slot] || index >= role_fixture_outputs)
            return -EINVAL;
        if (index && w->token != role_fixture_output[index - 1])
            return -EIO;
        out[i] = role_fixture_output[index];
    }
    c->fixture_pending = false;
    return 1;
}
int mos_engine_instance_poll(struct engine_instance *c,u32 *out) {
    int rc=engine_poll(c,out);
    if(rc<0)pr_err("MODEL_STEP_ERROR image=%llu stage=poll status=%d\n",c?c->image_key:0,rc);
    return rc;
}
int mos_engine_instance_batch(struct engine_instance *c,u32 phase, u32 count, const struct mos_work *w, u32 *out) {
    if(!c)return -ENODEV;
    int rc = mos_engine_instance_submit(c,phase, count, w);
    if (rc)
        return rc;
    do {
        rc = mos_engine_instance_poll(c,out);
    } while (!rc);
    return rc == 1 ? 0 : rc;
}
int mos_engine_instance_placement_post(struct engine_instance *c,u32 resident,u64 step) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        if(!step||resident>1)return -EINVAL;
        if(c->flash_placement||flash_any(c)||c->flash_phase)return -EBUSY;
        if(!resident) {
            if(c->load_phase!=4||!c->flash||!c->flash_image||!mos_strata_model_close_poll)return -EBUSY;
        } else {
            if(c->load_phase!=5||c->flash||c->flash_image)return -EBUSY;
            c->load_error=0;
            int rc=mos_strata_image_post(&c->flash_image);
            if(rc){c->load_error=rc;return rc;}
            c->load_phase=1;
        }
        c->flash_placement=step;c->flash_placement_mode=resident;
        c->flash_placement_phase=1;return 0;
    }
    if(!role_has_gpu)return -ENODEV;
    if(c->captured_pending)return -EBUSY;
    return source_placement_post(&c->model,resident,step);
}
int mos_engine_instance_placement_poll(struct engine_instance *c,u64 step) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        if(!step||step!=c->flash_placement)return -ESTALE;
        int rc;
        if(c->flash_placement_mode) {
            rc=mos_engine_image_poll(c);if(rc!=1)return rc;
            if(c->flash_prefix){if(!mos_strata_model_prefix_rebind)return -EOPNOTSUPP;
                rc=mos_strata_model_prefix_rebind(c->flash,&c->owner,c->flash_prefix);if(rc!=1)return rc;}
        } else {
            if(c->flash_placement_phase==1) {
                if(c->flash_prefix){rc=mos_prefix_snapshot_park(c->flash_prefix);if(rc!=1)return rc;}
                rc=mos_strata_model_close_poll(c->flash);if(rc!=1)return rc;
                c->flash=NULL;c->flash_placement_phase=2;return 0;
            }
            rc=mos_strata_image_retire(c->flash_image);if(rc!=1)return rc;
            c->flash_image=NULL;c->load_phase=5;
        }
        pr_info("ROLE_FLASH_PLACEMENT_PASS step=%llu resident=%u instance_retained=1 cold_disk=%u device_scratch_retained=1\n",step,c->flash_placement_mode,!c->flash_placement_mode);
        c->flash_placement=0;c->flash_placement_phase=0;return 1;
    }
    return role_has_gpu?source_placement_poll(&c->model,step):-ENODEV;
}
int mos_engine_instance_unload(struct engine_instance *c) {
    if(!c)return -ENODEV;
    if(c->format==MOS_IMAGE_GRAPH) {
        if((c->load_phase!=4&&c->load_phase!=5)||flash_any(c)||c->flash_phase||c->flash_placement)return -EBUSY;
        if(c->flash_prefix){int rc=mos_prefix_snapshot_retire(c->flash_prefix);if(rc!=1)return rc?rc:-EBUSY;c->flash_prefix=NULL;}
        if(c->flash){int rc=mos_strata_model_close(c->flash);if(rc)return rc;c->flash=NULL;}
        if(c->flash_image){int rc=mos_strata_image_retire(c->flash_image);if(rc!=1)return rc?rc:-EBUSY;c->flash_image=NULL;}
    } else if(role_has_gpu) {int rc=source_unload(&c->model);if(rc)return rc;}
    else {
        if(c->fixture_pending)return -EBUSY;
        for(unsigned i=0;i<MOS_REQUEST_CAPACITY;i++)if(c->fixture_slots[i])return -EBUSY;
    }
    struct mos_object_id id=c->owner;
    int rc=mos_role_object_free(id);if(rc)return rc;
    if(service_engine==c)service_engine=NULL;
    return 0;
}
/* Existing controls address the one public service until the model registry
 * supplies explicit selectors. All execution methods carry their Instance. */
int mos_engine_path(u32 mode) {return mos_engine_instance_path(service_engine,mode);}
bool mos_engine_ready(void) {return mos_engine_instance_ready(service_engine);}
int mos_engine_profile(u32 op,u64 *out) {return mos_engine_instance_profile(service_engine,op,out);}
int mos_engine_admit_check(u32 count,const struct mos_submission *items) {return mos_engine_instance_admit_check(service_engine,count,items);}
