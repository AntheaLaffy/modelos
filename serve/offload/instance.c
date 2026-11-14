/* SPDX-License-Identifier: MIT */
/* Joint production CPU routing +cold expert Moves +opaque GPU graph owner. */
#include "instance.h"
#include "mailbox.h"
#include "../core/strata-ple.h"
#include <string.h>
#define INSTANCE_API __attribute__((used,retain,visibility("default")))
static int instance_fail(struct mos_strata_instance *m,int rc,int unknown)
{m->result=unknown?-117:(rc<0?rc:-5);m->state=unknown?MOS_STRATA_INSTANCE_QUARANTINED:MOS_STRATA_INSTANCE_FAILED;return m->result;}
static int instance_ram(void *opaque,mos_u64 key,mos_u32 allocation,mos_u64 offset,mos_u64 bytes,const void **out)
{
 struct mos_strata_instance *m=opaque;mos_u64 actual;
 const struct mos_strata_tier_image *image=m->binding.image;
 if(key>=(mos_u64)image->layers*image->experts)return -22;
 /* The cache owns the fenced view. Allocation/offset are physical metadata,
  * not a member number; a Move may rotate this member into another Object. */
 (void)allocation;(void)offset;
 int rc=mos_expert_set_get(&m->experts,key/image->experts,key%image->experts,out,&actual,0);
 return rc?rc:actual==bytes?0:-22;
}
static int instance_init_cpu(void *opaque,mos_u32 child)
{
 struct mos_strata_instance *m=opaque;struct mos_strata_instance_binding *b=&m->binding;int rc;
 if(child)return -22;
 rc=mos_strata_tier_bind(&m->tier,b->image,b->residency,b->residency_bytes,m,instance_ram);if(rc)return m->cpu_error=rc;
 for(mos_u32 n=0;n<(mos_u64)b->image->layers*b->image->experts;n++)b->residency[n]=(struct mos_strata_residency){.flags=MOS_MEMORY_DISK,.slot=-1,.bytes=b->residency[n].bytes};
 rc=mos_strata_tier_slots(&m->tier,b->io.gpu_slots,b->io.slot_bytes);if(rc)return m->cpu_error=rc;
 m->dispatch=mos_strata_dispatch_create(&m->tier,&b->ops);return m->cpu_error=m->dispatch?0:-12;
}
static int instance_input_cpu(void *opaque,mos_u32 child)
{
 struct mos_strata_instance *m=opaque;struct mos_strata_live_io *io=&m->binding.io;
 if(child)return -22;
 int rc=m->row_positions?mos_strata_rows_stage(io->tokens,io->steps,io->positions,io->max_tokens,m->tokens,m->rows,m->row_positions,io->shape)
  :mos_strata_tokens_stage(io->tokens,io->steps,io->positions,io->max_tokens,m->tokens,m->rows,m->position,io->shape);
 if(rc)return m->cpu_error=rc;
 __atomic_store_n(io->seq,0,__ATOMIC_RELEASE);__atomic_store_n(io->flag,0,__ATOMIC_RELEASE);
 __atomic_store_n(io->a,0,__ATOMIC_RELEASE);__atomic_store_n(io->b,0,__ATOMIC_RELEASE);
 for(mos_u32 n=0;n<m->step.fence_count;n++){
  const struct mos_strata_graph_fence *f=m->step.fences+n;
  if(f->width==4)__atomic_store_n((volatile mos_u32 *)f->cpu,0,__ATOMIC_RELEASE);
  else __atomic_store_n((volatile mos_u64 *)f->cpu,0,__ATOMIC_RELEASE);
 }
 return m->cpu_error=0;
}
static int instance_commit_cpu(void *opaque,mos_u32 child)
{
 struct mos_strata_instance *m=opaque;if(child)return -22;
 mos_u32 keep=m->step.rows;
 if(m->slot_ports) {
  /* every slot keeps its one token: io.commit = {1, 0, positions[0..7]} (the H2D-fed port the slot clones read: keep and index are
   * shared words, slot s reads positions[s]); rows beyond the live ones carry -1 */
  {int rc=mos_strata_commit_stage(m->binding.io.commit,m->binding.io.max_tokens,1,m->row_positions[0]);if(rc)return m->cpu_error=rc;}
  for(mos_u32 s=0;s<m->binding.io.max_tokens;s++)m->binding.io.commit[2+s]=s<m->rows?(int)m->row_positions[s]:-1;
  __atomic_thread_fence(__ATOMIC_RELEASE);m->kept=m->rows;return m->cpu_error=0;
 }
 if(m->step.verify) {
  int rc=mos_speculation_accept(m->step.verify,m->tokens,m->binding.io.output,m->step.rows,&keep);
  if(rc)return m->cpu_error=rc;
 }
 int rc=mos_strata_commit_stage(m->binding.io.commit,m->binding.io.max_tokens,keep,m->position);
 if(!rc)m->kept=keep;
 return m->cpu_error=rc;
}
static int instance_close_cpu(void *opaque,mos_u32 child)
{
 struct mos_strata_instance *m=opaque;if(child)return -22;
 if(m->dispatch)mos_strata_dispatch_destroy(m->dispatch);m->dispatch=0;mos_strata_tier_unbind(&m->tier);return m->cpu_error=0;
}
static int instance_plan(void *opaque,mos_u32 layer,struct mos_strata_dispatch_plan *plan)
{struct mos_strata_instance *m=opaque;if(layer>=m->binding.image->layers)return -22;*plan=m->binding.plan;return 0;}
/* Only the Step's own rows are routed to Experts, as in Strata's row-exact
 * windows: padding rows get no CPU work and no GPU plan entry. */
static int instance_inputs_post(void *opaque,mos_u32 layer)
{
 struct mos_strata_instance *m=opaque;int *selected=m->binding.selected;mos_u32 count=0;
 for(mos_u32 n=0;n<(mos_u64)m->step.rows*m->binding.io.top_k;n++){
  int id=m->binding.io.ids[n];if(id<0||(mos_u32)id>=m->binding.image->experts)return -22;
  struct mos_strata_residency *r=m->tier.residency+(mos_u64)layer*m->binding.image->experts+id;
  r->last_used=++m->route_clock;
  if(!(r->flags&MOS_STRATA_GPU))selected[count++]=id;
 }
 return mos_expert_set_post(&m->experts,layer,selected,count);
}
/* This Instance serializes its graph. CPU and GPU readers of all routed
 * keys share that graph's lease set, including PCIe Expert operands. */
static int instance_release_readers(struct mos_strata_instance *m)
{
 for(mos_u64 key=0;key<m->tier.group.count&&m->leased;key++) {
  struct mos_residency *r=m->tier.residency+key;
  while(r->readers&&m->leased) {
   int rc=mos_group_release(&m->tier.group,key,r->epoch);if(rc)return rc;
   m->leased--;
  }
 }
 return m->leased?-116:0;
}
static int instance_inputs_poll(void *opaque,mos_u32 layer)
{
 struct mos_strata_instance *m=opaque;if(m->experts.layer!=layer)return -22;
 int rc=mos_expert_set_poll(&m->experts);if(rc!=1)return rc;
 rc=mos_expert_set_acquire(&m->experts);if(rc)return rc;
 for(mos_u32 n=0;n<(mos_u64)m->step.rows*m->binding.io.top_k;n++) {
  mos_u64 key=(mos_u64)layer*m->binding.image->experts+m->binding.io.ids[n];
  struct mos_selection selected;rc=mos_group_acquire(&m->tier.group,key,&selected);
  /* A failed layer has not fenced the submitted GPU graph. Keep earlier
   * reads and this cache borrow owned by that graph's failure path. */
  if(rc)return rc;
  m->leased++;
 }
 const int *ids=m->binding.io.ids;mos_u32 routed=m->step.rows*m->binding.io.top_k;m->layer_cpu_rows=0;
 for(mos_u32 n=0;n<routed;n++) {
  if(m->tier.residency[(mos_u64)layer*m->binding.image->experts+ids[n]].flags&MOS_STRATA_GPU)continue;
  m->cpu_rows++;m->layer_cpu_rows++;
  mos_u32 k=0;while(k<n&&(ids[k]!=ids[n]||(m->tier.residency[(mos_u64)layer*m->binding.image->experts+ids[k]].flags&MOS_STRATA_GPU)))k++;
  if(k==n)m->cpu_experts++;
 }
 m->routed_rows+=routed;
 if(layer<MOS_STRATA_ROUTE_LAYERS){m->layer_routed[layer]+=routed;m->layer_cpu[layer]+=m->layer_cpu_rows;}
 return 1;
}
static int instance_inputs_put(void *opaque,mos_u32 layer)
{
 struct mos_strata_instance *m=opaque;if(m->experts.layer!=layer)return -22;
 if(!m->layer_cpu_rows){const struct mos_strata_window *w=&m->graph.window;
  m->resident_layers++;m->resident_ns+=w->done_at-(w->plan_at?w->plan_at:w->start_at);m->layer_cpu_rows=~0U;}
 if(m->experts.borrowed){int rc=mos_expert_set_put(&m->experts);if(rc)return rc;}
 /* CPU completion returns the cache borrow, while group leases still retain
  * GPU operands. Only the publication/graph GPU fence releases those leases. */
 return 0;
}
static mos_u64 instance_now(void *opaque)
{struct mos_strata_instance *m=opaque;return m->binding.ops.now_ns(m->binding.ops.owner);}
static int instance_ple_chunk(struct mos_strata_instance *m)
{
 mos_u32 left=m->rows-m->ple_cursor;
 mos_u32 cap=sizeof(m->ple.tokens)/sizeof(*m->ple.tokens),rows=left<cap?left:cap;
 mos_u64 stride=m->binding.io.ple_bytes/m->binding.io.max_tokens;
 if(m->slot_versions) {   /* a slot window: the rows are independent sequences, each with its own token history; one chunk for all */
  return mos_ple_input_start_rows(&m->ple,m->binding.ple_source,m->tokens,left,m->ple_history,m->binding.ple_buffer,m->binding.ple_buffer_physical,
   m->binding.io.ple,stride*left);
 }
 return mos_ple_input_start(&m->ple,m->binding.ple_source,m->tokens+m->ple_cursor,rows,
  m->ple_history,m->binding.ple_buffer,m->binding.ple_buffer_physical,
  m->binding.io.ple+(mos_u64)m->ple_cursor*(stride/sizeof(float)),stride*rows);
}
static int instance_ple_post(void *opaque)
{
 struct mos_strata_instance *m=opaque;m->ple_cursor=0;
 if(m->slot_versions)for(mos_u32 n=0;n<m->rows;n++)memcpy(m->ple_history+2*n,m->slot_versions[n].history,2*sizeof(int));
 else memcpy(m->ple_history,m->version.history,sizeof(m->version.history));
 return instance_ple_chunk(m);
}
static int instance_ple_poll(void *opaque)
{
 struct mos_strata_instance *m=opaque;
 if(m->ple_cursor==m->rows)return 1;
 int rc=mos_ple_input_poll(&m->ple);if(rc!=1)return rc;
 m->ple_cursor+=m->ple.count;
 if(m->ple_cursor==m->rows)return 1;
 rc=mos_ple_input_retire(&m->ple);if(rc)return rc;
 rc=instance_ple_chunk(m);return rc?rc:0;
}
static int instance_publication_prepare(void *opaque,mos_u32 cursor)
{
 struct mos_strata_instance *m=opaque;if(!cursor)return 1;
 if(cursor!=1||m->step.count!=2)return -22;
 /* Only the forward publication is in flight here. Its independent MODEL
  * release must be observed along with all CPU windows; sorted counter VA
  * order does not identify which of forward/commit owns the first slot. */
 if(!m->graph.cpu_complete)return 0;
 int forward=0;
 for(mos_u32 n=0;n<m->step.fence_count;n++) {
  const struct mos_strata_graph_fence *f=m->step.fences+n;
  mos_u64 value=f->width==4?__atomic_load_n((const volatile mos_u32 *)f->cpu,__ATOMIC_ACQUIRE):__atomic_load_n((const volatile mos_u64 *)f->cpu,__ATOMIC_ACQUIRE);
  if(value==f->value)forward=1;
 }
 if(!forward)return 0;
 if(!m->commit_phase){
  int released=instance_release_readers(m);if(released)return released;
  m->cpu_error=0;int rc=mos_offload_coordinator_post(instance_commit_cpu,m,&m->commit_ticket);
  if(rc==-16&&!m->commit_ticket)return 0;if(rc)return -117;m->commit_phase=1;return 0;
 }
 int rc=mos_offload_coordinator_poll(m->commit_ticket);if(!rc)return 0;
 if(rc!=1||m->cpu_error)return -117;m->commit_ticket=0;m->commit_phase=2;return 1;
}
INSTANCE_API int mos_strata_instance_open(struct mos_strata_instance *m,const struct mos_strata_instance_binding *b)
{
 if(!m||!b||m->state||!b->image||!b->image->layers||!b->image->experts||
    (mos_u64)b->image->layers*b->image->experts>~(mos_u32)0||
    !b->residency||(mos_u64)b->image->layers*b->image->experts>b->residency_bytes/sizeof(*b->residency)||!b->layers||!b->entries||!b->entry_count||!b->ple_source||
    !b->io.tokens||!b->io.steps||!b->io.positions||!b->io.commit||!b->io.output||!b->io.ids||!b->io.input||!b->io.cpu_output||!b->io.ple||
    !b->io.seq||!b->io.flag||!b->io.a||!b->io.b||!b->io.gpu_slots||(mos_u64)b->image->layers*b->image->experts>b->io.slot_bytes/sizeof(*b->io.gpu_slots)||
    !b->io.max_tokens||!b->io.shape[6]||
    !b->selected||!b->io.top_k||(mos_u64)b->io.max_tokens*b->io.top_k>b->selected_capacity||!b->plan.counts||!b->plan.start||!b->plan.dst||!b->plan.tok||!b->plan.ptr||!b->plan.ptr2||!b->plan.start2||!b->plan.dst2||
    b->plan.cap<(mos_u64)b->io.max_tokens*b->io.top_k||b->plan.cap>128||!b->plan.staging_cap||b->plan.staging_cap>64||!b->plan.cache_base||!b->plan.cache_blob||
    (b->plan.pcie_mode!=1&&b->plan.pcie_mode!=2)||b->plan.pcie_num>256||
    !b->ops.allocate||!b->ops.release||!b->ops.now_ns||!b->ops.fatal||!b->ops.cpu_tasks||!b->ops.workers||b->ops.workers>18)return -22;
 *m=(struct mos_strata_instance){.binding=*b,.version={.history={-1,-1}},.state=MOS_STRATA_INSTANCE_INIT_POST};
 int rc=mos_expert_set_bind(&m->experts,b->layers,b->image->layers,b->entries,b->entry_count,b->scratch_slot);
 return rc?instance_fail(m,rc,0):0;
}
INSTANCE_API int mos_strata_instance_start(struct mos_strata_instance *m,const struct mos_strata_instance_step *s,
 const int *tokens,mos_u32 rows,mos_u64 position)
{
 if(!m||!s||!tokens||!rows||rows>m->binding.io.max_tokens||position>2147483646ULL-rows||
    !s->submissions||!s->count||s->count>2||!s->fences||s->fence_count!=s->count)return -22;
 if(m->state!=MOS_STRATA_INSTANCE_READY)return -16;
 if(!s->rows||s->rows>rows||(s->verify&&(s->count!=2||!s->verify->remaining)))return -22;
 for(mos_u32 n=0;n<rows;n++)if(tokens[n]<0)return -22;
 for(mos_u32 n=0;n<s->fence_count;n++)if(!s->fences[n].cpu||(s->fences[n].width!=4&&s->fences[n].width!=8)||
    ((unsigned long)s->fences[n].cpu&(s->fences[n].width-1)))return -22;
 m->step=*s;m->tokens=tokens;m->rows=rows;m->kept=s->rows;m->position=position;
 m->row_positions=NULL;m->slot_versions=NULL;m->slot_ports=NULL;
 m->commit_phase=0;m->commit_ticket=0;m->state=MOS_STRATA_INSTANCE_INPUT_POST;return 0;
}
INSTANCE_API int mos_strata_instance_start_slots(struct mos_strata_instance *m,const struct mos_strata_instance_step *s,
 const int *tokens,mos_u32 rows,const mos_u64 *positions,struct mos_committed_version *slot_versions,int *ports)
{
 if(!positions||!slot_versions||!ports||!rows||rows>sizeof(m->ple.tokens)/sizeof(*m->ple.tokens))return -22;
 int rc=mos_strata_instance_start(m,s,tokens,rows,positions[0]);if(rc)return rc;
 m->row_positions=positions;m->slot_versions=slot_versions;m->slot_ports=ports;return 0;
}
INSTANCE_API int mos_strata_instance_poll(struct mos_strata_instance *m)
{
 if(!m)return -22;int rc;
 switch(m->state){
 case MOS_INSTANCE_CACHE_RETIRE:
  rc=mos_expert_set_clear(&m->experts);if(rc<0)return instance_fail(m,rc,rc==-117);
  if(rc==1)m->state=MOS_STRATA_INSTANCE_CLOSE_POST;return 0;
 case MOS_STRATA_INSTANCE_INIT_POST:case MOS_STRATA_INSTANCE_INPUT_POST:case MOS_STRATA_INSTANCE_CLOSE_POST:{
  int (*fn)(void *,mos_u32)=m->state==MOS_STRATA_INSTANCE_INIT_POST?instance_init_cpu:m->state==MOS_STRATA_INSTANCE_INPUT_POST?instance_input_cpu:instance_close_cpu;
  m->cpu_error=0;m->ticket=0;rc=mos_offload_coordinator_post(fn,m,&m->ticket);
  if(rc==-16&&!m->ticket)return 0;if(rc)return instance_fail(m,rc,m->ticket||rc==-117);
  m->state=m->state==MOS_STRATA_INSTANCE_INIT_POST?MOS_STRATA_INSTANCE_INIT_POLL:m->state==MOS_STRATA_INSTANCE_INPUT_POST?MOS_STRATA_INSTANCE_INPUT_POLL:MOS_STRATA_INSTANCE_CLOSE_POLL;return 0;
 }
 case MOS_STRATA_INSTANCE_INIT_POLL:case MOS_STRATA_INSTANCE_INPUT_POLL:case MOS_STRATA_INSTANCE_CLOSE_POLL:
  rc=mos_offload_coordinator_poll(m->ticket);if(!rc)return 0;
  if(rc!=1||m->cpu_error)return instance_fail(m,m->cpu_error?m->cpu_error:rc,rc!=1&&rc!=-5);
  m->ticket=0;
  if(m->state==MOS_STRATA_INSTANCE_INIT_POLL){int committed=mos_commit_initialize(&m->version);if(committed)return instance_fail(m,committed,0);m->state=MOS_STRATA_INSTANCE_READY;return 1;}
  if(m->state==MOS_STRATA_INSTANCE_CLOSE_POLL){m->state=MOS_STRATA_INSTANCE_CLOSED;return 1;}
  {
   struct mos_strata_live_io *io=&m->binding.io;
   struct mos_strata_graph_binding b={.submissions=m->step.submissions,.count=m->step.count,
    .fences=m->step.fences,.fence_count=m->step.fence_count,
    .cpu={.dispatch=m->dispatch,.seq=io->seq,.flag=io->flag,.a=io->a,.b=io->b,.input=io->input,.ids=io->ids,.output=io->cpu_output,
     .layers=m->binding.image->layers,.rows=m->step.rows,.top_k=io->top_k,.owner=m,.bind=instance_plan,.inputs_post=instance_inputs_post,.inputs_poll=instance_inputs_poll,.inputs_put=instance_inputs_put,.greedy=1,
     .ple_post=instance_ple_post,.ple_poll=instance_ple_poll,.now=instance_now},
    .publication_prepare=instance_publication_prepare,.publication_owner=m};
   rc=mos_strata_graph_start(&m->graph,&b);if(rc)return instance_fail(m,rc,0);
   m->state=MOS_STRATA_INSTANCE_GRAPH;return 0;
  }
 case MOS_STRATA_INSTANCE_GRAPH:
  rc=mos_strata_graph_poll(&m->graph);if(rc<0)return instance_fail(m,rc,m->graph.state==MOS_GRAPH_QUARANTINED);
  if(rc==1){
   int released=instance_release_readers(m);if(released)return instance_fail(m,released,1);
   const struct mos_strata_window *w=&m->graph.window;
   m->hop_in_ns+=w->hop_in_ns;m->plan_ns+=w->plan_ns;m->expert_ns+=w->expert_ns;m->hop_out_ns+=w->hop_out_ns;m->device_ns+=w->device_ns;
   m->waits+=w->waits;if(w->gap_max>m->gap_max)m->gap_max=w->gap_max;
   /* The PLE gather writes only scratch. Publish accepted INPUT history
    * together with consumed position after every graph/CPU/native fence. */
   struct mos_state_commit commit[sizeof(m->ple.tokens)/sizeof(*m->ple.tokens)];
   mos_u32 count=m->slot_versions?m->rows:1;
   if(m->slot_versions)for(mos_u32 n=0;n<count;n++)
    commit[n]=(struct mos_state_commit){m->slot_versions+n,m->tokens+n,1,1,m->row_positions[n]};
   else commit[0]=(struct mos_state_commit){&m->version,m->tokens,m->rows,m->kept,m->position};
   int published=mos_commit_batch(commit,count);if(published)return instance_fail(m,published,0);
   m->state=MOS_STRATA_INSTANCE_DONE;return 1;
  }return 0;
 case MOS_STRATA_INSTANCE_READY:case MOS_STRATA_INSTANCE_DONE:case MOS_STRATA_INSTANCE_CLOSED:return 1;
 case MOS_STRATA_INSTANCE_FAILED:case MOS_STRATA_INSTANCE_QUARANTINED:return m->result;
 default:return -16;
 }
}
INSTANCE_API int mos_strata_instance_retire_step(struct mos_strata_instance *m)
{
 if(!m||m->state!=MOS_STRATA_INSTANCE_DONE)return -16;
 int rc=mos_strata_graph_retire(&m->graph);if(rc)return rc;
 rc=mos_ple_input_retire(&m->ple);if(rc)return instance_fail(m,rc,1);
 m->state=MOS_STRATA_INSTANCE_READY;return 0;
}
INSTANCE_API int mos_strata_instance_close(struct mos_strata_instance *m)
{
 if(!m||m->state!=MOS_STRATA_INSTANCE_READY||m->experts.borrowed||m->ticket||m->commit_ticket)return -16;
 m->state=MOS_INSTANCE_CACHE_RETIRE;return 0;
}
#undef INSTANCE_API
