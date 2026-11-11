/* SPDX-License-Identifier: MIT */
/* Production GPU-ready/CPU-finished handshake, polled by the engine owner.
 * No host thread, allocation, alternate queue, GPU arithmetic or disk reader. */
#include "window.h"
#include "mailbox.h"
static mos_u32 load(volatile mos_u32 *p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
static void publish(void *opaque)
{
 struct mos_strata_window *w=opaque;
 __atomic_store_n(w->binding.a,w->served+1,__ATOMIC_RELEASE);
 w->plan_at=w->binding.now(w->binding.owner);
}
static void fetched(void *opaque)
{
 struct mos_strata_window *w=opaque;
 __atomic_store_n(w->binding.b,w->served+1,__ATOMIC_RELEASE);
}
static int compute(void *opaque,mos_u32 first)
{
 struct mos_strata_window *w=opaque;struct mos_strata_window_binding *b=&w->binding;
 w->start_at=b->now(b->owner);
 int rc=first?-22:mos_strata_dispatch_run(b->dispatch,w->served,b->input,b->ids,
     b->rows,b->top_k,b->output,&w->plan);
 w->done_at=b->now(b->owner);
 w->cpu_result=rc;return rc;
}
static int failed(struct mos_strata_window *w,int rc)
{
#ifdef pr_err
 pr_err("ROLE_WINDOW_ERROR state=%d layer=%u status=%d\n",(int)w->state,w->served,rc);
#endif
 w->result=rc<0?rc:-5;
 w->state=w->result==-117?MOS_WINDOW_QUARANTINED:MOS_WINDOW_FAILED;
 return w->result;
}
int mos_strata_window_start(struct mos_strata_window *w,const struct mos_strata_window_binding *b)
{
 if(!w||!b)return -22;
 if(w->state!=MOS_WINDOW_IDLE)return -16;
 if(!b->dispatch||!b->seq||!b->flag||!b->a||!b->b||!b->input||!b->ids||!b->output||
    !b->layers||b->layers==~0U||!b->rows||!b->top_k||!b->bind||
    (!!b->inputs_post!=!!b->inputs_poll)|| (!!b->inputs_post!=!!b->inputs_put)||
    (!!b->ple_post!=!!b->ple_poll)||!b->now)return -22;
 volatile mos_u32 *words[]={b->seq,b->flag,b->a,b->b};
 for(unsigned i=0;i<4;i++){
  if((unsigned long)words[i]&3)return -22;
  for(unsigned j=0;j<i;j++)if(words[i]==words[j])return -22;
  if(load(words[i]))return -84;
 }
 *w=(struct mos_strata_window){.binding=*b};
 w->state=MOS_WINDOW_READY;return 0;
}
static int window_step(struct mos_strata_window *w)
{
 if(!w)return -22;
 struct mos_strata_window_binding *b=&w->binding;int rc;
 switch(w->state){
 case MOS_WINDOW_READY:
  if(load(b->seq)<w->served+1){
   mos_u64 t=b->now(b->owner);
   if(w->poll_at&&t-w->poll_at>w->gap_max)w->gap_max=t-w->poll_at;
   w->poll_at=t;w->waits++;return 0;
  }
  {mos_u64 t=b->now(b->owner);if(w->served)w->device_ns+=t-w->flag_at;w->seen_at=t;w->plan_at=0;w->poll_at=0;}
  w->plan=(struct mos_strata_dispatch_plan){0};
  rc=b->bind(b->owner,w->served,&w->plan);if(rc)return failed(w,rc);
  w->plan.owner=w;w->plan.publish=publish;w->plan.fetch_complete=fetched;
  w->state=b->inputs_post?MOS_WINDOW_INPUT_POST:MOS_WINDOW_CPU_POST;return 0;
 case MOS_WINDOW_INPUT_POST:
  rc=b->inputs_post(b->owner,w->served);if(rc==-16)return 0;
  if(rc)return failed(w,rc);
  w->state=MOS_WINDOW_INPUT_POLL;return 0;
 case MOS_WINDOW_INPUT_POLL:
  rc=b->inputs_poll(b->owner,w->served);if(!rc)return 0;
  if(rc!=1)return failed(w,rc);
  w->state=MOS_WINDOW_CPU_POST;return 0;
 case MOS_WINDOW_CPU_POST:
  w->cpu_result=0;w->ticket=0;
  rc=mos_offload_coordinator_post(compute,w,&w->ticket);
  if(rc==-16&&!w->ticket)return 0;
  if(rc){if(w->ticket)rc=-117;return failed(w,rc);}
  if(!w->ticket)return failed(w,-117);
  w->state=MOS_WINDOW_CPU_POLL;return 0;
 case MOS_WINDOW_CPU_POLL:
  rc=mos_offload_coordinator_poll(w->ticket);if(!rc)return 0;
  /* Only a matching success/fenced callback failure ends the CPU borrow.
   * A foreign ticket or any ambiguous port error retains every operand. */
  if(rc!=1&&rc!=-5)return failed(w,-117);
  if(w->cpu_result==-117)return failed(w,-117);
  w->ticket=0;
  w->hop_in_ns+=w->start_at-w->seen_at;
  if(w->plan_at){w->plan_ns+=w->plan_at-w->start_at;w->expert_ns+=w->done_at-w->plan_at;}
  else w->expert_ns+=w->done_at-w->start_at;
  w->result=rc==-5||w->cpu_result?(w->cpu_result?w->cpu_result:-5):
      load(b->a)!=w->served+1||load(b->b)!=w->served+1?-84:0;
  /* Inputs belong to this CPU borrow until the matching parent fence even
   * on a fenced arithmetic/handshake failure. Unknown children retain it.
   * Do not unmap/free GPU views here: their real graph fence is separate. */
  w->state=MOS_WINDOW_INPUT_PUT;return 0;
 case MOS_WINDOW_INPUT_PUT:
  rc=b->inputs_put?b->inputs_put(b->owner,w->served):0;
  if(rc==-16)return 0;
  if(rc)return failed(w,-117);
  if(w->result)return failed(w,w->result);
  w->state=!w->served&&b->ple_post?MOS_WINDOW_PLE_POST:MOS_WINDOW_PUBLISH;return 0;
 case MOS_WINDOW_PLE_POST:
  rc=b->ple_post(b->owner);if(rc==-16)return 0;
  if(rc)return failed(w,rc);
  w->state=MOS_WINDOW_PLE_POLL;return 0;
 case MOS_WINDOW_PLE_POLL:
  rc=b->ple_poll(b->owner);if(!rc)return 0;
  if(rc!=1)return failed(w,rc);
  w->state=MOS_WINDOW_PUBLISH;return 0;
 case MOS_WINDOW_PUBLISH:
  __atomic_store_n(b->flag,w->served+1,__ATOMIC_RELEASE);
  w->flag_at=b->now(b->owner);w->hop_out_ns+=w->flag_at-w->done_at;
  w->served++;
  w->state=w->served==b->layers?MOS_WINDOW_COMPLETE:MOS_WINDOW_READY;
  return w->state==MOS_WINDOW_COMPLETE?1:0;
 case MOS_WINDOW_COMPLETE:return 1;
 case MOS_WINDOW_FAILED:case MOS_WINDOW_QUARANTINED:return w->result;
 default:return -16;
 }
}
/* One owner pass runs the state machine on while a state completed: each state change used to
 * wait for the next owner loop pass, which on a layer with CPU Experts added up to ~0.4 ms of
 * handoff (hop_in and hop_out). A state that waits (the same state again) ends the pass. */
int mos_strata_window_poll(struct mos_strata_window *w)
{
 if(!w)return -22;
 if(!w->binding.greedy)return window_step(w);
 for(unsigned pass=0;pass<16;pass++){
  enum mos_strata_window_state before=w->state;
  int rc=window_step(w);
  if(rc||w->state==before||w->state==MOS_WINDOW_COMPLETE||w->state==MOS_WINDOW_FAILED||w->state==MOS_WINDOW_QUARANTINED)return rc;
 }
 return 0;
}
int mos_strata_window_retire(struct mos_strata_window *w)
{
 if(!w)return -22;
 if(w->state!=MOS_WINDOW_COMPLETE&&w->state!=MOS_WINDOW_FAILED)return -16;
 *w=(struct mos_strata_window){0};return 0;
}
