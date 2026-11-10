/* SPDX-License-Identifier: MIT */
/* Real owner state machine, controlled disk/CPU completions, no GPU math. */
#include <assert.h>
#include <string.h>
#include "window.h"
#include "mailbox.h"
static int (*task)(void *,mos_u32);
static void *context;
static mos_u64 last,ticket;
static int completed,post_busy,post_error,poll_error,dispatch_error,skip_b;
static unsigned binds,inputs,ple,computes,input_polls,ple_polls;
static int pinned,put_busy,put_error;
static unsigned puts;
int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *arg,mos_u64 *out)
{
 *out=0;if(post_busy){post_busy=0;return -16;}
 assert(!ticket);ticket=++last;*out=ticket;task=fn;context=arg;completed=0;
 return post_error;
}
int mos_offload_coordinator_poll(mos_u64 id)
{
 assert(id==ticket&&id);if(poll_error)return poll_error;
 if(!completed)return 0;
 int rc=completed;ticket=0;return rc;
}
int mos_strata_dispatch_run(struct mos_strata_dispatch *d,mos_u32 layer,const float *a,
 const int *ids,mos_u32 rows,mos_u32 top,float *out,struct mos_strata_dispatch_plan *p)
{
 assert(d&&pinned&&a&&ids&&out&&rows==1&&top==10);computes++;
 if(dispatch_error)return dispatch_error;
 *out=(float)layer;p->publish(p->owner);if(!skip_b)p->fetch_complete(p->owner);
 return 0;
}
static int bind_plan(void *owner,mos_u32 layer,struct mos_strata_dispatch_plan *p)
{
 assert(owner&&p&&!pinned);binds++;input_polls=0;p->cap=80;return 0;
}
static int inputs_post(void *owner,mos_u32 layer){assert(owner);inputs++;return 0;}
static int inputs_poll(void *owner,mos_u32 layer)
{assert(owner);if(++input_polls<3)return 0;pinned=1;return 1;}
static int inputs_put(void *owner,mos_u32 layer)
{
 assert(owner&&pinned&&!ticket&&layer==puts);
 if(put_busy){put_busy=0;return -16;}
 if(put_error)return put_error;
 pinned=0;puts++;return 0;
}
static int ple_post(void *owner){assert(owner);ple++;return 0;}
static int ple_poll(void *owner){assert(owner);return ++ple_polls<3?0:1;}
static void complete_cpu(void)
{assert(ticket&&!completed);int rc=task(context,0);completed=rc==-117?-117:rc?-5:1;}
static void reset(void)
{
 task=0;context=0;ticket=0;completed=0;post_busy=post_error=poll_error=dispatch_error=skip_b=0;
 binds=inputs=ple=computes=input_polls=ple_polls=puts=0;pinned=put_busy=put_error=0;
}
static mos_u64 clock_now(void *owner){static mos_u64 t;(void)owner;return t+=1000;}
static struct mos_strata_window_binding binding(volatile mos_u32 *words,float *output)
{
 static float activation;static int ids;
 return (struct mos_strata_window_binding){
  .dispatch=(void *)1,.seq=words,.flag=words+1,.a=words+2,.b=words+3,
  .input=&activation,.ids=&ids,.output=output,.layers=48,.rows=1,.top_k=10,.owner=output,
  .bind=bind_plan,.inputs_post=inputs_post,.inputs_poll=inputs_poll,.inputs_put=inputs_put,
  .ple_post=ple_post,.ple_poll=ple_poll,.now=clock_now};
}
static void until_cpu(struct mos_strata_window *w)
{
 for(unsigned i=0;w->state!=MOS_WINDOW_CPU_POLL&&i<20;i++)assert(!mos_strata_window_poll(w));
 assert(w->state==MOS_WINDOW_CPU_POLL&&w->ticket);
}
int main(void)
{
 reset();volatile mos_u32 words[4]={0};float output=-1;
 struct mos_strata_window w={0};struct mos_strata_window_binding b=binding(words,&output);
 struct mos_strata_window_binding invalid=b;invalid.inputs_poll=0;
 assert(mos_strata_window_start(&w,&invalid)==-22);
 invalid=b;invalid.inputs_put=0;assert(mos_strata_window_start(&w,&invalid)==-22);
 invalid=b;invalid.a=invalid.seq;assert(mos_strata_window_start(&w,&invalid)==-22);
 words[0]=1;assert(mos_strata_window_start(&w,&b)==-84);words[0]=0;
 assert(!mos_strata_window_start(&w,&b));assert(mos_strata_window_start(&w,&b)==-16);
 assert(!mos_strata_window_poll(&w)&&binds==0);assert(mos_strata_window_retire(&w)==-16);
 for(unsigned layer=0;layer<48;layer++){
  words[0]=layer+1;post_busy=1;until_cpu(&w);
  assert(!mos_strata_window_poll(&w)&&words[1]==layer);
  assert(computes==layer&&mos_strata_window_retire(&w)==-16);
  complete_cpu();assert(words[2]==layer+1&&words[3]==layer+1&&words[1]==layer);
  assert(!mos_strata_window_poll(&w)&&words[1]==layer);
  assert(w.state==MOS_WINDOW_INPUT_PUT&&pinned&&puts==layer);
  put_busy=1;assert(!mos_strata_window_poll(&w)&&pinned&&words[1]==layer);
  assert(!mos_strata_window_poll(&w)&&!pinned&&puts==layer+1&&words[1]==layer);
  if(!layer){
   assert(w.state==MOS_WINDOW_PLE_POST);assert(!mos_strata_window_poll(&w));
   assert(!mos_strata_window_poll(&w)&&!words[1]);
   assert(!mos_strata_window_poll(&w)&&!words[1]);
   assert(!mos_strata_window_poll(&w)&&!words[1]);
  }
  int rc=mos_strata_window_poll(&w);assert(rc==(layer==47?1:0));
  assert(words[1]==layer+1&&w.served==layer+1&&output==(float)layer);
 }
 assert(computes==48&&binds==48&&inputs==48&&puts==48&&ple==1&&last==48);
 assert(mos_strata_window_poll(&w)==1);
 /* Test caller has now supplied the separate graph fence. */
 assert(!mos_strata_window_retire(&w)&&w.state==MOS_WINDOW_IDLE);
 for(unsigned scenario=0;scenario<6;scenario++){
  reset();memset((void *)words,0,sizeof(words));w=(struct mos_strata_window){0};
  assert(!mos_strata_window_start(&w,&b));words[0]=1;
  if(scenario==0)post_error=-117;
  if(scenario==0){
   for(unsigned i=0;i<20&&w.state!=MOS_WINDOW_QUARANTINED;i++)mos_strata_window_poll(&w);
  }else{
   until_cpu(&w);
   if(scenario==1)poll_error=-116;
   else {dispatch_error=scenario==2?-61:scenario==3?-117:0;skip_b=scenario==4;put_error=scenario==5?-5:0;complete_cpu();
    if(scenario==3)poll_error=-117;}
   mos_strata_window_poll(&w);
  }
  assert(!words[1]);int result=mos_strata_window_poll(&w);
  if(scenario==2||scenario==4){
   assert(result==(scenario==2?-61:-84)&&!w.ticket&&!pinned&&puts==1);
   assert(!mos_strata_window_retire(&w));
  }else{
   assert(result==-117&&pinned&&puts==0&&w.state==MOS_WINDOW_QUARANTINED);
   assert(scenario==5?!w.ticket:!!w.ticket);
   assert(mos_strata_window_retire(&w)==-16);
  }
 }
 return 0;
}
