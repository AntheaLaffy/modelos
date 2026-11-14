/* SPDX-License-Identifier: MIT */
/* Actual graph/window owner machines; controlled native port, no GPU math. */
#include <assert.h>
#include <string.h>
#include "graph.h"
static volatile mos_u32 words[4];
static mos_u64 pending,next_ticket;
static unsigned posts,polls,computes,puts;
static int busy,post_error,poll_error,cpu_error,borrowed,tail_delay,early_tail;
static int (*cpu_task)(void *,mos_u32);
static void *cpu_context;
static mos_u64 cpu_ticket;
static struct mos_strata_graph_submission submissions[3];
static mos_u32 model_tail;
static mos_u64 model_tail64;
static struct mos_strata_graph_fence fences[2];
/* The actual channel admits several Ops at once; `pending` is the oldest and
 * the only ticket a FIFO retire may poll. A graph may therefore post ahead. */
static mos_u64 queue[8];static unsigned queued;
unsigned depth_limit;   /* 0 = unbounded; the actual channel is min(entries-1,4) */
int mos_native_post(struct mos_native_channel *c,mos_u64 push,mos_u32 n,mos_u32 *r,mos_u32 v,mos_u64 *t)
{
 assert(c&&push&&n&&r&&v&&queued<8);*t=0;
 if(busy){int rc=busy;busy=0;return rc;}
 if(depth_limit&&queued>=depth_limit)return -11;   /* no FIFO credit: try again */
 if(post_error==-22)return -22;
 *t=++next_ticket;queue[queued++]=*t;pending=queue[0];posts++;
 if(posts==2)words[0]=early_tail?48:1;
 return post_error;
}
int mos_native_poll(struct mos_native_channel *c,mos_u64 ticket)
{
 assert(c&&ticket==pending&&queued);polls++;
 if(poll_error)return poll_error;
 if(posts==2){
  if(!early_tail&&words[1]<48){words[0]=words[1]+1;return 0;}
  if(tail_delay){tail_delay--;return 0;}
 }
 memmove(queue,queue+1,(--queued)*sizeof(*queue));pending=queued?queue[0]:0;return 1;
}
int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *p,mos_u64 *t)
{assert(!cpu_ticket);cpu_task=fn;cpu_context=p;*t=cpu_ticket=++next_ticket;return 0;}
int mos_offload_coordinator_poll(mos_u64 ticket)
{assert(ticket==cpu_ticket);int rc=cpu_task(cpu_context,0);if(rc==-117)return -117;cpu_ticket=0;return rc?-5:1;}
int mos_strata_dispatch_run(struct mos_strata_dispatch *d,mos_u32 layer,const float *a,const int *ids,
 mos_u32 rows,mos_u32 top,float *out,struct mos_strata_dispatch_plan *p)
{
 assert(d&&a&&ids&&rows==1&&top==10&&out&&borrowed);computes++;
 if(cpu_error)return cpu_error;
 p->publish(p->owner);p->fetch_complete(p->owner);return 0;
}
static int bind(void *p,mos_u32 layer,struct mos_strata_dispatch_plan *plan)
{assert(p&&plan&&!borrowed&&layer==puts);return 0;}
static int inputs(void *p,mos_u32 layer){assert(p&&layer==puts);return 0;}
static int ready(void *p,mos_u32 layer){assert(p&&layer==puts);borrowed=1;return 1;}
static int put(void *p,mos_u32 layer){assert(p&&layer==puts&&borrowed&&!cpu_ticket);borrowed=0;puts++;return 0;}
static mos_u64 clock_now(void *p){static mos_u64 t;assert(p);return ++t;}
static void reset(void)
{memset((void *)words,0,sizeof(words));memset(queue,0,sizeof(queue));queued=0;depth_limit=0;pending=cpu_ticket=0;posts=polls=computes=puts=0;busy=post_error=poll_error=cpu_error=borrowed=tail_delay=early_tail=0;model_tail=model_tail64=0;}
static struct mos_strata_graph_binding binding(void)
{
 static float data;static int ids;static mos_u32 releases[2];
 submissions[0]=(struct mos_strata_graph_submission){(void *)1,4096,8,releases,1,0};
 submissions[1]=(struct mos_strata_graph_submission){(void *)2,8192,8,releases+1,2,1};
 fences[0]=(struct mos_strata_graph_fence){&model_tail,9,4};
 fences[1]=(struct mos_strata_graph_fence){&model_tail64,11,8};
 return (struct mos_strata_graph_binding){submissions,2,fences,2,{
  .dispatch=(void *)1,.seq=words,.flag=words+1,.a=words+2,.b=words+3,
  .input=&data,.ids=&ids,.output=&data,.layers=48,.rows=1,.top_k=10,.owner=&data,
  .bind=bind,.inputs_post=inputs,.inputs_poll=ready,.inputs_put=put,.now=clock_now}};
}
static unsigned prepare_calls[3],commit_calls;
static int phase_error;
static mos_u64 commit_ticket;
static int commit_stage(void *p,mos_u32 child)
{assert(p&&child==0&&puts==48&&model_tail==9);commit_calls++;return 0;}
static int prepare_publication(void *p,mos_u32 cursor)
{
 assert(p&&cursor<3);prepare_calls[cursor]++;
 if(cursor<2)return 1;
 if(phase_error)return phase_error;
 if(model_tail!=9||puts!=48)return 0;
 if(!commit_ticket){assert(!mos_offload_coordinator_post(commit_stage,p,&commit_ticket));return 0;}
 int rc=mos_offload_coordinator_poll(commit_ticket);if(rc==1){commit_ticket=0;return 1;}return rc;
}
int main(void)
{
 reset();struct mos_strata_graph g={0};struct mos_strata_graph_binding b=binding();
 struct mos_strata_graph_binding bad=b;bad.count=0;assert(mos_strata_graph_start(&g,&bad)==-22);
 bad=b;bad.fence_count=0;assert(mos_strata_graph_start(&g,&bad)==-22);
 model_tail=9;assert(mos_strata_graph_start(&g,&b)==-84);model_tail=0;
 const volatile void *saved=fences[0].cpu;fences[0].cpu=submissions[1].release;
 assert(mos_strata_graph_start(&g,&b)==-22);fences[0].cpu=saved;
 submissions[1].push=1ULL<<40;assert(mos_strata_graph_start(&g,&b)==-22);
 submissions[1].push=8192;submissions[1].words=1U<<21;assert(mos_strata_graph_start(&g,&b)==-22);
 submissions[1].words=8;
 assert(!mos_strata_graph_start(&g,&b));assert(mos_strata_graph_start(&g,&b)==-16);
 busy=-11;tail_delay=3;assert(!mos_strata_graph_poll(&g)&&posts==0&&g.cursor==0);
 busy=-16;assert(!mos_strata_graph_poll(&g)&&posts==0&&g.cursor==0);
 assert(mos_strata_graph_retire(&g)==-16);
 /* Both publications are posted before either retires: this is the overlap.
  * `posts==2 && retired==0` after one poll cannot happen with one ticket. */
 {int a=mos_strata_graph_poll(&g),b=0;if(!a)b=mos_strata_graph_poll(&g);
  assert(a==0&&b==0&&posts==2&&g.retired==0);}
 int rc=0;for(unsigned i=0;i<2000&&(!g.cpu_complete||g.retired<2);i++)assert(!mos_strata_graph_poll(&g));
 assert(g.cpu_complete&&g.cursor==2&&g.retired==2&&!pending&&!cpu_ticket);
 assert(!mos_strata_graph_poll(&g)&&mos_strata_graph_retire(&g)==-16);
 model_tail=9;assert(!mos_strata_graph_poll(&g)&&g.fence_cursor==1);
 assert(!mos_strata_graph_poll(&g)&&mos_strata_graph_retire(&g)==-16);
 model_tail64=11;assert(!mos_strata_graph_poll(&g));rc=mos_strata_graph_poll(&g);
 assert(rc==1&&posts==2&&computes==48&&puts==48&&!pending&&!cpu_ticket&&!borrowed);
 assert(g.cpu_complete&&g.cursor==2&&words[1]==48);
 assert(!mos_strata_graph_retire(&g)&&g.state==MOS_GRAPH_IDLE);
 /* The channel's FIFO credit bounds the post-ahead, and running out of it is
  * "try again", not a failure: the graph keeps the Op it already has. */
 reset();g=(struct mos_strata_graph){0};depth_limit=1;
 assert(!mos_strata_graph_start(&g,&b));
 /* One post fits the credit; the second is refused with -11 and the graph
  * keeps waiting rather than failing. The first is then retired, which the
  * mock allows, giving the credit back for the next. */
 int a1=mos_strata_graph_poll(&g);
 assert(a1==0&&posts==1&&(g.retired==0||g.retired==1));
 depth_limit=0;
 model_tail=9;model_tail64=11;
 {int rc2=0;for(unsigned i=0;i<4000&&!rc2;i++)rc2=mos_strata_graph_poll(&g);
  assert(rc2==1&&posts==2&&g.retired==2);}
 assert(!mos_strata_graph_retire(&g));
 /* The inverse completion order must also retain all borrowed operands. */
 reset();g=(struct mos_strata_graph){0};early_tail=1;
 assert(!mos_strata_graph_start(&g,&b));
 while(g.retired<2)assert(!mos_strata_graph_poll(&g));
 assert(!pending&&!g.cpu_complete&&mos_strata_graph_retire(&g)==-16);
 rc=0;for(unsigned i=0;i<2000&&!rc;i++){
  if(g.cpu_complete){model_tail=9;model_tail64=11;}
  rc=mos_strata_graph_poll(&g);
 }
 assert(rc==1&&computes==48&&puts==48&&!cpu_ticket&&!borrowed);
 assert(!mos_strata_graph_retire(&g));
 for(unsigned scenario=0;scenario<4;scenario++){
  reset();g=(struct mos_strata_graph){0};assert(!mos_strata_graph_start(&g,&b));
  if(scenario<2){post_error=scenario?-117:-22;rc=mos_strata_graph_poll(&g);}
  else{
   while(posts<2)assert(!mos_strata_graph_poll(&g));
   if(scenario==2)poll_error=-116;else cpu_error=-61;
   rc=0;for(unsigned i=0;i<30&&!rc;i++)rc=mos_strata_graph_poll(&g);
  }
  assert(rc<0&&words[1]==0);
  if(!scenario){assert(rc==-22&&!pending&&!g.window_live);assert(!mos_strata_graph_retire(&g));}
  else {assert(rc==-117&&pending&&g.state==MOS_GRAPH_QUARANTINED);assert(mos_strata_graph_retire(&g)==-16);}
 }
 /* Prefill's second work publication must await the independent model
  * release, all48 CPU windows and the actual CPU commit staging fence. */
 reset();g=(struct mos_strata_graph){0};b=binding();b.count=3;
 submissions[2]=submissions[1];submissions[2].push=12288;
 static mos_u32 third_tail;submissions[2].release=&third_tail;
 b.publication_prepare=prepare_publication;b.publication_owner=&g;
 memset(prepare_calls,0,sizeof(prepare_calls));commit_calls=0;commit_ticket=0;phase_error=0;
 early_tail=1;assert(!mos_strata_graph_start(&g,&b));busy=-11;
 assert(!mos_strata_graph_poll(&g)&&prepare_calls[0]==1&&posts==0);
 busy=-16;assert(!mos_strata_graph_poll(&g)&&prepare_calls[0]==1&&posts==0);
 for(unsigned i=0;i<2000&&!g.cpu_complete;i++)assert(!mos_strata_graph_poll(&g));
 assert(g.cpu_complete&&g.cursor==2&&posts==2&&!commit_calls&&!cpu_ticket);
 for(unsigned i=0;i<5;i++)assert(!mos_strata_graph_poll(&g));
 assert(posts==2&&prepare_calls[0]==1&&prepare_calls[1]==1&&!commit_calls);
 model_tail=9;assert(!mos_strata_graph_poll(&g)&&commit_ticket&&posts==2);
 busy=-11;assert(!mos_strata_graph_poll(&g)&&commit_calls==1&&posts==2);
 unsigned calls=prepare_calls[2];busy=-16;
 assert(!mos_strata_graph_poll(&g)&&prepare_calls[2]==calls&&commit_calls==1&&posts==2);
 model_tail64=11;rc=0;for(unsigned i=0;i<50&&!rc;i++)rc=mos_strata_graph_poll(&g);
 assert(rc==1&&posts==3&&commit_calls==1&&!commit_ticket&&!cpu_ticket);
 assert(!mos_strata_graph_retire(&g));
 /* A staging failure after work starts retains every graph operand. */
 reset();g=(struct mos_strata_graph){0};early_tail=1;phase_error=-5;
 assert(!mos_strata_graph_start(&g,&b));rc=0;
 for(unsigned i=0;i<2000&&!rc;i++)rc=mos_strata_graph_poll(&g);
 assert(rc==-117&&g.cursor==2&&posts==2&&g.state==MOS_GRAPH_QUARANTINED);
 assert(mos_strata_graph_retire(&g)==-16);
 return 0;
}
