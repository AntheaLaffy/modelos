/* SPDX-License-Identifier: MIT */
/* Full production-window orchestration on the existing native GPU Op port. */
#include "graph.h"
extern int mos_native_post(struct mos_native_channel *,mos_u64,mos_u32,mos_u32 *,mos_u32,mos_u64 *);
extern int mos_native_poll(struct mos_native_channel *,mos_u64);
#define GRAPH_API __attribute__((used,retain,visibility("default")))
static int graph_fail(struct mos_strata_graph *g,int rc)
{
 g->result=rc<0?rc:-5;
 if(g->ticket||g->window_live||g->result==-117){g->state=MOS_GRAPH_QUARANTINED;g->result=-117;}
 else g->state=MOS_GRAPH_FAILED;
 return g->result;
}
static mos_u64 graph_fence_value(const struct mos_strata_graph_fence *f)
{return f->width==4?__atomic_load_n((const volatile mos_u32 *)f->cpu,__ATOMIC_ACQUIRE):
    __atomic_load_n((const volatile mos_u64 *)f->cpu,__ATOMIC_ACQUIRE);}
GRAPH_API int mos_strata_graph_start(struct mos_strata_graph *g,const struct mos_strata_graph_binding *b)
{
 if(!g||!b||!b->submissions||!b->count||!b->fences||!b->fence_count||b->cpu.layers!=48||!b->cpu.rows||b->cpu.rows>8)return -22;
 if(g->state!=MOS_GRAPH_IDLE)return -16;
 mos_u32 work=0;
 for(mos_u32 n=0;n<b->count;n++){
  const struct mos_strata_graph_submission *s=b->submissions+n;
  if(!s->channel||!s->push||(s->push&3)||s->push>=1ULL<<40||
     !s->words||s->words>=1U<<21||!s->release||
     ((unsigned long)s->release&3)||s->work>1)return -22;
  work|=s->work;
 }
 if(!work)return -22;
 for(mos_u32 n=0;n<b->fence_count;n++){
  const struct mos_strata_graph_fence *f=b->fences+n;
  unsigned long address=(unsigned long)f->cpu;
  if(!address||(f->width!=4&&f->width!=8)||(address&(f->width-1))||
     address>~0UL-f->width||(f->width==4&&f->value>0xffffffffULL))return -22;
  for(mos_u32 k=0;k<b->count;k++){
   unsigned long release=(unsigned long)b->submissions[k].release;
   if(release<=~0UL-4&&address<release+4&&release<address+f->width)return -22;
  }
  if(graph_fence_value(f)==f->value)return -84;
 }
 struct mos_strata_window window={0};
 int rc=mos_strata_window_start(&window,&b->cpu);if(rc)return rc;
 *g=(struct mos_strata_graph){.binding=*b,.window=window,.state=MOS_GRAPH_POST};return 0;
}
GRAPH_API int mos_strata_graph_poll(struct mos_strata_graph *g)
{
 if(!g)return -22;
 if(g->state==MOS_GRAPH_COMPLETE)return 1;
 if(g->state==MOS_GRAPH_FAILED||g->state==MOS_GRAPH_QUARANTINED)return g->result;
 if(g->state!=MOS_GRAPH_POST&&g->state!=MOS_GRAPH_POLL)return -16;
 if(g->window_live&&!g->cpu_complete){
  int rc=mos_strata_window_poll(&g->window);
  if(rc<0){g->cpu_error=rc;return graph_fail(g,rc);}
  if(rc==1)g->cpu_complete=1;
 }
 if(g->cursor==g->binding.count){
  if(!g->cpu_complete)return 0;
  if(g->fence_cursor<g->binding.fence_count){
   const struct mos_strata_graph_fence *f=g->binding.fences+g->fence_cursor;
   if(graph_fence_value(f)!=f->value)return 0;
   g->fence_cursor++;return 0;
  }
  g->state=MOS_GRAPH_COMPLETE;return 1;
 }
 const struct mos_strata_graph_submission *s=g->binding.submissions+g->cursor;
 if(g->state==MOS_GRAPH_POST){
  if(!g->publication_ready&&g->binding.publication_prepare){
   int rc=g->binding.publication_prepare(g->binding.publication_owner,g->cursor);
   if(rc<0)return graph_fail(g,rc);
   if(!rc)return 0;
   if(rc!=1)return graph_fail(g,-22);
   g->publication_ready=1;
  }
  if(s->work&&!g->window_live)g->window_live=1;
  g->ticket=0;int rc=mos_native_post(s->channel,s->push,s->words,s->release,s->value,&g->ticket);
  if((rc==-11||rc==-16)&&!g->ticket)return 0;
  if(rc){g->gpu_error=rc;return graph_fail(g,rc);}
  if(!g->ticket)return graph_fail(g,-117);
  g->state=MOS_GRAPH_POLL;return 0;
 }
 int rc=mos_native_poll(s->channel,g->ticket);
 if(!rc)return 0;
 if(rc!=1){g->gpu_error=rc;return graph_fail(g,rc);}
 g->ticket=0;g->cursor++;g->publication_ready=0;g->state=MOS_GRAPH_POST;return 0;
}
GRAPH_API int mos_strata_graph_retire(struct mos_strata_graph *g)
{
 if(!g)return -22;
 if(g->state!=MOS_GRAPH_COMPLETE&&g->state!=MOS_GRAPH_FAILED)return -16;
 if(g->ticket)return -16;
 if(g->window_live){int rc=mos_strata_window_retire(&g->window);if(rc)return rc;}
 *g=(struct mos_strata_graph){0};return 0;
}
#undef GRAPH_API
