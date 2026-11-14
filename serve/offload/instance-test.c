/* SPDX-License-Identifier: MIT */
/* Real Instance+graph+window state machines; controlled CPU/native ports.
 * Exercises two owners and the independent prefill MODEL/commit ordering. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "serve/offload/instance.h"
#include "serve/core/strata-ple.h"
static int (*task)(void *,mos_u32);static void *task_owner;
static mos_u64 cpu_ticket,next_ticket,gpu_ticket;
static unsigned posts,commits,destroys,computes,clears;
static struct mos_strata_instance *active;
static int uncertain;
int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *p,mos_u64 *t)
{*t=0;if(cpu_ticket)return -16;task=fn;task_owner=p;*t=cpu_ticket=++next_ticket;return 0;}
int mos_offload_coordinator_poll(mos_u64 t)
{assert(t==cpu_ticket);if(uncertain)return -116;int rc=task(task_owner,0);cpu_ticket=0;return rc?-5:1;}
int mos_native_post(struct mos_native_channel *c,mos_u64 p,mos_u32 n,mos_u32 *r,mos_u32 v,mos_u64 *t)
{assert(c&&p&&n&&r&&v&&!gpu_ticket);if(posts)assert(commits==1&&!cpu_ticket);*t=gpu_ticket=++next_ticket;posts++;return 0;}
int mos_native_poll(struct mos_native_channel *c,mos_u64 t)
{assert(c&&t==gpu_ticket);gpu_ticket=0;return 1;}
int mos_strata_tier_bind(struct mos_strata_tier_instance *t,const struct mos_strata_tier_image *i,struct mos_strata_residency *r,mos_u64 n,void *p,int (*fn)(void *,mos_u64,mos_u32,mos_u64,mos_u64,const void **))
{assert(n>=(mos_u64)i->layers*i->experts*sizeof(*r));*t=(struct mos_strata_tier_instance){.image=i,.residency=r,.backing=p,.ram=fn};
 t->group_image=(struct mos_group_image){.rows=i->layers,.members=i->experts,.variants=~0U};
 return mos_group_bind(&t->group,&t->group_image,r,n,0);}
int mos_strata_tier_slots(const struct mos_strata_tier_instance *t,int *p,mos_u64 bytes)
{assert(bytes==48*512*4);for(unsigned n=0;n<t->image->layers*t->image->experts;n++){assert(t->residency[n].slot==-1);p[n]=-1;}return 0;}
void mos_strata_tier_unbind(struct mos_strata_tier_instance *t){memset(t,0,sizeof(*t));}
struct mos_strata_dispatch *mos_strata_dispatch_create(struct mos_strata_tier_instance *t,const struct mos_strata_dispatch_ops *o)
{assert(o->workers);return (void *)t;}
void mos_strata_dispatch_destroy(struct mos_strata_dispatch *d){assert(d);destroys++;}
int mos_strata_dispatch_run(struct mos_strata_dispatch *d,mos_u32 layer,const float *x,const int *ids,mos_u32 rows,mos_u32 top,float *out,struct mos_strata_dispatch_plan *plan)
{
 struct mos_strata_tier_instance *t=(void *)d;const void *blob=NULL;
 assert(t->backing==active&&layer==active->graph.window.served&&x&&ids&&rows==active->rows&&top==active->binding.io.top_k&&out);
 assert(active->experts.borrowed&&cpu_ticket);
 assert(t->residency[layer*t->image->experts+ids[0]].readers);
 if(!(t->residency[layer*t->image->experts].flags&MOS_STRATA_GPU))
  assert(!t->ram(t->backing,layer*t->image->experts,900+layer,4096+16*layer,16,&blob)&&blob);
 plan->publish(plan->owner);plan->fetch_complete(plan->owner);computes++;return 0;
}
int mos_expert_set_bind(struct mos_expert_set *e,const struct mos_expert_layer *l,mos_u32 n,struct mos_expert_entry *b,mos_u32 c,mos_u32 s)
{*e=(struct mos_expert_set){.layers=l,.entries=b,.layer_count=n,.capacity=c,.slot=s};return 0;}
int mos_expert_set_post(struct mos_expert_set *e,mos_u32 l,const int *ids,mos_u32 n)
{unsigned expected=0;for(unsigned k=0;k<active->rows*active->binding.io.top_k;k++)
 if(!(active->tier.residency[l*active->binding.image->experts+active->binding.io.ids[k]].flags&MOS_STRATA_GPU))expected++;
 assert(!e->borrowed&&n==expected&&ids);e->layer=l;e->state=MOS_EXPERT_SET_LOADING;return 0;}
int mos_expert_set_poll(struct mos_expert_set *e){
 for(unsigned k=0;k<active->rows*active->binding.io.top_k;k++) {
  struct mos_residency *r=active->tier.residency+(mos_u64)e->layer*active->binding.image->experts+active->binding.io.ids[k];
  if(!(r->flags&MOS_STRATA_GPU))r->flags|=MOS_MEMORY_RAM;
 }
 e->state=MOS_EXPERT_SET_READY;return 1;
}
int mos_expert_set_acquire(struct mos_expert_set *e){assert(!e->borrowed);e->borrowed=1;return 0;}
int mos_expert_set_get(const struct mos_expert_set *e,mos_u32 l,mos_u32 id,const void **p,mos_u64 *n,struct mos_object_id *o)
{static char blob[16];assert(e->borrowed&&l==e->layer&&!id);*p=blob;*n=16;return 0;}
int mos_expert_set_put(struct mos_expert_set *e){assert(e->borrowed&&!cpu_ticket);e->borrowed=0;return 0;}
int mos_expert_set_clear(struct mos_expert_set *e){assert(!e->borrowed&&!cpu_ticket);clears++;e->state=MOS_EXPERT_SET_IDLE;return 1;}
int mos_ple_input_start(struct mos_ple_input *p,const struct mos_source_object *s,const int *tok,mos_u32 n,int h[2],const unsigned char *buffer,mos_u64 buffer_physical,float *out,mos_u64 bytes)
{assert(s&&n&&n<=8&&out&&bytes>=10240*n&&!p->state);p->history=h;memcpy(p->tokens,tok,n*sizeof(*tok));p->count=n;p->state=MOS_PLE_HASH_POST;return 0;}
int mos_ple_input_start_rows(struct mos_ple_input *p,const struct mos_source_object *s,const int *tok,mos_u32 n,int *row_history,const unsigned char *buffer,mos_u64 buffer_physical,float *out,mos_u64 bytes)
{int rc=mos_ple_input_start(p,s,tok,n,row_history,buffer,buffer_physical,out,bytes);if(!rc)p->per_row=true;return rc;}
int mos_ple_input_poll(struct mos_ple_input *p) {
 for(unsigned i=0;i<p->count;i++) {
  int *history=p->history+(p->per_row?2*i:0);
  history[0]=history[1];history[1]=p->tokens[i];
 }
 p->state=MOS_PLE_READY;return 1;
}
int mos_ple_input_retire(struct mos_ple_input *p){assert(p->state==MOS_PLE_READY);memset(p,0,sizeof(*p));return 0;}
int mos_strata_tokens_stage(int *tok,int *step,int *pos,mos_u32 max,const int *input,mos_u32 n,mos_u64 p,const mos_u64 shape[9])
{assert(n&&n<=max&&shape[6]);memcpy(tok,input,n*sizeof(*input));for(unsigned i=0;i<n;i++)pos[i]=p+i;*step=n;return 0;}
int mos_strata_rows_stage(int *tok,int *step,int *pos,mos_u32 max,const int *input,mos_u32 n,const mos_u64 *rp,const mos_u64 shape[9])
{assert(n&&n<=max&&shape[6]);memcpy(tok,input,n*sizeof(*input));for(unsigned i=0;i<n;i++)pos[i]=rp[i];*step=n;return 0;}
int mos_strata_commit_stage(int *c,mos_u32 max,mos_u32 n,mos_u64 p)
{assert(n&&n<=max&&active->graph.cpu_complete&&computes==active->binding.image->layers);*c=n;commits++;return 0;}
static void *allocate(void *p,mos_u64 n,mos_u64 a){return p;}
static void release(void *p,void *q){}
static mos_u64 now(void *p){return 1;}
static void fatal(void *p,const char *s){assert(0);}
static int tasks(void *p,void *q,mos_u32 n,int (*fn)(void *,mos_u32)){return -1;}
struct fixture {
 struct mos_strata_instance instance;
 struct mos_strata_residency residency[48*512];struct mos_expert_entry entries[10];
 int slots[48*512],tok,step,pos,commit,out,ids[120],selected[120],plan[128];
 int token_rows[12],position_rows[12],output_rows[12],commit_rows[16];
 float input,output,ple[12*2560];mos_u32 words[4],native[2],model[2];
};
static struct fixture first,second,third,fourth;
static struct mos_strata_instance_binding binding(struct fixture *f)
{
 static struct mos_strata_tier_image images[]={{.layers=48,.experts=512},{.layers=3,.experts=7}};
 struct mos_strata_tier_image *image=images+(f==&second);
 static struct mos_expert_layer layers[48];static struct mos_source_object ple;
 return (struct mos_strata_instance_binding){.image=image,.residency=f->residency,.residency_bytes=sizeof(f->residency),.layers=layers,.entries=f->entries,.entry_count=10,.selected=f->selected,.selected_capacity=10,.ple_source=&ple,
 .io={.tokens=&f->tok,.steps=&f->step,.positions=&f->pos,.commit=&f->commit,.output=&f->out,.ids=f->ids,.gpu_slots=f->slots,.input=&f->input,.cpu_output=&f->output,.ple=f->ple,.seq=f->words,.flag=f->words+1,.a=f->words+2,.b=f->words+3,.shape={[6]=4},.slot_bytes=sizeof(f->slots),.ple_bytes=sizeof(f->ple),.max_tokens=1,.top_k=f==&second?2:10},
 .plan={.counts=f->plan,.start=f->plan,.dst=f->plan,.tok=f->plan,.ptr=(void *)f->plan,.ptr2=(void *)f->plan,.start2=f->plan,.dst2=(void *)f->plan,.staging=4096,.cache_base=8192,.cache_blob=16,.staging_cap=2,.cap=10,.pcie_mode=2},
 .ops={f,allocate,release,now,fatal,NULL,tasks,2}};
}
static void execute(struct fixture *f,int token,int prefill)
{
 active=&f->instance;posts=commits=computes=clears=0;
 struct mos_strata_graph_submission submissions[2]={{(void *)1,4096,8,f->native,1,1},{(void *)1,8192,8,f->native+1,2,1}};
 /* Forward counter is deliberately index1; sorted VA order is not graph order. */
 struct mos_strata_graph_fence fences[2]={{f->model,11,4},{f->model+1,9,4}};
 struct mos_strata_instance_step s={submissions,prefill?2:1,fences,prefill?2:1,NULL,1};
 f->model[0]=11;f->model[1]=9;for(unsigned n=0;n<4;n++)f->words[n]=99;
 assert(!mos_strata_instance_start(active,&s,&token,1,17));
 assert(mos_strata_instance_close(active)==-16&&mos_strata_instance_retire_step(active)==-16);
 struct mos_committed_version before=active->version;
 int rc=0;
 for(unsigned spin=0;spin<4000&&!rc;spin++){
  if(active->state==MOS_STRATA_INSTANCE_GRAPH&&posts){
   if(f->words[1]<active->binding.image->layers)f->words[0]=f->words[1]+1;
   if(active->graph.cpu_complete){
    if(prefill){assert(posts==1||commits==1);f->model[1]=9;if(posts==2)f->model[0]=11;}
    else f->model[0]=11;
   }
  }
  assert(!memcmp(&active->version,&before,sizeof(before)));
  rc=mos_strata_instance_poll(active);
 }
 assert(rc==1&&active->state==MOS_STRATA_INSTANCE_DONE&&computes==active->binding.image->layers&&!clears);
 assert(f->tok==token&&f->pos==17&&f->words[1]==active->binding.image->layers&&active->version.history[1]==token);
 assert(posts==(prefill?2:1)&&commits==(unsigned)prefill&&!gpu_ticket&&!cpu_ticket);
 for(unsigned layer=0;layer<active->binding.image->layers;layer++)
  assert(f->residency[layer*active->binding.image->experts].last_used>0);
 for(mos_u64 key=0;key<active->tier.group.count;key++)assert(!active->tier.residency[key].readers);
 assert(!active->leased);
 assert(!mos_strata_instance_retire_step(active));
}
static void verify_prefix(void)
{
 struct fixture *f=&third;struct mos_strata_instance_binding b=binding(f);
 b.io.max_tokens=12;b.io.tokens=f->token_rows;b.io.positions=f->position_rows;
 b.io.output=f->output_rows;b.selected_capacity=120;b.plan.cap=120;
 assert(!mos_strata_instance_open(&f->instance,&b));
 assert(!mos_strata_instance_poll(&f->instance));assert(mos_strata_instance_poll(&f->instance)==1);
 active=&f->instance;posts=commits=computes=clears=0;
 int tokens[12];for(unsigned i=0;i<12;i++){tokens[i]=11+i;f->output_rows[i]=12+i;}
 f->output_rows[1]=777; /* target row1 rejects draft row2; keep exactly2 */
 struct mos_speculation verify={.remaining=100};
 struct mos_strata_graph_submission submissions[2]={{(void *)1,4096,8,f->native,1,1},{(void *)1,8192,8,f->native+1,2,1}};
 struct mos_strata_graph_fence fences[2]={{f->model,11,4},{f->model+1,9,4}};
 struct mos_strata_instance_step step={submissions,2,fences,2,&verify,12};
 assert(!mos_strata_instance_start(active,&step,tokens,12,17));
 int rc=0;
 for(unsigned spin=0;spin<8000&&!rc;spin++) {
  if(active->state==MOS_STRATA_INSTANCE_GRAPH&&posts) {
   if(f->words[1]<active->binding.image->layers)f->words[0]=f->words[1]+1;
   if(active->graph.cpu_complete){f->model[1]=9;if(posts==2)f->model[0]=11;}
  }
  rc=mos_strata_instance_poll(active);
 }
 assert(rc==1&&posts==2&&commits==1&&active->kept==2);
 assert(active->ple_cursor==12&&active->version.history[0]==11&&active->version.history[1]==12);
 assert(verify.accepted==1&&verify.emitted==2&&verify.verified_rows==12);
 for(mos_u64 key=0;key<active->tier.group.count;key++)assert(!active->tier.residency[key].readers);
 assert(!active->leased);
 assert(!mos_strata_instance_retire_step(active));
 int prompt[129]={0};struct mos_prompt_span span;
 assert(mos_prompt_span(prompt,129,0,512,0,&span)==1&&span.rows==128);
 assert(mos_prompt_span(prompt,129,128,512,128,&span)==0);
 int packed[12];mos_u32 rows;
 assert(!mos_speculation_pack(packed,12,1,tokens,12,999,1000,100,&rows)&&rows==1);
 assert(!mos_speculation_pack(packed,12,1,tokens,12,0,1000,2,&rows)&&rows==2);
 puts("STRATA_SEQUENCE_HOST_PASS twelve-row forward, bounded PLE gathers, rejected draft rollback, prompt-tail and context budget; no GPU math");
}
static void verify_slot_commit(void)
{
 struct fixture *f=&fourth;struct mos_strata_instance_binding b=binding(f);
 b.io.max_tokens=2;b.io.tokens=f->token_rows;b.io.positions=f->position_rows;
 b.io.commit=f->commit_rows;b.io.output=f->output_rows;b.selected_capacity=20;b.plan.cap=20;
 assert(!mos_strata_instance_open(&f->instance,&b));
 assert(!mos_strata_instance_poll(&f->instance));assert(mos_strata_instance_poll(&f->instance)==1);
 active=&f->instance;posts=commits=computes=clears=0;
 struct mos_committed_version versions[2]={{0}};
 assert(!mos_commit_initialize(versions)&&!mos_commit_initialize(versions+1));
 int prefix0[]={3,4},prefix1[]={9};
 struct mos_state_commit initial[]={{versions,prefix0,2,2,0},{versions+1,prefix1,1,1,0}};
 assert(!mos_commit_batch(initial,2));
 struct mos_committed_version before[2];memcpy(before,versions,sizeof(before));
 int tokens[]={5,10};mos_u64 positions[]={2,1};int ports[32]={0};
 struct mos_strata_graph_submission submissions[]={{(void *)1,4096,8,f->native,1,1}};
 struct mos_strata_graph_fence fences[]={{f->model,11,4}};
 struct mos_strata_instance_step step={submissions,1,fences,1,NULL,2};
 assert(!mos_strata_instance_start_slots(active,&step,tokens,2,positions,versions,ports));
 int rc=0;
 for(unsigned spin=0;spin<4000&&!rc;spin++) {
  assert(!memcmp(versions,before,sizeof(before)));
  if(active->state==MOS_STRATA_INSTANCE_GRAPH&&posts) {
   if(f->words[1]<active->binding.image->layers)f->words[0]=f->words[1]+1;
   if(active->graph.cpu_complete)f->model[0]=11;
  }
  rc=mos_strata_instance_poll(active);
 }
 assert(rc==1&&versions[0].position==3&&versions[1].position==2);
 assert(versions[0].history[0]==4&&versions[0].history[1]==5&&versions[0].valid);
 assert(versions[1].history[0]==9&&versions[1].history[1]==10&&versions[1].valid);
 assert(!mos_strata_instance_retire_step(active));
 puts("STRATA_COMMIT_HOST_PASS slot PLE scratch never publishes before full graph fence; exact per-bank consumed inputs");
}

int main(void)
{
 struct mos_strata_instance_binding a=binding(&first),b=binding(&second);
 assert(!mos_strata_instance_open(&first.instance,&a));assert(!mos_strata_instance_open(&second.instance,&b));
 assert(!mos_strata_instance_poll(&first.instance));assert(!mos_strata_instance_poll(&second.instance));
 assert(mos_strata_instance_poll(&first.instance)==1);
 assert(!mos_strata_instance_poll(&second.instance));assert(mos_strata_instance_poll(&second.instance)==1);
 execute(&first,248045,0);execute(&second,248046,1);execute(&first,248047,0);
 assert(first.tok==248047&&second.tok==248046&&first.instance.dispatch!=second.instance.dispatch);
 /* GPU hits must keep advancing heat even though they bypass RAM loading.
  * The other Instance's route clock and placement stay untouched. */
 mos_u64 first_clock=first.instance.route_clock,second_clock=second.instance.route_clock;
 second.residency[0].flags=MOS_STRATA_GPU;second.residency[0].slot=0;second.residency[0].gpu_va=8192;
 execute(&second,248048,0);
 assert(second.residency[0].last_used>second_clock&&second.instance.route_clock>second_clock);
 assert(first.instance.route_clock==first_clock&&first.residency[0].slot==-1);
 verify_prefix();verify_slot_commit();
 assert(!mos_strata_instance_close(&first.instance));
 for(unsigned n=0;first.instance.state!=MOS_STRATA_INSTANCE_CLOSED&&n<8;n++)assert(mos_strata_instance_poll(&first.instance)>=0);
 assert(first.instance.state==MOS_STRATA_INSTANCE_CLOSED&&clears==1);
 assert(destroys==1&&second.instance.state==MOS_STRATA_INSTANCE_READY);
 assert(!mos_strata_instance_close(&second.instance));assert(!mos_strata_instance_poll(&second.instance));
 assert(!mos_strata_instance_poll(&second.instance));uncertain=1;assert(mos_strata_instance_poll(&second.instance)==-117);
 assert(second.instance.ticket&&second.instance.state==MOS_STRATA_INSTANCE_QUARANTINED);
 assert(mos_strata_instance_close(&second.instance)==-16&&destroys==1);
 puts("STRATA_INSTANCE_HOST_PASS two owners, cold expert borrows, MODEL commit ordering, repeated steps and uncertain CPU retention; no GPU math");
}
