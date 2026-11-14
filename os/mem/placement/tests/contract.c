/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <string.h>
#include "../placement.h"
#include "../placement.h"
#include "../../../engine/policy/policy.h"
static int candidate(const void *p,mos_mem_u32 n,mos_mem_u64 *key)
{const mos_mem_u32 *keys=p;*key=keys[n];return 1;}
/* The route and batch hooks are Rust (serve/core/src/policy.rs); this C program
 * links no Rust, so it stands in for them. Their BEHAVIOUR is covered by the
 * Rust unit tests; here they only have to be non-null, which is what makes the
 * table's shape visible. */
int mos_policy_route_cheapest(void *s,const struct mos_policy_costs *c,enum mos_select_variant *v)
{(void)s;(void)c;(void)v;return 0;}
int mos_policy_batch_work(void *s,const struct mos_policy_request *r,mos_mem_u64 b,mos_mem_u32 *rows,
 mos_mem_u64 cap,mos_mem_u64 *chunk)
{(void)s;(void)r;(void)b;(void)cap;(void)chunk;*rows=1;return 1;}
static void observe_each_route_once(void)
{
 const struct mos_group_image image={.name="changing-demand",.rows=1,.members=2,.stride=4096,.variants=~0U};
 struct mos_residency table[2]={
  {.flags=MOS_MEMORY_GPU,.gpu_va=0x10000,.slot=0},
  {.flags=MOS_MEMORY_GPU,.gpu_va=0x20000,.slot=1}};
 struct mos_group group;assert(!mos_group_bind(&group,&image,table,sizeof(table),0));
 struct mos_policy_view view={.group=&group};
 mos_mem_u64 scores[2]={0};
 const struct mos_strata_policy_config cfg={.interval=2,.interval_slots=2,.swaps=1,
  .decay_numerator=1,.decay_denominator=2};
 struct mos_strata_policy_state state={.config=&cfg,.scores=scores,.score_count=2};
 struct mos_policy_table policy={.hooks=mos_policy_find(MOS_POLICY_STRATA),.state=&state,.observe_each_step=true,.slot_windows=true};
 struct mos_policy_observation observations[2];struct mos_selection selection;
 /* Four rows first route to key0, then all following Steps route to key1.
  * Key0 must cool even though the policy is called on every Step. */
 for(unsigned step=0;step<4;step++) {
  unsigned key=step?1:0;
  for(unsigned row=0;row<4;row++) {
   assert(!mos_group_acquire(&group,key,&selection));
   assert(!mos_group_release(&group,key,selection.epoch));
  }
  assert(!mos_policy_observe_group(&policy,&view,observations,2,2));
  assert(!table[0].observed&&!table[1].observed);
 }
 assert(scores[0]==1ULL<<32&&scores[1]==5ULL<<32);
 /* Capacity rejection leaves the pending routes and Step number intact. */
 table[0].observed=3;
 assert(mos_policy_observe_group(&policy,&view,observations,1,2)==-28);
 assert(table[0].observed==3&&policy.windows==4);
 /* An interval policy consumes its whole interval once, not each Step. */
 memset(scores,0,sizeof(scores));table[0].observed=0;
 const struct mos_frequency_config fcfg={.numerator=1,.denominator=2,.interval=2};
 struct mos_frequency_state frequency={&fcfg,scores,2};
 policy=(struct mos_policy_table){.hooks=mos_policy_find(MOS_POLICY_FREQUENCY),.state=&frequency,.tier_interval=2};
 for(unsigned step=0;step<2;step++) {
  for(unsigned row=0;row<4;row++) {
   assert(!mos_group_acquire(&group,0,&selection));
   assert(!mos_group_release(&group,0,selection.epoch));
  }
  assert(mos_policy_observe_group(&policy,&view,observations,2,2)==(int)step);
  assert(table[0].observed==(step?0:4));
 }
 assert(scores[0]==8ULL<<32&&scores[1]==0);
}
static void epoch_and_alias_preflight_is_atomic(void)
{
 const struct mos_group_image image={.rows=1,.members=2,.stride=64,.variants=~0U};
 struct mos_residency table[2]={{.epoch=1},{.epoch=~0ULL}};
 struct mos_group group,alias;
 assert(!mos_group_bind(&group,&image,table,sizeof(table),0));
 assert(!mos_group_bind(&alias,&image,table,sizeof(table),0));
 struct mos_move_item items[]={{.group=&group,.key=0},{.group=&group,.key=1}};
 struct mos_move_op op={0};
 assert(mos_move_begin(&op,items,2)==-75&&!op.active&&!table[0].moving&&!table[1].moving);
 items[1]=(struct mos_move_item){.group=&alias,.key=0};
 assert(mos_move_begin(&op,items,2)==-16&&!op.active&&!table[0].moving);
 items[1]=(struct mos_move_item){.group=&group,.key=1};table[1].epoch=2;
 assert(!mos_move_begin(&op,items,2));
 table[1].moving=0; /* A malformed terminal batch cannot publish its first row. */
 assert(mos_move_finish(&op,0)==-116&&op.active&&table[0].epoch==1&&table[0].moving);
 table[1].moving=1;
 assert(mos_move_finish(&op,-5)==-5&&!op.active&&!table[0].moving&&!table[1].moving);
 assert(table[0].epoch==1&&table[1].epoch==2);
}
int main(void)
{
 epoch_and_alias_preflight_is_atomic();
 observe_each_route_once();
 const struct mos_group_image routed={.name="routed",.rows=2,.members=3,.stride=4096,.variants=~0U};
 const struct mos_group_image blocks={.name="blocks",.rows=1,.members=2,.stride=8192,.variants=~0U};
 struct mos_residency a[6]={0},b[2]={0};struct mos_group ga,gb;
 assert(!mos_group_bind(&ga,&routed,a,sizeof(a),0x10000));
 assert(!mos_group_bind(&gb,&blocks,b,sizeof(b),0x20000));
 a[1]=(struct mos_residency){.flags=MOS_MEMORY_GPU,.gpu_va=0x30000,.slot=4};
 b[1]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.ram_gpu_va=0x40000,.cpu=0x50000,.slot=-1};
 struct mos_selection s;
 assert(!mos_group_acquire(&ga,1,&s)&&s.variant==MOS_SELECT_GPU&&s.gpu==0x30000&&s.bytes==4096);
 assert(a[1].readers==1&&a[1].observed==1&&!b[1].readers);
 assert(mos_group_release(&ga,1,s.epoch+1)==-116&&a[1].readers==1);
 assert(!mos_group_release(&ga,1,s.epoch)&&!a[1].readers);
 assert(!mos_group_select(&gb,1,~0U,&s)&&s.variant==MOS_SELECT_PCIE&&s.gpu==0x40000&&s.bytes==8192);
 b[1].preferred=MOS_SELECT_CPU;
 assert(!mos_group_select(&gb,1,~0U,&s)&&s.variant==MOS_SELECT_CPU&&s.cpu==0x50000);
 b[1].moving=1;
 assert(mos_group_acquire(&gb,1,&s)==-11&&!b[1].readers);
 assert(!mos_group_select(&ga,0,~0U,&s)&&s.variant==MOS_SELECT_WAIT);
 /* Placement/source pins do not Select an execution variant: disk-only
  * inputs still exclude Move until the exact epoch is released. */
 a[0].flags=MOS_MEMORY_DISK;a[0].epoch=17;mos_mem_u64 epoch=99;
 assert(!mos_group_pin(&ga,0,&epoch)&&epoch==17&&a[0].readers==1&&!a[0].observed);
 assert(!mos_group_release(&ga,0,epoch)&&!a[0].readers);
 a[0].moving=1;epoch=99;assert(mos_group_pin(&ga,0,&epoch)==-11&&epoch==99&&!a[0].readers);
 a[0].moving=0;a[0].readers=~0U;
 assert(mos_group_pin(&ga,0,&epoch)==-28&&epoch==99&&a[0].readers==~0U);a[0].readers=0;
 assert(mos_group_pin(&ga,0,&a[0].epoch)==-22&&a[0].epoch==17&&!a[0].readers);
 a[0]=(struct mos_residency){0};
 a[0]=(struct mos_residency){0};

 assert(mos_group_select(&ga,ga.count,~0U,&s)==-22);
 assert(mos_group_bind(&ga,&routed,a,sizeof(a)-1,0)==-28);
 b[1].moving=0;
 struct mos_move_item items[2]={{.group=&ga,.key=1,.target=a[1]}, {.group=&gb,.key=1,.target=b[1]}};
 items[0].target.flags=MOS_MEMORY_RAM;items[0].target.gpu_va=0;items[0].target.ram_gpu_va=0x60000;
 items[1].target.flags=MOS_MEMORY_GPU;items[1].target.gpu_va=0x70000;
 struct mos_move_op op={0};
 assert(!mos_group_acquire(&ga,1,&s));
 assert(mos_move_begin(&op,items,2)==-16&&!op.active&&!b[1].moving);
 assert(!mos_group_release(&ga,1,s.epoch));
 assert(!mos_move_begin(&op,items,2)&&a[1].moving&&b[1].moving);
 assert(a[1].gpu_va==0x30000&&b[1].ram_gpu_va==0x40000);
 assert(mos_group_acquire(&ga,1,&s)==-11);
 assert(!mos_move_finish(&op,0)&&!a[1].moving&&!b[1].moving);
 assert(a[1].gpu_va==0&&a[1].ram_gpu_va==0x60000&&a[1].epoch==1);
 assert(b[1].gpu_va==0x70000&&b[1].epoch==1);
 assert(!mos_move_begin(&op,items,2));
 assert(mos_move_finish(&op,-5)==-5&&b[1].gpu_va==0x70000&&b[1].epoch==1);
 items[1]=items[0];
 assert(mos_move_begin(&op,items,2)==-16&&!a[1].moving&&!op.active);
 a[0]=(struct mos_residency){.flags=MOS_MEMORY_GPU,.gpu_va=0x80000,.slot=0,.last_used=1,.bytes=4096};
 a[1]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.last_used=9,.bytes=4096};
 a[4]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.last_used=100,.bytes=4096};
 const mos_mem_u32 keys[]={1,4},slot_keys[]={1},slot_rows[]={0};
 struct mos_policy_view view={.group=&ga,.slot_keys=slot_keys,.slot_rows=slot_rows,
  .slot_count=1,.candidate_count=2,.context=keys,.candidate=candidate,
  .score_context=&ga,.score=mos_policy_recency_score};
 struct mos_policy_row rows[2];struct mos_policy_move move;
 struct mos_policy_table lru={.hooks=mos_policy_find(MOS_POLICY_LRU),.score=mos_policy_recency_score};
 assert(lru.hooks->plan(&lru,&view,8192,rows,2,&move)==1&&move.key==1&&move.slot==0);
 assert(lru.hooks->plan(&lru,&view,4096,rows,2,&move)==0);
 a[1].readers=1;assert(lru.hooks->plan(&lru,&view,8192,rows,2,&move)==0);
 a[1].readers=0;
 mos_mem_u64 scores[6]={0};
 const struct mos_frequency_config config={.numerator=7,.denominator=10,.interval=4,.move_limit=96,.min_gain=3ULL<<31};
 struct mos_frequency_state frequency={&config,scores,6};
 const struct mos_policy_observation initial[]={{.key=0,.count=9},{.key=1,.count=1}};
 struct mos_policy_table freq={.hooks=mos_policy_find(MOS_POLICY_FREQUENCY),.state=&frequency,.tier_interval=4};
 /* the mechanism counts Steps in the table; the policy reads it */
 freq.windows=1;
 assert(!freq.hooks->observe(&freq,&view,initial,2));
 view.score=mos_policy_frequency_score;view.score_context=&frequency;view.min_gain=config.min_gain;
 assert(freq.hooks->plan(&freq,&view,8192,rows,2,&move)==0); // frequent GPU member survives a newer single access
 const struct mos_policy_observation incoming={.key=1,.count=50};
 /* every call decays the whole table, then adds this Step's counts */
 freq.windows=2;assert(!freq.hooks->observe(&freq,&view,&incoming,1));
 assert(scores[0]==((9ULL<<32)/10)*7+((9ULL<<32)%10)*7/10&&scores[1]>=50ULL<<32);
 freq.windows=4;assert(freq.hooks->observe(&freq,&view,&incoming,1)==1); /* interval 4 is due */
 assert(freq.hooks->plan(&freq,&view,8192,rows,2,&move)==1&&move.key==1);
 mos_mem_u64 other_scores[2]={0};struct mos_frequency_state other={&config,other_scores,2};
 struct mos_policy_table ofreq={.hooks=mos_policy_find(MOS_POLICY_FREQUENCY),.state=&other,.tier_interval=4};
 assert(ofreq.hooks->observe(&ofreq,&view,&incoming,1)==1&&other_scores[0]==0&&other_scores[1]==50ULL<<32); /* windows 0: (0%4)==0 is due */
 assert(scores[0]!=0); // another Instance does not decay or modify this state
 const struct mos_policy_hooks *fp=mos_policy_find(MOS_POLICY_FREQUENCY),*lp=mos_policy_find(MOS_POLICY_LRU),*sp=mos_policy_find(MOS_POLICY_STATIC);
 assert(fp&&fp->observe==mos_policy_frequency_observe&&fp->plan==mos_policy_score_plan);
 assert(lp&&!lp->observe&&lp->plan==mos_policy_score_plan);
 assert(sp&&!sp->observe&&!sp->plan&&!mos_policy_find(99));
 view.score=mos_policy_recency_score;view.score_context=&ga;view.min_gain=0;
 assert(lp->plan(&lru,&view,8192,rows,2,&move)==1&&move.key==1);
 /* Strata's adaptive tier is a policy, not a mechanism: it observes the
  * routed counts, ranks one plan at its own interval, and hands the mechanism
  * one move at a time. The table's knobs change its behaviour with no kind. */
 {
  mos_mem_u64 usage[6]={0};mos_mem_u32 cand[6],cand_idx[6],vict[6],order[6];
  struct mos_strata_pair pairs[6],chosen[6];
  const struct mos_strata_policy_config cfg={.interval=2,.interval_slots=1,.swaps=96,
   .decay_numerator=7,.decay_denominator=10,.floor=1ULL<<32,.floor_slots=1ULL<<32,.min_gain=0};
  /* candidates are keys; layer = key/members, so keys 1 and 4 are layers 0 and 1 */
  a[0]=(struct mos_residency){.flags=MOS_MEMORY_GPU,.gpu_va=0x80000,.slot=0,.bytes=4096};
  a[1]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.bytes=4096};
  a[4]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.bytes=4096};
  struct mos_strata_policy_state st={.config=&cfg,.scores=usage,.score_count=6,
   .candidates=cand,.candidate_indices=cand_idx,.victims=vict,.order=order,
   .candidate_capacity=6,.victim_capacity=6,
   .pairs=pairs,.chosen=chosen,.pair_capacity=6};
  struct mos_policy_table strata={.hooks=mos_policy_find(MOS_POLICY_STRATA),.state=&st,
   .min_gain=0,.tier_interval=2};
  const mos_mem_u32 cand_keys[]={1,4};  /* entry 0 = key 1, entry 1 = key 4 */
  struct mos_policy_view sv={.group=&ga,.slot_keys=slot_keys,.slot_rows=slot_rows,.slot_count=1,
   .candidate_count=2,.context=(void *)cand_keys,.candidate=candidate};
  const struct mos_policy_observation obs[]={{.key=1,.count=4}};
  strata.windows=1;assert(!strata.hooks->observe(&strata,&sv,obs,1));   /* interval 2: not due */
  assert(usage[1]==4ULL<<32);
  strata.windows=2;assert(strata.hooks->observe(&strata,&sv,obs,1)==1); /* due: one pair queued */
  /* the move names the mechanism's entry index, not the key */
  assert(strata.hooks->plan(&strata,&sv,~0ULL,rows,2,&move)==1&&move.candidate==0&&move.key==1&&move.slot==0);
  assert(strata.hooks->plan(&strata,&sv,~0ULL,rows,2,&move)==0);        /* the plan is consumed */
  /* usage decays by the config's ratio after the plan */
  assert(usage[0]==0);
  /* a swap budget of 0 falls back to the policy's own; one move at a time */
  struct mos_policy_table capped={.hooks=mos_policy_find(MOS_POLICY_STRATA),.state=&st,.swap_budget=1,.tier_interval=1};
  capped.windows=1;assert(capped.hooks->observe(&capped,&sv,obs,1)==1&&st.pair_count==1);
  /* and the queue is what plan() reports, so a moved residency can be skipped
     by the mechanism without the policy knowing */
  assert(strata.hooks->plan(&capped,&sv,~0ULL,rows,2,&move)==1&&move.key==1&&move.candidate==0);
  /* Rank order differs from the mechanism's entry walk: keys and backing
   * entry indices must move together when candidates are sorted. */
  a[2]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.bytes=4096};
  const mos_mem_u32 shuffled[]={4,1,2};
  const mos_mem_u32 two_slots[]={1,0},two_layers[]={0,0};
  sv.context=(void *)shuffled;sv.candidate_count=3;
  sv.slot_keys=two_slots;sv.slot_rows=two_layers;sv.slot_count=2;
  memset(usage,0,sizeof(usage));
  usage[4]=8ULL<<32;usage[1]=3ULL<<32;usage[2]=6ULL<<32;
  strata.tier_interval=1;strata.windows=1;
  assert(strata.hooks->observe(&strata,&sv,0,0)==1&&st.pair_count==2);
  assert(strata.hooks->plan(&strata,&sv,~0ULL,rows,2,&move)==1);
  assert(move.key==2&&move.candidate==2&&shuffled[move.candidate]==move.key);
  assert(strata.hooks->plan(&strata,&sv,~0ULL,rows,2,&move)==1);
  assert(move.key==1&&move.candidate==1&&shuffled[move.candidate]==move.key);
  assert(strata.hooks->plan(&strata,&sv,~0ULL,rows,2,&move)==0);
 }
 /* `route` and `batch`: the hooks are Rust now (serve/core/src/policy.rs), so
 * the C test checks the STRUCTURE -- every table the mechanism can select
 * carries both, and an unknown kind carries none -- and the BEHAVIOUR is
 * checked where it lives, by the Rust unit tests (`cargo test -p
 * modelos-core policy`). Calling through the pointers here would need the Rust
 * staticlib linked into a C program, which is not how either side builds. */
 {
  struct mos_policy_costs costs={.latency_ns={0,500,0,900}};
  struct mos_policy_request request={.work=4};
  (void)costs;(void)request;
  for(mos_mem_u32 kind=0;kind<=MOS_POLICY_STRATA;kind++) {
   const struct mos_policy_hooks *table=mos_policy_find(kind);
   assert(table&&table->route&&table->batch);
  }
  assert(!mos_policy_find(MOS_POLICY_STRATA+1)||!mos_policy_find(MOS_POLICY_STRATA+1)->route);
 }
return 0;
}
