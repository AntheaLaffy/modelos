/* SPDX-License-Identifier: MIT */
#include "policy.h"
#ifndef MOS_POLICY_PAIR_MAX
#define MOS_POLICY_PAIR_MAX 4096U
#endif
static mos_mem_u64 min_u64(mos_mem_u64 a,mos_mem_u64 b) {return a<b?a:b;}
/* Heap sort over a comparator, in place: the memory layer links without the
 * platform sort, and a plan ranks a few hundred items on the owner core. */
static void policy_swap(mos_mem_u32 *items,mos_mem_u32 *indices,mos_mem_u64 a,mos_mem_u64 b)
{
 mos_mem_u32 swap=items[a];items[a]=items[b];items[b]=swap;
 if(indices){swap=indices[a];indices[a]=indices[b];indices[b]=swap;}
}
static void policy_sift(mos_mem_u32 *items,mos_mem_u32 *indices,mos_mem_u64 root,mos_mem_u64 count,
 int (*compare)(mos_mem_u32,mos_mem_u32,const void *),const void *context)
{
 for(;;){
  mos_mem_u64 child=2*root+1;
  if(child>=count)return;
  if(child+1<count&&compare(items[child],items[child+1],context)<0)child++;
  if(compare(items[root],items[child],context)>=0)return;
  policy_swap(items,indices,root,child);root=child;
 }
}
static void policy_sort(mos_mem_u32 *items,mos_mem_u32 *indices,mos_mem_u64 count,
 int (*compare)(mos_mem_u32,mos_mem_u32,const void *),const void *context)
{
 if(!items||count<2)return;
 for(mos_mem_u64 start=count/2;start>0;start--)policy_sift(items,indices,start-1,count,compare,context);
 for(mos_mem_u64 end=count;end>1;end--) {
  policy_swap(items,indices,0,end-1);
  policy_sift(items,indices,0,end-1,compare,context);
 }
}
/* The score-based mechanism shared by the frequency and LRU policies: for each
 * row pick its least valuable slot, then take the candidate whose gain over
 * that slot is largest. */
__attribute__((used,retain,visibility("default")))
int mos_policy_score_plan(struct mos_policy_table *t,const struct mos_policy_view *v,mos_mem_u64 budget,
 struct mos_policy_row *rows,mos_mem_u64 capacity,struct mos_policy_move *out)
{
 if(!t||!v||!v->group||!v->group->image||!v->candidate||!v->score||!rows||!out)return -22;
 const struct mos_group *g=v->group;
 if(capacity<g->image->rows)return -28;
 for(mos_mem_u64 row=0;row<g->image->rows;row++)rows[row]=(struct mos_policy_row){~(mos_mem_u64)0,v->slot_count};
 for(mos_mem_u32 slot=0;slot<v->slot_count;slot++) {
  mos_mem_u32 row=v->slot_rows[slot],old=v->slot_keys[slot];
  if(row>=g->image->rows||(old&&(mos_mem_u64)old-1>=g->count))return -22;
  mos_mem_u64 age=old?v->score(v->score_context,old-1):0;
  if(rows[row].slot==v->slot_count||age<rows[row].age)rows[row]=(struct mos_policy_row){age,slot};
 }
 mos_mem_u64 gain=0;int found=0;
 for(mos_mem_u32 n=0;n<v->candidate_count;n++) {
  mos_mem_u64 key;int rc=v->candidate(v->context,n,&key);if(rc<0)return rc;if(!rc)continue;
  if(key>=g->count)return -22;
  const struct mos_residency *r=g->table+key;
  if((r->flags&MOS_MEMORY_GPU)||r->readers||r->moving)continue;
  mos_mem_u64 bytes=r->bytes?r->bytes:g->image->stride;
  const struct mos_policy_row *row=rows+key/g->image->members;
  /* A replacement downloads its victim and uploads this member. */
  mos_mem_u64 copies=row->slot<v->slot_count&&v->slot_keys[row->slot]?2:1;
  if(bytes>budget/copies)continue;
  mos_mem_u64 score=v->score(v->score_context,key);
  if(row->slot<v->slot_count&&score>row->age&&score-row->age>v->min_gain&&score-row->age>gain) {
   gain=score-row->age;*out=(struct mos_policy_move){key,n,row->slot};found=1;
  }
 }
 return found;
}

mos_mem_u64 mos_policy_recency_score(const void *context,mos_mem_u64 key)
{const struct mos_group *g=context;return g->table[key].last_used;}
mos_mem_u64 mos_policy_frequency_score(const void *context,mos_mem_u64 key)
{const struct mos_frequency_state *s=context;return s->scores[key];}
__attribute__((used,retain,visibility("default")))
int mos_policy_frequency_observe(struct mos_policy_table *t,const struct mos_policy_view *view,
 const struct mos_policy_observation *observations,mos_mem_u64 count)
{
 struct mos_frequency_state *s=t?t->state:0;
 if(!s||!s->config||!s->scores||(!observations&&count))return -22;
 const struct mos_frequency_config *c=s->config;
 if(!c->denominator||c->numerator>c->denominator)return -22;
 for(mos_mem_u64 n=0;n<count;n++)if(observations[n].key>=s->count)return -22;
 (void)view;
 for(mos_mem_u64 key=0;key<s->count;key++) {
  mos_mem_u64 score=s->scores[key],q=score/c->denominator,r=score%c->denominator;
  s->scores[key]=q*c->numerator+r*c->numerator/c->denominator;
 }
 for(mos_mem_u64 n=0;n<count;n++) {
  mos_mem_u64 *score=s->scores+observations[n].key,hits=observations[n].count;
  *score=hits>((~(mos_mem_u64)0-*score)>>32)?~(mos_mem_u64)0:*score+(hits<<32);
 }
 return t->windows%(t->tier_interval?t->tier_interval:c->interval)?0:1;
}

/* Strata's adaptive tier. Ranking order is by layer, then score: the best
 * candidate of a layer pairs with that layer's least used resident slot, so a
 * plan never crosses layers. */
struct strata_rank {const struct mos_strata_policy_state *s;const struct mos_policy_view *v;};
/* The arrays hold keys (candidates) and slot indices (victims): the
 * comparators read the values, not positions, because they are sorted. */
static mos_mem_u32 strata_layer(const struct strata_rank *r,mos_mem_u64 key)
{return (mos_mem_u32)(key/r->v->group->image->members);}
static int strata_candidate_order(mos_mem_u32 x,mos_mem_u32 y,const void *context)
{
 const struct strata_rank *r=context;const struct mos_strata_policy_state *s=r->s;
 mos_mem_u32 lx=strata_layer(r,x),ly=strata_layer(r,y);
 if(lx!=ly)return lx<ly?-1:1;
 mos_mem_u64 a=s->scores[x],b=s->scores[y];
 return a>b?-1:a<b?1:(x>y)-(x<y);
}
static int strata_victim_order(mos_mem_u32 x,mos_mem_u32 y,const void *context)
{
 const struct strata_rank *r=context;const struct mos_strata_policy_state *s=r->s;
 const struct mos_policy_view *v=r->v;
 mos_mem_u32 lx=v->slot_rows[x],ly=v->slot_rows[y];
 if(lx!=ly)return lx<ly?-1:1;
 mos_mem_u64 a=v->slot_keys[x]?s->scores[v->slot_keys[x]-1]:0;
 mos_mem_u64 b=v->slot_keys[y]?s->scores[v->slot_keys[y]-1]:0;
 return a<b?-1:a>b?1:(x>y)-(x<y);
}
static int strata_pair_order(mos_mem_u32 x,mos_mem_u32 y,const void *context)
{
 const struct mos_strata_policy_state *s=context;
 mos_mem_u64 a=s->pairs[x].gain,b=s->pairs[y].gain;
 return a>b?-1:a<b?1:(x>y)-(x<y);
}
__attribute__((used,retain,visibility("default")))
int mos_policy_strata_observe(struct mos_policy_table *t,const struct mos_policy_view *v,
 const struct mos_policy_observation *observations,mos_mem_u64 count)
{
 if(!t||!v||!v->group||!v->group->image)return -22;
 struct mos_strata_policy_state *s=t->state;
 if(!s||!s->config||!s->scores)return -22;
 const struct mos_strata_policy_config *c=s->config;
 for(mos_mem_u64 n=0;n<count;n++) {
  mos_mem_u64 key=observations[n].key;if(key>=s->score_count)return -22;
  mos_mem_u64 add=observations[n].count<<32;
  s->scores[key]=add>~(mos_mem_u64)0-s->scores[key]?~(mos_mem_u64)0:s->scores[key]+add;
 }
 s->slot_windows=t->slot_windows;
 mos_mem_u32 interval=s->slot_windows?(t->tier_interval_slots?t->tier_interval_slots:c->interval_slots)
  :(t->tier_interval?t->tier_interval:c->interval);
 if(!interval||t->windows%interval)return 0;
 mos_mem_u64 floor=s->slot_windows?(t->tier_floor?t->tier_floor:c->floor_slots)
  :(t->tier_floor?t->tier_floor:c->floor);
 /* Candidates: the layer's non-resident Experts above the floor, best first. */
 mos_mem_u64 candidates=0;
 for(mos_mem_u32 n=0;n<v->candidate_count&&candidates<s->candidate_capacity;n++) {
  mos_mem_u64 key;int rc=v->candidate(v->context,n,&key);if(rc<0)return rc;if(!rc)continue;
  if(key>=s->score_count)return -22;
  const struct mos_residency *r=v->group->table+key;
  if((r->flags&MOS_MEMORY_GPU)||r->readers||r->moving||s->scores[key]<floor)continue;
  s->candidate_indices[candidates]=n;
  s->candidates[candidates++]=key;
 }
 mos_mem_u64 victims=0;
 for(mos_mem_u32 slot=0;slot<v->slot_count&&victims<s->victim_capacity;slot++)s->victims[victims++]=slot;
 struct strata_rank rank={s,v};
 /* A key and its physical entry remain one candidate through ranking. */
 policy_sort(s->candidates,s->candidate_indices,candidates,strata_candidate_order,&rank);
 policy_sort(s->victims,0,victims,strata_victim_order,&rank);
 mos_mem_u64 min_gain=t->min_gain?t->min_gain:c->min_gain,keep=0;
 for(mos_mem_u64 ci=0,vi=0;ci<candidates;) {
  mos_mem_u32 layer=strata_layer(&rank,s->candidates[ci]);
  while(vi<victims&&v->slot_rows[s->victims[vi]]<layer)vi++;
  for(;ci<candidates&&strata_layer(&rank,s->candidates[ci])==layer;ci++,vi++) {
   if(vi>=victims||v->slot_rows[s->victims[vi]]!=layer)break;
   mos_mem_u64 in=s->scores[s->candidates[ci]],out=s->victims[vi]<v->slot_count&&v->slot_keys[s->victims[vi]]
    ?s->scores[v->slot_keys[s->victims[vi]]-1]:0;
   if(in<out+min_gain)break;
   if(keep<s->pair_capacity)s->pairs[keep++]=(struct mos_strata_pair){in-out,s->candidate_indices[ci],s->victims[vi],s->candidates[ci]};
  }
  while(ci<candidates&&strata_layer(&rank,s->candidates[ci])==layer)ci++;
 }
 /* Keep the largest gains, in gain order. */
 for(mos_mem_u64 n=0;n<keep;n++)s->order[n]=(mos_mem_u32)n;
 policy_sort(s->order,0,keep,strata_pair_order,s);
 mos_mem_u64 budget=t->swap_budget?t->swap_budget:c->swaps,total=min_u64(keep,budget);
 for(mos_mem_u64 n=0;n<total;n++)s->chosen[n]=s->pairs[s->order[n]];
 for(mos_mem_u64 n=0;n<total;n++)s->pairs[n]=s->chosen[n];
 s->pair_count=total;s->pair_cursor=0;
 mos_mem_u64 den=c->decay_denominator?c->decay_denominator:1,num=c->decay_numerator;
 for(mos_mem_u64 key=0;key<s->score_count;key++) {
  mos_mem_u64 score=s->scores[key];s->scores[key]=(score/den)*num+(score%den)*num/den;
 }
 return total?1:0;
}
__attribute__((used,retain,visibility("default")))
int mos_policy_strata_plan(struct mos_policy_table *t,const struct mos_policy_view *v,mos_mem_u64 budget,
 struct mos_policy_row *rows,mos_mem_u64 capacity,struct mos_policy_move *out)
{
 if(!t||!v||!out)return -22;
 (void)budget;(void)rows;(void)capacity;
 struct mos_strata_policy_state *s=t->state;if(!s)return -22;
 /* The mechanism re-checks the pair against the live residency and skips it
    when it moved since the plan; the policy reports the planned pair. */
 while(s->pair_cursor<s->pair_count) {
  const struct mos_strata_pair *p=s->pairs+s->pair_cursor++;
  if(p->key>=s->score_count)return -22;
  *out=(struct mos_policy_move){p->key,p->candidate,p->slot};
  return 1;
 }
 return 0;
}

/* `route`: choose where one member runs, from measured costs.
 *
 * `docs/design.md` line 63 lists `route` with the other hooks that "run between
 * Steps and write tables the mechanisms read ... on no token path". Its table is
 * the group's `preferred` field: the mechanism calls it once per member before
 * Select, writes the answer there, and Select honours it -- which is why Select
 * itself may never call a policy (placement.c:28).
 *
 * The rule is the cheapest tier whose measured cost is a latency, never a
 * guessed speed: `costs->latency_ns[tier]` zero means unknown (placement.h
 * says so of the tier struct too), so an unmeasured tier is not free. A tie
 * keeps the GPU, because the member is already there and a move costs a copy.
 */
int mos_policy_route_cheapest(void *state,const struct mos_policy_costs *costs,
 enum mos_select_variant *variant)
{
 /* `latency_ns` has one slot per `mos_select_variant`, indexed by the variant
  * itself, so a reader of the costs struct never has to learn a second order.
  * WAIT is not a tier a member can be routed to, so it is skipped. */
 (void)state;
 if(!costs||!variant)return -22;
 int best=-1;mos_mem_u64 best_ns=0;
 for(unsigned i=MOS_SELECT_GPU;i<=MOS_SELECT_CPU;i++) {
  mos_mem_u64 ns=costs->latency_ns[i];
  if(!ns)continue;
  if(best<0||ns<best_ns){best=(int)i;best_ns=ns;}
 }
 if(best<0)return 0;  /* nothing measured: leave the mechanism's own choice */
 *variant=(enum mos_select_variant)best;
 return 1;
}

/* `batch`: the rows and chunk a Step takes, from a per-request work estimate.
 *
 * design.md line 63: "`batch` returns a row and chunk plan". The mechanism
 * passes the request's own row (`mos_policy_request`) and the budget, and reads
 * back two numbers. The rule is the smallest number of chunks that keeps the
 * whole plan inside the budget, because a Step that does not fit is split
 * anyway and each split costs a fence; and it never returns zero rows, which a
 * caller could not tell from "no plan".
 */
int mos_policy_batch_work(void *state,const struct mos_policy_request *request,
 mos_mem_u64 budget,mos_mem_u32 *rows,mos_mem_u64 chunk_capacity,mos_mem_u64 *chunk)
{
 (void)state;
 if(!request||!rows||!chunk)return -22;
 /* The plan is the largest row count that fits BOTH the budget and the chunk
  * capacity the mechanism declares, and never fewer than one row: a Step that
  * does not fit is split anyway, and each split costs a fence. `request->work`
  * is what the Step costs, so a Step whose work exceeds the budget takes the
  * budget's worth and leaves the rest to the next Step. */
 mos_mem_u64 fit=budget;
 if(chunk_capacity&&fit>chunk_capacity)fit=chunk_capacity;
 if(!fit)fit=1;
 if(fit>request->work)fit=request->work?request->work:fit;
 if(!fit)fit=1;
 *rows=(mos_mem_u32)fit;
 *chunk=fit;
 return 1;
}

const struct mos_policy_hooks *mos_policy_find(mos_mem_u32 kind)
{
 /* route and batch are the same rule for every placement strategy: they read
  * the measured costs and the request, never the placement history. So every
  * table the mechanism can select carries them; an unknown kind still has no
  * hooks at all. */
 static const struct mos_policy_hooks frequency={.observe=mos_policy_frequency_observe,.plan=mos_policy_score_plan,.route=mos_policy_route_cheapest,.batch=mos_policy_batch_work};
 static const struct mos_policy_hooks lru={.plan=mos_policy_score_plan,.route=mos_policy_route_cheapest,.batch=mos_policy_batch_work};
 static const struct mos_policy_hooks fixed={.route=mos_policy_route_cheapest,.batch=mos_policy_batch_work};
 static const struct mos_policy_hooks strata={.observe=mos_policy_strata_observe,.plan=mos_policy_strata_plan,.route=mos_policy_route_cheapest,.batch=mos_policy_batch_work};
 switch(kind) {
 case MOS_POLICY_FREQUENCY:return &frequency;
 case MOS_POLICY_LRU:return &lru;
 case MOS_POLICY_STATIC:return &fixed;
 case MOS_POLICY_STRATA:return &strata;
 default:return 0;
 }
}
