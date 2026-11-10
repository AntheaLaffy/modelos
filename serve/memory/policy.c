/* SPDX-License-Identifier: MIT */
#include "policy.h"
__attribute__((used,retain,visibility("default")))
int mos_policy_score_plan(void *context,const struct mos_policy_view *v,mos_mem_u64 budget,
 struct mos_policy_row *rows,mos_mem_u64 capacity,struct mos_policy_move *out)
{
 (void)context;
 if(!v||!v->group||!v->group->image||!v->candidate||!v->score||!rows||!out)return -22;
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
int mos_policy_frequency_observe(void *context,const struct mos_policy_observation *observations,mos_mem_u64 count)
{
 struct mos_frequency_state *s=context;
 if(!s||!s->config||!s->scores||(!observations&&count))return -22;
 const struct mos_frequency_config *c=s->config;
 if(!c->denominator||c->numerator>c->denominator)return -22;
 for(mos_mem_u64 n=0;n<count;n++)if(observations[n].key>=s->count)return -22;
 for(mos_mem_u64 key=0;key<s->count;key++) {
  mos_mem_u64 score=s->scores[key],q=score/c->denominator,r=score%c->denominator;
  s->scores[key]=q*c->numerator+r*c->numerator/c->denominator;
 }
 for(mos_mem_u64 n=0;n<count;n++) {
  mos_mem_u64 *score=s->scores+observations[n].key,hits=observations[n].count;
  *score=hits>((~(mos_mem_u64)0-*score)>>32)?~(mos_mem_u64)0:*score+(hits<<32);
 }
 return 0;
}

const struct mos_policy_hooks *mos_policy_find(mos_mem_u32 kind)
{
 static const struct mos_policy_hooks frequency={.observe=mos_policy_frequency_observe,.plan=mos_policy_score_plan};
 static const struct mos_policy_hooks lru={.plan=mos_policy_score_plan};
 static const struct mos_policy_hooks fixed={0};
 switch(kind) {
 case MOS_POLICY_FREQUENCY:return &frequency;
 case MOS_POLICY_LRU:return &lru;
 case MOS_POLICY_STATIC:return &fixed;
 case MOS_POLICY_STRATA:return &fixed; /* The Model runs Strata's adaptive tier itself. */
 default:return 0;
 }
}
