/* SPDX-License-Identifier: MIT */
#include "policy.h"
__attribute__((used,retain,visibility("default")))
int mos_policy_recency_plan(void *context,const struct mos_policy_view *v,mos_mem_u64 budget,
 struct mos_policy_row *rows,mos_mem_u64 capacity,struct mos_policy_move *out)
{
 (void)context;
 if(!v||!v->group||!v->group->image||!v->candidate||!rows||!out)return -22;
 const struct mos_group *g=v->group;
 if(capacity<g->image->rows)return -28;
 for(mos_mem_u64 row=0;row<g->image->rows;row++)rows[row]=(struct mos_policy_row){~(mos_mem_u64)0,v->slot_count};
 for(mos_mem_u32 slot=0;slot<v->slot_count;slot++) {
  mos_mem_u32 row=v->slot_rows[slot],old=v->slot_keys[slot];
  if(row>=g->image->rows||(old&&(mos_mem_u64)old-1>=g->count))return -22;
  mos_mem_u64 age=old?g->table[old-1].last_used:0;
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
  if(row->slot<v->slot_count&&r->last_used>row->age&&r->last_used-row->age>gain) {
   gain=r->last_used-row->age;*out=(struct mos_policy_move){key,n,row->slot};found=1;
  }
 }
 return found;
}
