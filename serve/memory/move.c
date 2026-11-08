/* SPDX-License-Identifier: MIT */
#include "move.h"
#define MEMORY_API __attribute__((used,retain,visibility("default")))
MEMORY_API int mos_move_begin(struct mos_move_op *op,struct mos_move_item *items,mos_mem_u64 count)
{
 if(!op||(!items&&count))return -22;
 if(op->active)return -16;
 mos_mem_u64 n=0;int rc=0;
 for(;n<count;n++) {
  struct mos_move_item *item=items+n;
  if(!item->group||item->key>=item->group->count){rc=-22;break;}
  struct mos_residency *r=item->group->table+item->key;
  if(r->readers||r->moving){rc=-16;break;}
  r->moving=1;
 }
 if(rc){while(n){struct mos_move_item *item=items+--n;item->group->table[item->key].moving=0;}return rc;}
 *op=(struct mos_move_op){items,count,1,0};return 0;
}
MEMORY_API int mos_move_finish(struct mos_move_op *op,int result)
{
 if(!op||!op->active||result>0)return -22;
 for(mos_mem_u64 n=0;n<op->count;n++) {
  const struct mos_move_item *item=op->items+n;
  struct mos_residency *r=item->group->table+item->key;
  if(!result) {
   struct mos_residency target=item->target;
   target.last_used=r->last_used;target.epoch=r->epoch+1;
   target.preferred=r->preferred;target.readers=0;target.moving=0;
   *r=target;
  }else r->moving=0;
 }
 /* Owner publishes once for the complete set. GPU readers start only after
  * this release and the graph dependency on the Move's device completion. */
 __atomic_thread_fence(__ATOMIC_RELEASE);
 op->active=0;op->result=result;return result;
}
#undef MEMORY_API
