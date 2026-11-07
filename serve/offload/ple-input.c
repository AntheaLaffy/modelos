/* SPDX-License-Identifier: MIT */
/* Canonical Image TU provides role_va and string primitives. */
#include "ple-input.h"
#include "mailbox.h"
#include "../core/strata-ple.h"
static int ple_input_fail(struct mos_ple_input *p,int rc)
{
 p->result=rc;p->state=rc==-117?MOS_PLE_QUARANTINED:MOS_PLE_FAILED;return rc;
}
static int ple_input_hash(void *opaque,mos_u32 first)
{
 struct mos_ple_input *p=opaque;
 if(first)return -22;
 int rc=mos_strata_ple_rows(p->tokens,p->next,p->count,p->rows);if(rc)return rc;
 for(unsigned i=0;i<p->count*16;i++)if(p->rows[i]>=p->table_rows)return -22;
 return 0;
}
static int ple_input_decode(void *opaque,mos_u32 first)
{
 struct mos_ple_input *p=opaque;if(first)return -22;
 mos_strata_ple_decode_iq4(p->raw,p->output+p->row*160);return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_start(struct mos_ple_input *p,const struct mos_source_object *table,
 const int *tokens,mos_u32 count,int history[2],mos_u32 slot,float *output,mos_u64 bytes)
{
 if(!p||!table||!tokens||!history||!output||!count||count>8||slot>=MOS_OFFLOAD_IMAGE_SLOTS||
    (unsigned long)output%4||bytes<(mos_u64)count*10240||
    (mos_u64)count*10240>~(unsigned long)0-(unsigned long)output||
    table->kind!=1||table->dtype!=20||table->shape[0]!=160||!table->shape[1]||
    table->shape[2]||table->shape[3]||table->shape[1]>~(mos_u64)0/90||
    table->bytes!=table->shape[1]*90||table->logical>~(mos_u64)0-table->bytes)return -22;
 if(p->state!=MOS_PLE_EMPTY)return -16;
 *p=(struct mos_ple_input){.history=history,.count=count,.slot=slot,.logical=table->logical,
  .table_rows=table->shape[1],.output=output,.state=MOS_PLE_HASH_POST};
 memcpy(p->tokens,tokens,count*sizeof(int));memcpy(p->next,history,2*sizeof(int));return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_poll(struct mos_ple_input *p)
{
 if(!p)return -22;
 int rc;mos_u64 address,bytes;
 switch(p->state){
 case MOS_PLE_HASH_POST:
  p->ticket=0;rc=mos_offload_coordinator_post(ple_input_hash,p,&p->ticket);
  if(rc==-16&&!p->ticket)return 0;
  if(rc){if(p->ticket)rc=-117;return ple_input_fail(p,rc);}
  if(!p->ticket)return ple_input_fail(p,-117);
  p->state=MOS_PLE_HASH_POLL;return 0;
 case MOS_PLE_HASH_POLL:
  rc=mos_offload_coordinator_poll(p->ticket);if(!rc)return 0;
  if(rc!=1&&rc!=-5)return ple_input_fail(p,-117);
  p->ticket=0;if(rc==-5)return ple_input_fail(p,-5);
  p->state=MOS_PLE_RESERVE;return 0;
 case MOS_PLE_RESERVE:
  rc=mos_offload_image_reserve_typed(p->slot,p->logical+(mos_u64)p->rows[p->row]*90,0,90,0);
  if(rc==-16)return 0;
  if(rc)return ple_input_fail(p,rc);
  p->scratch=1;rc=mos_offload_image_target(p->slot,&address,&bytes);
  if(rc||bytes!=90)return ple_input_fail(p,-117);
  p->raw=role_va(address);p->state=MOS_PLE_POST;return 0;
 case MOS_PLE_POST:
  rc=mos_offload_image_post_cpu(p->slot,ple_input_decode,p);if(rc==-16)return 0;
  if(rc)return ple_input_fail(p,-117);
  p->state=MOS_PLE_POLL;return 0;
 case MOS_PLE_POLL:
  rc=mos_offload_image_poll();if(!rc)return 0;
  if(rc==-5){p->scratch=0;return ple_input_fail(p,rc);}
  if(rc!=1)return ple_input_fail(p,-117);
  p->state=MOS_PLE_RELEASE;return 0;
 case MOS_PLE_RELEASE:
  rc=mos_offload_image_release(p->slot);if(rc==-16)return 0;
  if(rc)return ple_input_fail(p,-117);
  p->scratch=0;p->row++;
  if(p->row!=p->count*16){p->state=MOS_PLE_RESERVE;return 0;}
  memcpy(p->history,p->next,2*sizeof(int));
  __atomic_thread_fence(__ATOMIC_RELEASE);p->state=MOS_PLE_READY;return 1;
 case MOS_PLE_READY:return 1;
 case MOS_PLE_FAILED:case MOS_PLE_QUARANTINED:return p->result;
 default:return -16;
 }
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_retire(struct mos_ple_input *p)
{
 if(!p)return -22;
 if(p->scratch||p->ticket||(p->state!=MOS_PLE_READY&&p->state!=MOS_PLE_FAILED))return -16;
 *p=(struct mos_ple_input){0};return 0;
}
