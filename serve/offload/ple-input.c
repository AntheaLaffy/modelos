/* SPDX-License-Identifier: MIT */
/* Canonical Image TU provides role_va and string primitives. */
#include "ple-input.h"
#include "mailbox.h"
#include "../core/strata-ple.h"
static int ple_input_fail(struct mos_ple_input *p,int rc)
{
#ifdef pr_err
 pr_err("ROLE_PLE_INPUT_ERROR state=%d status=%d\n",(int)p->state,rc);
#endif
 p->result=rc;p->state=rc==-117?MOS_PLE_QUARANTINED:MOS_PLE_FAILED;return rc;
}
static int ple_input_hash(void *opaque,mos_u32 first)
{
 struct mos_ple_input *p=opaque;
 if(first)return -22;
 int rc;
 if(p->per_row) {
  for(mos_u32 r=0;r<p->count;r++) {
   int h[2]={p->history[2*r],p->history[2*r+1]};
   rc=mos_strata_ple_rows(p->tokens+r,h,1,p->rows+16*r);if(rc)return rc;
   p->row_next[r][0]=h[0];p->row_next[r][1]=h[1];
  }
 } else {rc=mos_strata_ple_rows(p->tokens,p->next,p->count,p->rows);if(rc)return rc;}
 for(unsigned i=0;i<p->count*16;i++)if(p->rows[i]>=p->table_rows)return -22;
 return 0;
}
static int ple_input_decode(void *opaque,mos_u32 first)
{
 struct mos_ple_input *p=opaque;if(first)return -22;
 for(mos_u32 n=0;n<p->count*16;n++)
  mos_strata_ple_decode_iq4(p->buffer+(mos_u64)n*MOS_PLE_ROW_STRIDE+p->shifts[n],p->output+n*160);
 return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_start(struct mos_ple_input *p,const struct mos_source_object *table,
 const int *tokens,mos_u32 count,int history[2],const unsigned char *buffer,mos_u64 buffer_physical,float *output,mos_u64 bytes)
{
 if(!p||!table||!tokens||!history||!output||!count||count>8||!buffer||!buffer_physical||
    (unsigned long)output%4||bytes<(mos_u64)count*10240||
    (mos_u64)count*10240>~(unsigned long)0-(unsigned long)output||
    table->kind!=1||table->dtype!=20||table->shape[0]!=160||!table->shape[1]||
    table->shape[2]||table->shape[3]||table->shape[1]>~(mos_u64)0/90||
    table->bytes!=table->shape[1]*90||table->logical>~(mos_u64)0-table->bytes)return -22;
 if(p->state!=MOS_PLE_EMPTY)return -16;
 *p=(struct mos_ple_input){.history=history,.count=count,.buffer=buffer,.buffer_physical=buffer_physical,.logical=table->logical,
  .table_rows=table->shape[1],.output=output,.state=MOS_PLE_HASH_POST};
 memcpy(p->tokens,tokens,count*sizeof(int));memcpy(p->next,history,2*sizeof(int));return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_start_rows(struct mos_ple_input *p,const struct mos_source_object *table,
 const int *tokens,mos_u32 count,int *row_history,const unsigned char *buffer,mos_u64 buffer_physical,float *output,mos_u64 bytes)
{
 int rc=mos_ple_input_start(p,table,tokens,count,row_history,buffer,buffer_physical,output,bytes);
 if(!rc)p->per_row=true;
 return rc;
}
__attribute__((used,retain,visibility("default")))
int mos_ple_input_poll(struct mos_ple_input *p)
{
 if(!p)return -22;
 int rc;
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
  p->state=MOS_PLE_ROWS_POST;return 0;
 case MOS_PLE_ROWS_POST: {
  mos_u64 offsets[MOS_PLE_ROWS];
  for(mos_u32 n=0;n<p->count*16;n++)offsets[n]=MOS_OFFLOAD_SOURCE(MOS_OFFLOAD_SOURCE_PACK)+p->logical+(mos_u64)p->rows[n]*90;
  rc=mos_offload_rows_post(offsets,p->count*16,90,p->buffer_physical,MOS_PLE_ROW_STRIDE,p->shifts);
  if(rc==-16)return 0;
  if(rc)return ple_input_fail(p,rc);
  p->state=MOS_PLE_ROWS_POLL;return 0;
 }
 case MOS_PLE_ROWS_POLL:
  rc=mos_offload_rows_poll();if(!rc)return 0;
  if(rc==-5)return ple_input_fail(p,-5);
  if(rc!=1)return ple_input_fail(p,-117);
  p->state=MOS_PLE_DECODE_POST;return 0;
 case MOS_PLE_DECODE_POST:
  p->ticket=0;rc=mos_offload_coordinator_post(ple_input_decode,p,&p->ticket);
  if(rc==-16&&!p->ticket)return 0;
  if(rc){if(p->ticket)rc=-117;return ple_input_fail(p,rc);}
  if(!p->ticket)return ple_input_fail(p,-117);
  p->state=MOS_PLE_DECODE_POLL;return 0;
 case MOS_PLE_DECODE_POLL:
  rc=mos_offload_coordinator_poll(p->ticket);if(!rc)return 0;
  if(rc!=1&&rc!=-5)return ple_input_fail(p,-117);
  p->ticket=0;if(rc==-5)return ple_input_fail(p,-5);
  if(p->per_row)memcpy(p->history,p->row_next,(mos_u64)p->count*2*sizeof(int));else memcpy(p->history,p->next,2*sizeof(int));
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
 if(p->ticket||(p->state!=MOS_PLE_READY&&p->state!=MOS_PLE_FAILED))return -16;
 *p=(struct mos_ple_input){0};return 0;
}
