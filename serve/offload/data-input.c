/* SPDX-License-Identifier: MIT */
/* Canonical Image TU supplies role_va, memcpy and memset. */
#include "data-input.h"
#include "mailbox.h"
static int data_input_fail(struct mos_data_input *i,int rc) {
 i->error=rc;i->phase=rc==-117?MOS_DATA_UNCERTAIN:MOS_DATA_FAILED;return rc;
}
static int data_input_copy(void *context,mos_u32 first) {
 struct mos_data_input *i=context;if(first)return -22;
 if(i->zero)memset(i->copy_destination,0,i->copy_bytes);
 else memcpy(i->copy_destination,i->copy_source,i->copy_bytes);
 return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_input_start(struct mos_data_input *i,const struct mos_data_span *spans,mos_u32 count,
 void *destination,mos_u64 bytes,const void *raw,mos_u64 raw_bytes,mos_u64 pack_bytes,mos_u32 slot) {
 if(!i||!spans||!count||!destination||!bytes||slot>=MOS_OFFLOAD_IMAGE_SLOTS||
    bytes>~(unsigned long)0-(unsigned long)destination||
    (raw_bytes&&(!raw||raw_bytes>~(unsigned long)0-(unsigned long)raw)))return -22;
 if(i->phase!=MOS_DATA_EMPTY)return -16;
 if(raw_bytes&&(unsigned long)raw<(unsigned long)destination+bytes&&
    (unsigned long)destination<(unsigned long)raw+raw_bytes)return -22;
 mos_u64 end=0;
 for(mos_u32 n=0;n<count;n++) {
  const struct mos_data_span *s=&spans[n];
  if(s->reserved||!s->bytes||s->offset<end||s->offset>bytes||s->bytes>bytes-s->offset||s->kind>MOS_DATA_PACK)return -22;
  mos_u64 capacity=s->kind==MOS_DATA_RAW?raw_bytes:pack_bytes;
  if(s->kind==MOS_DATA_ZERO){if(s->source)return -22;}
  else if(s->source>capacity||s->bytes>capacity-s->source)return -22;
  end=s->offset+s->bytes;
 }
 *i=(struct mos_data_input){.spans=spans,.raw=raw,.destination=destination,
  .count=count,.slot=slot,.phase=MOS_DATA_NEXT};return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_input_poll(struct mos_data_input *i) {
 if(!i)return -22;int rc;mos_u64 address,bytes;
 switch(i->phase) {
 case MOS_DATA_NEXT: {
  if(i->span==i->count){i->phase=MOS_DATA_READY;return 1;}
  const struct mos_data_span *s=&i->spans[i->span];
  i->copy_bytes=s->bytes-i->position;if(i->copy_bytes>65536)i->copy_bytes=65536;
  i->copy_destination=i->destination+s->offset+i->position;i->zero=s->kind==MOS_DATA_ZERO;
  if(s->kind==MOS_DATA_PACK)i->phase=MOS_DATA_RESERVE;
  else {i->copy_source=i->zero?0:i->raw+s->source+i->position;i->phase=MOS_DATA_CPU_POST;}
  return 0;
 }
 case MOS_DATA_RESERVE:
  rc=mos_offload_image_reserve_typed(i->slot,i->spans[i->span].source+i->position,0,i->copy_bytes,0);
  if(rc==-16)return 0;if(rc)return data_input_fail(i,rc);
  i->scratch=1;rc=mos_offload_image_target(i->slot,&address,&bytes);
  if(rc||bytes!=i->copy_bytes)return data_input_fail(i,-117);
  i->copy_source=role_va(address);i->phase=MOS_DATA_MOVE_POST;return 0;
 case MOS_DATA_MOVE_POST:
  rc=mos_offload_image_post_cpu(i->slot,data_input_copy,i);if(rc==-16)return 0;
  if(rc)return data_input_fail(i,-117);
  i->move_ops++;i->cpu_ops++;i->phase=MOS_DATA_MOVE_POLL;return 0;
 case MOS_DATA_MOVE_POLL:
  rc=mos_offload_image_poll();if(!rc)return 0;
  if(rc==-5){i->scratch=0;return data_input_fail(i,-5);}
  if(rc!=1)return data_input_fail(i,-117);
  i->phase=MOS_DATA_RELEASE;return 0;
 case MOS_DATA_RELEASE:
  rc=mos_offload_image_release(i->slot);if(rc==-16)return 0;
  if(rc)return data_input_fail(i,-117);i->scratch=0;break;
 case MOS_DATA_CPU_POST:
  i->ticket=0;rc=mos_offload_coordinator_post(data_input_copy,i,&i->ticket);
  if(rc==-16&&!i->ticket)return 0;
  if(rc)return data_input_fail(i,i->ticket?-117:rc);
  if(!i->ticket)return data_input_fail(i,-117);
  i->cpu_ops++;i->phase=MOS_DATA_CPU_POLL;return 0;
 case MOS_DATA_CPU_POLL:
  rc=mos_offload_coordinator_poll(i->ticket);if(!rc)return 0;
  if(rc!=1&&rc!=-5)return data_input_fail(i,-117);
  i->ticket=0;if(rc==-5)return data_input_fail(i,-5);break;
 case MOS_DATA_READY:return 1;
 case MOS_DATA_FAILED:case MOS_DATA_UNCERTAIN:return i->error;
 default:return -16;
 }
 i->position+=i->copy_bytes;i->initialized_bytes+=i->copy_bytes;
 if(i->position==i->spans[i->span].bytes){i->position=0;i->span++;}
 i->phase=MOS_DATA_NEXT;return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_input_retire(struct mos_data_input *i) {
 if(!i)return -22;
 if(i->scratch||i->ticket||(i->phase!=MOS_DATA_READY&&i->phase!=MOS_DATA_FAILED))return -16;
 *i=(struct mos_data_input){0};return 0;
}
