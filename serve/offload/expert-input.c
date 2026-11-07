/* SPDX-License-Identifier: MIT */
/* Included in the canonical Image TU with role_va/string primitives. */
#include "expert-input.h"
static int expert_input_fail(struct mos_expert_input *i,int rc)
{
 i->result=rc;i->state=rc==-117?MOS_EXPERT_QUARANTINED:MOS_EXPERT_FAILED;
 return rc;
}
static int expert_input_copy(void *opaque,mos_u32 first)
{
 struct mos_expert_input *i=opaque;
 if(first)return -22;
 memcpy(i->copy_destination,i->source,i->copy_bytes);return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_expert_input_start(struct mos_expert_input *i,const struct mos_source_object *const tensors[3],
 const struct mos_strata_expert_format *format,mos_u32 expert,mos_u32 slot,void *destination,mos_u64 bytes)
{
 if(!i||!format||!destination||slot>=MOS_OFFLOAD_IMAGE_SLOTS||bytes<format->blob_bytes||
    format->blob_bytes>~(unsigned long)0-(unsigned long)destination)return -22;
 if(i->state!=MOS_EXPERT_EMPTY)return -16;
 struct mos_source_expert_part parts[3];
 int rc=mos_source_expert_parts(tensors,format,expert,parts);if(rc)return rc;
 *i=(struct mos_expert_input){.destination=destination,.slot=slot,.state=MOS_EXPERT_RESERVE};
 memcpy(i->parts,parts,sizeof(parts));return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_expert_input_poll(struct mos_expert_input *i)
{
 if(!i)return -22;
 int rc;mos_u64 address,bytes;
 switch(i->state){
 case MOS_EXPERT_RESERVE:
  rc=mos_offload_image_reserve_typed(i->slot,i->parts[i->part].logical,0,i->parts[i->part].bytes,2);
  if(rc==-16)return 0;
  if(rc)return expert_input_fail(i,rc);
  i->scratch=1;
  rc=mos_offload_image_target(i->slot,&address,&bytes);
  if(rc||bytes!=i->parts[i->part].bytes)return expert_input_fail(i,-117);
  i->source=role_va(address);
  i->copy_destination=(unsigned char *)i->destination+i->parts[i->part].destination;
  i->copy_bytes=bytes;i->state=MOS_EXPERT_POST;return 0;
 case MOS_EXPERT_POST:
  rc=mos_offload_image_post_cpu(i->slot,expert_input_copy,i);
  if(rc==-16)return 0;
  /* Failed admission keeps a reserved destination; without an abort fence
   * it is not permission to drop this context or recycle the scratch slot. */
  if(rc)return expert_input_fail(i,-117);
  i->state=MOS_EXPERT_POLL;return 0;
 case MOS_EXPERT_POLL:
  rc=mos_offload_image_poll();if(!rc)return 0;
  if(rc==-5){i->scratch=0;return expert_input_fail(i,rc);}
  if(rc!=1)return expert_input_fail(i,-117);
  i->copied_bytes+=i->copy_bytes;i->state=MOS_EXPERT_RELEASE;return 0;
 case MOS_EXPERT_RELEASE:
  rc=mos_offload_image_release(i->slot);if(rc==-16)return 0;
  if(rc)return expert_input_fail(i,-117);
  i->scratch=0;i->part++;
  i->state=i->part==3?MOS_EXPERT_READY:MOS_EXPERT_RESERVE;
  return i->state==MOS_EXPERT_READY?1:0;
 case MOS_EXPERT_READY:return 1;
 case MOS_EXPERT_FAILED:case MOS_EXPERT_QUARANTINED:return i->result;
 default:return -16;
 }
}
__attribute__((used,retain,visibility("default")))
int mos_expert_input_retire(struct mos_expert_input *i)
{
 if(!i)return -22;
 if(i->scratch||(i->state!=MOS_EXPERT_READY&&i->state!=MOS_EXPERT_FAILED))return -16;
 *i=(struct mos_expert_input){0};return 0;
}
