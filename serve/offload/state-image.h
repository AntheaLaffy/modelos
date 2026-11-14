/* SPDX-License-Identifier: MIT */
/* Included once by the Flash model owner, after its Object/CE primitives. */
static int joint_state_schema(struct joint_owner *o)
{
 struct mos_image_text_source source;
 int rc=mos_image_directory_state(o->load_raw,o->load_raw_bytes,&source);if(rc)return rc;
 if(!source.bytes)return -ENODATA;
 const void *raw=(const u8 *)o->load_raw+source.offset;
 struct mos_checkpoint_schema_info info;
 rc=mos_checkpoint_schema_info(raw,source.bytes,&info);if(rc)return rc;
 if(info.context!=o->description.context)return -EINVAL;
 /* Initial restoration has no valid positional cells. Full schemas carry
  * pools for later versions, but their live maps belong to that provider. */
 struct mos_checkpoint_layout layout;
 struct mos_checkpoint_q8 scratch[MOS_PREFILL_QSA_LAYERS+1];
 rc=mos_checkpoint_schema_bind(raw,source.bytes,scratch,ARRAY_SIZE(scratch),&layout);if(rc)return rc;
 layout.positional=NULL;layout.positional_count=0;
 return mos_checkpoint_state_plan(&layout,0,o->state_regions,ARRAY_SIZE(o->state_regions),
  &o->state_regions_count,&o->state_payload_bytes);
}
static int joint_state_copy_start(struct joint_owner *o,enum mos_checkpoint_direction direction)
{
 struct mos_checkpoint_copy_io io={
  .copies=(void *)((u8 *)o->frame.cpu+o->state_copies_offset),.copy_capacity=o->state_copies,
  .commands=(void *)((u8 *)o->frame.cpu+o->state_command_offset),.command_capacity=o->state_copies*17,
  .push=o->frame.va+o->state_command_offset,
  .release=o->frame.va+o->release_offset+o->copy_release_offset,
  .release_cpu=(void *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),.value=1};
 return mos_checkpoint_image_copy_start(&o->state_move,o->load_data,&o->channel,
  o->state_regions,o->state_regions_count,o->state_base.va,o->state_base.bytes,direction,&io);
}
