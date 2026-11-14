/* SPDX-License-Identifier: MIT */
/* Included once by the Flash model owner, after its Object/CE primitives. */
static int joint_state_schema(struct joint_owner *o)
{
 const struct mos_prefill_geometry *g=&mos_prefill_geometry;
 struct mos_checkpoint_qsa qsa[MOS_PREFILL_QSA_LAYERS];
 for(u32 n=0;n<MOS_PREFILL_QSA_LAYERS;n++) {
  const struct mos_prefill_kv *q=mos_prefill_kv+n;
  qsa[n]=(struct mos_checkpoint_qsa){q->idx_tail,q->idx_dead,q->idx_block_pos,q->idx_pooled,
   q->max_cells,q->max_cells/PF_IDX_BLOCK+2};
 }
 /* Original conversation_state.cpp: NG_HIST=9, pooled index blocks=4.
  * These are typed model ABI dimensions, never ZERO-bank byte quotients. */
 struct mos_checkpoint_shape shape={.gdn=MOS_PREFILL_GDN_STATE,
  .gdn_layer_bytes=MOS_PREFILL_GDN_LAYER_FLOATS*sizeof(float),
  .ple=MOS_PREFILL_PLE_HISTORY,.ple_bytes=9ULL*g->n*g->hc*sizeof(float),
  .gdn_layers=g->layers-MOS_PREFILL_QSA_LAYERS,.qsa_layers=MOS_PREFILL_QSA_LAYERS,
  .index_width=g->idx_dim,.index_block=PF_IDX_BLOCK,.qsa=qsa};
 struct mos_checkpoint_layout layout={.running=shape};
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
