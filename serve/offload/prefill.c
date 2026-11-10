/* SPDX-License-Identifier: MIT */
/* Strata's batched prompt path on the Flash owner (see prefill.h). Included
 * by model.c: it uses the owner's objects, frame and channel. */
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
/* Load every prompt module once, at bind, with the Model's channel held and
 * the device banks in place: relocate each image into a RAM stage at its
 * VRAM address, copy the stage to VRAM on the channel, then describe every
 * kernel's entry at its loaded address. The stage is retired afterwards. */
static int prefill_load(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 const u8 *modules=(const u8 *)o->load_raw+MOS_PREFILL_OFFSET;
 struct joint_object stage={0};
 /* The CE copies use the initialization command region, idle once the
  * device banks fenced; one release word carries the last copy's value. */
 u32 *commands=(void *)((u8 *)o->frame.cpu+o->qb+o->command_bytes),words=0,value=0;
 u64 offset[MOS_PREFILL_MODULES],end=0,ticket,signal=o->frame.va+o->release_offset;
 int rc,retired;
 if(MOS_PREFILL_OFFSET>o->load_raw_bytes||MOS_PREFILL_BYTES>o->load_raw_bytes-MOS_PREFILL_OFFSET)return -EINVAL;
 for(u32 m=0;m<MOS_PREFILL_MODULES;m++) {
  size_t bytes;
  rc=mos_native_module_bytes(modules+mos_prefill_modules[m].offset,mos_prefill_modules[m].bytes,&bytes);if(rc)return rc;
  offset[m]=ALIGN(end,4096);end=offset[m]+bytes;
 }
 rc=joint_object_new(&p->code,1,ALIGN(end,4096),2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&stage,0,ALIGN(end,4096),4096);if(rc)goto out;
 for(u32 m=0;m<MOS_PREFILL_MODULES;m++) {
  p->module_va[m]=p->code.va+offset[m];
  rc=mos_native_load(modules+mos_prefill_modules[m].offset,mos_prefill_modules[m].bytes,p->module_va[m],
   (u8 *)stage.cpu+offset[m],stage.bytes-offset[m],NULL,0);
  if(rc)goto out;
 }
 for(u64 at=0;at<end;) {
  u32 n=min_t(u64,joint_zero_chunk_bytes(),end-at);
  if(words+17>o->init_command_bytes/sizeof(*commands)){rc=-ENOSPC;goto out;}
  struct mos_native_dma copy={stage.va+at,p->code.va+at,signal,n,++value};
  rc=mos_native_dma_pushbuffer(&copy,commands+words);if(rc)goto out;
  words+=17;at+=n;
 }
 rc=mos_native_post(&o->channel,o->frame.va+o->qb+o->command_bytes,words,(u32 *)((u8 *)o->frame.cpu+o->release_offset),value,&ticket);
 if(rc)goto out;
 rc=joint_native_wait(o,ticket,10000000000ULL);if(rc)goto out;
 for(u32 k=0;k<MOS_PREFILL_KERNELS;k++) {
  const struct mos_prefill_entry *e=mos_prefill_entries+k;
  const struct mos_prefill_module *m=mos_prefill_modules+e->module;
  struct mos_native_prepared *d=p->kernels+k;
  rc=mos_native_requirements(modules+m->offset,m->bytes,(const u8 *)e->name,strlen(e->name),d);if(rc)goto out;
  /* Requirements are module-relative; place them at the loaded module. */
  d->program+=p->module_va[e->module];
  for(u32 b=1;b<ARRAY_SIZE(d->constants);b++)if(d->constants[b].bytes)d->constants[b].address+=p->module_va[e->module];
  p->local_bytes=max_t(u32,p->local_bytes,d->local_bytes);
  p->shared_bytes=max_t(u32,p->shared_bytes,d->shared_section_bytes);
 }
 /* The weights the prompt path reads: placed in the Image, or read from the
  * model disk (mos_prefill_sources) once a layer that needs them is ported. */
 for(u32 l=0;l<MOS_PREFILL_LAYERS;l++)for(u32 r=0;r<MOS_PREFILL_ROLES;r++)
  p->weights+=mos_prefill_weights[l][r].data||mos_prefill_weights[l][r].native;
 p->ready=true;
 pr_info("ROLE_FLASH_PREFILL_MODULES modules=%u kernels=%u code_bytes=%llu copies=%u local_bytes_max=%u shared_bytes_max=%u layers=%u weights=%u from_disk=%u gdn_state=%llx qsa_layers=%u\n",
  (u32)MOS_PREFILL_MODULES,(u32)MOS_PREFILL_KERNELS,p->code.bytes,value,p->local_bytes,p->shared_bytes,
  (u32)MOS_PREFILL_LAYERS,p->weights,(u32)MOS_PREFILL_SOURCES,(u64)MOS_PREFILL_GDN_STATE,(u32)MOS_PREFILL_QSA_LAYERS);
out:
 retired=stage.bytes?joint_object_retire(&stage):0;
 return rc?rc:retired;
}
/* Retire after every prompt launch fenced (close runs with no Step). */
static int prefill_retire(struct joint_owner *o) {
 o->prefill.ready=false;return joint_object_retire(&o->prefill.code);
}
#endif
