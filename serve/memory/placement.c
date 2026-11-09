/* SPDX-License-Identifier: MIT */
#include "placement.h"
#define MEMORY_API __attribute__((used,retain,visibility("default")))
MEMORY_API int mos_group_bind(struct mos_group *g,const struct mos_group_image *image,
 struct mos_residency *table,mos_mem_u64 capacity,mos_mem_u64 table_va)
{
 if(!g||!image||!table||!image->rows||!image->members)return -22;
 if(image->rows>~(mos_mem_u64)0/image->members)return -22;
 mos_mem_u64 count=image->rows*image->members;
 if(count>capacity/sizeof(*table))return -28;
 *g=(struct mos_group){image,table,count,table_va};return 0;
}
MEMORY_API int mos_group_select(const struct mos_group *g,mos_mem_u64 key,
 mos_mem_u32 variants,struct mos_selection *out)
{
 if(!g||!g->image||!out||key>=g->count)return -22;
 const struct mos_residency *r=g->table+key;
 struct mos_selection s={.key=key,.bytes=r->bytes?r->bytes:g->image->stride,.epoch=r->epoch,.slot=r->slot};
 variants&=g->image->variants;
 if(r->moving){*out=s;return 0;}
 mos_mem_u32 available=0;
 if((r->flags&MOS_MEMORY_GPU)&&r->gpu_va)available|=MOS_VARIANT(MOS_SELECT_GPU);
 if(r->flags&MOS_MEMORY_RAM){
  available|=MOS_VARIANT(MOS_SELECT_CPU);
  if(r->ram_gpu_va)available|=MOS_VARIANT(MOS_SELECT_PCIE);
 }
 available&=variants;
 if(r->preferred && r->preferred<=MOS_SELECT_CPU && (available&MOS_VARIANT(r->preferred)))s.variant=(enum mos_select_variant)r->preferred;
 else if(available&MOS_VARIANT(MOS_SELECT_GPU))s.variant=MOS_SELECT_GPU;
 else if(available&MOS_VARIANT(MOS_SELECT_PCIE))s.variant=MOS_SELECT_PCIE;
 else if(available&MOS_VARIANT(MOS_SELECT_CPU))s.variant=MOS_SELECT_CPU;
 s.cpu=r->cpu;s.gpu=s.variant==MOS_SELECT_GPU?r->gpu_va:r->ram_gpu_va;
 *out=s;return 0;
}
MEMORY_API int mos_group_acquire(struct mos_group *g,mos_mem_u64 key,struct mos_selection *out)
{
 int rc=mos_group_select(g,key,~0U,out);if(rc)return rc;
 if(out->variant==MOS_SELECT_WAIT)return -11;
 if(g->table[key].readers==~(mos_mem_u32)0)return -28;
 g->table[key].readers++;g->table[key].observed++;return 0;
}
MEMORY_API int mos_group_release(struct mos_group *g,mos_mem_u64 key,mos_mem_u64 epoch)
{
 if(!g||key>=g->count)return -22;
 struct mos_residency *r=g->table+key;
 if(r->epoch!=epoch||!r->readers)return -116;
 r->readers--;return 0;
}
MEMORY_API int mos_group_slots(const struct mos_group *g,int *slots,mos_mem_u64 capacity)
{
 if(!g||!g->image||!slots||((unsigned long)slots&3))return -22;
 if(g->count>capacity/sizeof(*slots))return -28;
 mos_mem_u64 start=(unsigned long)slots,bytes=g->count*sizeof(*slots);
 if(bytes>~(mos_mem_u64)0-start)return -22;
 const void *inputs[]={g,g->image,g->table};
 mos_mem_u64 sizes[]={sizeof(*g),sizeof(*g->image),g->count*sizeof(*g->table)};
 for(unsigned n=0;n<3;n++) {
  mos_mem_u64 input=(unsigned long)inputs[n];
  if(sizes[n]>~(mos_mem_u64)0-input||(start<input+sizes[n]&&input<start+bytes))return -22;
 }
 for(mos_mem_u64 n=0;n<g->count;n++) {
  const struct mos_residency *r=g->table+n;
  if(!r->flags||r->flags&~(MOS_MEMORY_RAM|MOS_MEMORY_GPU|MOS_MEMORY_DISK))return -61;
  if(r->flags&MOS_MEMORY_GPU){if(!r->gpu_va||r->slot<0)return -22;}
  else if(r->slot>=0)return -22;
 }
 for(mos_mem_u64 n=0;n<g->count;n++)slots[n]=(g->table[n].flags&MOS_MEMORY_GPU)?g->table[n].slot:-1;
 return 0;
}
#undef MEMORY_API
