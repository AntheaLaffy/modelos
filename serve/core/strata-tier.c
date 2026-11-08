// SPDX-License-Identifier: MIT
/* Model-object binding only: production CPU/GPU kernels remain unchanged. */
#ifdef __KERNEL__
#include <linux/errno.h>
#include <linux/string.h>
#else
#include <errno.h>
#include <string.h>
#endif
#include "strata-tier.h"
int mos_strata_tier_bind(struct mos_strata_tier_instance *instance,
	const struct mos_strata_tier_image *image,struct mos_strata_residency *residency,
	mos_u64 capacity,void *backing,
	int (*ram)(void *,mos_u32,mos_u64,mos_u64,const void **))
{
	mos_u64 count;
	if (!instance || !image || !residency || !ram || !image->layers ||
	    !image->experts || !image->formats || !image->pcie_num || !image->initial)
		return -EINVAL;
	count=(mos_u64)image->layers*image->experts;
	if (count>capacity/sizeof(*residency)) return -ENOSPC;
	memcpy(residency,image->initial,count*sizeof(*residency));
	instance->image=image;instance->residency=residency;
	instance->backing=backing;instance->ram=ram;
	return 0;
}
int mos_strata_tier_expert(const struct mos_strata_tier_instance *instance,
	mos_u32 layer,mos_u32 expert,struct mos_strata_expert_view *view)
{
	const struct mos_strata_tier_image *image;
	const struct mos_strata_residency *entry;
	int ret;
	if (!instance || !view || !(image=instance->image) || !instance->residency ||
	    !instance->ram || layer>=image->layers || expert>=image->experts) return -EINVAL;
	entry=&instance->residency[(mos_u64)layer*image->experts+expert];
	memset(view,0,sizeof(*view));view->format=&image->formats[layer];
	view->flags=entry->flags;view->slot=entry->slot;view->pcie_num=image->pcie_num[layer];
	if (!entry->flags || entry->flags&~(MOS_STRATA_RAM|MOS_STRATA_GPU)) return -ENODATA;
	if (entry->flags&MOS_STRATA_RAM) {
		ret=instance->ram(instance->backing,entry->ram_allocation,entry->ram_offset,
			view->format->blob_bytes,&view->ram);
		if (ret) return ret;
		view->ram_gpu_va=entry->ram_gpu_va;
	}
	if (entry->flags&MOS_STRATA_GPU) {
		if (!entry->gpu_va || entry->slot<0) return -EINVAL;
		view->gpu_va=entry->gpu_va;
	} else if (entry->slot>=0) return -EINVAL;
	return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_strata_tier_slots(const struct mos_strata_tier_instance *instance,int *slots,mos_u64 capacity)
{
 const struct mos_strata_tier_image *image;
 if(!instance||!slots||((unsigned long)slots&3)||!(image=instance->image)||
    !instance->residency||!image->layers||!image->experts)return -EINVAL;
 mos_u64 count=(mos_u64)image->layers*image->experts;
 if(count>~(mos_u64)0/sizeof(*instance->residency)||count>capacity/sizeof(*slots))return -ENOSPC;
 mos_u64 start=(unsigned long)slots,bytes=count*sizeof(*slots);
 if(bytes>~(mos_u64)0-start)return -EINVAL;
 const void *inputs[]={instance,image,instance->residency};
 mos_u64 sizes[]={sizeof(*instance),sizeof(*image),count*sizeof(*instance->residency)};
 for(unsigned n=0;n<3;n++) {
  mos_u64 input=(unsigned long)inputs[n];
  if(sizes[n]>~(mos_u64)0-input || (start<input+sizes[n] && input<start+bytes))return -EINVAL;
 }
 for(mos_u64 n=0;n<count;n++) {
  const struct mos_strata_residency *r=instance->residency+n;
  if(!r->flags || r->flags&~(MOS_STRATA_RAM|MOS_STRATA_GPU))return -ENODATA;
  if(r->flags&MOS_STRATA_GPU){if(!r->gpu_va||r->slot<0)return -EINVAL;}
  else if(r->slot>=0)return -EINVAL;
 }
 for(mos_u64 n=0;n<count;n++)slots[n]=(instance->residency[n].flags&MOS_STRATA_GPU)?instance->residency[n].slot:-1;
 return 0;
}
void mos_strata_tier_unbind(struct mos_strata_tier_instance *instance)
{
	if (instance) memset(instance,0,sizeof(*instance));
}
