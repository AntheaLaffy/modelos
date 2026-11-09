// SPDX-License-Identifier: MIT
/* Model-object binding only: production CPU/GPU kernels remain unchanged. */
#ifdef __KERNEL__
#include <linux/errno.h>
#include <linux/string.h>
#else
#include <errno.h>
#include <string.h>
#endif
#include "residency.h"
int mos_strata_tier_bind(struct mos_strata_tier_instance *instance,
	const struct mos_strata_tier_image *image,struct mos_strata_residency *residency,
	mos_u64 capacity,void *backing,
	int (*ram)(void *,mos_u64,mos_u32,mos_u64,mos_u64,const void **))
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
 instance->group_image=(struct mos_group_image){.name="routed",.rows=image->layers,.members=image->experts,
  .variants=MOS_VARIANT(MOS_SELECT_GPU)|MOS_VARIANT(MOS_SELECT_PCIE)|MOS_VARIANT(MOS_SELECT_CPU)};
 for(mos_u64 n=0;n<count;n++)residency[n].bytes=image->formats[n/image->experts].blob_bytes;
 return mos_group_bind(&instance->group,&instance->group_image,residency,capacity,0);
}
int mos_strata_tier_expert(const struct mos_strata_tier_instance *instance,
	mos_u32 layer,mos_u32 expert,struct mos_strata_expert_view *view)
{
	const struct mos_strata_tier_image *image;
	const struct mos_strata_residency *entry;
	int ret;
	if (!instance || !view || !(image=instance->image) || !instance->residency ||
	    !instance->ram || layer>=image->layers || expert>=image->experts) return -EINVAL;
	mos_u64 key=(mos_u64)layer*image->experts+expert;
 struct mos_selection selected;
 ret=mos_group_select(&instance->group,key,~0U,&selected);if(ret)return ret;
 if(selected.variant==MOS_SELECT_WAIT)return -EAGAIN;
 entry=&instance->residency[key];
	memset(view,0,sizeof(*view));view->format=&image->formats[layer];
	view->flags=entry->flags;view->slot=entry->slot;view->pcie_num=image->pcie_num[layer];
	if (!entry->flags || entry->flags&~(MOS_STRATA_RAM|MOS_STRATA_GPU|MOS_MEMORY_DISK)) return -ENODATA;
	if (entry->flags&MOS_STRATA_RAM) {
		ret=instance->ram(instance->backing,key,entry->ram_allocation,entry->ram_offset,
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
 if(!instance||!instance->image||!instance->residency)return -EINVAL;
 return mos_group_slots(&instance->group,slots,capacity);
}
void mos_strata_tier_unbind(struct mos_strata_tier_instance *instance)
{
	if (instance) memset(instance,0,sizeof(*instance));
}
