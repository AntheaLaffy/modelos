/* SPDX-License-Identifier: MIT */
/* Reuse the real encoder/channel fixture; this part checks actual Data Image
 * ownership/retirement with CPU ObjectMemory ports, no device execution. */
#define main checkpoint_copy_fixture_main
#include "checkpoint.c"
#undef main
#include "../../../../serve/offload/data-image.c"
#include "../../../image/checkpoint.h"
static u8 bank_bytes[0x70000];static unsigned generation=7,unmaps,frees,returns;
static struct mos_data_image image;static unsigned resident_tier;
void *mos_owner_ram_address(struct mos_object_id id,mos_u64 bytes)
{return !resident_tier&&id.namespace==123&&id.slot==3&&id.generation==generation&&bytes<=sizeof(bank_bytes)?bank_bytes:NULL;}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier)
{if(id.namespace!=123||id.slot!=3||id.generation!=generation)return -EINVAL;
 *physical=0x800000;*bytes=sizeof(bank_bytes);*tier=resident_tier;return 0;}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 align,struct mos_object_id *id)
{(void)kind;(void)bytes;(void)align;(void)id;return -EOPNOTSUPP;}
int mos_role_object_free(struct mos_object_id id)
{assert(!image.pins&&id.namespace==123&&id.slot==3&&id.generation==generation);frees++;generation++;return 0;}
int mos_role_gpu_va_acquire_at(u64 va,u64 bytes,u64 *ticket)
{(void)va;(void)bytes;(void)ticket;return -EOPNOTSUPP;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket)
{(void)id;(void)va;(void)ticket;return -EOPNOTSUPP;}
int mos_role_gpu_unmap(u64 ticket)
{assert(ticket==99&&!image.pins);unmaps++;return 0;}
int mos_role_gpu_poll(u64 ticket)
{assert(ticket==99);return 1;}
int mos_role_gpu_va_release(u64 lease)
{assert(lease==100&&!image.pins);returns++;return 0;}
int mos_data_input_start(struct mos_data_input *i,const struct mos_data_span *s,mos_u32 count,
 void *dest,mos_u64 bytes,const void *raw,mos_u64 raw_bytes,mos_u64 pack,mos_u32 slot)
{(void)i;(void)s;(void)count;(void)dest;(void)bytes;(void)raw;(void)raw_bytes;(void)pack;(void)slot;return -EOPNOTSUPP;}
int mos_data_input_poll(struct mos_data_input *i)
{(void)i;return -EOPNOTSUPP;}
int mos_data_input_retire(struct mos_data_input *i)
{(void)i;return 0;}
int main(void)
{
 struct mos_data_bank bank={.bytes=sizeof(bank_bytes)};
 struct mos_program_alias alias={.bank=0,.va=0x10000};
 struct mos_data_source source={.banks=&bank,.aliases=&alias,.count=1,.maps=1};
 struct mos_program_resident resident={.object={123,3,7},.allocated=1};
 struct mos_program_mapping mapping={.lease=100,.ticket=99};
 image=(struct mos_data_image){.source=&source,.banks=&resident,.maps=&mapping,.phase=MOS_DATA_IMAGE_READY};
 struct mos_data_pin first={0},second={0};
 assert(!mos_data_image_pin(&image,&first)&&!mos_data_image_pin(&image,&second));
 struct mos_data_pin copied=first;
 assert(mos_data_image_unpin(&copied)==-EINVAL&&image.pins==&second);
 assert(mos_data_image_retire(&image)==-EBUSY&&image.phase==MOS_DATA_IMAGE_READY&&!unmaps&&!frees);
 assert(mos_data_image_pin(&image,&first)==-EBUSY);
 assert(!mos_data_image_unpin(&first)&&image.pins==&second&&!second.next);
 assert(mos_data_image_unpin(&first)==-EINVAL);
 assert(!mos_data_image_unpin(&second)&&!image.pins);
 /* Restore initial state through the SAME save/restore transport. Only
  * running state and its moving pooled spare change; unrelated cells stay. */
 /* The actual activation first Moves state to VRAM. CPU view must fail,
  * but the generation-bearing mapped region remains a valid CE operand. */
 resident_tier=1;resident.tier=1;
 struct mos_data_view gpu_region;
 assert(mos_data_image_view(&image,0x10000,16,&gpu_region)==-EINVAL);
 assert(!mos_data_image_region(&image,0x10000,16,&gpu_region)&&!gpu_region.cpu);
 struct mos_checkpoint_image_copy initial={0};reset();
 assert(!mos_checkpoint_running_plan(&shape,0,regions,32,&region_count,&payload));
 assert(!mos_checkpoint_image_copy_start(&initial,&image,&channel,regions,region_count,
  0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 job=initial.copy;complete();assert(mos_checkpoint_image_copy_poll(&initial)==1&&!image.pins);
 gdn[0]=99;dead[0]=11;pooled[0]=33;pooled[2]=29;
 assert(!mos_checkpoint_image_copy_start(&initial,&image,&channel,regions,region_count,
  0x20000,sizeof(packed),MOS_CHECKPOINT_RESTORE,&io));
 job=initial.copy;complete();assert(mos_checkpoint_image_copy_poll(&initial)==1&&!image.pins);
 assert(!gdn[0]&&!dead[0]&&!pooled[0]&&pooled[2]==29);
 reset();
 assert(!mos_checkpoint_running_plan(&shape,0,regions,32,&region_count,&payload));
 assert(regions[3].mirror==q.pooled); /* version0 moving spare */
 assert(!mos_checkpoint_running_plan(&shape,9,regions,32,&region_count,&payload));
 struct mos_checkpoint_image_copy copy={0};reset();
 resident.object.generation=6;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EINVAL);
 assert(!image.pins&&!copy.pin.image&&!posts);resident.object.generation=7;
 assert(!mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 assert(image.pins==&copy.pin&&copy.copy.ticket==1&&!mos_checkpoint_image_copy_poll(&copy));
 assert(mos_data_image_retire(&image)==-EBUSY&&!unmaps&&!frees);
 mos_checkpoint_image_copy_cancel(&copy);
 assert(!mos_checkpoint_image_copy_poll(&copy)&&image.pins==&copy.pin);
 release_word=io.value;
 assert(mos_checkpoint_image_copy_poll(&copy)==-ECANCELED&&!copy.pin.image&&!image.pins);
 reset();post_error=2;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EIO);
 assert(copy.copy.ticket==1&&image.pins==&copy.pin&&mos_data_image_retire(&image)==-EBUSY);
 release_word=io.value;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&!image.pins);
 reset();u64 original=regions[0].offset;regions[0].offset=4;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EINVAL);
 assert(!posts&&!image.pins);regions[0].offset=original;
 assert(!mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 poll_error=1;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&image.pins==&copy.pin);
 poll_error=0;release_word=io.value;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&!image.pins);
 /* Only after the exact data fence can normal unmap/MMU/lease/free run. */
 int rc=0;for(unsigned n=0;n<16&&!rc;n++)rc=mos_data_image_retire(&image);
 assert(rc==1&&unmaps==1&&returns==1&&frees==1&&generation==8&&!image.phase);
 struct mos_data_pin empty={0};assert(mos_data_image_pin(&image,&empty)==-EBUSY);
 /* Unknown publication with no ticket retains the parent's real generation
  * indefinitely for recovery, rather than permitting a free/reuse. */
 resident=(struct mos_program_resident){.object={123,3,8},.allocated=1};
 mapping=(struct mos_program_mapping){.lease=100,.ticket=99};
 image=(struct mos_data_image){.source=&source,.banks=&resident,.maps=&mapping,.phase=MOS_DATA_IMAGE_READY};
 copy=(struct mos_checkpoint_image_copy){0};reset();unknown_post=1;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EIO);
 assert(copy.copy.phase==MOS_CHECKPOINT_COPY_UNKNOWN&&image.pins==&copy.pin);
 assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&mos_data_image_retire(&image)==-EBUSY&&frees==1);
 return 0;
}
