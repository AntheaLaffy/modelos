/* SPDX-License-Identifier: MIT */
#include "checkpoint-image.h"
static int checkpoint_image_finish(struct mos_checkpoint_image_copy *j,int rc)
{
 /* Validation/encoding failure can leave EMPTY; native publication errors
  * with a live ticket or UNKNOWN state never authorize unpinning. */
 if(j->pin.image&&(j->copy.phase==MOS_CHECKPOINT_COPY_EMPTY||j->copy.phase==MOS_CHECKPOINT_COPY_DONE)) {
  int unpin=mos_data_image_unpin(&j->pin);if(unpin)return unpin;
 }
 return rc;
}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_image_copy_start(struct mos_checkpoint_image_copy *j,struct mos_data_image *image,
 struct mos_native_channel *channel,const struct mos_checkpoint_region *regions,mos_u32 count,
 mos_u64 snapshot,mos_u64 snapshot_bytes,enum mos_checkpoint_direction direction,
 const struct mos_checkpoint_copy_io *io)
{
 if(!j||!image||!regions||!count)return -EINVAL;
 if(j->pin.image||j->copy.ticket||j->copy.phase==MOS_CHECKPOINT_COPY_POST||
    j->copy.phase==MOS_CHECKPOINT_COPY_POLL||j->copy.phase==MOS_CHECKPOINT_COPY_UNKNOWN)return -EBUSY;
 /* Views verify real Object IDs including namespace/generation via the
  * existing RAM owner port, and require admitted fully fenced mappings.
  * They borrow nothing yet; the single owner cannot retire between these
  * checks and linking the explicit pin. No unadmitted VA is fabricated. */
 for(mos_u32 n=0;n<count;n++) {
  struct mos_data_view view;
  int rc=mos_data_image_view(image,regions[n].address,regions[n].bytes,&view);if(rc)return rc;
  if(regions[n].mirror) {
   rc=mos_data_image_view(image,regions[n].mirror,regions[n].bytes,&view);if(rc)return rc;
  }
 }
 int rc=mos_data_image_pin(image,&j->pin);if(rc)return rc;
 rc=mos_checkpoint_copy_start(&j->copy,channel,regions,count,snapshot,snapshot_bytes,direction,io);
 return checkpoint_image_finish(j,rc);
}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_image_copy_poll(struct mos_checkpoint_image_copy *j)
{return j?checkpoint_image_finish(j,mos_checkpoint_copy_poll(&j->copy)):-EINVAL;}
__attribute__((used,retain,visibility("default")))
void mos_checkpoint_image_copy_cancel(struct mos_checkpoint_image_copy *j)
{if(j)mos_checkpoint_copy_cancel(&j->copy);}
