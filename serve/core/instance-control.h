/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_INSTANCE_CONTROL_H
#define MODELOS_INSTANCE_CONTROL_H
#include "core.h"
/* Advance an explicitly quiesced copy. With no live Requests, quiesce()
 * already returns Drained; with live work it first returns Quiescing. */
static inline int mos_copy_park_progress(const struct mos_instance_info *info,bool text_idle)
{
 if((info->state==2||info->state==3)&&text_idle) {
  struct mos_accounting a;int rc=mos_stats_for(info->id,&a);
  return rc?rc:a.live?0:mos_park_for(info->id);
 }
 if(info->state==6||info->state==7) {
  int rc=mos_placement_poll_for(info->id);return rc>0?0:rc;
 }
 return 0;
}
#endif
