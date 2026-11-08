/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MEMORY_MOVE_H
#define MODELOS_MEMORY_MOVE_H
#include "placement.h"
/* The device owner reserves physical destinations in ObjectMemory before
 * begin. It submits the entire set as a copy Op, overlaps unrelated compute,
 * and calls finish only after its data AND mapping fences. Neither function
 * manufactures a device fence. Items and both backings outlive that fence. */
struct mos_move_item {struct mos_group *group;mos_mem_u64 key;struct mos_residency target;};
struct mos_move_op {struct mos_move_item *items;mos_mem_u64 count;int active,result;};
#ifdef __cplusplus
extern "C" {
#endif
int mos_move_begin(struct mos_move_op *,struct mos_move_item *,mos_mem_u64 count);
/* A fenced error leaves old locations intact. An uncertain device error must
 * retain the active Op and both backings, rather than call this function. */
int mos_move_finish(struct mos_move_op *,int fenced_result);
#ifdef __cplusplus
}
#endif
#endif
