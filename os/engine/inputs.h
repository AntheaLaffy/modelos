/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ENGINE_INPUTS_H
#define MODELOS_ENGINE_INPUTS_H
#include "../mem/placement/placement.h"
struct mos_input_lease {mos_mem_u64 key,epoch;};
struct mos_inputs {struct mos_group *group;struct mos_input_lease *leases;mos_mem_u32 count,capacity;};
#ifdef __cplusplus
extern "C" {
#endif
int mos_inputs_begin(struct mos_inputs *,struct mos_group *,const mos_mem_u32 *keys,
 mos_mem_u32 count,mos_mem_u64 base,struct mos_input_lease *records,mos_mem_u32 capacity);
/* 1 only after every compute/CPU/transfer user fenced, or admission rollback. */
int mos_inputs_end(struct mos_inputs *,mos_mem_u32 fenced);
#ifdef __cplusplus
}
#endif
#endif
