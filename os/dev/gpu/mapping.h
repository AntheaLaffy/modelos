/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_GPU_MAPPING_H
#define MODELOS_GPU_MAPPING_H
#include "../../mem/mem.h"
struct mos_gpu_mapping_view {struct mos_object_id object;mos_mem_u64 va,bytes,granule,ticket;};
/* Serialize with the GPU owner and retain the exact ticket. Only fenced Live
 * mapping returns0; pending=-11, stale=-116 leave output unchanged. This
 * actual identity must be checked before trusting an Image's nominal alias. */
int mos_role_gpu_mapping_view(mos_mem_u64 ticket,struct mos_gpu_mapping_view *);
#endif
