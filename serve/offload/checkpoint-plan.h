/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_CHECKPOINT_PLAN_H
#define MODELOS_FLASH_CHECKPOINT_PLAN_H
#include "../core/strata-cpu.h"
/* Flash's original conversation_state.cpp running-state layout. The caller
 * supplies its admitted Image addresses/geometry and holds every source
 * through the actual copy fence. This is NOT positional KV ownership or a
 * cache hit: a separate prefix/lineage proof must keep its K/V cells valid.
 * No inference from ZERO compression spans or token-major byte prefixes. */
struct mos_checkpoint_qsa {
 mos_u64 tail,dead,block_position,pooled;
 mos_u32 max_cells,pooled_rows;
};
struct mos_checkpoint_shape {
 mos_u64 gdn,gdn_layer_bytes,ple,ple_bytes;
 mos_u32 gdn_layers,qsa_layers,index_width,index_block;
 const struct mos_checkpoint_qsa *qsa;
};
enum mos_checkpoint_role {
 MOS_CHECKPOINT_GDN,MOS_CHECKPOINT_PLE,MOS_CHECKPOINT_INDEX_TAIL,
 MOS_CHECKPOINT_INDEX_DEAD,MOS_CHECKPOINT_INDEX_POSITION
};
struct mos_checkpoint_region {
 mos_u64 address,bytes,offset,mirror;
 mos_u32 role,layer;
};
/* Packed four-byte-aligned running payload, matching the producer's scalar
 * types. DEAD has a restore-only mirror: pooled[tokens/index_block], which
 * must be reconstructed when rewinding. It adds no saved payload bytes.
 * regions==NULL/capacity==0 queries size/count; otherwise emit a whole plan.
 * Invalid shape, overlap/overflow or insufficient capacity writes NOTHING,
 * including count/bytes. All output storage is distinct from all inputs.
 * Planning never submits GPU work, mutates state or proves a cache hit. */
int mos_checkpoint_running_plan(const struct mos_checkpoint_shape *,mos_u64 tokens,
 struct mos_checkpoint_region *regions,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes);
#endif
