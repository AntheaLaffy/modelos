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
 MOS_CHECKPOINT_INDEX_DEAD,MOS_CHECKPOINT_INDEX_POSITION,MOS_CHECKPOINT_KEY,
 MOS_CHECKPOINT_VALUE,MOS_CHECKPOINT_KEY_SCALE,MOS_CHECKPOINT_VALUE_SCALE,
 MOS_CHECKPOINT_INDEX_POOLED
};
struct mos_checkpoint_region {
 mos_u64 address,bytes,offset,mirror;
 mos_u32 role,layer;
};
/* Position zero is the immutable initialized-state version, not a prefix hit.
 * Packed four-byte-aligned running payload, matching the producer's scalar
 * types. DEAD has a restore-only mirror: pooled[tokens/index_block], which
 * must be reconstructed when rewinding. It adds no saved payload bytes.
 * regions==NULL/capacity==0 queries size/count; otherwise emit a whole plan.
 * Invalid shape, overlap/overflow or insufficient capacity writes NOTHING,
 * including count/bytes. All output storage is distinct from all inputs.
 * Planning never submits GPU work, mutates state or proves a cache hit. */
int mos_checkpoint_running_plan(const struct mos_checkpoint_shape *,mos_u64 tokens,
 struct mos_checkpoint_region *regions,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes);
/* Original Q8 append/gather layout [physical page][head][cell][dim], scales
 * are FP16 per64values. page_table is the actual owner-held CPU page map,
 * not a presumed identity. All prefix pages must be resident and exclusive;
 * a negative/non-injective map needs its backing restored before planning.
 * Caller supplies admitted payload extents via physical_slots/geometry.
 * Draft has pooled/index fields zero; main pooled excludes its moving spare
 * (running DEAD restores that separately). No page-table contents are saved
 * into a different bank: restore uses that bank's own authoritative map.
 */
struct mos_checkpoint_q8 {
 mos_u64 key,value,key_scale,value_scale,pooled;
 const int *page_table;
 mos_u32 logical_pages,physical_slots,page_size,kv_heads,head_dim;
 mos_u32 index_width,index_block,pooled_rows,layer;
};
/* Canonical packed payload order is K,V,Kscale,Vscale,completed pooled rows,
 * always by LOGICAL page. Consecutive physical pages coalesce, so different
 * save/restore maps may have different region counts but identical offsets
 * and payload bytes. Four-byte-aligned original page granules are required.
 * Query and whole-validation/no-output-on-error match running_plan. This is
 * a positional payload plan, not a lineage/format/consumed-position proof.
 */
int mos_checkpoint_q8_plan(const struct mos_checkpoint_q8 *,mos_u64 tokens,
 struct mos_checkpoint_region *,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes);
/* Complete Flash version: running state, every main QSA pool, then draft.
 * positional[i] names main layer i; the last pool is draft with no indexer.
 * Position0 has no valid positional cells and uses positional_count0.
 * Nonzero versions require every main layer and the original draft pool.
 * The admitted Image format identity retains original key transforms.
 */
struct mos_checkpoint_layout {
 struct mos_checkpoint_shape running;
 const struct mos_checkpoint_q8 *positional;
 mos_u32 positional_count;
};
/* One canonical logical payload, independent of physical page placement.
 * Whole validation/no-output-on-error match running_plan. Cross-pool aliases
 * fail before output. DEAD restores the uncommitted pooled spare separately.
 * This is byte layout only: provider Commit/copy fences, CPU token history
 * and Image/format identity still govern checkpoint publication and reuse.
 */
int mos_checkpoint_state_plan(const struct mos_checkpoint_layout *,mos_u64 tokens,
 struct mos_checkpoint_region *,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes);
#endif
