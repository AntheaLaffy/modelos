/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_CHECKPOINT_PLAN_H
#define MODELOS_FLASH_CHECKPOINT_PLAN_H
#include "../mem.h"
/* Flash's original conversation_state.cpp running-state layout. The caller
 * supplies its admitted Image addresses/geometry and holds every source
 * through the actual copy fence. This is NOT positional KV ownership or a
 * cache hit: a separate prefix/lineage proof must keep its K/V cells valid.
 * No inference from ZERO compression spans or token-major byte prefixes. */
struct mos_checkpoint_qsa {
 mos_mem_u64 tail,dead,block_position,pooled;
 mos_mem_u32 max_cells,pooled_rows;
};
struct mos_checkpoint_shape {
 mos_mem_u64 gdn,gdn_layer_bytes,ple,ple_bytes;
 mos_mem_u32 gdn_layers,qsa_layers,index_width,index_block;
 const struct mos_checkpoint_qsa *qsa;
};
enum mos_checkpoint_role {
 MOS_CHECKPOINT_GDN,MOS_CHECKPOINT_PLE,MOS_CHECKPOINT_INDEX_TAIL,
 MOS_CHECKPOINT_INDEX_DEAD,MOS_CHECKPOINT_INDEX_POSITION,MOS_CHECKPOINT_KEY,
 MOS_CHECKPOINT_VALUE,MOS_CHECKPOINT_KEY_SCALE,MOS_CHECKPOINT_VALUE_SCALE,
 MOS_CHECKPOINT_INDEX_POOLED,MOS_CHECKPOINT_PAGE_TABLE
};
struct mos_checkpoint_region {
 mos_mem_u64 address,bytes,offset,mirror;
 mos_mem_u32 role,layer;
};
/* Original immutable Image rows: each [bytes,slot0 VA,...,slotN VA].
 * Empty zero view is identity. Image/Object generations and every writer
 * remain leased through the whole StateCopy. Whole spans must fit one row. */
struct mos_checkpoint_bank {
 const mos_mem_u64 *rows;mos_mem_u64 bytes;
 mos_mem_u32 slots,ranges,selected,reserved;
};
int mos_checkpoint_bank_validate(const struct mos_checkpoint_bank *);
int mos_checkpoint_bank_project(const struct mos_checkpoint_bank *,struct mos_checkpoint_region *,mos_mem_u32);
/* Position zero is the immutable initialized-state version, not a prefix hit.
 * Packed four-byte-aligned running payload, matching the producer's scalar
 * types. DEAD has a restore-only mirror: pooled[tokens/index_block], which
 * must be reconstructed when rewinding. It adds no saved payload bytes.
 * regions==NULL/capacity==0 queries size/count; otherwise emit a whole plan.
 * Invalid shape, overlap/overflow or insufficient capacity writes NOTHING,
 * including count/bytes. All output storage is distinct from all inputs.
 * Planning never submits GPU work, mutates state or proves a cache hit. */
int mos_checkpoint_running_plan(const struct mos_checkpoint_shape *,mos_mem_u64 tokens,
 struct mos_checkpoint_region *regions,mos_mem_u32 capacity,mos_mem_u32 *count,mos_mem_u64 *bytes);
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
 mos_mem_u64 key,value,key_scale,value_scale,pooled;
 const int *page_table;
 mos_mem_u32 logical_pages,physical_slots,page_size,kv_heads,head_dim;
 mos_mem_u32 index_width,index_block,pooled_rows,layer;
 /* Original GPU operand; CPU page_table above is the current planner view. */
 mos_mem_u64 page_table_va;
};
/* Canonical packed payload order is K,V,Kscale,Vscale,completed pooled rows,
 * always by LOGICAL page. Consecutive physical pages coalesce, so different
 * save/restore maps may have different region counts but identical offsets
 * and payload bytes. Four-byte-aligned original page granules are required.
 * Query and whole-validation/no-output-on-error match running_plan. This is
 * a positional payload plan, not a lineage/format/consumed-position proof.
 */
int mos_checkpoint_q8_plan(const struct mos_checkpoint_q8 *,mos_mem_u64 tokens,
 struct mos_checkpoint_region *,mos_mem_u32 capacity,mos_mem_u32 *count,mos_mem_u64 *bytes);
/* Complete Flash version: running state, every main QSA pool, then draft.
 * positional[i] names main layer i; the last pool is draft with no indexer.
 * Position0 has no valid positional cells and uses positional_count0.
 * Nonzero versions require every main layer and the original draft pool.
 * The admitted Image format identity retains original key transforms.
 */
struct mos_checkpoint_layout {
 struct mos_checkpoint_shape running;
 const struct mos_checkpoint_q8 *positional;
 mos_mem_u32 positional_count;
};
/* One canonical logical payload, independent of physical page placement.
 * Whole validation/no-output-on-error match running_plan. Cross-pool aliases
 * fail before output. DEAD restores the uncommitted pooled spare separately.
 * This is byte layout only: provider Commit/copy fences, CPU token history
 * and Image/format identity still govern checkpoint publication and reuse.
 */
int mos_checkpoint_state_plan(const struct mos_checkpoint_layout *,mos_mem_u64 tokens,
 struct mos_checkpoint_region *,mos_mem_u32 capacity,mos_mem_u32 *count,mos_mem_u64 *bytes);
/* Read-only Image schema, generated by serve/image/checkpoint.py. The Image
 * bytes and private decoded-Q8 scratch outlive the bound layout. info validates
 * sizes/running geometry. bind publishes out only on success; private scratch
 * may be changed on failure. Neither API moves bytes or creates a Commit. */
struct mos_checkpoint_schema_info {mos_mem_u64 context;mos_mem_u32 bytes,qsa_count,positional_count,reserved;};
int mos_checkpoint_schema_info(const void *,mos_mem_u64,struct mos_checkpoint_schema_info *);
/* Charged metadata after an existing owner prefix, for one consumed
 * position. Region capacity permits every prefix page to be a separate
 * physical run. Payload bytes are exact logical storage, independent of
 * residency/maps. map_bytes includes complete current main/draft tables.
 * This query neither reads live maps nor proves snapshot readiness. */
struct mos_checkpoint_schema_workspace {
 mos_mem_u64 q8,regions,bytes;mos_mem_u32 region_capacity,positional_capacity;
 mos_mem_u64 map_bytes,payload_bytes;
};
int mos_checkpoint_schema_workspace(const void *,mos_mem_u64,mos_mem_u64 prefix,
 mos_mem_u64 tokens,struct mos_checkpoint_schema_workspace *);
int mos_checkpoint_schema_bind(const void *,mos_mem_u64,struct mos_checkpoint_q8 *,mos_mem_u32 capacity,
 struct mos_checkpoint_layout *);

/* Current CPU page maps, held after their real mapping/read fence. The
 * descriptor covers every logical page; only the consumed prefix is planned.
 * Views and their backing are retained through the actual save/restore Op. */
struct mos_checkpoint_live_map {const int *pages;mos_mem_u32 count,reserved;};
/* Provider entry point: version0 requires no maps. Every nonzero version
 * requires one current map per main/draft pool. There is NO initial-map
 * fallback: views into the immutable schema are rejected. Same canonical
 * planner/payload; scratch is private and MAY change on failure, while
 * regions/count/bytes publish only on success. Declared output/scratch extents
 * are disjoint from schema, views and maps. This does not create a Commit,
 * perform a transfer or prove that the caller's mapping fence completed. */
int mos_checkpoint_schema_plan(const void *,mos_mem_u64,
 struct mos_checkpoint_q8 *,mos_mem_u32 capacity,
 const struct mos_checkpoint_live_map *,mos_mem_u32 map_count,mos_mem_u64 tokens,
 struct mos_checkpoint_region *,mos_mem_u32 region_capacity,mos_mem_u32 *count,mos_mem_u64 *bytes);

/* Source table readback for the admitted main/draft layout. Packed logical
 * CPU map payload, one region per pool, using the ORIGINAL GPU table operand.
 * CPU page_table views need not yet exist and are not read. Send this plan
 * through the existing CE SAVE transport to independent owner-held RAM.
 * Only its actual terminal read/mapping fence permits LiveMap use.
 * Query/no-output-on-error match state_plan; initial-only layouts yield0. */
int mos_checkpoint_map_plan(const struct mos_checkpoint_layout *,
 struct mos_checkpoint_region *,mos_mem_u32 capacity,mos_mem_u32 *count,mos_mem_u64 *bytes);

/* After the actual table-readback fence, borrow its independent RAM in Q8
 * scratch. No table contents are read here; state_plan checks the consumed
 * prefix's residency/injectivity. Exact in-place Layout/Q8 binding is allowed.
 * Partial overlap, short/unaligned RAM or short scratch leaves out unchanged;
 * scratch is private staging. Source/Image/RAM owners outlive the result.
 * This does not wait for or establish any hardware/mapping fence. */
int mos_checkpoint_maps_bind(const struct mos_checkpoint_layout *,
 const void *ram,mos_mem_u64 bytes,struct mos_checkpoint_q8 *,mos_mem_u32 capacity,
 struct mos_checkpoint_layout *);

/* Initialized version only, after its real readback fence. Compare actual
 * copied table words to the immutable Image maps before binding CPU views.
 * Expected maps are disjoint from readback RAM and outputs. Mismatch returns
 * -EIO without publishing out. Later bank versions use maps_bind and their
 * own current-map/Commit lineage, never this initialization comparison. */
int mos_checkpoint_initial_maps_bind(const struct mos_checkpoint_layout *,
 const void *ram,mos_mem_u64 bytes,struct mos_checkpoint_q8 *,mos_mem_u32 capacity,
 struct mos_checkpoint_layout *);
#endif
