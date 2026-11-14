/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFIX_CACHE_H
#define MODELOS_PREFIX_CACHE_H
#include "prefix-index.h"
enum mos_prefix_tier {MOS_PREFIX_VRAM,MOS_PREFIX_RAM,MOS_PREFIX_NVME,MOS_PREFIX_TIERS};
enum mos_prefix_phase {MOS_PREFIX_EMPTY,MOS_PREFIX_SAVING,MOS_PREFIX_READY,MOS_PREFIX_MOVING};
/* Exact identities supplied by the admitted provider, never inferred from names
 * or token matches. layout includes tokenizer/precision/positional manifest. */
struct mos_prefix_identity {
 mos_mem_u64 image,model_generation,storage_owner,storage_generation;
 mos_mem_u64 layout,tokenizer,adapter,scope;
};
/* Opaque owner-held Object/extent, NOT an address for the index to dereference.
 * bytes is actual reserved extent size, including the tier's alignment. */
struct mos_prefix_backing {mos_mem_u64 handle,bytes;enum mos_prefix_tier tier;};
struct mos_prefix_cache;
struct mos_prefix_entry {
 struct mos_prefix_cache *cache;
 struct mos_prefix_entry *next;
 const mos_mem_u32 *tokens;
 mos_mem_u64 length,metadata_bytes,payload_bytes,epoch,next_epoch,last_used;
 struct mos_prefix_backing backing,target;
 mos_mem_u32 readers;
 enum mos_prefix_phase phase;
};
struct mos_prefix_cache {
 struct mos_prefix_index index;
 struct mos_prefix_identity identity;
 struct mos_prefix_entry *entries;
 mos_mem_u64 capacity[MOS_PREFIX_TIERS],used[MOS_PREFIX_TIERS],epoch,clock;
};
/* A lease is stable caller storage, must not be copied, and stays live through
 * all restore running/KV/fixup/mapping fences. Candidate != restored cache hit. */
struct mos_prefix_lease {struct mos_prefix_entry *entry;mos_mem_u64 epoch;};
int mos_prefix_cache_init(struct mos_prefix_cache *,struct mos_prefix_node *,mos_mem_u32,
 const struct mos_prefix_identity *,const mos_mem_u64 capacity[MOS_PREFIX_TIERS]);
/* key_bytes is the actual immutable key allocation size. RAM accounts keys,
 * entry metadata, cache+node arena AND any RAM snapshot. Backing already belongs
 * to the provider. Index insertion/budget failures leave the entry untouched.
 * Provider holds source writer, destination, keys and Image generation until a
 * terminal fenced save_finish; unknown transfer results must not call finish. */
int mos_prefix_save_begin(struct mos_prefix_cache *,struct mos_prefix_entry *,
 const struct mos_prefix_identity *,const mos_mem_u32 *,mos_mem_u64 length,mos_mem_u64 key_bytes,
 mos_mem_u64 payload_bytes,struct mos_prefix_backing);
int mos_prefix_save_finish(struct mos_prefix_entry *,int fenced_result);
/* Returns 1 candidate, 0 miss or negative error. Retains final prompt input row
 * unless the provider has separately retained logits (not supported here). */
int mos_prefix_acquire(struct mos_prefix_cache *,const struct mos_prefix_identity *,
 const mos_mem_u32 *,mos_mem_u64 prompt_length,struct mos_prefix_lease *);
int mos_prefix_release(struct mos_prefix_lease *);
int mos_prefix_remove(struct mos_prefix_entry *);
/* Move reserves BOTH extents and excludes readers. Caller drives existing
 * CE/NVMe transport. Finish only after terminal fences; fenced failure retains
 * the source and frees target accounting. Caller frees physical storage after
 * the matching finish receipt, not when this metadata method is invoked. */
int mos_prefix_move_begin(struct mos_prefix_entry *,struct mos_prefix_backing);
int mos_prefix_move_finish(struct mos_prefix_entry *,int fenced_result);
/* Policy only: fastest fitting tier; LRU unpinned victim for demotion/eviction.
 * Mechanism and byte transport are independent of this default policy. */
int mos_prefix_choose_tier(const struct mos_prefix_cache *,mos_mem_u64 bytes,mos_mem_u64 extra_ram,
 enum mos_prefix_tier *);
struct mos_prefix_entry *mos_prefix_victim(const struct mos_prefix_cache *,enum mos_prefix_tier);
#endif
