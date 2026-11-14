/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFIX_INDEX_H
#define MODELOS_PREFIX_INDEX_H
#include "../mem.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Owner-serialized exact-token radix tree. Keys are immutable caller storage
 * through remove(). Removal repairs all borrowed representative pointers before
 * returning. Payloads are complete checkpoints, never slices of longer state.
 * Image/layout/adapter/sharing identity belongs to the enclosing cache. */
struct mos_prefix_node {
 const mos_mem_u32 *key;
 mos_mem_u64 length;
 void *value;
 struct mos_prefix_node *parent,*child,*next;
};
struct mos_prefix_index {struct mos_prefix_node root,*free;};
void mos_prefix_index_init(struct mos_prefix_index *,struct mos_prefix_node *,mos_mem_u32 count);
/* At most two arena nodes per key, no heap allocation. Error leaves tree intact.
 * Zero-length keys and NULL payloads are invalid. */
int mos_prefix_index_insert(struct mos_prefix_index *,const mos_mem_u32 *,mos_mem_u64,void *);
/* Maximum dependency-key length to compare; consumed position belongs to the
 * checkpoint value. Result borrows the tree until mutation. */
const struct mos_prefix_node *mos_prefix_index_longest(const struct mos_prefix_index *,
 const mos_mem_u32 *,mos_mem_u64 limit);
void *mos_prefix_index_remove(struct mos_prefix_index *,const mos_mem_u32 *,mos_mem_u64);
#ifdef __cplusplus
}
#endif
#endif
