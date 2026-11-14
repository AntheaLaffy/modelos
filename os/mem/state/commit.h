/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COMMIT_H
#define MODELOS_COMMIT_H
#include "../mem.h"
/* Rust owner ABI. The epoch names this bank version, position is consumed
 * INPUT count, history is committed PLE input history. valid=0 forbids prefix
 * publication after a discontinuous/padded physical-bank write.
 * No emitted-but-unconsumed token is included here. */
struct mos_committed_version {mos_mem_u64 epoch,position;int history[2];mos_mem_u32 valid,reserved;};
struct mos_state_commit {
 struct mos_committed_version *version;const int *tokens;
 mos_mem_u32 rows,keep;mos_mem_u64 position;
};
/* Owner calls only at actual initialized/copy/Commit fences. The complete
 * batch validates before any destination changes. Inputs/outputs are stable
 * disjoint owner storage; functions neither synthesize nor wait for a fence. */
int mos_commit_initialize(struct mos_committed_version *);
int mos_commit_clone(struct mos_committed_version *,const struct mos_committed_version *);
int mos_commit_batch(const struct mos_state_commit *,mos_mem_u32 count);
#endif
