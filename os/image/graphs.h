/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_GRAPHS_H
#define MODELOS_IMAGE_GRAPHS_H
#include "../../serve/offload/graph.h"
enum mos_image_program_kind {
 MOS_IMAGE_PROGRAM_WINDOW, MOS_IMAGE_PROGRAM_WINDOW_SLOTS,
 MOS_IMAGE_PROGRAM_DRAFT_PROMPT, MOS_IMAGE_PROGRAM_DRAFT
};
struct mos_image_wait {mos_u32 producer,consumer,publication,mode;mos_u64 flag;mos_u32 value,reserved;};
struct mos_image_graph {
 mos_u32 kind,rows,counters;const struct mos_strata_frame_source *source;
 const struct mos_strata_counter_binding *counter;
 const struct mos_strata_graph_fence *fence;const mos_u32 *fence_of;
 const struct mos_image_wait *waits;mos_u32 wait_count;const mos_u32 *ranks;
};
struct mos_image_context {
 mos_u64 local_window,shared_window,local_bytes,valid_bytes,pool_bytes;
 mos_u32 local_size_hi,local_size_lo,local_count,qmd_version,spa_version,
 texture_version,header_limit,sampler_limit;
};
struct mos_image_graphs {
 const struct mos_image_context *context;const struct mos_image_graph *templates;
 mos_u32 count,max_publications,max_counters,max_waits;
};
struct mos_image_graph_abi {mos_u32 submissions,fences,counters,waits;};
struct mos_image_graph_workspace {
 mos_u64 tables,submissions,fences,counters,waits,selected,end;
};
int mos_image_graph_bind(const void *,mos_u64,void *,mos_u64,struct mos_image_graphs *);
#endif
