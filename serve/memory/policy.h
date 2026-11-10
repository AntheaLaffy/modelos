/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MEMORY_POLICY_H
#define MODELOS_MEMORY_POLICY_H
#include "move.h"
/* Policy runs only on a drained owner between Steps. Select itself never
 * calls a policy. Views borrow the framework's existing counters. */
struct mos_policy_view {
 const struct mos_group *group;
 const mos_mem_u32 *slot_keys,*slot_rows; /* key+1; zero means an empty slot */
 mos_mem_u32 slot_count,candidate_count;
 const void *context;
 int (*candidate)(const void *,mos_mem_u32,mos_mem_u64 *key);
 const void *score_context;
 mos_mem_u64 (*score)(const void *,mos_mem_u64 key);
 mos_mem_u64 min_gain;
};
struct mos_policy_row {mos_mem_u64 age;mos_mem_u32 slot;};
struct mos_policy_move {mos_mem_u64 key;mos_mem_u32 candidate,slot;};
struct mos_policy_observation {mos_mem_u64 key,count,elapsed_ns,bytes;mos_mem_u32 tier,variant;};
struct mos_policy_costs {mos_mem_u64 bytes,latency_ns[4],bytes_per_second[4];mos_mem_u32 variants;};
struct mos_policy_request {mos_mem_u64 request,instance,deadline,work;};
struct mos_policy_hooks {
 int (*fill)(void *,const struct mos_policy_view *,mos_mem_u32 *,mos_mem_u64,mos_mem_u64 *);
 int (*observe)(void *,const struct mos_policy_observation *,mos_mem_u64);
 int (*plan)(void *,const struct mos_policy_view *,mos_mem_u64 copy_budget,
             struct mos_policy_row *,mos_mem_u64 rows,struct mos_policy_move *);
 int (*route)(void *,const struct mos_policy_costs *,enum mos_select_variant *);
 int (*batch)(void *,const struct mos_policy_request *,mos_mem_u64,mos_mem_u32 *,mos_mem_u64,mos_mem_u64 *);
};
#ifdef __cplusplus
extern "C" {
#endif
/* Policies keep their own scores, separate from the residency mechanism.
 * Q32 routing counts preserve fractional history without owner-core FP. */
enum mos_placement_policy { MOS_POLICY_FREQUENCY, MOS_POLICY_LRU, MOS_POLICY_STATIC, MOS_POLICY_STRATA };
const struct mos_policy_hooks *mos_policy_find(mos_mem_u32);
struct mos_frequency_config {
 mos_mem_u32 numerator,denominator,interval,move_limit;
 mos_mem_u64 min_gain;
};
struct mos_frequency_state {
 const struct mos_frequency_config *config;
 mos_mem_u64 *scores,count;
};
mos_mem_u64 mos_policy_recency_score(const void *,mos_mem_u64);
mos_mem_u64 mos_policy_frequency_score(const void *,mos_mem_u64);
int mos_policy_frequency_observe(void *,const struct mos_policy_observation *,mos_mem_u64);
int mos_policy_score_plan(void *,const struct mos_policy_view *,mos_mem_u64,
 struct mos_policy_row *,mos_mem_u64,struct mos_policy_move *);
#ifdef __cplusplus
}
#endif
#endif
