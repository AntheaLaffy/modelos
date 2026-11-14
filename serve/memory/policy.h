/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MEMORY_POLICY_H
#define MODELOS_MEMORY_POLICY_H
#include "../../os/mem/placement/placement.h"
#ifndef __KERNEL__
#include <stdbool.h>
#endif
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
/* One Instance's policy: the hooks, their state and the knobs the mechanisms
 * read. Set between Steps through the control path; the defaults come from the
 * Image (serve/image/policy.h), so a policy changes behaviour with no rebuild. */
struct mos_policy_table;
struct mos_policy_hooks {
 int (*fill)(void *,const struct mos_policy_view *,mos_mem_u32 *,mos_mem_u64,mos_mem_u64 *);
 /* observe folds this Step's routed counts into the policy's scores; 1 means a
  * plan is due and the mechanism calls plan() until it returns 0. */
 int (*observe)(struct mos_policy_table *,const struct mos_policy_view *,
                const struct mos_policy_observation *,mos_mem_u64);
 /* plan returns one move (1), nothing more (0) or a negative error. */
 int (*plan)(struct mos_policy_table *,const struct mos_policy_view *,mos_mem_u64 copy_budget,
             struct mos_policy_row *,mos_mem_u64 rows,struct mos_policy_move *);
 int (*route)(void *,const struct mos_policy_costs *,enum mos_select_variant *);
 int (*batch)(void *,const struct mos_policy_request *,mos_mem_u64,mos_mem_u32 *,mos_mem_u64,mos_mem_u64 *);
};
/* One candidate/victim pair of Strata's adaptive tier (generate.cpp adapt()):
 * `candidate` is the mechanism's entry index, `key` the residency key the
 * scores are held under, `slot` the victim. */
struct mos_strata_pair {mos_mem_u64 gain;mos_mem_u32 candidate,slot,key;};
struct mos_strata_policy_config {
 mos_mem_u32 interval,interval_slots,swaps,decay_numerator,decay_denominator;
 mos_mem_u64 floor,floor_slots,min_gain;
};
/* One Instance's adaptive tier: the score table it decays plus ranking scratch
 * owned by the Instance, so the policy allocates nothing. */
struct mos_strata_policy_state {
 const struct mos_strata_policy_config *config;
 mos_mem_u64 *scores,score_count;
 mos_mem_u32 *candidates,*candidate_indices,*victims,*order;
 mos_mem_u64 candidate_capacity,victim_capacity;
 struct mos_strata_pair *pairs,*chosen;mos_mem_u64 pair_capacity;
 mos_mem_u64 pair_count,pair_cursor;
 mos_mem_u32 windows;bool slot_windows;
};
struct mos_policy_table {
 const struct mos_policy_hooks *hooks;void *state;
 const char *name;                    /* the policy a results line records */
 /* The policy's scoring of a resident key, for the score-based mechanism. */
 const void *score_context;mos_mem_u64 (*score)(const void *,mos_mem_u64);
 mos_mem_u64 min_gain;               /* smallest gain a score-based plan may take */
 /* Knobs. Zero: the policy's own default applies. */
 mos_mem_u32 tier_interval;          /* Steps between plans */
 mos_mem_u32 tier_interval_slots;    /* the same while slot windows run */
 mos_mem_u32 swap_budget;            /* moves one plan may keep */
 mos_mem_u64 tier_floor;             /* score a candidate needs to move */
 mos_mem_u32 move_limit;             /* moves the mechanism runs per plan */
 mos_mem_u32 cpu_share_permille;     /* prompt: of the non-resident Experts a layer routes to, this many go to the CPU pool */
 mos_mem_u32 cpu_task_wave;          /* CPU Expert tasks in flight (the worker cores used) */
 mos_mem_u32 use_copy_channel;       /* prompt Expert copies on the copy engine */
 mos_mem_u32 prefill_resident_prefix; /* prompt: chain resident groups before streamed groups */
 bool observe_each_step;              /* the mechanism hands over every Step's counts */
 mos_mem_u32 windows;                /* Steps this policy has observed */
 bool slot_windows;                  /* the current Steps are slot windows */
};
/* Owner-side handoff on a drained Step. Scores belong to the policy; these
 * residency counters contain only routing not handed to it yet. Interval
 * policies keep accumulating until their hook is due. */
static inline int mos_policy_observe_group(struct mos_policy_table *t,
 const struct mos_policy_view *view,struct mos_policy_observation *observations,
 mos_mem_u64 capacity,mos_mem_u32 interval)
{
 if(!t||!view||!view->group||!view->group->table||!observations)return -22;
 const struct mos_group *g=view->group;
 if(capacity<g->count)return -28;
 t->windows++;
 if(!t->hooks||!t->hooks->observe)return 0;
 if(!t->observe_each_step&&(!interval||t->windows%interval))return 0;
 mos_mem_u64 count=0;
 for(mos_mem_u64 key=0;key<g->count;key++) {
  struct mos_residency *r=g->table+key;
  if(!r->observed)continue;
  observations[count++]=(struct mos_policy_observation){.key=key,.count=r->observed};
  r->observed=0;
 }
 return t->hooks->observe(t,view,observations,count);
}
#ifdef __cplusplus
extern "C" {
#endif
/* Policies keep their own scores, separate from the residency mechanism.
 * Q32 routing counts preserve fractional history without owner-core FP. */
enum mos_placement_policy { MOS_POLICY_FREQUENCY, MOS_POLICY_LRU, MOS_POLICY_STATIC, MOS_POLICY_STRATA };
/* The Instance policy table's fields the control path sets (item 3b). */
enum mos_policy_knob { MOS_POLICY_KNOB_INTERVAL=1,MOS_POLICY_KNOB_INTERVAL_SLOTS,MOS_POLICY_KNOB_SWAP_BUDGET,
 MOS_POLICY_KNOB_MOVE_LIMIT,MOS_POLICY_KNOB_TIER_FLOOR,MOS_POLICY_KNOB_CPU_SHARE,
 MOS_POLICY_KNOB_CPU_WAVE,MOS_POLICY_KNOB_COPY_CHANNEL,MOS_POLICY_KNOB_RESIDENT_PREFIX };
const struct mos_policy_hooks *mos_policy_find(mos_mem_u32);
/* The two hooks every table carries. `route` picks the cheapest tier whose
 * cost is measured (a zero latency is unknown, not free) and the mechanism
 * writes its answer to the member's `preferred`; `batch` returns the rows and
 * chunk a Step takes, never zero. `mos_policy_find` returns a table with both
 * set, so a mechanism calls through the table and not these names. */
int mos_policy_route_cheapest(void *,const struct mos_policy_costs *,enum mos_select_variant *);
int mos_policy_batch_work(void *,const struct mos_policy_request *,mos_mem_u64,mos_mem_u32 *,
 mos_mem_u64,mos_mem_u64 *);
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
int mos_policy_frequency_observe(struct mos_policy_table *,const struct mos_policy_view *,
 const struct mos_policy_observation *,mos_mem_u64);
int mos_policy_score_plan(struct mos_policy_table *,const struct mos_policy_view *,mos_mem_u64,
 struct mos_policy_row *,mos_mem_u64,struct mos_policy_move *);
/* Strata's adaptive tier (generate.cpp adapt()): every routed entry adds one
 * to its Expert's usage; every interval-th Step, in each layer the
 * non-resident Experts with usage >= floor, best first, replace the layer's
 * least used resident ones while the gain stays >= min_gain; the largest
 * swap_budget gains run, then usage decays by the config's ratio. */
int mos_policy_strata_observe(struct mos_policy_table *,const struct mos_policy_view *,
 const struct mos_policy_observation *,mos_mem_u64);
int mos_policy_strata_plan(struct mos_policy_table *,const struct mos_policy_view *,mos_mem_u64,
 struct mos_policy_row *,mos_mem_u64,struct mos_policy_move *);
#ifdef __cplusplus
}
#endif
#endif
