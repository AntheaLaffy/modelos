/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_POLICY_H
#define MODELOS_IMAGE_POLICY_H
#include "../memory/policy.h"
/* Resident-tier preset from the pinned source engine's generate.cpp.
 * Immutable Image data; mutable scores and observations belong to Instances. */
static const struct mos_frequency_config mos_image_frequency_policy={
 .numerator=7,.denominator=10,.interval=4,.move_limit=96,.min_gain=3ULL<<31,
};
/* Strata's adaptive tier, from generate.cpp adapt() and expert_source.cpp:
 * after every 4th window (every 2nd once slot windows run, where each window
 * routes 4 rows), in each layer the non-resident Experts with usage >= 2
 * (>= 1 for slot windows), best first, replace the layer's least used
 * resident ones while the gain stays >= 1.5; the 96 largest gains across
 * layers run, then usage decays by 0.7. Usage is Q32; counts are never reset. */
static const struct mos_strata_policy_config mos_image_strata_policy={
 .interval=4,.interval_slots=2,.swaps=96,.decay_numerator=7,.decay_denominator=10,
 .floor=2ULL<<32,.floor_slots=1ULL<<32,.min_gain=3ULL<<31,
};
/* The knobs the mechanisms read (item 3b): an Instance starts from these and
 * changes any of them through the control path, with no rebuild. */
struct mos_image_policy_knobs {
 mos_mem_u32 kind;                /* enum mos_placement_policy */
 mos_mem_u32 cpu_share_permille;  /* prompt CPU share: 0xFFFFFFFF = the measured split (Strata's `auto`), 0 = off, x = a fixed x/1000. 450 per mille by default: a FIXED share is deterministic (5 of 5 prompts identical across three runs) and 16.3% faster on first token (648 vs 774 ms median, interleaved). The MEASURED split (0xFFFFFFFF) is NOT deterministic: it agreed on 1 of 5, because both c/(c+g) and the candidate count move between runs, and the CPU and GPU round differently. */
 mos_mem_u32 cpu_task_wave;       /* CPU Expert tasks in flight */
 mos_mem_u32 use_copy_channel;    /* prompt copies on the copy-engine channel */
 mos_mem_u32 prefill_resident_prefix; /* experimental grouping; same-Image OFF/ON control */
};
static const struct mos_image_policy_knobs mos_image_policy_knobs={
 .kind=MOS_POLICY_STRATA,
 .cpu_share_permille=450,.cpu_task_wave=64,.use_copy_channel=1,
 .prefill_resident_prefix=0,
};
#endif
