/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_VLLM_PLAN_H
#define MODELOS_NATIVE_VLLM_PLAN_H
/* CPU-only key for one loaded owner's immutable decode bindings. Token IDs,
 * positions and page contents are deliberately absent: actual metadata is
 * validated and transferred before every lookup. No GPU-owned QMD is cached. */
struct source_vllm_plan_key {
    struct mos_vllm8b_step_v1 step;
    struct mos_vllm8b_layer_v1 layers[36];
    struct mos_vllm8b_loaded_v2 bank[20];
    u64 storage_owner,generation;
    bool kernel_times;
};
#endif
