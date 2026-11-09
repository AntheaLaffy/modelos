/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_TRAINING_OBJECTS_H
#define MODELOS_TRAINING_OBJECTS_H
/* Actual64-row Qwen LoRA activation geometry: x plus padded q/v z per layer. */
#define MOS_TRAINING_LOGITS_BYTES (64U*151936U*2U)
#define MOS_TRAINING_LAYER_BYTES (131072U+2U*16384U)
#define MOS_TRAINING_TAPE_BYTES (28U*MOS_TRAINING_LAYER_BYTES)
#define MOS_TRAINING_RECEIPT_BYTES (MOS_TRAINING_LOGITS_BYTES+MOS_TRAINING_TAPE_BYTES)
#define MOS_TRAINING_LOSS_RECEIPT_BYTES (MOS_TRAINING_RECEIPT_BYTES+MOS_TRAINING_LOGITS_BYTES)
#define MOS_TRAINING_HEAD_BYTES (64U*1024U*2U)
#define MOS_TRAINING_HEAD_RECEIPT_BYTES (MOS_TRAINING_LOSS_RECEIPT_BYTES+MOS_TRAINING_HEAD_BYTES)
#define MOS_TRAINING_NORM_INPUTS_BYTES (2U*MOS_TRAINING_HEAD_BYTES)
#define MOS_TRAINING_NORM_RECEIPT_BYTES (MOS_TRAINING_HEAD_RECEIPT_BYTES+MOS_TRAINING_NORM_INPUTS_BYTES)
#define MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES (MOS_TRAINING_NORM_RECEIPT_BYTES+MOS_TRAINING_HEAD_BYTES)
#define MOS_TRAINING_DOWN_GRADIENT_BYTES (64U*3072U*2U)
#define MOS_TRAINING_GATE_UP_BYTES (64U*6144U*2U)
#define MOS_TRAINING_DOWN_RECEIPT_BYTES (MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES+MOS_TRAINING_DOWN_GRADIENT_BYTES+MOS_TRAINING_GATE_UP_BYTES)
#define MOS_TRAINING_SILU_RECEIPT_BYTES (MOS_TRAINING_DOWN_RECEIPT_BYTES+MOS_TRAINING_GATE_UP_BYTES)
#define MOS_TRAINING_GATE_UP_RECEIPT_BYTES (MOS_TRAINING_SILU_RECEIPT_BYTES+MOS_TRAINING_HEAD_BYTES+MOS_TRAINING_NORM_INPUTS_BYTES)
enum mos_training_operand {
    MOS_TRAINING_WEIGHT, MOS_TRAINING_NORM_INPUTS,
    MOS_TRAINING_NORM_GRADIENT, MOS_TRAINING_GATE_UP_GRADIENT,
    MOS_TRAINING_OUTPUT, MOS_TRAINING_PROGRAM_GRADIENT,
    MOS_TRAINING_FORWARD_QKV, MOS_TRAINING_FORWARD_ATTENTION, MOS_TRAINING_WORKSPACE, MOS_TRAINING_TAPE, MOS_TRAINING_PARAMETER, MOS_TRAINING_FIRST_MOMENT, MOS_TRAINING_SECOND_MOMENT
};
struct mos_training_view {const char *name;u32 source,rows,width;u64 bytes,offset;};
struct mos_training_program_binding {u32 parameter,source;u64 offset,bytes;const char *role;};
struct mos_training_launch {
    const char *role;
    const struct mos_native_model_op *op;
    const struct mos_training_program_binding *bindings;
    u32 binding_count;
};
struct mos_training_program {
    const char *role,*receipt;
    const struct mos_training_launch *launches;
    u32 launch_count,rows,width,mutates;
    u64 output_bytes,workspace_bytes;
};
/* Caller-owned opaque Rust Job storage; role binding asserts size/alignment.
 * Exactly112 weight/moment1/moment2 triples. Serialize on the single owner. */
struct mos_training_job { u64 storage[680]; bool bound; };
struct mos_training_initial_parameter {u64 offset,bytes;};
int mos_role_training_bind(u64 *storage,size_t bytes,const struct mos_object_id *ids,size_t count);
int mos_role_training_release(u64 *storage);
/* Diagnostic immutable CPU receipt, held until VM exit like native fixtures.
 * NULL/0 queries whether the first forward has already been retained. */
int mos_native_training_receipt(const u8 *data,size_t bytes,const struct mos_training_program *programs,u32 count,const struct mos_training_view *views,u32 view_count);
#endif
