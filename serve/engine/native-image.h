/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_MODEL_IMAGE_H
#define MODELOS_NATIVE_MODEL_IMAGE_H
/* Input byte offsets, never GPU addresses. Include after u8/u32/u64 types. */
struct mos_native_model_header {
    u8 magic[8];
    u32 version, header_bytes;
    u64 bytes, weights_offset, weights_bytes, rope_offset, rope_bytes;
    u64 programs_offset, programs_bytes;
    u8 reserved_weights[32], reserved_rope[32], reserved_programs[32];
    u32 tensors, programs;
    u32 attention_backend, attention_maximum; /* 1=Triton, source split policy */
    u8 reserved_numerical[32];
} __attribute__((packed));
struct mos_native_tensor_source {
    const char *name;
    u64 offset, bytes;
    u32 rows, columns, dtype; /* 0=BF16,1=F32 */
};
struct mos_native_program_source {
    const char *role, *entry;
    u64 offset, bytes;
    u32 max_sequences, dynamic_shared, function_only;
    const char *origin; /* original module/file identity; NULL for legacy inputs */
};
#endif
