/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_GPU_NATIVE_H
#define MODELOS_GPU_NATIVE_H
/* Include after the platform's u8/u32/u64/size_t definitions. All output is
 * caller-owned CPU staging memory. Publish to owned GPU mappings only after a
 * zero return; failed preparation may have modified staging bytes. */
struct mos_native_argument { const u8 *data; size_t bytes; };
struct mos_native_windows { u64 shared, local; };
struct mos_native_bank { u64 address; u32 bytes; };
struct mos_native_prepared {
    u64 program;
    size_t image_bytes, constant0_bytes;
    u32 code_bytes, registers, shared_section_bytes, local_bytes;
    u32 parameter_base, parameter_bytes;
    struct mos_native_bank constants[8];
};
struct mos_native_launch {
    u64 program;
    u32 code_bytes, registers, shared_bytes, local_bytes;
    u32 grid[3], block[3];
    struct mos_native_bank constants[8];
    u64 release_address;
    u32 release_value;
};
/* Pointers must be valid and disjoint. Objects and mappings remain leased
 * through the last GPU release. __assertfail-dependent modules need the Rust
 * load_with entry instead of this simple two-kernel preparation path. */
int mos_native_prepare(const u8 *cubin, size_t cubin_bytes,
                       const u8 *name, size_t name_bytes,
                       u64 program_va, u8 *image, size_t image_capacity,
                       u64 constant_va, u8 *constant0, size_t constant_capacity,
                       const struct mos_native_argument *args, size_t argc,
                       const struct mos_native_windows *windows,
                       struct mos_native_prepared *prepared);
/* Populates bank0 blockDim/gridDim and QMD geometry from the same Launch. */
int mos_native_qmd(const struct mos_native_launch *, u32 qmd[96],
                   u8 *constant0, size_t constant0_bytes);
int mos_native_pushbuffer(u64 qmd_address, u32 push[8]);
#endif
