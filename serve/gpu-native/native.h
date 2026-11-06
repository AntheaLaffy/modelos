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
struct mos_native_channel_aliases {
    u64 *fifo;
    u32 entries;
    u32 *userd;
    size_t userd_bytes;
    u32 *doorbell;
    size_t doorbell_bytes;
    u32 token;
};
/* Private state: access through the functions below; no independent FIFO code. */
struct mos_native_channel {
    struct mos_native_channel_aliases aliases;
    u32 put;
    u64 next, pending_ticket;
    u32 *release;
    u32 value;
};
int mos_native_requirements(const u8 *, size_t, const u8 *, size_t,
                            struct mos_native_prepared *);
/* Requires the platform's exclusive lease and actual GPU completion fences
 * for every earlier submission. Does not infer idleness from USERD GPGet.
 * After init only one Op may be pending; its actual release restores credit. */
int mos_native_channel_init(struct mos_native_channel *, const struct mos_native_channel_aliases *);
int mos_native_post(struct mos_native_channel *, u64 push, u32 words,
                    u32 *release, u32 value, u64 *ticket);
int mos_native_poll(struct mos_native_channel *, u64 ticket);
u32 mos_native_put(const struct mos_native_channel *);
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
/* Witnessed cuBLAS CUTLASS WMMA 16x16x128 TN/align8, alpha=1/beta=0.
 * Splits>1 writes BF16 partial matrices; reduction is a separate launch. */
struct mos_native_wmma {
    u32 rows, columns, inner, splits;
    u64 input, weight, source, output;
};
#define MOS_NATIVE_WMMA_PARAMETER_BYTES 360
#define MOS_NATIVE_WMMA_DYNAMIC_SHARED 16896
int mos_native_wmma_parameters(const struct mos_native_wmma *, u8 params[360],
                               u32 grid[3], u64 *workspace_bytes);
/* Acceptance fixture: caller must have activated the declared placement and
 * fenced the captured provider. Failure retains objects/channel until reset;
 * do not continue serving after a nonzero return. Build includes fixture.c and
 * generates native-fixture-data.h from the pinned asset bundle. */
int mos_native_fixture_run(void);
#endif
