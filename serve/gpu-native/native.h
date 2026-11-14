/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_GPU_NATIVE_H
#define MODELOS_GPU_NATIVE_H
/* Include after the platform's u8/u32/u64/size_t definitions. All output is
 * caller-owned CPU staging memory. Publish to owned GPU mappings only after a
 * zero return; failed preparation may have modified staging bytes. */
struct mos_native_argument { const u8 *data; size_t bytes; };
struct mos_native_argmax { u64 input, output; u32 rows, columns; };
/* Source-defined BF16 argmax: grid rows, block256, static shared64B and no
 * dynamic shared/local/workspace/counter memory. Retain both complete extents. */
int mos_native_argmax_parameters(const struct mos_native_argmax *, u8 parameters24[24]);
/* CAB5 copy uses mapped virtual extents. Keep all bindings and the exclusive
 * channel lease through actual GPU release; aliases must not overlap. */
struct mos_native_dma { u64 source, destination, release; u32 bytes, value; };
int mos_native_dma_pushbuffer(const struct mos_native_dma *, u32 *words17);
/* Ordered batch, one final SYS release from the last descriptor. capacity is
 * in words. No intermediate descriptor completion is published. */
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *,size_t count,
 u32 *,size_t capacity,size_t *written);
int mos_native_dma_batch_pipelined_pushbuffer(const struct mos_native_dma *,size_t count,
 u32 *,size_t capacity,size_t *written);
struct mos_native_symbol { const u8 *name; size_t name_bytes; u64 address; };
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
/* Private state: access through the functions below; no independent FIFO code.
 * Several Ops may be in flight in FIFO order, so each keeps its own release
 * word and retires on its own poll; `depth` bounds them by the channel's
 * inheritable FIFO entries. */
#define MOS_NATIVE_IN_FLIGHT 4
struct mos_native_pending {u64 ticket;u32 *release;u32 value;u64 push;u32 words;};
struct mos_native_channel {
    struct mos_native_channel_aliases aliases;
    u32 put;
    u64 next;
    struct mos_native_pending pending[MOS_NATIVE_IN_FLIGHT];
};
int mos_native_requirements(const u8 *, size_t, const u8 *, size_t,
                            struct mos_native_prepared *);
/* Module residency is independent of launch arguments. Offsets name defined
 * executable functions in that same module, never guessed GPU addresses. */
int mos_native_module_bytes(const u8 *, size_t, size_t *);
int mos_native_function_offset(const u8 *, size_t, const u8 *, size_t, size_t *);
/* External bindings name actual owner-loaded functions with leases retained
 * through every dependent launch. Unresolved imports, duplicate bindings
 * and invalid target addresses fail. Stage bytes may be partial on error; do not publish them. */
int mos_native_load(const u8 *, size_t, u64 program_va, u8 *, size_t,
                    const struct mos_native_symbol *, size_t);
int mos_native_bind(const u8 *, size_t, const u8 *, size_t, u64 program_va,
                    u64 constant_va, u8 *constant0, size_t constant_capacity,
                    const struct mos_native_argument *, size_t,
                    const struct mos_native_windows *, struct mos_native_prepared *);
/* Load/validate the immutable entry template once. Rebind a fresh flat block
 * from the semantic parameter factories each round; no captured parameters
 * or cached Step graph. All object/descriptor lifetimes remain owner-held. */
int mos_native_entry_template(const u8 *,size_t,const u8 *,size_t,u64,u64,u8 *,size_t,
                              const struct mos_native_windows *,struct mos_native_prepared *);
int mos_native_rebind(const struct mos_native_prepared *,u64,u8 *,size_t,const u8 *,size_t,
                      const struct mos_native_windows *,struct mos_native_prepared *);
/* Requires the platform's exclusive lease and actual GPU completion fences
 * for every earlier submission. Does not infer idleness from USERD GPGet.
 * After init only one Op may be pending; its actual release restores credit. */
int mos_native_channel_init(struct mos_native_channel *, const struct mos_native_channel_aliases *);
int mos_native_post(struct mos_native_channel *, u64 push, u32 words,
                    u32 *release, u32 value, u64 *ticket);
int mos_native_poll(struct mos_native_channel *, u64 ticket);
u32 mos_native_put(const struct mos_native_channel *);
/* Pointers must be valid and disjoint. Objects and mappings remain leased
 * through the last GPU release. Modules with external imports must use
 * mos_native_load with explicit bindings, then mos_native_bind. */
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
/* Reuse a pristine per-kernel QMD from mos_native_qmd(), never a descriptor
 * modified by chaining/profiling/hardware. Geometry/resources/programs and
 * nonzero banks keep their leases. Rebind fresh bank0 address and release,
 * writing geometry into bank0 and 96 words into disjoint fresh staging.
 * All regions are valid/aligned/disjoint and retained through completion. */
int mos_native_qmd_reuse(const u32 prototype[96],u64 bank0,u32 release,
                         u32 qmd[96],u8 *constant0,size_t constant0_bytes);
/* Adjacent compute dependency, published only after both complete QMDs are
 * uploaded. The producer's own release is replaced by hardware dependent0;
 * the chain tail keeps its SYS release for copy/CPU consumers. No live edits. */
/* Programs and every constant bank stay immutable through the chain. All
 * uploads precede the root's instruction/constant cache refresh; dependents
 * reuse cached code/constants. Shader data is still invalidated.
 * Consumer staging is disjoint. RAM-producing dependencies require1; GPU-only
 * dependencies use0. Both retain a CWD barrier and the tail's SYS release. */
int mos_native_chain_qmd(u32 producer_qmd[96],u64 consumer_qmd_va,
                          u32 consumer_qmd[96],u32 system_dependency);
/* Real owned/mapped backing; retain through the channel's last local user.
 * Sizing uses conservative architectural bounds, never a guessed free pool. */
struct mos_native_local {u64 address,bytes;u32 bytes_per_thread,tpc_slots;};
int mos_native_qmd_with_local(const struct mos_native_launch *,const struct mos_native_local *,
                              u32 qmd[96],u8 *constant0,size_t constant0_bytes);
int mos_native_local_requirements(u32 bytes_per_thread,u32 tpc_slots,u64 *bytes);
int mos_native_local_pushbuffer(const struct mos_native_local *,u32 push[7]);
int mos_native_pushbuffer(u64 qmd_address, u32 push[8]);
int mos_native_pushbuffer_with_windows(u64 qmd_address,
                                      const struct mos_native_windows *, u32 push[14]);
/* Host acquire-equal for a preceding QMD/CE SYS release. No CPU polling or
 * submission; retain the mapped signal and every dependent object's lease. */
int mos_native_acquire_pushbuffer(u64 signal_va,u32 value,u32 push[6]);
/* External producer flag: CIRC_GEQ with SWITCH_TSG; full57-bit mapped VA.
 * Flag AND target stay in0..2^31 for the fenced window; target is nonzero.
 * Consumer root must retain its SYS barrier. No submission/fence completion,
 * flag/producer/consumer leases remain owned through the real final fence. */
int mos_native_acquire_external_pushbuffer(u64 signal_va,u32 value,u32 push[6]);
int mos_native_timestamp_pushbuffer(u64 signal_va,u32 push[8]);
int mos_native_secondary_release(u32 qmd[96],u64 signal_va,u32 value,u32 timestamp);
/* Wait-edge lowering in fresh, disjoint CPU staging. The owner admits
 * unchanged plain-wait code/CB operands and topological publication ownership.
 * Every signal/flag/program/consumer lease survives the final MODEL+CPU fence.
 * Original wait QMD bytes remain unchanged and its kernel is not scheduled;
 * FE continues its single side-effect-free outgoing edge after the acquire. */
/* mode0 SCHEDULE/counter0; mode1 DECREMENT/counter2 requires exactly one
 * original PCASC7 arrival in this publication. Its load/arrival are omitted:
 * publication order plus the producer gate preserve both dependencies. */
struct mos_native_wait_cut {u32 producer,consumer;u64 flag;u32 value,mode;};
/* One patch: producer's actual SYS completion, then external GEQ readiness.
 * Retained through the full Program fence; timestamps are GPU clock ns.
 * Ready/done must both be 1 before start_ns/end_ns are observations. */
struct mos_native_patchpoint {u32 ready,reserved_start;u64 start_ns;u32 done,reserved_end;u64 end_ns;};
#define MOS_NATIVE_WAIT_WORDS 34U
/* ranks has count bounded CPU rank values. Every enabled edge must increase
 * rank, as must consumer order in cuts. Checked before writes, no QMD moves.
 * The rank mapping is immutable, disjoint from all other extents. */
int mos_native_wait_chain_ranked(u8 *qmds,u32 count,u64 qmd_va,u32 *commands,
 size_t used,size_t capacity,u8 *signals,size_t signal_bytes,u64 signal_va,
 const u32 *ranks,const struct mos_native_wait_cut *cuts,size_t cut_count,size_t *words);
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
/* Reduction after a split-K WMMA fence. Same config: source=final output,
 * output=partial workspace. Actual partitions come from K/splits, not the
 * requested split count. Arguments are [0,60] then twenty u64 at64..216;
 * launch block32x16x1. Host scalar mode has no CUDA stack dependencies. */
#define MOS_NATIVE_SPLITK_PARAMETER_BYTES 224
int mos_native_splitk_parameters(const struct mos_native_wmma *, u8 params[224],
                                 u32 grid[3]);
/* Source-defined Qwen BF16 helpers, hidden1024/head128/MLP3072.
 * Binding order: RMS(input,weight,out), ADD_RMS(hidden,residual,weight),
 * QK(qkv,q_weight,k_weight), ROPE(qkv,cos_sin,positions_i64),
 * KV(qkv,k_cache,v_cache,slots_i64), SILU(gate_up,out). */
enum mos_native_helper_kind {
    MOS_NATIVE_RMS=0, MOS_NATIVE_ADD_RMS=1, MOS_NATIVE_QK=2,
    MOS_NATIVE_ROPE=3, MOS_NATIVE_KV=4, MOS_NATIVE_SILU=5
};
struct mos_native_helper {
    u32 kind, rows;
    u64 bindings[5], kv_slots;
    u32 epsilon_bits, reserved;
    u32 hidden_size, intermediate_size, query_heads, kv_heads, head_dim;
};
struct mos_native_helper_launch {
    u8 data[104];
    u32 ranges[5][2], count, grid[3], block[3], dynamic_shared;
};
/* Each range supplies one mos_native_argument to the existing loader.
 * KV slots must be in bounds; original KV cubin still needs __assertfail
 * resolution. No GPU qualification is implied by argument construction. */
int mos_native_helper_parameters(const struct mos_native_helper *,
                                 struct mos_native_helper_launch *);
/* Qwen Triton grouped decode attention: Q16/KV8/head128/MAX_SPLITS8,
 * PAGE_SIZE1, no sink/score modifier/forced splits. Splits and indptr are
 * live device buffers; owner validates row lengths/indices and extents.
 * Do not reuse MAX_NUM_SEQ4 metadata code for B5; metadata is a separate
 * build-side source specialization and must cover all rows. */
struct mos_native_attention {
    u32 rows, reserved;
    u32 query_heads,kv_heads,head_dim;
    u64 qkv, k, v, indptr, indices, mid, lse, splits, uneven, output;
};
struct mos_native_attention_launch {
    u8 data[168];
    u32 ranges[29][2], count, grid[3], block[3], dynamic_shared;
};
int mos_native_attention_parameters(const struct mos_native_attention *, u32 stage,
                                    struct mos_native_attention_launch *);
/* Same engine metadata source, compiled with num_group1 and a sufficient
 * power-of-two MAX_NUM_SEQ. Grid1/block128; dynamic shared comes from the
 * compiler receipt (MAX_NUM_SEQ64 currently needs8B), never assume old0B.
 * By-value ranges: 0:8,8:8,16:4,20:4,24:4,28:4,32:4,40:8,48:8,56:8. */
struct mos_native_metadata {
    u32 rows, max_sequences, device_cores, reserved;
    u64 splits, lengths, uneven;
    u32 query_heads,kv_heads;
};
int mos_native_metadata_parameters(const struct mos_native_metadata *, u8 params[64]);
/* Source-defined Torch helper specializations: BF16 embedding(V151936,D1024),
 * BF16 logits -> FP32, FP32 ArgMaxOps<float> -> first-index i64.
 * Argmax follows ReduceConfig's device cores/thread-limit policy and reports
 * partial/semaphore extents; initialize semaphores to zero before launch.
 * TensorIterator uint32 variant requires signed32 byte offsets. */
enum mos_native_tensor_kind { MOS_NATIVE_EMBEDDING=0, MOS_NATIVE_CAST=1, MOS_NATIVE_ARGMAX=2 };
struct mos_native_tensor {
    u32 kind, rows, device_cores, max_threads_per_sm;
    u64 input, output, weight, workspace, semaphores;
    u32 hidden_size,vocab_size;
};
struct mos_native_tensor_launch {
    u8 data[1064];
    u32 ranges[7][2], count, grid[3], block[3], dynamic_shared;
    u64 workspace_bytes, semaphore_bytes;
};
int mos_native_tensor_parameters(const struct mos_native_tensor *,
                                 struct mos_native_tensor_launch *);
/* Selected _small_copy_kernel int64 contiguous field0 specialization.
 * Own rows*8 bytes in BOTH tensors, even if argmax uses only rows*4 bytes.
 * The source must contain the intended reset data before posting. This is
 * ordinary GPU work, with the same input/output leases and release fence. */
struct mos_native_copy { u64 source, destination; u32 rows, reserved; };
struct mos_native_copy_launch {
    u8 data[112];
    u32 ranges[20][2], count, grid[3], block[3], dynamic_shared;
    u64 bytes;
};
int mos_native_copy_parameters(const struct mos_native_copy *,
                               struct mos_native_copy_launch *);
/* Acceptance fixture: caller must have activated the declared placement and
 * fenced the captured provider. Failure retains objects/channel until reset;
 * do not continue serving after a nonzero return. Build includes tests/gpu_native/fixture.c and
 * generates native-fixture-data.h from the pinned asset bundle. */
/* An unpublished original-kernel Program. Mutable staging and immutable entry
 * templates/argument targets stay owned through the actual completion fence. */
struct mos_native_program_list {u64 used,root;u32 count;u32 *last;};
struct mos_native_program_op {
 const struct mos_native_prepared *prototype;
 const u8 *bank_template,*parameters;
 size_t template_bytes,parameter_capacity;
 u32 parameter_used,grid[3],block[3],dynamic_shared;
 struct mos_native_windows windows;
 struct mos_native_local local;
 u64 release_address;
 u32 release_value,first_root;
};
int mos_native_program_append(struct mos_native_program_list *,u8 *stage,size_t capacity,
 u64 device_va,const struct mos_native_program_op *);
int mos_native_program_root(u64 qmd_va,u32 first,u32 push[8]);

#endif
/* The address the GPU writes when `ticket`'s release completes, and the value
 * it writes; the caller waits on the ADDRESS (mos_role_wait_word). Returns 1
 * with both set, or 0 when the channel has no pending release. */
int mos_native_release_word(const struct mos_native_channel *,unsigned **word,unsigned *value);
