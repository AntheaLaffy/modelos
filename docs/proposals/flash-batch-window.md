# Flash: rows of several requests in one window (proposal from the flash lane, 2026-11-11)

Evidence and a plan for the coordinator's step "rows as data" (design line 77). Nothing here is implemented.

## What the captured window is made of

The window-8 Program (2093 QMDs, `/workspaces/core/mtp-family/family/graphs/image.json`) names 61 distinct kernels.
They were identified by matching each QMD's program address and its first 96 code bytes against the cubin functions
of Strata's own capture run (`/workspaces/build/core-strata/runs/20261111T074843Z-matrix/kernels/module-*.cubin`).

**Row-generic kernels (rows are independent, no session state):** `native_quantize_q8_1`, `bf16_f32_mmvf_multi`,
`gr_up_v4`, `gr_down_v4`, `native_mmvq_il`, `native_mmvq_multi` (all quantisations), `native_q8_1_interleave`,
`native_gu_swiglu`, `native_down_multi`, `route_multi`, `fetch_blobs`, `rebase_ptrs`, `add_hits`, `combine_k10_vec4`,
`scale_rows`, `weighted_rms_norm`, `quantize_q8_1`, `swiglu_quantize`, `fwht256`, `doorbell_publish_res`, the copies,
`k_gate_mul`, `k_add`, `gdn_ab_multi` (per-row gates from per-row inputs). These are ~80% of the 2093 launches and of
the window's time: they serve any mix of rows.

**Session-state kernels (a slot's recurrence, cache or history):**
- GDN: `gdn_conv_l2_multi` (one `hist` pointer), `gdn_step_norm_multi` (state pointer; its `GdnGroups` parameter,
  `state[8]/first[8]/ntok[8]/n`, already lets ONE launch cover several slots' row groups, grid.y = group),
  `gdn_step_commit_layers`, `gdn_conv_commit_layers`.
- QSA / KV: `norm_rope` (positions per row: generic), `block_scores_multi` (+`QsaScoreRows`), `block_topk_cluster`,
  `attn_chunk_pre75` (`QsaAttnPools` by value), `attn_merge_v2`, `kv_append_q8` (`KvHostPools`), indexer `append` /
  `append_layers` (QsaIndexerLayers).
- PLE: `history_advance`, `conv_residual`.
- Output: `sampler_greedy_cluster`, `logits_nonfinite`, `copy_indexed`.

Strata's own `--batch` verify (core/verify.cpp, `batch_rec_`, per-row slot `brow_[t]`) runs the generic kernels ONCE for
all rows and launches the session-state kernels once per slot group on that slot's pointers (GDN also as a single
`gdn_step_norm_groups` launch with STRATA_BATCH_GDN_GROUPS=1; QSA via the `*_slots` variants, STRATA_QSA_SLOTS=1).
It is an eager sequence; the group tables are kernel parameters by value, so a captured graph would bake them.

## What the Image already has

- Five session banks (the capture ran `--batch 4`): slot s state at VA `7efe80000000 - s*0x10000000` (+ drafter and 8 MiB
  families, `strata_slot_ranges` in the generated header). `mos_strata_model_slot()` selects a slot by remapping
  (1.53 ms, outputs identical, g68-g71). For a window serving several slots at once the slots' own VAs would be used
  directly instead: the session-state kernels' pointers then differ by `-s*0x10000000` (session) and the drafter deltas.
- The pointers into session 0 in the control blocks: 924 aligned u64 words in 181 offsets of controls.bin.

## Plan (each step measurable)

1. Window time vs rows: run the existing window Programs with 1 row and 8 rows and compare (the fixed per-layer cost
   decides the gain: g57 window ~10 ms at ~2 rows/window, weights reads ~2.45 ms).
2. A 2-slot window with rows A0 A1 B0 B1: clone every session-state QMD of the window-8 Program per slot (param block copy
   with the session pointers moved by the slot delta, row offset/count/positions patched), generic QMDs unchanged. The QMD
   list and its cb0 copies are built at Image build or at admission from the captured Program (no new capture, no new kernel).
3. Engine: per-slot request state (`flash_*` arrays), a window per Step with the rows of all runnable slots, commit/rollback
   per slot (the MODEL commit already works per window).
4. Measure 4 clients 128/128 against Strata's 255.1 tok/s and 1-row against 4-row window time.

Risk: the captured param blocks carry position/row counters in places the generic parameter map does not name; each
session-state kernel needs its own patch recipe (the kernel list above). The alternative is a batch-mode RM capture of
Strata (4 clients, STRATA_BATCH_GDN_GROUPS=1): heavy and fragile (the earlier row captures aborted).

## Parameter blocks of the session-state kernels (decoded from controls.bin, window-8, one GDN layer)

Kernel parameters start at constant bank 0 offset 0x380; the QMD's bank-0 address is `(w[42]<<6)|((w[43]&0x7ffff)<<38)`
(a QMD record in the payload is an 8-byte header + 96 words). Layer 0 (GDN), pointer words as `A<allocation>+offset`:

- `gdn_ab_multi`: `x, wa, wb, dt, ssm_a, gate(A540+17a7a00), beta, n=0x3000000a00 (h_v=0x30? N), T=8`: row-generic; window buffers A540.
- `gdn_conv_l2_multi`: `hist = A290+0x654200` (session 0 conv history), `qkv = A540+..`, `w`, `h`, `C=10240, qk_heads=32`, `eps`, `t_begin=0`,
  `commit=0`; the row count is the launch's grid.y: Strata's batch path launches it once per slot group on
  `qkv + first*C`, `h + first*C` with that slot's `hist` (core/verify.cpp, batch_rec_).
- `gdn_step_norm_multi`: `state = A290+0x354200`, `hbuf, C, gate, beta, z, gamma(A58), eps, y, h_k, h_v, T=8, n_keep=0, t_out_begin=0, xq=0`
  and a trailing `GdnGroups` (zero = one slot). With `n>0` one launch (grid.y = group) covers several slots:
  `state[i], first[i], ntok[i]`, per group the same arithmetic as separate calls.
So the GDN conv needs one cloned QMD per slot (hist/qkv/h pointers, grid.y), the step needs the group table filled and grid.y = n.
The QSA kernels carry their pools by value (`QsaAttnPools`, `KvHostPools`, `QsaScoreRows`): to be decoded the same way.

## QSA and PLE parameter blocks (same decode), and a simplification

All session pointers sit in the parameter blocks as plain u64 words into the session bank (A290+off): `kv_append_q8`
(k, v, k_scale, v_scale, page table = 5 pointers), `attn_chunk_pre75` (the same 5 inside `QsaAttnPools`), `block_scores_multi`
(pooled, dead), indexer `append` (idx_tail, idx_dead, idx_pooled, idx_block_pos), `history_advance` / `copy_indexed` (PLE
history). `norm_rope`'s `RopeTab` points into the LAST session bank (A294+...): a constant table, identical in all five
sessions (the raw spans are byte-equal), so it is shared, not slot state. Per-row inputs are already data: positions
(`A540+0x100`), steps and the window buffers are arrays indexed by row; only the session pointers (and the row base of the
buffers) change per slot group.

Simplification: fixed row groups per slot instead of arbitrary splits: a 2-slot window = rows 0-3 slot A + rows 4-7
slot B, a 4-slot window = 2 rows per slot (token + one draft). That is two extra templates (`window-8-g2x4`,
`window-8-g4x2`) generated at Image build from `window-8`: every session-state QMD cloned per group with (a) session
pointers moved by `-s*0x10000000` (and the drafter/8 MiB families by their per-family deltas), (b) row-indexed window
buffer pointers advanced by `first*row_stride` (stride per buffer from the kernel's own wrapper in core/verify.cpp),
(c) grid.y = the group's rows where the kernel runs a row per grid.y (conv, attention), (d) `GdnGroups` filled for
`gdn_step_norm_multi` (one launch). Generic QMDs stay as they are.

## Recipes (kernel by kernel; verified against the Strata wrapper and the captured parameter words)

Rows of a slot group = `[first, first+n)`. "row ptr" words advance by `first * stride`; "grid" is the launch's grid dimension
that counts rows. Window buffers are in A540 (the window activations); session words move by the slot delta.

- `kv_append_q8` (kv_q8.cu `kv_append_q8_steps`): words `k,v,k_scale,v_scale,page_table` = session; `step` (A540+0x100) row ptr,
  stride `step_stride` = 4 ints (kStepCount); `kcur`,`vcur` row ptr, stride `cur_stride` = 512 floats (NKV*HD = 2*256);
  grid = (n_head_kv, head_dim/32, **2*n_tok**): captured (2,4,16) = 8 rows -> a one-row group is (2,4,2).
- (to do, same method: `attn_chunk_pre75`, `attn_merge_v2`, `block_scores_multi`, `block_topk_cluster`, indexer `append`,
  `norm_rope`, `gdn_conv_l2_multi` (grid.y rows, buffers `+first*C` floats), `gdn_step_norm_multi` (GdnGroups),
  `k_gate_mul`/`k_add`, `conv_residual`, `history_advance`, the commit kernels, `copy_indexed`.)

## Recipes, continued (word = 8-byte parameter index counted from constant bank 0 + 0x380; grids as captured, 8 rows)

Generic, run once for all rows (no session pointer, rows independent): `block_topk_cluster` (grid.y = rows), `attn_merge_v2` (grid.y = rows),
`gdn_ab_multi`, `fwht256`, the matmuls/experts/norms. For a slot group `[first, first+n)` of the session-state kernels:

| kernel | session words | row words (+first*stride) | grid | notes |
|---|---|---|---|---|
| kv_append_q8 | 0-4 | 5 steps (16 B), 6 kcur, 7 vcur (2048 B) | z = 2n | strides: step 4 ints, cur 512 floats |
| block_scores_multi | 0 pooled, 1 dead | 2 q_idx (IDX_HEADS*IDX_DIM floats), 3 steps (16 B), 6 scores (max_blocks=2050 floats) | 256 fixed | word 4 = n rows |
| attn_chunk_pre75 | 3..8 (pools: k_q v_q k_scale v_scale k_q4 v_q4) and 9 page table | 0 q (NH*HD floats), 10 ids (cap=2051 ints), 11 steps, 14/15/16 part_acc/m/l (+first*stride, stride 0x204400 floats, word 18) | z = n | grid (33,2,8) |
| indexer append | 6 tail, 7 dead, 8 pooled, 9 block_pos | 0 raw, 1 steps | (1,1,1) | word 2 low = rows? (4 = group count of 4-row blocks?) read native_qsa_indexer.cu |
| gdn_conv_l2_multi | 0 hist | 1 qkv, 3 h (C=10240 floats per row) | y = n | t_begin word, commit word |
| gdn_step_norm_multi | 0 state | via GdnGroups (state[i], first[i], ntok[i]) one launch, grid.y = n groups | y | trailing struct after word 11 |
| conv/step commit_layers (1 QMD each, 36 layers in grid.y) | 0 hist/state | n_keep word (A540+0x600: one int per slot group) | | per-slot clone with keep pointer +4*s |
| PLE conv_residual / history_advance | 0 history (A290+0xe9dab00) | | | the history is session state advanced once per window (not per row): per slot clone, needs the same-window serialisation |
| copy_indexed | 0 | | | |

Engine side (per window): the ports the CPU writes (tokens, steps, positions, keep scalars, rows) get one entry per row/slot; the
live roles are in `strata_live_roles` (model.c views); `mos_mtp_stage` stages the draft ports.
Not yet read: native_qsa_indexer.cu `append`, the commit kernels' exact word meanings, who writes A540+0x600 (keep).
