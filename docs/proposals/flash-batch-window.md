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
