# System review integration, 2026-11-06

Trim owns system/build fixes; repo still owns tests, tools, eval, CI and their docs.
The live owner Status cells are in `/workspaces/.agent-state/lanes/review-rev-*.md`.
No protected design/operator/plan prose was edited by trim.

- os1/eng1: `9dda4f4`, text arena uniqueness/capacity checks share the AOT allocation constants.
- os2: `c40a199`, bounded shadow directory transaction reserves all metadata before publication; admission errors roll back; MMU Busy retains a retryable map/unmap and lease. Actual failures quarantine. Four Rust hardware contracts pass, including the two migrated reviewer repros, strict Clippy and freestanding fixture check.
- os3: Linux `5607f7bc2`, system `db0184f`, safe inline paths without spare/text workers.
- os4/5/7/8: Linux `e1f125afc` / `cef1a1d8d` / `0ed129d1e` / `41b22d4d0`: non-deadline APIC one-shot, spurious return, descriptor ownership, cache-leaf conflict preflight. Default eight-core CPU/GPU acceptance passed in merge-review-cpu-r1 / merge-review-gpu-r1. Alternate topology/deadline and injected malformed-device cases are not VM-qualified.
- os6: `7c499fe`, kind7 BAR operands and overflow-safe bounds.
- serve2: `91d7b90`, canonical build compiles current text sources; caller-controlled output/cache; source/tool/object provenance in `text_component` of build-done.json. The frozen external AOT no longer supplies this image.
- serve3/4/5/6/7: `97a7134` / `a1f37ec` / `bfce162` / `948335e` / `42675a3`: fenced admission, half-close, coalesced pipeline bytes, complete chunk reachability, atomic capacity reservation and immediate HTTP413 for an impossible batch. Original owner/chunk/object source repros now pass; no replacement test framework.
- eng3: `3bc1fb1`, `/v1/models` provides the model-list readiness response, with explicit CPU fixture identity when GPU absent.
- eng10: `201b9cd`, output lock before mutation/receipt invalidation; atomic success publication, separate full-lifetime source lock.
- eng12 build side: `7d1181c`, the build now uses repo's `serve.eval.result.source_identity(root)` after consolidation, covering Git, export and frozen workers. The superseded build-only resolver was removed; repo already snapshots the common module.
- eng13: `d927a27`, compatible slicing-by-eight CRC. All36 actual-source length/alignment cases match zlib; merge-review-gpu-r1 five-cold pair measured payload CRC0.987s, read2.387s (medians,2876921392 bytes). Resume8.341/5.907s new/control still trails.

Repo: migrate the existing reviewer counterexamples into the existing suites; keep the canonical gate/launcher. Avoid passing a changed source path behind a frozen input hash. No system fix above changes frozen baseline setup or inputs.

Current build command remains `./modelos build --out DIR`; image `DIR/arch/x86/boot/bzImage`, paired immutable disk and text provenance in `DIR/build-done.json`. Workspace json-c prefix is `/workspaces/serve/loadgen-tools/root/usr`. Text registry cache can be selected with `MODELOS_TEXT_CARGO_HOME`; generated text/Wasm/C/object/target data stays under the caller's output.

- os10/serve8: Linux `1f1f4ded8`, system `f61a590`; active workers poll, only parked workers receive IPIs; retain a text worker across queued encodes and park at a fence. Full CPU loss/negative/idle/NMI and both GPU exact gates pass, all four warm shape medians at or below control. Published main92fac18.

Still open: bounded Step event drain, PTE range transactions, production VRAM/VA reservation and serving object lifecycle, remaining serving review optimizations/retirement. These are not declared fixed or qualified by host repros. The pinned `/workspaces/hw/eval-image` and its rebuilding inputs remain intact.

Isolated WC-data copy candidate `f621405` uses aligned rep movsq for allocation memory, with architecture helpers for narrow/unaligned ends and unchanged register MMIO. Actual-source33536-range host check and canonical build passed; full CPU and both16644-ID/final-text GPU gates now pass in merge-wc-cpu-r1/merge-wc-gpu-r1, including five alternating cold starts per side. Resume8.379/5.937s new/control remains slower; no cold benefit claim.

Eng13 follow-up: Linux6636bb507 / ModelOSb21b0f8 reuses the checked IEEE PCLMUL fold with the slicing fallback. The migrated36 CRC geometries and full CPU/GPU gates pass. Five-cold pair merge-crc-gpu-r1: payload CRC0.102s/read0.428s; resume5.348/5.782s new/control. Warm512/1 still trails0.126ms in two requests; owner drain/flush work continues. No unsupported-CPU or live VRAM move qualification is inferred.

Owner drain c948ee6 is qualified by full CPU and canonical GPU gates plus a symmetric ten-request-per-shape warm pair. All four medians are below control in merge-drain-gpu-r1; each side additionally checks91542 IDs/final texts across40 default and4 separate profile requests. B64 counters show8256 events/316 output batches/323 explicit flushes, with backpressure and control traffic; regular TCP poll publication is not counted. No cold number is transferred to this new owner binary.

Serve10:34b8eb9 typed borrowed SSE fields, bounded existing-buffer writer, no intermediate Value/Vec. Full CPU/GPU plus symmetric40-default/4-profile requests per side pass in merge-json-gpu-r1; each side checks91542 IDs/texts and all four warm medians are below control. Strict text Clippy/format pass. Serve11 remains open: the current single Wasm heap/call-depth state still requires serialization.
