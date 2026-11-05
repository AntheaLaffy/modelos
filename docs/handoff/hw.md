# hw merge handoff
Development stopped; no GPU or jobs were started for this handoff.
- ModelOS `handoff/hw`: implementation through `d2ca135`; this commit adds the handoff.
- Linux `handoff/hw` @ `60e3f02f445269fa984927f09956eace9fb975d1`: production bootstrap snapshot selected by merge.
- Linux parents: `b91360355132d9682b8eea5dce66f8dfae2bfd9c` preserves integer-cubin capture/runtime fixture; `2fa33287041d2e4a7a0a3f7d981c63e33c764eeb` preserves production source.
- Driver `handoff/hw` @ `6fa070d572598fc07564d2c5cb2854c6df4b93dc`: fixed allocations, physical CPU writes/copies, MMIO/PCI/MCTP recorder; full RM producer only.
- Forks: https://github.com/yunwei37/linux and https://github.com/yunwei37/open-gpu-kernel-modules .
- Generated plan.S, production.c, cubin.c, GPU headers/blobs, installed provider copies, objects, logs and captures are deliberately excluded.
Keep `/workspaces/hw/m3/generic-linux` and `/workspaces/hw/m3/driver` temporarily: current build scripts/Kconfig use these absolute source paths; stop using them after canonical path integration.
Remove `/workspaces/worktrees/hw` and the old `/workspaces/hw/m3/linux` worktree after push.
`/workspaces/hw/m3/linux` becomes only a symlink to generic-linux for cold.py's standard extract-vmlinux helper; legacy integer builders must not use it.
Retain `/workspaces/hw/m3` generated native headers/configs/build metadata, http-components.json, firmware and immutable payloads until canonical packaging replaces their paths.
Retain qualified pairs: `/workspaces/hw/m3-copy-replay-r1/capture`, `m3-generic-capture-r4`, `m3-generic64-capture-r3` (last two under `/workspaces/hw/`).
Passing: no-RM cubin; standalone 4KiB object rebinding/execution; Qwen text HTTP/SSE exact B1 256 tokens and B64 16384 tokens; five-per-side cold comparison.
Commands below are for the coordinator AFTER merge approval; they were not run during handoff. Run from a checkout of this ModelOS branch with the retained prepared inputs.
CPU ownership/PTE tests:
`CARGO_TARGET_DIR=/workspaces/hw/runtime-cpu-build cargo test --manifest-path serve/hw/runtime/Cargo.toml`
Build-only production B1:
`M3_GENERIC_HTTP=1 python3 serve/hw/m3/generic_boot_build.py`
Build-only production B64:
`M3_GENERIC_BATCH=64 M3_GENERIC_HTTP=1 python3 serve/hw/m3/generic_boot_build.py`
Rebuild plus exact HTTP gates (one queued job at a time):
`python3 serve/hw/m3/generic_http_run.py submit /workspaces/hw/UNIQUE_B1`
`M3_GENERIC_BATCH=64 python3 serve/hw/m3/generic_http_run.py submit /workspaces/hw/UNIQUE_B64`
Cold first exact token / exact-kernel section sizes:
`python3 serve/hw/m3/cold.py submit /workspaces/hw/UNIQUE_COLD`
Controllers enforce shared launcher/flock, health recovery, done markers; write the returned marker path to `/workspaces/.agent-state/lanes/hw.wait` and end the turn.
Unfinished: live Qwen KV relocation, RAM-to-VRAM tensor migration, per-move timing and stale-source poisoning. No online-move implementation was written before the stop.
The Rust API `serve/hw/runtime` uses core memory.rs and leases; it qualifies fresh 4KiB PITCH mappings only, rejects existing large/sparse entries, and has no production migration hook.
C owner API is `serve/hw/m3/runtime.h`: physical access, MMU post/poll, GSP post/poll; SYS access is restricted to bring-up arenas. General M4 RAM registration remains open.
Consumer still reserves capture windows (including unused tape); do not claim RAM-capacity gain. GSP firmware stays; scheduler/RCU/IRQ services remain for M4.
Known runner hazards: one-shot prepare.py must never be rerun on prepared/committed fork trees; fresh B1 capture depends on the mutable shared generic cache, while qualified consumer headers are retained privately.
Merge primary code: capture compiler + boot.c + runtime.h, Rust memory/PTE API, production binding adapter, and launcher clock observations.
Superseded: integer-only prepare.py/build.py/capture.py/pipeline.py/repair.py/build_boot.py/cubin.py and their independent fixture build path; preserve useful checks in the unified test framework, then delete these runners.
Consolidate generic_run.py, generic_boot.py, generic_http_run.py and cold.py into serve/eval; remove bespoke queue/build wrappers after migrating imports from boot_run.py.
Extract stock-health support before deleting the old remap.py/disk.py audit runners; current controllers still import them.
Linux init/modelos_serve copies are generated from canonical ModelOS sources; copied M1/M2 transport/NIC glue must not become a second implementation in the merge.
Test witnesses and result boundaries: `serve/hw/m3/README.md` and `serve/hw/runtime/README.md`; raw per-run evidence stays outside Git.
