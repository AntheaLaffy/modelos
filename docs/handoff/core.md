# Core handoff — development frozen (quotes 105–106)
- ModelOS `handoff/core`: based on `0f33232`; `d018135` preserves the unfinished full-128 source-oracle prototype; this document completes the handoff. No jobs remain.
- Already upstream: `c689776` Step; `8d2c6a2` CPU rings/block adapter; `4a92964` activation lifecycle; `53202e1` production PLE component.
- Already upstream: `34a75b7` runtime open/append/seal and ObjectMemory Move; `51824fd` load-selected roles/shared-table moves; `e021608` reusable production CPU-dispatch binding.
- Linux `handoff/core` at `029d0a6af`: tracked role Makefile/image/runtime source overlay, based on `7c1f30458`; generated fixture headers, objects and wrappers are excluded. Build through the ModelOS runner, not this overlay alone.
- Driver fork: no core-owned changes to hand off.
- All seven core-m5 trees and core-strata were reconciled against upstream blob history: older dirty copies are superseded snapshots, not patches to reapply. Shared checkout has no uncommitted `serve/core/` files.
## Exact historical build/run commands (for the merged maintainer; not run during handoff)
- Core contracts, no GPU: `CARGO_TARGET_DIR=/workspaces/build/core-step/checks cargo test --manifest-path serve/core/Cargo.toml`
- Freestanding binding: `CARGO_TARGET_DIR=/workspaces/build/core-step/checks cargo check --release --manifest-path serve/core/role-step/Cargo.toml --features expert-workers`
- Native role qualification below passed at ModelOS `e021608`, Linux `7c1f30458`; the newer frozen Linux pin has NOT been requalified by core.
```sh
python3 serve/core/role-step-job.py --root /workspaces/build/core-step/handoff-core-check --end-marker /workspaces/build/core-strata/jobs/handoff-core-check.done --linux /workspaces/trim/linux --base /workspaces/trim/build --expert-source /workspaces/build/core-strata/runs/20261105T043105Z-matrix
python3 kernel/conformance.py /workspaces/build/core-step/handoff-core-check/native --label core-handoff --json /workspaces/build/core-step/handoff-core-check/conformance.json
```
- Native prerequisite: pinned Rust 1.98.1/rust-src, LLVM19 and PVC flex/bison/toolchain paths in the runner; M4 CPU fixture `.config`, text-aot.o, image.raw/image.json under `--base`; matching existing tokenizer oracle and immutable model disk.
- Keep source input `/workspaces/build/core-strata/runs/20261105T043105Z-matrix` and local `/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw`; never duplicate the pack. Source MTP capture `20261105T065958Z-matrix` is retained for later parity.
- `role-step-job.py` builds then invokes `kernel/test-role.py` through `serve/eval/guest.py`: CPU-only 4 vCPU/2048 MiB, HTTP/tokenizer over COM2, no TCP/GPU/full model computation.
- Gates: 27 CPU contracts; native layer-47 IQ4_XS/IQ4_NL CPU contributions 102400/102400 bytes against identical Linux production objects; fixture 384/384 IDs/text, idle/NMI, 1→2 worker-role changes and three fenced 137-byte shared-ObjectMemory moves.
- Legacy full-model control command (existing prepared artifacts, NOT Step-engine M5):
```sh
python3 serve/core/strata-native-restore-job.py --run /workspaces/build/core-strata/runs/20261105T043105Z-matrix --build-root /workspaces/build/core-strata/native-restore-highres --end-marker /workspaces/build/core-strata/jobs/handoff-control.done --prepared --tcp --chunked-prefill --high-res-timers --eval-launcher serve/eval/guest.py --shape 128/128/1
```
## Unfinished / known limits
- Full offload GPU token flow still uses legacy native-window/dispatch kthreads and kernel_fpu_begin; no full-model Step-engine 128/128 C1 pair exists.
- The legacy control uses an external production HTTP/tokenizer gateway; repeated 64/16 qualifies 32 exact IDs, while its 128-output measurement only checks count. It is diagnostic, not a final-table boundary.
- `d018135` oracle attempt was interrupted (exit 247), has no qualified 128-token reference; its hardcoded paths/engine settings need consolidation, not a claim of passing.
- Hot RAM→VRAM expert placement, runtime GPU mapping integration and second-model activation are unfinished; retained/restoring states alone do not prove either scene.
- CPU component uses a delegated boot table plus a bounded metadata arena; runtime tensor moves use the original M4 table. The full serving Instance is not yet integrated with this ownership path.
## Merge deletions / test-framework consolidation
- Keep `src/{step,worker,disk,memory,objects}.rs`, production math/capture compilers and `strata-dispatch-role`; converge on `serve/eval/guest.py` plus the merged owner/test framework.
- Delete old component-only CPU/storage probes and their runners after their gates move into the merged framework: `strata-cpu-probe*`, `strata-cpu-pool-probe*`, `strata-storage-probe.py`, `strata-storage-build.sh`.
- Delete strata-cpu-worker.c, strata-cpu-pool.c and strata-dispatch-native.c only AFTER replacing the legacy full-model control that still links them; preserve that control until its exact-gate replacement exists.
- Consolidate run-suite.py, strata-resident-{job,next}.py, strata-capture-job.py, strata-native-job.py/strata-native-restore-job.py and role-step-job.py; remove duplicate launch/wait/health logic, retaining the shared launcher and required control boundaries.
- Merge the new oracle request/gate into the canonical client, then delete strata-m5-oracle-job.py; do not start another independent runner.
- MTP source/capture work is paused until M5; no further parity harness development. Generated headers/objects, tapes, serial logs and results remain outside Git.
- Named core worktrees and the two private core role Linux source worktrees can be removed after push; no worktree exemption is needed. Historical passing build/result directories remain on the PVC.
