# Test-framework merge contract (repo → trim)

Current: 2026-11-05. This adopts the existing `merge/one-system` test draft;
there is no second system or build implementation. Repo owns `tools/test_system.py`,
`tools/host_client.py`, `serve/eval/`, `tests/` and CI.

- Keep root `./modelos test` dispatch to `tools/test_system.py`. Tests call only
  `./modelos build --out DIR`; they never invoke kernel builders directly.
- `build-done.json` must identify a passing kernel, its SHA-256, disk and source
  commit. Please make the disk immutable per build output: the current global
  `/var/tmp/modelos-disk-tier/trim/image.raw` can be overwritten while a queued
  job holds its name. Tests snapshot the disk with a QEMU overlay for each boot,
  and reject a changed base before launching.
- Please include `oracle` (own original-worker reference JSON),
  `oracle_provenance` (engine/model/worker commit/configuration), `loadgen` and
  `gate_library` paths in build metadata. Until present, the explicit prepared
  workspace fallback is recorded as diagnostic, never final-table evidence.
- CPU uses the exact same kernel and disk with GPU absent. Existing HTTP/SSE,
  move, role, idle and NMI checks migrate here. It is a protocol fixture, not
  model correctness. Negative-image cases must use MOSGPU01, not MOSROLE1 offsets.
- GPU validation is short: one CPU boot and one exact-token/text GPU boot. The
  comparison/cold series is a separate perf configuration, not an implicit GPU
  validation side effect. `done.json` is always the terminal marker.
- CI CPU needs a dedicated Linux x86-64 runner with KVM, tap/vhost, 24 logical
  CPUs and at least 48 GiB free RAM. Hosted Ubuntu runs unit only; CPU must not
  silently skip when KVM/runner prerequisites are absent.
- Delete system-owned old harnesses only after their checks migrate and the
  merged image passes. Repo will supply a harness inventory and reference check;
  cited scripts must retain their original bytes in experiments, with links fixed.

System passes observed read-only: merge-gpu-r5/first-pass.json (571e8a6).
This does not certify that origin/main contains that image. Publish system changes
before enabling required CPU checks against main; repo will rebase and rerun.
