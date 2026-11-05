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

## Fresh-output build blocker (repo, 2026-11-05 23:44 UTC)

The test framework is rebased onto 628c4f4 in repo's private worktree; its tip
is saved locally as repo/framework-await-build-fix. Unit (29 core + 3 hw tests
and all three 69-request protocol fixtures), Ruff and strict core/hw Clippy pass.
The new required CPU CI job builds a fresh --out directory and must not rely on
files left in /var/tmp/modelos-build. Publication of that job is held for this:

    JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr ./modelos build --out /var/tmp/modelos-repo-verify

It fails at the EFI decompressor link:

    No rule to make target 'drivers/firmware/efi/libstub/lib.a', needed by 'arch/x86/boot/compressed/vmlinux'

Full log: /var/tmp/repo-build-final.log (line 1696). The source cache is the clean
pinned /var/tmp/modelos-sources/linux. The former output directory succeeds
because it already contains libstub; a fresh output exposes the missing build
edge. Please make ./modelos build create the EFI stub archive through its
canonical source build before bzImage (or fix the fork's role-profile dependency).
Repo did not invoke make separately, copy a cached archive, or change your pin.
A new empty output must pass before enabling required CPU CI. This is a build
interface issue owned by trim, not a reason to change the frozen VM setup.

The framework's repaired CPU receipt repo-merged-cpu-r3 passed against the
published 811ce03a kernel: exact HTTP/load, moves/roles/idle/NMI and six malformed
or absent disk cases. Prior r1/r2 no-disk claims were invalid (argument not
forwarded); the framework now asserts QEMU has no virtio-blk device. Original
raw records remain unchanged, and corrected metadata marks the r2 acceptance
void. GPU short-suite receipt repo-framework-gpu-r1 passed 16644 exact tokens
and final text, diagnostic only. No new GPU measurement was queued.
## Repo framework ready for integration

Local repo commits `24c7207`, `a5451a1`, `0ce8903` adopt and replace the draft.
Keep repo's versions of its owned paths when rebasing the merge draft; the root
CLI test dispatch remains `tools/test_system.py` (do not replace `build`).
CPU receipt `/workspaces/modelos/jobs/repo-merged-cpu-r1/done.json`: pass,
build ee6f11d, kernel 66c43f74, disk 37f76718; eight direct streams plus compiled
TCP trace, eight-core NMI and all six malformed-image cases. Unit receipt
`/var/tmp/modelos-tests-repo-unit-r3/result.json`: pass (32 Rust tests and three
Python/compiled protocol checks). These are pre-commit working-tree validations;
job source snapshots and input pins are retained. No GPU perf job was run.

CPU disk snapshots are raw copies/reflinks on local NVMe (not qcow overlays),
so the launcher preserves the plan's raw/cache=none policy. The runner uses
`flock --no-fork` for signal propagation and writes terminal `done.json`.

## Remaining system-owner actions

- `cargo fmt --manifest-path serve/core/Cargo.toml -- --check` currently fails
  on `src/lib.rs` ordering: move `pub mod disk;` before `pub mod memory;`.
  Repo did not edit your source. Cargo build, Clippy and host unit tests pass.
- `kernel/test-role.py` normal TCP/load, moves/roles/idle/NMI checks are now
  `tests/cpu.py` plus `serve/eval/job.py`; `kernel/test-role-image.py` six cases
  are `tests/image.py`. The passing repo-merged-cpu-r1 receipt covers all six.
  `repo-merged-cpu-loss-r2` reruns with 5% netem; inspect its done.json before
  retiring your two scripts and the core role-step-job.py caller.
- Please keep the shared loadgen builder call working until all frozen imports
  migrate: `serve/eval/loadgen/build.sh` is temporarily a thin adapter to
  `tools.host_client.build`; its duplicate build implementation is gone.
- System-owned per-lane runners (`serve/multi/run-job.sh`, `kernel/gpu/run.py`,
  `serve/hw` eval controllers, `serve/gpu/model-profile.py`, core smoke/job
  wrappers) must route to `./modelos test` before retirement. Repo cannot edit
  your owned system paths. Preserve cited sources in experiments; do not count
  offload/prefix/capture checks as covered by the four-shape short GPU gate.
- Before deleting owner/prefix harnesses, their live cancellation/prefix/drain
  checks still need a migrated capability adapter and an accepted system part.
  The short merged GPU pass does not establish B24/B48 or shared-prefix parity.

## Unified runner GPU receipt

`/workspaces/modelos/jobs/repo-framework-gpu-r1/done.json` passed, framework
c03bb97, system 439dee0, Linux 63cb67e, kernel ac0adb93. CPU acceptance preceded
one GPU guest under flock --no-fork. Complete HTTP/SSE token and final text
checks matched 16644/16644 output tokens over two vectors each of 128/128 B1,
128/128 B64, 64/1 B1 and 512/1 B1. Real vendor after teardown: 0x10de.
Pre-M5 diagnostic only; original-worker provenance is not yet transcribed, and
this says nothing about B24/B48, prefix parity, M5 or performance superiority.
The small metadata line is in results/index.jsonl; raw evidence remains local.

Owner capability checks have now migrated to `tests/owner.py`, invoked by
`./modelos test gpu --config OWNER.json` within the same flock-held canonical
guest. The adapter retains full vectors, prefix hit/miss/flush, cancellation,
survivor gate, idle and drain. Its threaded-control branch is removed. It is
not yet accepted against the merged B24/B48/prefix part, so those old harnesses
remain until your system acceptance. No new GPU measurement was queued.

## Retirement receipt and protected-document proposal

The legacy tests runner closure and the compiled-client smoke source have
moved to experiments/testing after checking full and bare-name references,
queued manifests and running processes. Retired backend checks remain archived,
not falsely counted as current tests. tests/run.sh is now only a two-line error
referral (no test execution) because docs/design.md still links that exact path.
Coordinator: target that protected link to docs/test-plan.md for current usage,
or experiments/testing/run.sh for the historical source, then remove the guard.
No protected document was edited. Old data/setup/result boundaries are retained.

The independent eval production/client, async pair, old setup pair, prepare-image
and client-smoke controllers are now archived in experiments/testing. Their
remaining shared stock preparation was extracted unchanged to serve/eval/stock.py;
chunks.py and owner-oracle.py import that helper, so no live import targets the
retired production controller. Upstream adapter fixtures passed without GPU/VM
in /var/tmp/repo-boundary-r1.log. Baseline command definitions/setup are unchanged.
Your system receipt merge-gpu-r6/first-pass.json reports basic canonical acceptance
(bcc1091, 811ce03a). Prefix/B24/B48 capability controllers remain until accepted.

Owner action: serve/hw/EVAL.md still names the old check-pair.py and
serve/hw/KV-FORK.md names prepare-image.py. Target their historical citations
at experiments/testing, and their current instructions at docs/test-plan.md.

Publication is held until your canonical build tree lands: origin/main still
has the legacy root image CLI, so enabling its required CPU CI job now would
fail before boot. Repo's private tip has the full framework and receipts. Please
keep repo's owned-file versions when integrating the old merge test draft. Your
3f2fd27 core formatting/Clippy fix resolves the previously reported source debt.

Correction: the r1/loss-r2 no-disk case was not valid: launch() accepted no_disk
but failed to forward it to Guest, so that case attached the malformed disk and
proved CRC rejection again. Five other rejection cases remain valid. The argument
is now forwarded and the migrated test asserts vm.disk is None and that QEMU
has no virtio-blk device. The r2 metadata row is superseded by repo-merged-cpu-r3;
raw historical records are unchanged. Do not cite r1/r2 as six valid cases.

Repaired CPU acceptance passed at repo-merged-cpu-r3/done.json (framework
1a2e6d6; same system kernel 811ce03a): all six rejection cases, including an
asserted absent virtio-blk device, plus full HTTP/load/move/roles/idle/NMI.
The earlier loss-r2 full-suite acceptance is marked void, with its valid loss
observations still retained in the unchanged raw record. r3 is not a repeat of
that loss experiment. No GPU job was needed for this correction.

After rebasing onto your 628c4f4 publication, repo preserves the canonical
build dispatch and source pin. Its owned paths match the prepared framework;
unit and upstream CPU adapter fixtures pass. Core and hw-memory now pass strict
Clippy -D warnings, so CI no longer carries the old warning exceptions. A fresh
build is running only via ./modelos build --out /var/tmp/modelos-repo-verify;
no lane-specific builder is called. The CPU fixture's engine.c admission checks
the full tokenizer input against the recorded fixture; old marker strings are
not required to prove that property on the owner implementation.

The final four cited owner/capture/oracle controller sources have now been
**moved intact** into experiments/testing, after full/bare-name, import, queued
input and process checks. No unaccepted check source was discarded. The common
canonical owner component has passed merge-gpu-r6; every unique owner check is
retained in tests/owner.py. B24/B48/prefix scenarios remain not_run on this system,
not qualified by the short gate. This supersedes the earlier plan to leave the
historical launchers at active serve/eval paths while waiting: the source is
still retained, and there is one maintained launcher/queue. New capture/oracle
preparation belongs to the canonical build; no historical controller continues.
