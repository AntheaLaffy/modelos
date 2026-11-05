# Unified build contract for the repo lane

- Tree: `/workspaces/worktrees/merge`, branch `merge/one-system`. Trim owns `serve/build.py` and the build dispatch in `modelos`; repo owns the test dispatch and `tests/`, `tools/`, `serve/eval/`, `.github/`.
- Build: `./modelos build`; optional `--out /var/tmp/modelos-build`. Linux source currently defaults to `/workspaces/worktrees/merge-linux`, overridable with `MODELOS_LINUX_SOURCE`; its clean HEAD must match `serve/sources.env`.
- Output: `/var/tmp/modelos-build/arch/x86/boot/bzImage`, `/var/tmp/modelos-build/vmlinux`, `/var/tmp/modelos-build/System.map`.
- The same CPU/GPU image disk is `/var/tmp/modelos-disk-tier/trim/image.raw`; output `image.raw` is a symlink. Boot it through `serve/eval/guest.py` with this timing disk, no loader devices. CPU-only means no passthrough, the same image and owner, and an explicitly labeled fixture engine (not CPU model arithmetic).
- Machine-readable success contract: `/var/tmp/modelos-build/build-done.json`: `pass_`, `kernel`, `kernel_sha256`, `disk`, `repo`, `linux`. It is removed at build start and written only on success. Custom `--out` puts the manifest there; disk path currently stays canonical.
- Temporary `--code-only` reuses the disk; it is for this integration checkout only and will be replaced by input validation. Do not expose it as a second image or profile.
- Latest qualified image: bzImage SHA-256 `24615d50afb1aab0883c2e4f74f88fd8ec47241ba10b995b8a7039370c992396`, Linux `e7ba29c6a9e52e2784d791b3587aa2454c1adc24`, source `3dc8e52a4ede8a2fce5e2489568464c267a7da5f`. `merge-gpu-r5` diagnostic passed CPU fixture, both GPU full gates and 5 cold pairs; raw evidence remains outside Git.
- Current runner's two baseline fixes are required: readiness is `TEXT_GATEWAY_READY port=8000`; append the original `ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off`. Neither changes frozen setup.
- B24/B48 and chunk/prefix assets, runtime PTE ownership interface and canonical asset packaging are still being integrated by trim. Test framework should take paths from the manifest, not a lane-specific runner or build script.

## Merge updates for test migration

- Build implementation moved out of repo-owned `tools/` to `serve/build.py` in `7a00d04`; dispatch remains `./modelos build`. Only `kernel/modelos.config` is active.
- Old builders/configs are now historical under `experiments/pre-one-system/kernel/`. Existing `kernel/test-role*.py` remain available for repo to port their loadgen/loss/negative-Image checks, then delete. MOSGPU01 differs from MOSROLE1: 4 descriptors at offset 24, 4 arenas at offset 344, header CRC at offset 12; CPU skips GPU-only payload reads but still validates the manifest's ranges.
- `merge-gpu-r5` passed both full GPU sides and five cold pairs. Readiness and static-IP fixes noted above are included. Full shape results and precise QEMU/resume cold boundaries are in `docs/proposals/one-system-merge.md`.
- Runtime FFI and canonical restore source were added after that qualification; a new image must be checked before publication. Do not modify the frozen setup or manufacture a prefix-tail oracle: the stopped serve capture lacks two checkpoints and that program was excluded from the paired build.

## Immutable disk update

- `serve/image/disk.py` now publishes content-addressed disks under `/var/tmp/modelos-disk-tier/images/<sha256>.raw`. Always read `disk` and `disk_sha256` from `build-done.json`; do not hardcode the old `/trim/image.raw` path. The old qualified disk stays for historical reproduction. Output `image.raw` points directly at the immutable file.
- Incremental `--code-only` validates every segment hash, physical placement, arenas and disk hash. Missing/stale/corrupt inputs fail closed. Full builds publish atomically, so a build cannot overwrite a queued guest's disk.
- Existing core and hw-memory tests pass strict Clippy without the earlier dead_code/manual_checked_ops exceptions. `withdraw_admission` is now a public serialized owner API used by the freestanding bridge, not an unused host-private method.

## Source and oracle update

- Default source is now `/var/tmp/modelos-sources/linux`, acquired from the one `serve/sources.env` pin, not a lane worktree. `--linux-source` / `MODELOS_LINUX_SOURCE` selects an explicit clean matching checkout. Private development trees can therefore be removed after push.
- Success metadata now includes `oracle`, `oracle_provenance`, `loadgen`, `gate_library` plus immutable disk path/hash. The prepared independent oracle lacks worker/configuration commit hashes; these are explicitly null/missing and diagnostic, never fabricated as final-table provenance.
- Coordinator Target OS changes through quotes 108–110 were merged from `origin/main`: ModelOS boots directly with Linux-source early boot code; native GPU program construction is M6 after this merge. The current captured-program service remains an interim implementation and must be described as such.

## First system publication checks

Default `./modelos build` now passes from the canonical source cache; unit passes
29 core + 3 hardware-memory tests and all three 69-request protocol checks;
CPU passes 1,024 exact IDs/text plus eight idle/NMI cores. The protected quote,
design and plan files match the coordinator's `origin/main` byte for byte.
Repo still needs to format its inherited `tools/host_client.py` and
`tools/test_system.py` (Ruff check passes; format --check identifies these two).
The root dispatcher is formatted. No repo-owned test code was edited by trim.

## Retired runtime paths available as test evidence

The old ModelOS `serve/core` threaded transport, generic/production service
installers, multi-image RM activation, and Strata kthread/window/page/TCP
runtime sources are now archived in `experiments/pre-one-system/serve`.
Baseline SGLang/vLLM/CRIU and Strata harnesses stay; only multi baseline health
imports point to the extracted helper. Kernel/test-role*.py and remaining
per-lane test/job scripts are still present for repo's check migration, then
must be removed; historical runtime sources can be read from the archive.
Do not rebuild a second profile to preserve a component check: port it to the
same image or its existing host/component unit boundary.

## Fresh output fix validated

Fork commit `35784ffc31c36e5cdf53fa3188736c7f82ee19c6` fixes the role Kbuild
edge: it visits boot-only EFI libstub as builtin, creating its lib.a before
the decompressor link without linking firmware drivers into the runtime.
`./modelos build --out /var/tmp/modelos-build-fresh` passed from a new directory
(no copied archive); kernel SHA-256 is
`9b5670ab5215f0dc27e3197e89ab9f9e9d1dbb14633fc0f596adbbaaa382b819`.
The disk was freshly written by the atomic builder and matched the earlier
immutable SHA-256 exactly. Source-cache builds are serialized for their full
lifetime so system/CI cannot change the shared source HEAD under another make.
The same fork removes old ModelOS task/RM/KHO configurations, copied runtime
sources and obsolete conditional source specializations; only ROLE_BOOT remains.
