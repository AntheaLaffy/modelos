# One-system build and test-owner handoff

Current: 2026-11-06. Trim owns the system/build; repo owns the test framework.

- Build only with `./modelos build [--out DIR]`; implementation `serve/build.py`.
- Default output `/var/tmp/modelos-build/arch/x86/boot/bzImage`, plus `vmlinux` and `System.map`.
- Read `build-done.json`: `pass_`, `kernel`, `kernel_sha256`, `disk`, `disk_sha256`, `repo`, `linux`, `oracle`, `oracle_provenance`, `loadgen`, `gate_library`. It is removed at build start and written only on success.
- The sole source pin is `serve/sources.env`. Default cache `/var/tmp/modelos-sources/linux` is acquired from that pin and locked for the full build. `--linux-source` / `MODELOS_LINUX_SOURCE` accepts a clean matching checkout. No private worktree is a required input.
- Disk is immutable `/var/tmp/modelos-disk-tier/images/<sha256>.raw`; output `image.raw` points to it. Never hardcode historical `/trim/image.raw`. `--code-only` validates all segment/layout/arena/disk hashes before reuse; there is no second profile.
- Same kernel/disk with no passthrough selects the CPU recorded fixture, not CPU LLM arithmetic. The polled virtio-blk reader loads MOSGPU01; no QEMU loader for this image.
- MOSGPU01 has eight descriptor slots at offset24 and six arena slots at offset344 (current4+4); CRC offset12. CPU skips GPU payload reads but validates the complete manifest.
- Prepared local assets/toolchains remain listed in `docs/getting-started.md`. For this Workspace use `JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr` when json-c is not installed through pkg-config.
- Linux35784ffc fixed empty-output EFI libstub build ordering. Fresh build used no copied cached archive. Source cache is serialized across concurrent builders.

## Qualification before the regression fixes

- Fresh kernel `9b5670ab5215f0dc27e3197e89ab9f9e9d1dbb14633fc0f596adbbaaa382b819`, Linux35784ffc, disk `37f76718a298a6468894f89149680cc8183a25573fa60d57610e3da56813939e`.
- `/workspaces/modelos/jobs/merge-gpu-final-r1/done.json`: same-image CPU preflight1024 exact IDs/text plus280 compiled streams; GPU16644 exact IDs/text across the four required complete HTTP/SSE shapes. Eight idle vCPU counters were zero in the sampled second. Pre-M5 diagnostic only.
- `/workspaces/modelos/jobs/repo-publish-cpu-r4/done.json`: fresh-image complete CPU acceptance, observed1858 drops at5%, roles/moves/high-RAM/idle/NMI and six malformed/absent disks.
- Pair/cold evidence remains `docs/proposals/one-system-merge.md`; do not transfer its timing to a later kernel.
- B24/B48/chunk/prefix remain not_run on the combined asset. Production reserved VRAM/VA ownership and live Qwen moves are unfinished. M6 native launch construction follows this merge; replay is interim.

## Regression investigation, before further retirement

- Coordinator wake00:35 identifies byte-loop RAM copies, one-event TCP polling/flush, and helper wake as suspects, not measured causes. Keep `/workspaces/hw/eval-image` and its rebuilding inputs unchanged.
- First isolated candidate changes only role `memcpy` to ERMS `rep movsb`. Architecture MMIO copies remain separate. Synthetic per-Step work, event draining and helper policy are not changed in that candidate.
- Repo framework request: preserve the earlier pair/cold ability and collect per-request component deltas through the one runner. Current short `gpu` checks only CPU+newGPU; `perf` can take the frozen comparator payload. Both need identical own-worker exact gates.
- Existing old control exposes binary profile op8/reset and op7/read on7373 and `/modelos_gateway_profile?op=1/2` for text/TCP CPU time. New owner exposes `/modelos_stats` and `/modelos_profile/reset`; extend those totals rather than adding another harness or second product image.
- Raw jobs are detached source/input snapshots; no raw logs/captures enter Git.

## Timing collection interface (ec4ac0a)

The synthetic-work exclusion is qualified by `merge-step-r1`; B1/B64 now
match the frozen control's warm complete-request boundary in the two-request
diagnostic. Short-output and resume-boundary differences remain. Details are
in `docs/proposals/one-system-merge.md`; no final-table claim.

Optional profiling is implemented in the same image: after draining, POST
`/modelos_profile/reset`; after the exact complete request, GET `/modelos_stats`.
It adds owner_ns, engine_profile, text_profile, profile_tokens/loops without
removing existing fields. All vector indices and overlap/clock boundaries are
in `serve/platform/README.md`. Default service leaves timing disabled. Boot
ROLE_GPU_DISK records read_ns and crc_ns separately. The old control remains
unchanged and has binary7373 ops8(reset)/7(read16u64), plus its existing HTTP
gateway profile endpoint. Please retain these counter snapshots per request
through the shared runner; do not add another launcher/oracle/framework.


## Current one-main interface on local Workspace storage

Use `MODELOS_TEXT_CARGO_HOME=/workspaces/serve/cargo-home JSON_C_PREFIX=/workspaces/serve/loadgen-tools/root/usr ./modelos build --out /workspaces/modelos/build`. The kernel is `/workspaces/modelos/build/bzImage`; read `kernel`, `kernel_sha256`, `disk`, `disk_sha256`, `repo` and `linux` from `build-done.json`, rather than guessing a mutable disk alias. Default builds, immutable images, frozen submissions and results use `/workspaces/modelos`, not pod scratch. Terminal jobs remove their complete owned input snapshots while retaining results/receipts. GPU admission and launch both require20% free root disk.

Sourcef8b104bd/kernel3263b81d passes the phase-0 CPU/GPU and required warm/resume pair on the recovered local disk; exact bounds are in the merge report and conformance. All three native component gates remain enabled. Their full output bytes are saved by the shared QMP path after requests/idle, not printed through the startup serial path. Qwen still runs captured whole programs: the full native Step is not qualified. The fixed control remains pinned. New producer model-view metadata does not by itself complete the missing clean-repository capture/fixture producer.
