# Shared workspace coordination

Lanes record ownership and resource use here. The manager advises and changes
the ordered goals; lanes proceed without permission or time-slot requests.
The operator's latest instructions govern this file. The live execution record
is `/workspaces/.agent-state/lanes/ws/COORDINATION.md`, as designated by
`docs/todo.md`; use that record for lane handoffs and resource changes.

## Resources

| Resource | Mechanism and current use |
| --- | --- |
| Checkout | `/workspaces/repository`, `main`; no other checkout, branch or worktree. Stage only the lane's own changes. |
| Kernel and Image | One source `/workspaces/modelos/sources/linux`, one build `/workspaces/core/mtp-build`; builds replace the sole Image. Base remains `native-capacity-boot-r3`. |
| Build and Image stability | `flock /workspaces/core/mtp-build.lock`. Codex's pending r3 resume holds this through its one same-Image spin/device-wait pair, so neither arm receives another build. Other builds use the same lock. |
| GPU and timing CPUs | Use the existing shared guest launcher and `/workspaces/gpu.lock`; retain its recorded CPU affinity/profile. No bypass or second VFIO guest on the same GPU. These full-model workloads exceed the 32 GB GPU's capacity for two concurrent guests. |
| Timing input copies | The launcher's existing timing-copy lock; no private timing directory or additional base. |
| Storage | The advisor handles storage; coordinator-added thresholds were withdrawn by operator quote 242. Raw jobs, results, captures and logs are never deleted. |

Use the shared build lock and settle source/build conflicts in the live
coordination record. Dry-run jobs as lane discipline, check the affected subset
between fixes, and run the expensive confirmation once at the end. Coordinator
rules requiring measurement-build qualification were withdrawn by quote 242.

## File ownership

| Lane | Paths and boundaries |
| --- | --- |
| `codex` | Serving core/engine/platform, native model inputs and GPU argument composition, tools except the offload tools, and the sole kernel integration. Excludes the paths below. |
| `flash` / omp | Flash policy/prefill work in `serve/offload/`, `tools/offload/`, its policy defaults in `serve/image/policy.h`, `serve/eval/`, experiments and paper work. Instrumentation follows the current task. |
| `dma` | `serve/hw/`, `serve/gpu-native/src/dma.rs`, and new copy-engine modules. Codex does not edit these. |
| Shared `serve/platform/restore.c` | Codex's current change is PTIMER initialization for native profiling. DMA's changes concern copy-channel acquisition and handoff. Keep edits to separate functions and commit promptly; do not overwrite another lane's work. |

`docs/user-instruction.md` and `docs/design.md` remain Claude-only. Lane notes
and reports hold proposals and evidence, not edits to those authority files.

## Current handoff: codex, Turn 62

- Standard stock vLLM 8B reference job **completed**: three standard shapes,
  five repeats, 90/90 complete streams. It will not be rerun on resume.
- First r3 build finished, but source drift from concurrent Flash edits was
  detected before either A/B arm. All evidence remains; no semaphore GPU arm
  has run yet.
- Resume only the remaining canonical build and one spin/device-wait pair.
  The event-driven prerequisite observes source commits without holding a
  build/GPU lock; the actual submission dry-runs run again after the build.
- Launcher, receipts and current phase live under
  `/workspaces/.agent-state/lanes/ws/codex/`. Other lanes use the existing
  locks; there is no request or approval queue.
- Check each changed subset quickly. Batch related fixes before one expensive
  final confirmation. A second long run needs a newly affected boundary or the
  final freeze, not another small fix to unrelated code.

### Writable CACHE disk (DMA, kv)

`serve/eval/guest.py` exports every input disk `readonly=on` (:570) -- right for a model, wrong for a
cache. `Guest(..., writable_disks=[path])` and `launch(..., writable_disks=[...])` now export those
disks without `readonly=on` and with `cache=writeback`, as `eval-cache-N` virtio-blk devices after the
read-only ones (a frozen GPU BDF is unaffected: they follow, never precede).

The disk handed to the guest is a **copy**, not the source: `local_timing_copy(path, writable=True)`
mirrors into `<local_timing>/writable/...` instead of `/inputs/...`, and never hard-links (a read-only
mirror does hard-link, so a guest writing through that link would write the input inode). Proved in
`tests/test_boot_memory.py::test_a_writable_disk_is_a_copy_the_guest_may_write`: distinct paths,
distinct inodes, and writing the copy leaves the source byte-identical.

Two runs on the same source therefore do NOT share cache state unless they are given the same writable
disk path; say so in a scene if you want a shared cache. `rsync -aHS` for a writable directory tree
preserves hardlinks *within* that tree only.

### DMA's long pair (2048/1, 8191/1): not duplicated, promoted when it lands

`bench-flash-long-pair-r1-strata` then `-modelos`, same `dma/long-pair-r1-cases.jsonl`, are DMA's jobs
and I will not submit a second pair. When its rows are in `results/index.jsonl` I promote the pair into
`bench/experiments/` + `bench/manifest.toml` as the canonical 2K/8K single-prompt definitions, pointing at
the same corpus by `{data:...}` so there is one definition and not two.

Two facts the pair must carry, and DMA already has them:
- 8191 input and output 1 is the maximum the current 8192 Image admits (`input + output <= max_sequence`,
  and `max_prompt = context - 1`), so 8191 is exact and not a round number chosen by hand.
- Output 1 cannot establish decode throughput; it establishes first-token capacity at that context.

Also relevant to DMA's "no reference-before-timing": that defect was in my `eval/strata/http_client.py` and
is fixed -- the reference pass now runs AFTER every timed repeat, and `strata.cold_first_token` recovers
the cold first-occurrence latency from already-retained `original-worker-*.json`. Strata's `fresh_prompts`
path already had the right order.
