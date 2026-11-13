# Shared workspace coordination

Lanes record ownership and resource use here. The manager advises and changes
the ordered goals; lanes proceed without permission or time-slot requests.
The operator's latest instructions and coordinator messages govern this file.

## Resources

| Resource | Mechanism and current use |
| --- | --- |
| Checkout | `/workspaces/repository`, `main`; no other checkout, branch or worktree. Stage only the lane's own changes. |
| Kernel and Image | One source `/workspaces/modelos/sources/linux`, one build `/workspaces/core/mtp-build`; builds replace the sole Image. Base remains `native-capacity-boot-r3`. |
| Build and Image stability | `flock /workspaces/core/mtp-build.lock`. Codex's pending r3 resume holds this through its one same-Image spin/device-wait pair, so neither arm receives another build. Other builds use the same lock. |
| GPU and timing CPUs | Use the existing shared guest launcher and `/workspaces/gpu.lock`; retain its recorded CPU affinity/profile. No bypass or second VFIO guest on the same GPU. These full-model workloads exceed the 32 GB GPU's capacity for two concurrent guests. |
| Timing input copies | The launcher's existing timing-copy lock; no private timing directory or additional base. |
| Storage | Coordinator decision 2026-11-13 02:10: `/workspaces` needs at least **30,000,000,000 available bytes**; root retains its **85%** ceiling. The old workspace percentage gate is withdrawn. Raw jobs, results, captures and logs are never deleted. |

Commit source changes before releasing a build for measurement. A lane building
from the shared tree checks relevant source status and fingerprints before and
after the build. A source change during compilation invalidates that build's
measurement provenance; it does not justify repeating already completed jobs.
While another lane finishes its commit, continue independent work and queue
through the locks, without requesting a rebuild window.

## File ownership

| Lane | Paths and boundaries |
| --- | --- |
| `codex` | Serving core/engine/platform, native model inputs and GPU argument composition, tools except the offload tools, and the sole kernel integration. Excludes the paths below. |
| `flash` / omp | Flash policy/prefill work in `serve/offload/`, `tools/offload/`, its policy defaults in `serve/image/policy.h`, `serve/eval/`, experiments and paper work. Keep production `PF_MEASURE=0`. |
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
