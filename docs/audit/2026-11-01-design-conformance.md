# Design conformance audit — 2026-11-01

Project baseline: `8f15de15f2d6466264242fb7372368e9fc254cb5`. Linux trim pin:
`870b4eab27eb8d726f3816d4bd962e2dab112f42`; L1 Linux:
`f929f7155e173f59f50f889d69af499f7f4f8683`; L1 NVIDIA:
`3751c47901dccc668830e38f8970c06788a4e314`. File:line citations below are
against these revisions unless a later revision or uncommitted hash is named.
All design sections, operator instructions, test plan, AGENTS and CONTRIBUTING
were read. The execution limits were four build jobs and CPU guests of 1/4 GiB.

## Conformance map

| Constraining statement | Implementation/artifact with exact location | Audit verdict |
| --- | --- | --- |
| §5.1: enter a built-in service in ring 0, no guest user executable | Public Linux `init/modelos.c:51-97` logs CPL and mm, creates kernel workers; `init/modelos_rust.rs:22-31` delegates to that C entry. `serve/serve_core.c:216-224` checks CPL/mm/init_mm; `docs/gpu-serve/l1-qwen.log` contains `L1_RM_CONTEXT cpl=0 mm=none` and `L1_QWEN_PASS ...`. | Trim C/Rust profiles freshly built/static-checked/booted; L1 ELF freshly checked, historical GPU log independently validated. No fresh GPU runtime acceptance. |
| §3/§5: remove traditional process/user-VM service from selected image | Public Linux `mm/Makefile:150-156` excludes mmap/memory/gup/rmap/VMA objects; `arch/x86/entry/Makefile:17,31` separates kernel-only entry. Fresh C/Rust and L1 audits have no forbidden symbols and zero user GDT entries. | Trim/L1 conform within the checked image. Separate CPU serving image violates this: **A01**. Kernel tasks, GPU VAs and hardware mappings are permitted, not a process abstraction. |
| §5.1: stable object-lifetime mappings, explicit privileged changes | Public Linux `arch/x86/mm/init.c:825-856` creates the kernel text-patching root; `serve/serve_core.c:140` maps reserved model RAM; public L1 `init/modelos_l1/replay.c:23-37,115-124` maps memory during loading. | These are consistent with the revised §5.1 contract. The discarded absolute “one mapping never changes” rule must not be reintroduced. GPU asynchronous lifetime/generation coverage is still partial. |
| §1/§8: no libcuda or CUDA userspace after ModelOS entry | Public NVIDIA `src/nvidia/arch/nvalloc/unix/src/modelos-rm.c:8-49` calls `RMAPI_EXTERNAL_KERNEL`; L1 `replay.c:13-16,21-34,174-205` calls direct allocation/control/mapping, then writes the channel doorbell at `:152`. `serve/gpu/prepare-reference.sh:37-40` confines libcuda to the stock recorder root. | Direct RM is real. Builder/recorder/gateway Linux userspace is explicitly outside the ModelOS boundary; its presence is not a hidden runtime dependency. Historical console plus fresh ELF checks support this bounded claim. |
| §7/D1: compile at load time, no runtime JIT, mature backend required | `serve/gpu-l1/build-modelos.sh:36-44` invokes the compiler before linking; `make-qwen.py:15-80,89-111` transforms the CPU arithmetic graph and invokes clang/ptxas, extracts cubin resources. Public L1 `replay.c:126-154` installs compiled code and launch metadata. | Load-time compilation implemented. The custom single-CTA translation is not an accepted mature backend; Rust/core/backend milestone remains open. Image admission checks are incomplete: **A03**. |
| §4: Model Image is immutable/versioned, compatibility checked before acquiring resources | `serve/qwen.h:29-42` supplies layout/header and immutable model pointer; `serve/serve_core.c:132-170` validates dimensions/tensor bounds. L1 `replay.c:115-119` checks only magic and bytes after device setup. `serve/gpu-l1/image.py:68-80` emits payload arrays. | CPU layout checks are useful partial evidence. No full node-side image/compiler/firmware/hash/shape compatibility gate: **A03**. The host analyzer's later hashes are not load admission. |
| §4: Instance lifecycle and generation; Request resource owner; Job and Task semantics | `serve/serve_core.c:40-58,176-210,285-380` supplies domain state, exclusive worker claim, private arena admission and reclamation. `serve/qwen.h:43-56` sizes per-request KV. L1 `replay.c:155-163` uses one shared state for sequential validation cases. | Request-like CPU ownership exists. No full instance generation/retain/restore API, training Job/backward/optimizer state, or generic generation/epoch/fenced asynchronous Task path was found in these implementations. This is a disclosed destination gap, not a completed Rust object core. |
| §4.3/§6: bounded resources, cancellation/drain and transport backpressure | `serve/serve_core.c:189-210,230-278,285-380` finishes CPU work before arena reuse; `:416-429` caps connections and sets a send timeout. | CPU cancel/reclaim freshly passes. Receive-side incomplete frames are unbounded: **A06**. L1's success path checks the release semaphore (`replay.c:165-170`), timeout retains RM (`probe.c:61`); error cleanup still has **A04/A05**. GPU concurrency/cancellation and a TCP GPU service remain absent. |
| §9/D2/§16: C2 retained data, reconstructed execution, live device context are separate | Historical `serve/gpu-kexec/results/ram-result.json:2-9` validates 2 MiB stock-to-stock only. Later project `755785f`, `kernel/kho/verify.c:22-43` requires warm KHO and checks every byte; `docs/kernel-trim/kho/warm-result.json` records the actual ModelOS receiver. | RAM continuity now reaches ModelOS, superseding the old link-only blocker. No model weights/code/KV/request manifest, checked resumed token, GPU reconstruction or K2 adoption was demonstrated. No recovery timing/extra-KV result follows. **A10** covers stale status. |
| §9.1/D3: per-platform memory contract | CPU `serve/serve_core.c:24-25,140` reserves/maps host RAM. L1 `replay.c:109-124,195-197` explicitly allocates host/control and GPU weight/state regions. `serve/gpu-l1/modelos.config` is x86; `docs/gpu-serve/l1-qwen-result.json:35-56` records an 8-GiB historical guest and a model at physical 4 GiB. | RTX has distinct host/VRAM copies. No measured complete host+VRAM accounting or native arm64 GB10 implementation/unique-physical-page accounting is accepted. The audit did not launch that 8-GiB GPU guest. |
| §0/§12/§16: 1.3x primary performance, strong baselines and same-core/backend attribution | `tests/protocol.py` emits a not-run protocol; `docs/test-plan.md:166-233` defines baselines, offered load, uncertainty and total costs. Uncommitted perf tools are separate exploratory baseline work. | No completed C1/1.3x comparison, real LoRA or production soak/failover result. Correct token output and a successful build do not establish performance advantage. |
| §0/§10/D4: C3 deferred under quote 41 | `docs/test-plan.md:135-137,237-244` explicitly defers isolation. Current C/driver trusted paths do not certify the future checked-GPU/Rust ownership contract. | No C3 acceptance is claimed. Do not impose the superseded isolation gate on current performance work; **A10** asks the coordinator to reconcile the stale milestone row. |

## A01 — High: serving source boundary and acceptance checker disagree

The freshly rebuilt serving ELF retains `do_mmap`, `handle_mm_fault`,
`start_thread`, `user_mode_thread`; see the committed [fresh ELF audit](../../results/archive/docs/audit/evidence/2026-11-01-serve-entry.json).
This violates design §3.1/§5.1 even though all sampled service tasks have no mm.
The fresh runtime independently passes 5×64 tokens, concurrency/cancel and
115 admitted/115 released with zero live arenas/descriptors/bytes.

`serve/client.py:190-202` omits all four names from its forbidden-symbol regex,
then writes `pass=true` and prints `S5_ALL_PASS`. Consequently
`docs/minimal-serve/README.md:148-150,167` and
`docs/minimal-serve/results.json:734-742` overstate whole-image static acceptance.
The common `kernel/audit-entry.py`/`tests/run.py:125-171` correctly preserves FAIL.
Later trim evidence `755785f:docs/kernel-trim/kho/serving-four-symbol-refs.json`
also shows live callers into `do_mmap`/`handle_mm_fault`; deleting only symbols
or weakening the test would not remove those dependencies.

**Instruction → serve (`serve/build.sh`, integration patches, client and CPU
report): remove the retained user-entry/user-MM dependency roots in the serving
image, and make the standalone client/report use the same complete ELF verdict
as the common audit; close only with a fresh passing integration result.**

## A03 — Medium: the L1 image compatibility gate is incomplete

Public Linux `f929f7155:init/modelos_l1/replay.c:115-119` checks a seven-byte
magic and total byte count, then allocates GPU buffers. It does not validate
the dimensions, tensor offsets, image hash, architecture/firmware/trace identity
or complete launch contract described by design §4.1/§7/§8.1. Device setup has
already occurred in `probe.c:42-56`. `image.py:68-80` turns payload bytes into
arrays; this is not node-side compatibility validation. The image is a trusted
bundled validation fixture today, so this is not evidence of an exposed tenant
exploit or a demand to resume C3.

**Instruction → serve/L1 (`replay.c`, `serve/gpu-l1/image.py` and image producer):
make the selected image's complete compatibility/layout/resource contract
machine-checkable at admission, and reject mismatches before live model/device
resource acquisition; keep the current workload-specific acceptance label.**

## A04 — Medium at baseline, subsequently closed by owner

At `replay.c:115`, `source=memremap(...)` succeeds. Either following `L1_TRY`
at `:118-119` can return directly through the macro at `:20`, bypassing
`memunmap(source)` at `:124`. Recursive RM client free cannot unmap this
independent kernel CPU mapping. This contradicts §4.2's loading-failure cleanup
and §5.1's explicit mapping lifecycle. No GPU fault was injected by the audit.

**Closure:** project `7e71dd5` pins public Linux
`bb3f4e4518b13a26d48cc71a45dc7654da709d94`. Its `replay.c:183-196` obtains
already-allocated weight/state resources before `memremap`; the old intervening
`L1_TRY` returns no longer exist. The bad-header and normal paths both unmap.
This exact baseline leak is therefore closed by source review. A03 remains:
the latest `:191` still validates only magic and byte count. A05's `probe.c`
free-failure path is unchanged. No credit is taken for implementing this fix.

**Instruction → serve/L1 (`init/modelos_l1/replay.c`): route every failure after
the successful source memremap through ownership-aware cleanup that unmaps it
exactly once and preserves the failing RM status.**

## A05 — Medium: failed RM free still releases its adapter owner

`probe.c:61` properly retains resources on `NV_ERR_TIMEOUT`. However `:62`
only logs the status of `modelos_rm_free`, and `:63-64` unconditionally drops
the adapter and stack even when free failed. Compare the explicit retained
ownership contract already implemented in public NVIDIA
`3751c479:kernel-open/nvidia/modelos-submit.c:49-60`.

**Instruction → serve/L1 (`init/modelos_l1/probe.c`): propagate/record recursive
RM-free failure and retain the adapter/resource ownership required for safe
recovery instead of continuing successful-release teardown.**

## A06 — Medium: 16 partial TCP frames can occupy every control slot

`serve/serve_core.c:74-87` performs blocking receives with no deadline;
`:285-307` waits for header/budget/prompt before admission. `:416-429` limits
connections to 16 and configures only `sk_sndtimeo`. Sixteen connected clients
that send no complete header retain all slots indefinitely; later healthy
clients are rejected. This is a source-derived reliability defect against
§3.1/§6's bounded admission/backpressure, including for one trusted tenant's
buggy or disconnected clients. No new production exposure is implied.

**Instruction → serve (`serve/serve_core.c`): bound incomplete-frame and idle
control-connection lifetime, release their slots on expiry/disconnect and
preserve cancellation/drain accounting for already admitted work.**

## Target-gap handoff

These are planned architecture work, not regressions hidden by this audit:

- **serve/perf** — implement and qualify the Rust object core and mature backend,
  including Instance/Job/Task generations, real LoRA and a same-core/backend
  Linux comparison; current C domain and sequential L1 checks remain prerequisites.
  The later governing quote 45/commit `335169e` also requires measured persistent,
  CUDA Graph, device graph and hybrid launch paths plus standard GPU techniques.
  The generalized resource interpreter's two successful layouts do not close
  those newly recorded requirements.
- **l2** — close the named user-launch/DMA/firmware capture gaps in
  `docs/gpu-serve/l2.md:153-225` and qualify actual RM-free GPU output before
  separately claiming kernel-only integration. The audit verified the existing
  seven captures, not a replayer.
- **kexec/trim** — use the now-passing receiver prerequisite to demonstrate the
  retained model-state manifest and checked resumed token; report reconstructed
  execution independently from live-context adoption and include full pause costs.
- **serve/coordinator** — qualify the native GB10/arm64 memory/placement contract and
  publish measured physical allocation accounting separately from RTX VRAM/staging.
  No fixed memory saving or universal coherence property is established today.
