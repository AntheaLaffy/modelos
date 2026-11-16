# Physical GPU resources

## What it is

`Restore::new` consumes sealed original System payload initialization and owns
the actual bootstrap activation. Entry advances its existing Executor/Step
once per owner pass, beside the control plane. Successful whole completion
exposes the same `Booted`/GSP owner; code, weights, KV and Native binding still
require model activation.

Resources come from `Claim::for_program`: actual PCI identity/header, decode
and master off during BAR sizing, high halves skipped, only required windows
mapped through shared UC MMIO and the all-core fence. Exact-width config writes
preserve W1C status. Actual FADT-described RTC, original arena pins and one
charged exact metadata/TX/RX/copy frame survive partial/unknown failure. No
Drop releases a claim, resets, frees or grants completion. Immutable Program
and tokenizer payloads never become writable bootstrap RAM ports.

`Restore::take_mmu` hands off one persistent MMU sequence only after exact
Booted completion. It shares retained RefCell register ports with GSP instead
of inventing a mutable BAR slice. Original arenas resolve RAM table words;
immutable payloads never do. MMU port/coherence uncertainty retains ownership
and refuses ticket completion until actual reset.

## Public interface

`Restore::{new, take_mmu, take_channels}` and `Claim::for_program`.

## Depends on

Depends on `gpu/bootstrap`, original System Scope and CPU aliases, canonical
PCI/MMIO/ObjectMemory, RTC and Engine Step. Run touched boot_memory CPU checks
and kernel-feature check in the canonical target. Physical bootstrap/PCI/DMA
and first served model still require actual guest evidence. Actual PCI absence
is distinguished from bad identity/mapping/clock, while retaining the control
plane; neither case publishes NativeAcceptance or model Ready.

## Test

Actual `gpu-bootstrap-r1` on source5de4b628 reached the full original
bootstrap Step and private MMU Space in a GPU guest, with a real HTTP200.
It did not activate/serve a model. The launcher reported BAR P2P unsupported;
no peer-DMA qualification follows. Native channel handoff is now wired through
`Restore::take_channels` and its charged one-time registry; physical handoff
passed in the actual `native-channels-r1` GPU guest. Fresh model mappings and
tensor copies are a separate changed-source first-use boundary. Its README describes the exact
ownership seam and touched CPU checks.

`space::Mapped::into_unmap` hands the original Unmap transaction and VA
reservation to the caller after old users drain. `Space::with_unmap_device`
borrows the original Memory, PageTables and hardware MMU for that caller's
Step. The Image owner builds and progresses retirement Steps; this GPU
mechanism owns neither an engine graph nor an Image allocation table.
