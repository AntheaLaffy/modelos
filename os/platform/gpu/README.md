# GPU platform resources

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

Depends on `dev/gpu/bootstrap`, original System Scope/CRC/CPU aliases, canonical
PCI/MMIO/ObjectMemory, RTC and Engine Step. Run touched boot_memory CPU checks
and kernel-feature check in the canonical target. Physical bootstrap/PCI/DMA
and first served model still require actual guest evidence. Actual PCI absence
is distinguished from bad identity/mapping/clock, while retaining the control
plane; neither case publishes NativeAcceptance or model Ready.

`Restore::take_mmu` hands off one persistent MMU sequence only after exact
Booted completion. It shares retained RefCell register ports with GSP instead
of inventing a mutable BAR slice. Original arenas resolve RAM table words;
immutable payloads never do. MMU port/coherence uncertainty retains ownership
and refuses ticket completion until actual reset.
