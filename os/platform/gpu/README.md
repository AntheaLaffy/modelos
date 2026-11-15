# GPU platform resources

`platform::gpu::Claim::for_program` is the physical resource entry. It compares
op33 identity with real PCI, disables decode/master before sizing BARs, skips
each 64-bit high word and maps only required windows through the shared UC
mapper and its actual all-core fence. `bar` and `configuration` borrow this
same non-Copy claim. Failure keeps the original claim and partial mappings;
Drop never resets, frees or grants completion.

Depends on `dev/gpu/bootstrap::{Program, hardware::Plan, ports}`, canonical PCI
config cycles, E820/ObjectMemory and `platform/mmio`. Run the `gpu_bootstrap`
CPU tests, `platform::pci` lib tests, then the kernel-feature check in the
canonical Cargo target directory. These tests simulate hardware facts and
resources. First physical claim/bootstrap still needs an actual entry caller,
imported RAM, a real clock, an empty Step and subsequent model activation.

`Restore::new` now consumes sealed actual system payload initialization and
assembles Claim, RTC, same arena aliases, shared MMIO/GSP and charged exact
TX/RX/copy scratch. Entry drives its original Executor/Step once per existing
owner pass. Whole completion yields Booted; partial/unknown failures retain
all original owners. Model code/weights/KV/MMU initialization and Native
Binding remain later steps, never inferred from bootstrap completion.
