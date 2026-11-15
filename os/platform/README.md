# os/platform

## What it is

Boot glue and the machine-level envelope: the ordered boot stages, the entry
assembly calls into, the serial line, the clock, the zero page, the object RAM
pool, the processor state and the AP startup sequence, and the bounded wait the
workers sleep on.

## Public interface

- `boot.rs` — `Stage` (`ImageMetadata`, `GpuBootRestore`, `NativeAcceptance`,
  `TextOwner`, `Serving`), `Boot` (enter/fail, elapsed figures), `Cores`
  (owner plus workers), `Fixture`; `ImageSource` (capacity plus a read that
  fills caller bytes) and `create_image_from(source, page, directory)`, the
  `image_metadata` stage, which reads the header page, then the directory the
  page names, then calls `create_image(page, directory, disk_bytes, policy)`.
  `disk::Disk` is the producer: it brings the NVMe controller up behind BAR0
  and answers `ImageSource`, so a boot registers the Instance its Image
  declares. `engine::boot_stages` runs the stage.
- `entry.rs` — `start_kernel` and `role_fault`, the two symbols `head.S`
  calls. `start_kernel` brings `Cores` up and then hands the machine to
  `engine::boot_stages::Owner`, which owns the stages and the serving pass.
- `envelope.rs` — `role_puts`, `role_hex`, `role_now_ns`,
  `role_boot_params_store`, `role_memory_init`, `role_ram_contains`,
  `mos_net_panic`, plus `boot_params()` and `write_str`.
- `processor.rs` — `role_core_init` (GDT, TSS, IDT, APIC, PAT),
  `role_start_aps` (PIT calibration, MADT walk, INIT/SIPI, park), and
  `role_ap_entry` with its mailbox.
- `objects.rs` — the three allocator ports over `os/mem`'s one table:
  `mos_role_ram_alloc`, `mos_owner_ram_address`, `mos_role_object_free`.
- `pci.rs` — configuration space, the bridge walk and BAR sizing, shared by
  both boot devices.
- `disk.rs` — the boot's NVMe disk: class 0x0108 to a ready controller, and
  that controller as `ImageSource`.
- `net.rs` — `Net`, the NIC ABI as `server::serve::Transport`.
- `nic.rs` — the device the net crate polls: the six `mos_nic_*` calls, over
  PCI configuration space, split virtqueues in model objects, the notify BAR,
  and a fixed 2 MiB-leaf mmap pool. Polled only: no interrupt handler, no
  MSI-X, no netdev.
- `wait.rs` — `mos_role_wait_word`: one bounded `UMWAIT` on a live 32-bit
  word, returning 1 only on an exact match.

## Depends on

`os::memory` (the object table), `os::engine` (the loop), `os::server` (the
transport trait). Nothing here allocates.

## Test

```sh
cargo test --lib --manifest-path os/Cargo.toml platform::
```

The kernel-side half is verified at link time: `head.o` plus
`role-runtime.o` resolves every symbol, NIC included. `./modelos build` reaches
`vmlinux` with no undefined symbol.

The NVMe startup owner is `disk::Disk::begin` followed by one `Startup::poll`
per existing entry owner pass. Controller Pending is retained, not limited to
64 polls; the boot deadline holds all original DMA resources on failure and
reports the actual phase/status. Network and text backing retain original
RamBuffer pins and use their CPU aliases, never a physical DMA address.
CPU controller tests simulate the device. Real firstboot r5 reached all eight
cores but failed NVMe and faulted on the old network PA; neither is qualified
as fixed in a guest until the next coherent boot.

`Net::poll` returns a status (`Result<()>`), matching the original stack's
zero-on-success convention. A successful poll always reaches the existing
server accept/read/control-reply pass, including when the connection table is
empty. It does not claim that a frame or model token was produced. Physical
HTTP first use is checked by the focused `./modelos test boot` diagnostic.

The original RAM address ABI remains a physical-address observation for DMA
and debugger clients. Registry CPU writes use ram_cpu_address, which validates
the same current RAM Object and resolves its actual kernel direct-map alias.
Returning a physical scalar does not grant a CPU-dereferenceable pointer.

The serving std component uses `tls::initialize` after Memory is available. It
copies only linker-declared initialized bytes into one charged RAM Object,
zeros the TLS tail, then installs a Variant II TCB after the aligned template.
Processor startup and AP numerical kernels do not share its thread-local state.
The `platform::tls::tests` subset checks copied data, negative offsets, zero
tail, independent backing and refusal without mutation; real FS/MSR behavior
requires the next actual guest.
