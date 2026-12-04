# Platform envelope

## What it does

CPU boot glue, firmware discovery, processor startup, serial output, clock,
RAM-object access, TLS and the shared CPU MMIO service. Startup and serving
advance through the existing engine owner loop; each stage retains its disk,
System or Image owners for their whole lifetime. Device implementations
live in `os/disk`, `os/gpu`, `os/nic` and `os/pci`; no device compatibility entry
remains in this module.

## Public interface

`entry::start_kernel` is the assembly handoff. It initializes the CPU envelope
and runs the existing engine boot and serving owners. The activation owner
keeps its serving and failure flags directly; `system::System::poll` advances metadata reads through the same
DiskDevice and Step completion path as payload initialization.
`objects::with_memory` borrows the one ObjectMemory table for allocation,
release, RAM admission, accounting and Instance ownership. `ram_cpu_address`
returns the current RAM Object's CPU alias; physical addresses stay in its metadata.
The other platform ports supply serial/clock, core rendezvous, RAM Objects,
firmware tables and MMIO mappings to those owners. `acpi::nvme_bar` parses the
platform's installed `NVDM` requester-domain handoff for the original NVMe
queue and retained GPU BAR1 owner; the wire contract and physical deployment
conditions are in `os/disk/README.md`. The platform retains the actual IOMMU
mappings; a firmware record never installs them.
`processor::owner_cycles` reads architectural fixed counter 1 on the owner
core when CPUID exposes it; it never substitutes the elapsed TSC. The fixed
counter counts OS/user unhalted cycles, without overflow interrupts. Its width
accompanies the observation for wrapping differences. The installed wake/timer
and spurious entries count actual external interrupt deliveries on all cores.
`execution_counts` observes acknowledged online permanent contexts, including
parked APs; it is not a scheduler-thread count or the configured vCPU count.
Host builds return missing hardware observations.
Startup, worker wakes and cache/TLB rendezvous share one ordered APIC ICR
sender. Firmware MADT entry lengths are checked before local APIC fields are read.

The System disk is `disk::nvme_device::Disk`, created by its asynchronous
`begin`/`Startup::poll` mechanism. System retains the namespace pin, Move cell
and final metadata destinations through the actual Step fence, including
timeout or uncertain completion. There is no per-read staging copy or private
polling loop. Model Images use `disk::virtio_blk::ModelDisk`.
The physical GPU claim, restore, spaces and channels live in `gpu::device`.
Moving these modules does not prove device completion or model readiness.

## Dependencies

The one Memory Object table, engine owners, firmware/CPU instructions and the
common resource types. The TLS owner retains the std text component's charged
backing; core startup and Expert workers do not share its thread-local state.
Dynamic TLS uses the linked module's offset directly in that installed block.
RAM DMA addresses are physical observations. CPU users obtain the validated
current Object's direct-map alias through the existing RAM access port.

## Testing

Run the `platform::` library subset through `os/Cargo.toml`, using the Workspace's queued `cargo` command. These CPU cases simulate privileged
operations. `./modelos build` checks the assembly/runtime link; the unified
`./modelos test boot` modes provide actual serial, HTTP and device evidence.
Guest starts, HTTP responses, whole-job success and model inference are counted
separately. A source relocation alone adds no physical qualification.

The Linux `linux-vendor` build reads CLOCK_MONOTONIC at the existing clock
seam so the shared placement and source-cost policy observes elapsed time.
Bare-metal execution keeps its calibrated TSC clock.
