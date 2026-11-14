# Model Image inputs

This directory builds and validates immutable model inputs. Device code comes
from original engine binaries; these tools describe and package it.

- Native weights, rotary coefficients and Programs are laid out by
  native_image.py. native_descriptor.py publishes their semantic directory:
  model identity, geometry, serving demand and typed tensor/Program extents.
- model_disk.py attaches model inputs separately from the system boot Image.
  The owner reads the directory at activation. Core identity and capacity come
  from the loaded Instance through the C/Rust ABI, rather than generated Rust
  constants or a build-time VRAM reservation.
- native_boot.py packages device initialization. Captured device initialization
  is not a model identity or a native serving schedule.
- strata_data.py, strata_programs.py and strata_graphs.py describe retained
  Flash inputs. flash_descriptor.py appends model identity to the immutable
  initialization source, together with original Program banks and aliases.
  Root version 9 also carries the same-source logical disk extent/object catalogue;
  the old startup-global catalogue and its boot payload copy are removed.
  Rust checks Program and Tensor/control bank/span/alias tables and sizes
  mutable metadata from admitted counts. The Image loader owns source borrows
  and fences through retirement. These tables have no generated C binding.
  Original graph templates, context, counters, ranks and wait patch points
  also enter the runtime directory; no Graph C arrays or shape maxima remain.
  Draft/live ports, slot mapping and Expert topology still need migration
  from generated C tables. Prompt/weight geometry, text and state operands bind
  from the selected Image and Memory layout at activation. Paired training requires a runtime Job descriptor before admission.
- text.py and strata_tokenizer.py bind the actual tokenizer inputs.

The runtime owner is in ../engine; the core Image/Instance contract is in
../core. CPU producer tests validate layouts and directories without qualifying
GPU arithmetic. Functional GPU acceptance must compare actual outputs with the
reference engine; it is separate from timing.

## Flash device rendezvous

`strata_waits.py` binds the Image's `offload_programs.wait_program` descriptor
(`module`, `entry`) to the original ELF ptr/u32 parameter ABI and compares its
complete text directly with the loaded Program banks. `strata_graphs.py` requires
all plain window waits to lower. It emits causal ranks, publication ownership
and live parameter patch points; the native wait-chain backend posts hardware
semaphore acquires with TSG switching. Runtime operands come from the live slot's
controls and must name that Instance's bounded handshake flags. A malformed
binding fails preparation. There is no policy knob or spin fallback.

Run the adjacent CPU functional checks with
`python3 -m unittest serve.image.test_strata_waits`. They compile the actual
owner translation unit, relocate every retained window publication, and exercise
the native lowering against its original QMD/CB operands. Device execution and
reference-output acceptance are separate functional checks; this is no timing
qualification. Conditional and copy-with-wait Programs retain their original
semantics until their effects can be expressed by the same Program compiler.

Native bootstrap publication replaces the selected base's `bootstrap.json`
atomically and references retained producer tapes. Replacing generated named
bring-up objects is serialized by the canonical build writer. Existing tapes
and job recordings stay untouched; no second active base is created. The
adjacent `test_native_boot_promotion.py` checks preservation on both a valid
replacement and an incomplete-recording rejection.


Architecture-specific checkpoint packing belongs to `models/<architecture>`.
Qwen3's public builder is `models.qwen3.producer`; immutable input JSON and
source labels share `metadata.py`. The former `native_model.py` and its
duplicate location for Qwen tensor semantics are removed.


Native runtime publication uses `native_descriptor.encode` and the v3 model
disk directory. The unused `native_image.emit_header` path, which baked model
geometry and tensor/program tables into C, has been deleted together with
its old fixture path. Metadata checks use the actual runtime directory;
the Rust/C decoder checks remain the serving ABI evidence.

Original-engine source arguments are read once by metadata.source_arguments,
which recognizes config.json or capture-config.json explicitly. A producer's
frozen source_args must agree with that run. Context and prompt chunk sizes
therefore come from the original run rather than a default or file-layout
inference. tools/offload/initial_sources.py supplies same-capture Tensor input
metadata; program_family no longer relocates a sibling capture by allocation
order.

# Firmware disk boot

`esp.py` puts the **existing** EFI-stub bzImage at
`EFI/BOOT/BOOTX64.EFI` on a GPT/FAT32 ESP. It uses `dosfstools` and `mtools`,
works only on a new file under `/workspaces/modelos` on local NVMe, and never writes a
host disk or EFI variable. `--image` adds the canonical MOSGPU01 payload as a
separate GPT partition with type `c8f9d9b5-1323-4b19-a3a8-4d4f53494d47`.
Its segment sectors remain relative to that partition. Primary and backup GPT
headers and partition-array CRCs are generated. Secure Boot is not qualified.

The shared `eval.guest.launch` accepts `firmware_disk=PATH`: OVMF starts
from an emulated NVMe ESP with no `-kernel`, `-initrd`, loader device or injected
command line. This is the sole boot path for the canonical CPU, GPU and
ModelOS perf suites. The Image is read by the polled NVMe driver.

First firmware gate, 2026-11-06: `/workspaces/bare/efi-stage1/done.json` and
`launcher.json`,.
OVMF read the EFI executable from NVMe, entered the role platform and served
8 requests / 1,024 exact token IDs and final texts over the existing CPU fixture
and polled TCP stack. No Linux ran before ModelOS. Model payload reads at this
intermediate gate still used virtio; the next gate must qualify native NVMe
payload reads. This is CPU protocol-fixture evidence, not model arithmetic or
hardware acceptance.

## NVMe payload gate

`./modelos test cpu --build BUILD --output JOB` packages that build's
kernel and MOSGPU01 Image into one GPT disk, boots it via OVMF, and runs the
existing CPU suite. Its seven malformed/missing Image checks also boot from
NVMe ESPs; the missing-Image case has only an ESP. CPU checks access neither
the GPU nor its lock. `./modelos test gpu` uses the same firmware path with
VFIO passthrough. Requirements: `mkfs.vfat`, `mmd`, `mcopy` on PATH.
The prepared Workspace keeps them under `/workspaces/bare/tools/usr/sbin`
and `/workspaces/bare/tools/usr/bin`. The former `--uefi`/`--nvme` switches
and canonical `-kernel` alternative are removed.

The role storage backend automatically uses NVMe when no virtio disk exists.
It owns an admin queue and one I/O queue (depth 8), polls completion phase tags,
uses model-object DMA addresses and PRP lists, masks interrupts, identifies the
active namespace, and supports 512/4096-byte raw namespace blocks. A GPT boot
disk currently requires 512-byte blocks. The partition type above identifies
the Image; header and partition-array CRCs, uniqueness and bounds are checked.
All disk operations are reads. Close/error resets and fences the controller
before releasing DMA objects. A reset that cannot be confirmed halts while
retaining ownership. Firmware owns PCI enumeration/BAR assignment; an active
nonidentity IOMMU is not qualified by these tests.

QEMU evidence, 2026-11-06: `/workspaces/modelos/jobs/bare-nvme-raw`,
`bare-uefi-nvme`, and final depth-8 `bare-uefi-nvme-wrap` all passed the complete
CPU suite: 1,024 exact IDs/final text, network traffic/backpressure cases, idle
and eight-core NMI checks, and six corrupted/absent Image rejection cases.
The final combined boot reads enough payload commands to cross the I/O ring
and phase boundary. This is a CPU fixture with real HTTP/tokenization, not
model arithmetic. The 4096-byte namespace branch and physical T710 are not
hardware-qualified.

Protocol reference: [NVM Express Base 2.1](https://nvmexpress.org/wp-content/uploads/NVM-Express-Base-Specification-Revision-2.1-2024.08.05-Ratified.pdf),
controller initialization, queue management, completion entries and PRPs.

## Default-path acceptance, 2026-11-07

The native-source image in `uefi-gpu-ovmf-r3` passed all four required GPU
shapes (128/128 B1/B64, 64/1 and 512/1), two vectors each: 16,644 exact token
IDs and final texts. Its CPU fixture passed 1,024 IDs/text and the compiled
TCP trace, idle and eight-core NMI checks. OVMF boots the ESP and the polled
NVMe driver reads GPT Image segments; the canonical guest argv contains no
`-kernel`, initrd, injected command line or QEMU loader.

Both reserved bring-up arenas, `0x40000000 + 512 MiB` and
`0x400000000 + 2 GiB`, passed E820 RAM containment and object reservation
before any replay writes. All nine Image ranges are recorded in the guest
result. No reservation adjustment was needed with this OVMF/VFIO map.

| Boundary / retained job under `/workspaces/modelos/jobs/` | QEMU to first exact token (s) |
|---|---:|
| CPU fixture, former `-kernel` path, `uefi-baseline` | 2.104412457 |
| CPU fixture, same kernel/Image via OVMF/NVMe, `uefi-cpu` | 3.299043239 |
| Later native-source GPU image, OVMF/NVMe, `uefi-gpu-ovmf-r3` | 26.284956841 |

These are individual diagnostic startup observations, without page eviction
or a quiet-host performance claim. The first two boot the same preserved kernel and Image.
The GPU image has since changed with native model serving; its resume-to-first
exact token was 15.080969816 s and QEMU-to-ready was 22.366188269 s. Raw
kernel/disk paths and source commits, argv, memory ranges, vectors and traces are in each job's
receipts. Earlier `uefi-gpu-ovmf-r1/r2` failed on missing tool PATH/frozen
Python dependencies; r2 reached GPU readiness and passed stock CUDA health,
but supplied no GPU exact result. r3 supersedes those attempts.

The final default CPU invocation (without boot-mode flags) passed in
`cpu-1794022039852285908`: both complete CPU fixture boots, including the
separate immutable timing-device adapter, and all seven malformed/missing
Image boots. Every launcher receipt uses OVMF/NVMe without kernel/loader
injection or GPU access. The primary fixture reached its first exact token
in 2.718763021 s from QEMU start; this is another single diagnostic sample.

`esp.py` and `firmware.py` were `serve/boot/` until this landing; the module
that builds the ESP is named for what it builds (`disk.py` here is the MOSGPU01
payload), and `firmware.py` is the RTL8126 blob `serve/build.py` pins into the
kernel.


Flash model data uses one derived `model-disks/flash.raw` in the canonical
build directory. Its sparse weight prefix is copied once from the immutable
original pack; Programs and initialized Image data follow it. The container
header occupies only the prefix sector that no source extent names. Only
the derived initializer's catalogue capacity changes; weight extents retain
their original physical offsets. Later builds reuse the prefix and replace
the owned tail under the canonical build lease. The original pack and
producer outputs remain unchanged.

MOSGPU01 v4 carries two small external extent descriptors for that disk,
kind7 for Programs and kind8 for initialization. Activation reads each extent
through the existing Move and CPU publication fences. The boot Image contains neither part,
and model placement does not allocate the weight disk's full capacity in RAM.
Scene attachment replaces the original pack's device with its container, so
model ordinals and an explicitly attached writable cache retain their order.
