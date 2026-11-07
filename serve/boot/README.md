# Firmware disk boot

`disk.py` puts the **existing** EFI-stub bzImage at
`EFI/BOOT/BOOTX64.EFI` on a GPT/FAT32 ESP. It uses `dosfstools` and `mtools`,
works only on a new file under `/workspaces/modelos` on local NVMe, and never writes a
host disk or EFI variable. `--image` adds the canonical MOSGPU01 payload as a
separate GPT partition with type `c8f9d9b5-1323-4b19-a3a8-4d4f53494d47`.
Its segment sectors remain relative to that partition. Primary and backup GPT
headers and partition-array CRCs are generated. Secure Boot is not qualified.

The shared `serve.eval.guest.launch` accepts `firmware_disk=PATH`: OVMF starts
from an emulated NVMe ESP with no `-kernel`, `-initrd`, loader device or injected
command line. This is the sole boot path for the canonical CPU, GPU and
ModelOS perf suites. The Image is read by the polled NVMe driver.

First firmware gate, 2026-11-06: `/workspaces/bare/efi-stage1/done.json` and
`launcher.json`, kernel SHA256 `c4010e32c2d0c6a0d9881eba772b55ad3157965d7407e3a540ee2a92e5c6af00`.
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
or a quiet-host performance claim. The first two use identical kernel SHA256
`29804434b5f2e132800fddcf7ff3914757bf78d62b88d2294d7a11589b1f2d98`.
The GPU image has since changed with native model serving; its resume-to-first
exact token was 15.080969816 s and QEMU-to-ready was 22.366188269 s. Raw
kernel/disk pins, argv, memory ranges, vectors and traces are in each job's
receipts. Earlier `uefi-gpu-ovmf-r1/r2` failed on missing tool PATH/frozen
Python dependencies; r2 reached GPU readiness and passed stock CUDA health,
but supplied no GPU exact result. r3 supersedes those attempts.

The final default CPU invocation (without boot-mode flags) passed in
`cpu-1794022039852285908`: both complete CPU fixture boots, including the
separate immutable timing-device adapter, and all seven malformed/missing
Image boots. Every launcher receipt uses OVMF/NVMe without kernel/loader
injection or GPU access. The primary fixture reached its first exact token
in 2.718763021 s from QEMU start; this is another single diagnostic sample.
