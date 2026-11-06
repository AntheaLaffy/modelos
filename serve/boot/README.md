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
command line. The normal launcher behavior is unchanged.

First firmware gate, 2026-11-06: `/workspaces/bare/efi-stage1/done.json` and
`launcher.json`, kernel SHA256 `c4010e32c2d0c6a0d9881eba772b55ad3157965d7407e3a540ee2a92e5c6af00`.
OVMF read the EFI executable from NVMe, entered the role platform and served
8 requests / 1,024 exact token IDs and final texts over the existing CPU fixture
and polled TCP stack. No Linux ran before ModelOS. Model payload reads at this
intermediate gate still used virtio; the next gate must qualify native NVMe
payload reads. This is CPU protocol-fixture evidence, not model arithmetic or
hardware acceptance.

## NVMe payload gate

`./modelos test cpu --build BUILD --uefi --output JOB` packages that build's
kernel and MOSGPU01 Image into one GPT disk, boots it via OVMF, and runs the
existing CPU suite. `--nvme` uses the same suite with direct EFI-kernel boot
and a raw NVMe Image to separate driver and firmware failures. Neither mode
accesses the GPU or its lock. Requirements: `mkfs.vfat`, `mmd`, `mcopy` on PATH.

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
