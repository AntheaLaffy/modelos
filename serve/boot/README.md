# Firmware disk boot

`disk.py` puts the **existing** EFI-stub bzImage at
`EFI/BOOT/BOOTX64.EFI` on a GPT/FAT32 ESP. It uses `dosfstools` and `mtools`,
works only on a new file in `/var/tmp/modelos-disk-tier`, and never writes a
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
