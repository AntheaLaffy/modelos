# SPDX-License-Identifier: MIT
"""Stage the existing EFI-stub image on a GPT/FAT ESP; never open a host device."""
import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import uuid
import zlib

ESP_TYPE = uuid.UUID('c12a7328-f81f-11d2-ba4b-00a0c93ec93b').bytes_le
IMAGE_TYPE = uuid.UUID('c8f9d9b5-1323-4b19-a3a8-4d4f53494d47').bytes_le
ESP_START = 2048
ESP_SECTORS = 262144  # Minimum 128 MiB; grow for the actual EFI application.
SBIN = '/usr/sbin:/sbin'  # Often absent from PATH in non-login shells.


def mkfs_vfat():
    found = shutil.which('mkfs.vfat') or shutil.which('mkfs.vfat', path=SBIN)
    if not found:
        raise RuntimeError('mkfs.vfat not found in PATH, /usr/sbin or /sbin; install dosfstools')
    return found


def prepare(kernel, output, image=None, *, metadata=None):
    kernel, output = Path(kernel), Path(output)
    if not kernel.is_file():
        raise ValueError('Expected the one EFI-stub bzImage')
    with kernel.open('rb') as stream:
        if stream.read(2) != b'MZ':
            raise ValueError('Expected the one EFI-stub bzImage')
    if output.exists() or output.is_symlink():
        raise ValueError('Refuse to overwrite: ' + str(output))
    # FAT tables/directories need space beyond BOOTX64.EFI. Round to MiB so
    # the following Image partition remains aligned as the application grows.
    mib = 1024 * 1024
    esp_sectors = max(ESP_SECTORS, ((kernel.stat().st_size + 16*mib + mib-1) // mib) * 2048)
    image_start = ESP_START + esp_sectors
    payload_sectors = (Path(image).stat().st_size + 511) // 512 if image else 0
    sectors = image_start + payload_sectors + 2048
    entries = bytearray(128 * 128)

    def entry(index, kind, start, count, name):
        struct.pack_into('<16s16sQQQ72s', entries, index * 128, kind,
                         uuid.uuid4().bytes_le, start, start + count - 1, 0,
                         name.encode('utf-16le'))

    entry(0, ESP_TYPE, ESP_START, esp_sectors, 'ModelOS EFI')
    if image:
        entry(1, IMAGE_TYPE, image_start, payload_sectors, 'ModelOS Image')
    disk_id = uuid.uuid4().bytes_le

    def header(current, backup, table):
        data = bytearray(512)
        struct.pack_into('<8sIIIIQQQQ16sQIII', data, 0, b'EFI PART', 0x10000,
                         92, 0, 0, current, backup, 34, sectors - 34,
                         disk_id, table, 128, 128, zlib.crc32(entries))
        struct.pack_into('<I', data, 16, zlib.crc32(data[:92]))
        return data

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        esp = Path(tmp) / 'esp.fat'
        with esp.open('wb') as stream:
            stream.truncate(esp_sectors * 512)
        subprocess.run([mkfs_vfat(), '-F', '32', '-n', 'MODELOS', str(esp)], check=True)
        subprocess.run(['mmd', '-i', str(esp), '::/EFI', '::/EFI/BOOT'], check=True)
        subprocess.run(['mcopy', '-i', str(esp), str(kernel), '::/EFI/BOOT/BOOTX64.EFI'], check=True)
        with output.open('xb') as stream:
            stream.truncate(sectors * 512)
            mbr = bytearray(512)
            struct.pack_into('<B3sB3sII', mbr, 446, 0, b'\0\2\0', 0xee,
                             b'\xff'*3, 1, min(sectors - 1, 0xffffffff))
            mbr[510:] = b'\x55\xaa'
            stream.write(mbr)
            stream.write(header(1, sectors - 1, 2))
            stream.write(entries)
            stream.seek((sectors - 33) * 512)
            stream.write(entries)
            stream.write(header(sectors - 1, 1, sectors - 33))
            stream.seek(ESP_START * 512)
            with esp.open('rb') as source:
                shutil.copyfileobj(source, stream)
            if image:
                stream.seek(image_start * 512)
                with Path(image).open('rb') as source:
                    shutil.copyfileobj(source, stream)
    if metadata is not None:
        metadata.update(boot_format="uefi-gpt",payload_offset=image_start*512,
                        payload_bytes=payload_sectors*512,firmware_disk_bytes=sectors*512)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kernel', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--image', type=Path)
    a = p.parse_args()
    print(prepare(a.kernel, a.output, a.image))
