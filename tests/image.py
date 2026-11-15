"""MOSGPU01 rejection cases, including expert integrity before CPU execution."""

import struct
import time
import zlib

from eval.guest import launch
from kernels.capture.image.esp import prepare


def negative_images(job, disk):
    with disk.open("rb") as stream:
        original = stream.read(512)
    assert original[:8] == b"MOSGPU01", "Negative tests require the canonical image format"
    results = []
    for case in [
        "header-crc",
        "payload-crc",
        "expert-crc",
        "overlap",
        "outside-ram",
        "outside-map",
        "no-disk",
    ]:
        data = bytearray(original)
        root = job / ("reject-" + case)
        root.mkdir()
        bad = disk.parent / (job.name + "-" + case + ".raw")
        boot_disk = bad.with_suffix(".efi.raw")
        if case == "header-crc":
            data[0] ^= 1
        elif case == "overlap":
            struct.pack_into("<Q", data, 344, struct.unpack_from("<Q", data, 32)[0])
        elif case in ["outside-ram", "outside-map"]:
            struct.pack_into("<Q", data, 32, 1 << (40 if case == "outside-ram" else 46))
        if case in ["overlap", "outside-ram", "outside-map"]:
            struct.pack_into("<I", data, 12, 0)
            struct.pack_into("<I", data, 12, zlib.crc32(data))
        try:
            with bad.open("wb") as output:
                output.write(data)
                output.truncate(disk.stat().st_size)
                if case in ["payload-crc", "expert-crc"]:
                    segments = [
                        struct.unpack_from("<IIQQQII", original, 24 + 40 * i)
                        for i in range(struct.unpack_from("<I", original, 16)[0])
                    ]
                    selected = [
                        row
                        for row in segments
                        if row[0] in ([1] if case == "payload-crc" else [1, 2, 5])
                    ]
                    corrupt = next(
                        row for row in selected if row[0] == (1 if case == "payload-crc" else 5)
                    )
                    with disk.open("rb") as source:
                        for row in selected:
                            size, sector = row[3:5]
                            source.seek(sector * 512)
                            output.seek(sector * 512)
                            remaining = size
                            while remaining:
                                block = source.read(min(remaining, 1 << 20))
                                if not block:
                                    raise RuntimeError("Truncated image segment")
                                output.write(block)
                                remaining -= len(block)
                        at = corrupt[4] * 512 + (513 if case == "expert-crc" else 0)
                        source.seek(at)
                        output.seek(at)
                        output.write(bytes([source.read(1)[0] ^ 1]))
            prepare(job / "bzImage", boot_disk, None if case == "no-disk" else bad)
            with launch(
                ["qemu-system-x86_64"],
                root,
                profile="cpu-only",
                gpu=False,
                timing_disk=boot_disk,
                no_disk=case == "no-disk",
                firmware_disk=boot_disk,
                nvme=True,
            ) as vm:
                assert vm.guard is None and not vm.gpu
                if case == "no-disk":
                    assert vm.disk is None
                    assert not any("virtio-blk-pci" in arg for arg in vm.args)
                assert not any("vfio-pci" in arg or "loader," in arg for arg in vm.args)
                assert not any(arg in ("-kernel", "-initrd", "-append") for arg in vm.args)
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    if "ROLE_GPU_IMAGE_ERROR" in log:
                        break
                    if "SERVE_READY" in log or "ROLE_EXCEPTION" in log or vm.poll() is not None:
                        raise AssertionError(log[-2000:])
                    time.sleep(0.02)
                else:
                    raise TimeoutError(log[-2000:])
                assert "SERVE_READY" not in log
                if case == "expert-crc":
                    assert "ROLE_EXPERT_PHASE" not in log
                    assert "ROLE_CPU_EXPERT_PASS" not in log
                results.append(dict(case=case, rejected_before_text=True))
        finally:
            bad.unlink(missing_ok=True)
            boot_disk.unlink(missing_ok=True)
    return results
