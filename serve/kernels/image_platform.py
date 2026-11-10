"""Local reference-guest assets; mutable and large files belong on the PVC."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths


import os

_local=Path(paths['toolchain'])
_firmware=_local/'usr/share/OVMF'
FIRMWARE=Path(os.environ.get('MODELOS_FIRMWARE_ROOT',str(_firmware if _firmware.is_dir() else Path('/usr/share/OVMF'))))
OVMF_CODE=FIRMWARE/'OVMF_CODE_4M.fd'
OVMF_VARS=FIRMWARE/'OVMF_VARS_4M.fd'
_kernel=_local/'boot/vmlinuz-6.12.113+deb13-amd64'
REFERENCE_KERNEL=Path(os.environ.get('MODELOS_STOCK_KERNEL',str(_kernel if _kernel.is_file() else Path('/boot/vmlinuz-6.12.113+deb13-amd64'))))
TMP=Path(os.environ.get('MODELOS_SERVE_TMP',paths['workspace']/'serve/tmp'))
if not TMP.resolve().is_relative_to(paths['workspace']):
    raise ValueError('ModelOS image temporary data must be under /workspaces')
TMP.mkdir(parents=True,exist_ok=True)
os.environ['TMPDIR']=str(TMP)


def snapshot_ram_arguments(path, image_bytes, total_bytes=24 << 30):
    """Back the immutable restore source at GPA 4 GiB directly with its file.

    q35 otherwise places 2 GiB below the PCI hole for this machine. Make that
    split explicit, then put the file in the first above-hole RAM region. Only
    the local disk-tier cache may be padded; the captured image stays immutable.
    ROM backing opens the file read-only and avoids private writable-page copies.
    """
    path=Path(path).resolve()
    if not path.is_relative_to('/var/tmp/modelos-disk-tier'):
        raise ValueError('Mapped snapshot must be the authorized local disk-tier cache')
    size=(image_bytes+4095)//4096*4096
    if not image_bytes<=path.stat().st_size<=size:
        raise ValueError('Unexpected mapped snapshot cache size')
    if path.stat().st_size<size:
        with path.open('r+b')as stream:stream.truncate(size)
    lower=2<<30;remaining=total_bytes-lower-size
    assert remaining>0 and remaining%4096==0
    return ['-machine','max-ram-below-4g=2G',
      '-object',f'memory-backend-ram,id=base,size={lower}',
      '-object',f'memory-backend-file,id=snapshot,size={size},mem-path={path},readonly=on,rom=on,share=on,prealloc=off',
      '-object',f'memory-backend-ram,id=rest,size={remaining}',
      '-numa','node,nodeid=0,cpus=0-3,memdev=base',
      '-numa','node,nodeid=1,memdev=snapshot',
      '-numa','node,nodeid=2,memdev=rest']
