"""Local reference-guest assets; mutable and large files belong on the PVC."""
import os
from pathlib import Path

_local=Path('/workspaces/serve/toolchain')
_firmware=_local/'usr/share/OVMF'
FIRMWARE=Path(os.environ.get('MODELOS_FIRMWARE_ROOT',str(_firmware if _firmware.is_dir() else Path('/usr/share/OVMF'))))
OVMF_CODE=FIRMWARE/'OVMF_CODE_4M.fd'
OVMF_VARS=FIRMWARE/'OVMF_VARS_4M.fd'
_kernel=_local/'boot/vmlinuz-6.12.113+deb13-amd64'
REFERENCE_KERNEL=Path(os.environ.get('MODELOS_STOCK_KERNEL',str(_kernel if _kernel.is_file() else Path('/boot/vmlinuz-6.12.113+deb13-amd64'))))
TMP=Path(os.environ.get('MODELOS_SERVE_TMP','/workspaces/serve/tmp'))
if not TMP.resolve().is_relative_to('/workspaces'):
    raise ValueError('ModelOS image temporary data must be under /workspaces')
TMP.mkdir(parents=True,exist_ok=True)
os.environ['TMPDIR']=str(TMP)
