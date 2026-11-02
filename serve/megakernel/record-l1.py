#!/usr/bin/env python3
"""Use the existing L1 recorder, retaining this lane's outputs in its own paths."""
import hashlib
import os
import subprocess
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
source = subprocess.check_output(['git','-C',str(repo),'show','43f1df1:serve/gpu-l1/record.py'],text=True)
source = source.replace("REPORT=Path('/workspaces/repository/docs/gpu-serve')",
                        "REPORT=Path('/workspaces/repository/docs/megakernel')")
source = source.replace("RAW=Path('/workspaces/traces/l1')", "RAW=Path('/workspaces/megakernel/traces')")
assert "REPORT=Path('/workspaces/repository/docs/megakernel')" in source
memory=int(os.environ.get('MEGAKERNEL_GUEST_MIB','8192'))
assert 0<memory<=32768
assert source.count("'-m','8192'")==1
source=source.replace("'-m','8192'",f"'-m','{memory}'")
if os.environ.get('MEGAKERNEL_NO_ROM')=='1':
    assert "f'vfio-pci,host={device}'" in source
    source=source.replace("f'vfio-pci,host={device}'","f'vfio-pci,host={device},rombar=0'")
print('L1_RECORDER_SOURCE_SHA256', hashlib.sha256(source.encode()).hexdigest(), flush=True)
exec(compile(source, str(repo / 'serve/gpu-l1/record.py'), 'exec'))
