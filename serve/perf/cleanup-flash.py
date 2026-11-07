#!/usr/bin/env python3
"""Remove only this lane's private Flash model download and disk."""
import json
import os
from pathlib import Path
import shutil
import time

BASE=Path('/tmp/modelos-perf').resolve()
SOURCE=BASE/'offload-download/flashnext.oom'
IMAGE=BASE/'disks/flashnext.raw'
RESULTS=Path(__file__).resolve().parents[2]/'docs/perf/results/flash-inputs'
for target in (SOURCE,IMAGE):
    assert target.resolve().is_relative_to(BASE) and not target.is_symlink()
assert SOURCE.is_dir() and IMAGE.is_file()
# Checking every fd also covers independent readers, not just QEMU command lines.
for proc in Path('/proc').glob('[0-9]*/fd'):
    try:
        for fd in proc.iterdir():
            try:
                target=os.readlink(fd)
                assert target!=str(IMAGE) and not target.startswith(str(SOURCE)+'/'),f'Private asset is open: {fd}'
            except (FileNotFoundError,PermissionError):pass
    except (FileNotFoundError,PermissionError):pass
before=shutil.disk_usage(BASE).free
allocated=IMAGE.stat().st_blocks*512+sum(p.stat().st_blocks*512 for p in SOURCE.rglob('*') if p.is_file())
IMAGE.unlink();shutil.rmtree(SOURCE)
after=shutil.disk_usage(BASE).free
receipt={'date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'machine':'g485 / modelos-vfio',
    'removed_paths':[str(IMAGE),str(SOURCE)],'allocated_bytes_before':allocated,'filesystem_free_bytes_before':before,
    'filesystem_free_bytes_after':after,
    'scope':'Only this lane private Flash source weights and private raw model disk, after checking no process has either open. Engine binary, pinned source, metadata and traces retained; no shared PVC/fleet assets removed.'}
(RESULTS/'cleanup.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
