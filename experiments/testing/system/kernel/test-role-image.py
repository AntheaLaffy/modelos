#!/usr/bin/env python3
"""Adversarial disk Images: no tokenizer execution before bounds/CRC checks."""
import argparse
import importlib.util
import json
import struct
import time
import zlib
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('kernel',type=Path);p.add_argument('image',type=Path);p.add_argument('run',type=Path)
a=p.parse_args();a.run.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('guest',Path(__file__).resolve().parents[1]/'serve/eval/guest.py')
guest=importlib.util.module_from_spec(spec);spec.loader.exec_module(guest)
# Any hardware probe in this CPU test is a failure, including during teardown.
def forbidden_vendor():raise AssertionError('CPU profile attempted GPU PCI access')
guest.vendor=forbidden_vendor
source=a.image.read_bytes()
results=[]
for case in ['header-crc','payload-crc','overlap','outside-ram','outside-map','no-disk']:
 data=bytearray(source);run=a.run/case;run.mkdir(exist_ok=True);disk=run/'bad.raw'
 if case=='header-crc':data[0]^=1
 elif case=='payload-crc':data[512]^=1
 elif case=='overlap':
  # The first arena overlaps the tokenizer segment. Recompute header CRC so
  # this specifically tests layout validation, rather than only integrity.
  struct.pack_into('<Q',data,160,0x8000000)
 elif case=='outside-ram':struct.pack_into('<Q',data,32,0x100000000)
 elif case=='outside-map':struct.pack_into('<Q',data,32,1<<46)
 if case in ['overlap','outside-ram','outside-map']:
  struct.pack_into('<I',data,24,0);struct.pack_into('<I',data,24,zlib.crc32(data[:512]))
 disk.write_bytes(data)
 try:
  with guest.launch(['qemu-system-x86_64','-kernel',str(a.kernel.resolve())],run,profile='cpu-only',timing_disk=disk if case!='no-disk' else None,guest_host='10.0.7.15',tap_host='10.0.7.2/24')as vm:
   assert vm.guard is None and not vm.gpu
   assert not any('vfio-pci'in arg or 'loader,'in arg for arg in vm.args)
   deadline=time.monotonic()+10
   while time.monotonic()<deadline:
    log=(run/'eval-boot.log').read_text(errors='replace')
    if 'ROLE_IMAGE_ERROR' in log:break
    if 'ROLE_HTTP_READY'in log or 'ROLE_EXCEPTION'in log or vm.poll()is not None:raise AssertionError(log)
    time.sleep(.01)
   else:raise TimeoutError(log)
   assert 'ROLE_HTTP_READY'not in log and 'ROLE_FIXTURE_INPUT_PASS'not in log
   results.append(dict(case=case,rejected_before_text=True))
 finally:disk.unlink(missing_ok=True)
(a.run/'result.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
