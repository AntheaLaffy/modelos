"""NVIDIA's own device functions for vprintf and __assertfail, out of libcuda.

The driver embeds, per architecture, one device ELF that defines vprintf,
vfprintf and __assertfail (with the syscall functions they call) and a second,
small one that defines __cuda_syscall_asmFuncs, the table of inline-assembly
syscall entries the first one calls. Both are taken from the stock root's
libcuda the way Strata's kernels come out of its fatbin: by the architecture in
their e_flags and the symbols they define. Nothing here is device code of ours.
"""
import re
import struct
from pathlib import Path

from tools.paths import paths

LIBCUDA = 'usr/lib/libcuda.so.615.78.08'


def _elf_size(data, at):
    shoff, = struct.unpack_from('<Q', data, at + 0x28)
    entsize, count = struct.unpack_from('<HH', data, at + 0x3a)
    rows = [struct.unpack_from('<IIQQQQIIQQ', data, at + shoff + n * entsize) for n in range(count)]
    return max(shoff + count * entsize, max(r[4] + (r[5] if r[1] != 8 else 0) for r in rows)), rows


def _defines(data, at, rows, name):
    for r in rows:
        if r[1] != 2:
            continue
        strings = rows[r[6]]
        for n in range(r[5] // 24):
            sym = struct.unpack_from('<IBBHQQ', data, at + r[4] + n * 24)
            start = at + strings[4] + sym[0]
            if sym[3] and data[start:data.index(b'\0', start)] == name:
                return True
    return False


def extract(device, libcuda=None):
    """(main ELF, syscall-table ELF) for an SM number (e.g. 120)."""
    path = Path(libcuda) if libcuda else paths['stock_root'] / LIBCUDA
    data = path.read_bytes()
    main = asm = None
    for match in re.finditer(b'\x7fELF\x02\x01\x01\x41', data):
        at = match.start()
        if at + 0x40 > len(data) or (struct.unpack_from('<I', data, at + 0x30)[0] >> 8) & 0xff != device:
            continue
        try:
            size, rows = _elf_size(data, at)
        except (struct.error, ValueError):
            continue
        if main is None and _defines(data, at, rows, b'vprintf') and _defines(data, at, rows, b'__assertfail'):
            main = data[at:at + size]
        elif asm is None and _defines(data, at, rows, b'__cuda_syscall_asmFuncs'):
            asm = data[at:at + size]
    if main is None or asm is None:
        raise ValueError(f'libcuda has no vprintf module for SM {device}')
    return main, asm
