"""Existing read-only per-file mincore/DONTNEED cold boundary."""

import ctypes
import os

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def resident(fd, size):
    p = libc.mmap(None, size, 0, 2, fd, 0)
    if p == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "mmap mincore")
    try:
        n = (size + 4095) // 4096
        v = (ctypes.c_ubyte * n)()
        if libc.mincore(p, size, v):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(x & 1 for x in v), n
    finally:
        libc.munmap(p, size)


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        before, pages = resident(fd, size)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        after, _ = resident(fd, size)
        assert after == 0, ("File pages still resident;cannot label cold", str(path), after, pages)
        return dict(path=str(path), pages=pages, resident_before=before, resident_after=after)
    finally:
        os.close(fd)
