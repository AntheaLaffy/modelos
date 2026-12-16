"""Exact BF16 conversion of GGUF F32, F16, Q8_0 and Q6_K tensors.

Flash's GPU stages read a few small dense tensors as row-major BF16. The
conversion runs in a C helper built once on demand (about 350M elements for
Qwen4-35B-A3B); a pure-Python path with identical rounding is the fallback.
"""
import ctypes
import struct
import subprocess
import tempfile
from pathlib import Path

F32, F16, Q8_0, Q6_K = 0, 1, 8, 14
BLOCK = {F32: (1, 4), F16: (1, 2), Q8_0: (32, 34), Q6_K: (256, 210)}

C_SOURCE = r'''
#include <stdint.h>
#include <string.h>
#include <stddef.h>
static uint16_t bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40;
    return (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
}
static float half(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 31) u = s | 0x7f800000u | (m << 13);
    else if (e) u = s | ((e + 112) << 23) | (m << 13);
    else if (!m) u = s;
    else { int k = 0; while (!(m & 1024)) { m <<= 1; k++; } u = s | ((113 - k) << 23) | ((m & 1023) << 13); }
    float f; memcpy(&f, &u, 4); return f;
}
void to_bf16(int dtype, const uint8_t *src, uint16_t *dst, size_t n) {
    if (dtype == 0) for (size_t i = 0; i < n; i++) { float f; memcpy(&f, src + 4*i, 4); dst[i] = bf(f); }
    else if (dtype == 1) for (size_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, src + 2*i, 2); dst[i] = bf(half(h)); }
    else if (dtype == 8) for (size_t b = 0; b < n / 32; b++, src += 34, dst += 32) {
        uint16_t h; memcpy(&h, src, 2); float d = half(h);
        for (int i = 0; i < 32; i++) dst[i] = bf(d * (int8_t)src[2 + i]);
    } else for (size_t b = 0; b < n / 256; b++, src += 210, dst += 256) {
        const uint8_t *ql = src, *qh = src + 128; const int8_t *sc = (const int8_t *)(src + 192);
        uint16_t h; memcpy(&h, src + 208, 2); float d = half(h);
        uint16_t *y = dst;
        for (int half_ = 0; half_ < 2; half_++, ql += 64, qh += 32, sc += 8, y += 128)
            for (int l = 0; l < 32; l++) {
                int is = l >> 4;
                int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = bf(d * sc[is] * q1); y[l + 32] = bf(d * sc[is + 2] * q2);
                y[l + 64] = bf(d * sc[is + 4] * q3); y[l + 96] = bf(d * sc[is + 6] * q4);
            }
    }
}
'''

_lib = []


def _native():
    if not _lib:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                source, so = Path(tmp) / 'bf16.c', Path(tmp) / 'bf16.so'
                source.write_text(C_SOURCE)
                subprocess.run(['cc', '-O3', '-shared', '-fPIC', '-o', str(so), str(source)],
                               check=True, capture_output=True)
                lib = ctypes.CDLL(str(so))  # mapped; the file may go away
            lib.to_bf16.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            _lib.append(lib)
        except (OSError, subprocess.CalledProcessError):
            _lib.append(None)
    return _lib[0]


def _f32(x):
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return float('inf') if x > 0 else float('-inf')


def _bf16(f):
    u, = struct.unpack('<I', struct.pack('<f', f))
    if u & 0x7fffffff > 0x7f800000:
        return (u >> 16) | 0x40
    return ((u + 0x7fff + ((u >> 16) & 1)) & 0xffffffff) >> 16


def _python(dtype, raw, n):
    if dtype == F32:
        out = [_bf16(f) for f, in struct.iter_unpack('<f', raw)]
    elif dtype == F16:
        out = [_bf16(f) for f, in struct.iter_unpack('<e', raw)]
    else:
        out = []
        size = BLOCK[dtype][1]
        for at in range(0, len(raw), size):
            block = raw[at:at + size]
            if dtype == Q8_0:
                d, = struct.unpack_from('<e', block)
                out += [_bf16(_f32(d * q)) for q in struct.unpack_from('<32b', block, 2)]
                continue
            ql, qh, sc = block[:128], block[128:192], struct.unpack_from('<16b', block, 192)
            d, = struct.unpack_from('<e', block, 208)
            y = [0] * 256
            for half in range(2):
                a, b, s, o = ql[64*half:], qh[32*half:], sc[8*half:], 128*half
                for l in range(32):
                    i = l >> 4
                    for k, q in enumerate((
                            (a[l] & 15) | ((b[l] & 3) << 4), (a[l + 32] & 15) | (((b[l] >> 2) & 3) << 4),
                            (a[l] >> 4) | (((b[l] >> 4) & 3) << 4), (a[l + 32] >> 4) | (((b[l] >> 6) & 3) << 4))):
                        y[o + l + 32*k] = _bf16(_f32(_f32(d * s[i + 2*k]) * (q - 32)))
            out += y
    return struct.pack(f'<{n}H', *out)


def to_bf16(dtype, raw, elements, native=True):
    """Row-major BF16 bytes of `elements` values stored as GGUF `dtype`."""
    if dtype not in BLOCK:
        raise ValueError(f'Unsupported dtype {dtype} for a BF16 tensor')
    per, size = BLOCK[dtype]
    if elements % per or len(raw) != elements // per * size:
        raise ValueError('Tensor bytes do not match its shape')
    lib = _native() if native else None
    if lib is None:
        return _python(dtype, raw, elements)
    out = ctypes.create_string_buffer(elements * 2)
    lib.to_bf16(dtype, raw, out, elements)
    return out.raw
