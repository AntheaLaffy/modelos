"""The CUTLASS GemmUniversal parameter block of cuBLAS's prompt GEMMs, built from the shape.

cublasGemmEx launches cutlass_80_tensorop_s16816gemm_{bf16,f16}_<tile>_tn_align8
kernels whose 360-byte parameter block is a function of (rows, columns, depth,
split-K, pointers). The constants per tile are read from the CUPTI capture of
Strata reading a prompt (kernels/cupti-*.jsonl of the capture run); `check`
rebuilds every captured launch of a tile from its own shape and compares.
Rows are the prompt tokens, columns the weight rows (cuBLAS computes C^T).
"""
import json
import struct
import sys
from pathlib import Path

# name fragment -> (tile over rows, tile over columns, tile k, A (strided, steps), B (strided, steps),
#                   epilogue multiples of the column count, threads, dynamic shared bytes)
TILES = {
    '128x64_64x3': (64, 128, 64, (8, 24), (8, 56), (4, 8, -4, -4, 32, 128, 256, 64), 128, 73728),
    '64x64_64x6': (64, 64, 64, (8, 24), (8, 24), (4, 8, -4, -4, 32, 128, 256, 64), 128, 98304),
}


def build(tile, rows, columns, depth, splits, pointers):
    """(parameters, grid) of one launch; pointers = (A, B, C, D) device addresses."""
    tile_m, tile_n, tile_k, a, b, epilogue, threads, shared = TILES[tile]
    tiled_m, tiled_n = -(-rows // tile_m), -(-columns // tile_n)
    log = 3 if tiled_n >= 6 else 2 if tiled_n >= 3 else 1 if tiled_n >= 2 else 0
    swizzle = 1 << log
    k_size = ((-(-depth // splits)) + 63) & ~63
    tiled_k = -(-depth // k_size)
    p = bytearray(360)
    struct.pack_into('<10I', p, 0, rows, columns, depth, tiled_m, tiled_n, tiled_k, log, int(splits > 1),
                     splits, k_size)
    for base, (delta, steps) in ((56, a), (88, b)):
        struct.pack_into('<4q', p, base, depth, delta * depth, 2 * tile_k - steps * depth, 2 * tile_k)
    for base in (120, 184):
        struct.pack_into('<8q', p, base, *[m * columns for m in epilogue])
    struct.pack_into('<I', p, 248, 0x3f800000)
    # The FP32-output kernels take no activation: the clamp word is all ones (offset 260 is padding).
    struct.pack_into('<I', p, 256, 0xffffffff)
    if splits > 1:
        struct.pack_into('<Q', p, 40, rows * columns)
    struct.pack_into('<4Q', p, 280, *pointers)
    return bytes(p), (tiled_m * swizzle, -(-tiled_n // swizzle), tiled_k), threads, shared


def check(path):
    bad = good = 0
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        name = row.get('name', '')
        tile = next((t for t in TILES if f'gemm_bf16_{t}_tn' in name or f'gemm_f16_{t}_tn' in name), None)
        if row.get('event') != 'launch' or tile is None:
            continue
        got = bytes.fromhex(row['parameters'][0]['hex'])
        m, n, k, _, _, _, _, _, splits, k_size = struct.unpack_from('<10I', got)
        splits = row['grid'][2]
        pointers = struct.unpack_from('<4Q', got, 280)
        mine, grid, threads, shared = build(tile, m, n, k, splits, pointers)
        diff = [at for at in range(0, 360, 4) if at != 260 and mine[at:at + 4] != got[at:at + 4]]
        ok = not diff and grid == tuple(row['grid']) and threads == row['block'][0] and shared == row['dynamic_shared']
        good += ok
        bad += not ok
        print(tile, (m, n, k, splits), 'ok' if ok else f'DIFF words {diff} grid {grid} vs {row["grid"]}')
    return good, bad


if __name__ == '__main__':
    print(check(sys.argv[1]))
