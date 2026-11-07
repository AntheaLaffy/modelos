# SPDX-License-Identifier: MIT
"""Compile immutable source extents and typed object slices, without weights.

Filesystem names exist only in this producer. The owner receives integer
object keys, shapes and logical extents for its existing read-only Move port.
The caller supplies a verified pack SHA; submission must pin that same medium.
"""

import hashlib
import math
import struct

HEADER = struct.Struct("<8sIIQQQIIQQ32s32s")
EXTENT = struct.Struct("<QQQ")
OBJECT = struct.Struct("<16sQQ4Q4I")
GEOMETRY = {
    0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 18: (256, 98),
    20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 30: (1, 2), 42: (64, 18),
}


def key(name):
    if not isinstance(name, str) or not name or "\0" in name:
        raise ValueError("Invalid model object identity")
    return hashlib.sha256(name.encode()).digest()[:16]


def tensor_bytes(dtype, shape):
    if (not 1 <= len(shape) <= 4 or any(type(d) is not int or not 0 < d < 1 << 64 for d in shape)
        or dtype not in GEOMETRY):
        raise ValueError("Unsupported source tensor geometry")
    block, size = GEOMETRY[dtype]
    elements = math.prod(shape)
    if elements >= 1 << 64 or shape[0] % block:
        raise ValueError("Invalid quantized row geometry")
    count = elements // block * size
    if not 0 < count < 1 << 48:
        raise ValueError("Source tensor byte count overflow")
    return count


def compile_catalog(files, objects, capacity, identity):
    """Return a bounded binary catalog and its producer-only name manifest.

    files maps names to complete, gap-free byte extents (offset/sector/bytes).
    objects explicitly names slices in those sources; kind1 is a GGUF tensor,
    kind2 an opaque immutable blob with no implied arithmetic interpretation.
    No file content, guessed free space or captured GPU address enters output.
    """
    if (type(capacity) is not int or not 0 < capacity < 1 << 64
        or not isinstance(identity, bytes) or len(identity) != 32 or not any(identity)):
        raise ValueError("Missing verified source capacity/identity")
    extents, sources, end = [], {}, 0
    for number, (name, source) in enumerate(sorted(files.items()), 1):
        size, at = source["bytes"], 0
        if type(size) is not int or not 0 < size < 1 << 48:
            raise ValueError("Invalid source size")
        for extent in source["extents"]:
            offset, sector, count = (extent[k] for k in ("offset", "sector", "bytes"))
            if (any(type(v) is not int for v in (offset, sector, count)) or offset != at
                or sector < 0 or count <= 0 or count > size - at
                or sector * 512 + count > capacity):
                raise ValueError("Hole, overflow or foreign physical source extent")
            extents.append((end + at, sector * 512, count))
            at += count
        if at != size:
            raise ValueError("Incomplete source extent coverage")
        sources[name] = dict(number=number, logical=end, bytes=size)
        end += size
    if not 0 < end <= 1 << 48 or not 1 <= len(extents) <= 8192 or not 1 <= len(objects) <= 4096:
        raise ValueError("Unsupported catalog extent/object capacity")
    encoded, names = {}, {}
    for item in objects:
        name, offset, kind = item["name"], item["offset"], item["kind"]
        source = sources[item["file"]]
        if kind == 1:
            shape, dtype = item["shape"], item["dtype"]
            count = tensor_bytes(dtype, shape)
            if "bytes" in item and item["bytes"] != count:
                raise ValueError("Tensor source byte count differs from geometry")
        elif kind == 2:
            count, dtype = item["bytes"], 0xffffffff
            shape = [count]
        else:
            raise ValueError("Unsupported object kind")
        if (type(offset) is not int or type(count) is not int or not 0 <= offset <= source["bytes"]
            or not 0 < count <= source["bytes"] - offset):
            raise ValueError("Object outside its admitted source")
        identity_key = key(name)
        if identity_key in encoded:
            raise ValueError("Duplicate/colliding model object identity")
        logical = source["logical"] + offset
        encoded[identity_key] = OBJECT.pack(identity_key, logical, count, *(shape + [0] * (4 - len(shape))),
                                             dtype, kind, source["number"], 0)
        names[name] = dict(key=identity_key.hex(), logical=logical, bytes=count,
                           shape=shape, dtype=dtype, kind=kind, source=source["number"])
    extent_data = b"".join(EXTENT.pack(*e) for e in extents)
    object_data = b"".join(encoded[k] for k in sorted(encoded))
    body = extent_data + object_data
    result = HEADER.pack(b"MOSCAT01", 1, HEADER.size, HEADER.size + len(body), capacity, end,
                         len(extents), len(encoded), HEADER.size, HEADER.size + len(extent_data),
                         identity, hashlib.sha256(body).digest()) + body
    return result, dict(format="modelos-object-source-v1", disk_sha256=identity.hex(),
                        disk_bytes=capacity, logical_bytes=end, extents=len(extents),
                        sources=sources, objects=names, sha256=hashlib.sha256(result).hexdigest())


def gguf_objects(inventory, source):
    """Translate the existing production GGUF inventory into typed slices."""
    if inventory["version"] != 3:
        raise ValueError("Unsupported GGUF inventory")
    result = []
    for tensor in inventory["tensors"]:
        count = tensor_bytes(tensor["type"], tensor["dims"])
        if count > tensor["padded_bytes"] or tensor["file_offset"] < inventory["data_offset"]:
            raise ValueError("Invalid GGUF tensor span")
        result.append(dict(name="tensor/" + tensor["name"], file=source, kind=1,
                           dtype=tensor["type"], shape=tensor["dims"],
                           offset=tensor["file_offset"], bytes=count))
    return result
