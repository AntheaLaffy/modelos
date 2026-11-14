"""Immutable Flash Image identity, appended after original initialization bytes."""
import struct

PAGE = 4096
HEADER = struct.Struct('<8sIIQQQII16x')


def encode(*, payload_bytes, name, context, vocab, key=2):
    """Return a directory page; no model constant is emitted as kernel C."""
    if (type(payload_bytes) is not int or payload_bytes <= 0 or
            type(key) is not int or key != 2 or
            type(context) is not int or not 2 <= context <= 0xffffffff or
            type(vocab) is not int or not 0 < vocab <= 0xffffffff or
            not isinstance(name, str) or not name or '\0' in name):
        raise ValueError('Invalid Flash Image identity')
    label = name.encode('utf-8') + b'\0'
    if len(label) > PAGE - HEADER.size:
        raise ValueError('Flash Image name exceeds its directory page')
    raw = HEADER.pack(b'MOSFLS01', 1, HEADER.size, payload_bytes, key,
                      context, vocab, HEADER.size) + label
    return raw + bytes(PAGE-len(raw))
