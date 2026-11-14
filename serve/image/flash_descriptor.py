"""Immutable Flash directory with original Program bank/view metadata."""
import struct

ROOT = struct.Struct('<8sIIQQQIIQIIII24x')
BANK = struct.Struct('<QQII')
ALIAS = struct.Struct('<IIQ')
LOCATOR = struct.Struct('<8sQQII')


def encode(*, payload_bytes, name, context, vocab, programs, key=2):
    """Return the append-only directory suffix, with no kernel C binding."""
    if (type(payload_bytes) is not int or not 0 < payload_bytes <= 0xffffffffffffffff or
            type(key) is not int or key != 2 or
            type(context) is not int or not 2 <= context <= 0xffffffff or
            type(vocab) is not int or not 0 < vocab <= 0xffffffff or
            not isinstance(name, str) or not name or '\0' in name):
        raise ValueError('Invalid Flash Image identity')
    if not isinstance(programs, dict):
        raise ValueError('Flash Image requires original Program metadata')
    banks = programs['banks']
    aliases = programs['aliases']
    if not banks or not aliases:
        raise ValueError('Flash Image requires original Program banks and aliases')
    bank_at = ROOT.size
    alias_at = bank_at + len(banks)*BANK.size
    name_at = alias_at + len(aliases)*ALIAS.size
    try:
        root = ROOT.pack(b'MOSFLS01', 2, ROOT.size, payload_bytes, key, context,
                         vocab, name_at, programs['bytes'], len(banks), len(aliases), bank_at, alias_at)
        bank_data = b''.join(BANK.pack(row['source'], row['bytes'], row['first'], row['count']) for row in banks)
        alias_data = b''.join(ALIAS.pack(row['bank'], 0, row['va']) for row in aliases)
    except (struct.error, OverflowError) as error:
        raise ValueError('Flash Program directory field exceeds its wire type') from error
    directory = root + bank_data + alias_data + name.encode('utf-8') + b'\0'
    offset = (payload_bytes+7) & ~7
    total = (offset+len(directory)+LOCATOR.size+511) & ~511
    if total > 0xffffffffffffffff:
        raise ValueError('Flash directory exceeds disk offset space')
    return (bytes(offset-payload_bytes) + directory +
            bytes(total-offset-len(directory)-LOCATOR.size) +
            LOCATOR.pack(b'MOSFLEND', offset, len(directory), 1, 0))
