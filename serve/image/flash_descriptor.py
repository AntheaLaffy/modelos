"""Immutable Flash identity, Program and Tensor/control initialization directory."""
import struct

ROOT = struct.Struct('<8sIIQQQIIQIIIIII16x')
BANK = struct.Struct('<QQII')
ALIAS = struct.Struct('<IIQ')
DATA_SOURCE = struct.Struct('<QQQIIIIII')
DATA_BANK = struct.Struct('<QIIIIII')
SPAN = struct.Struct('<QQQII')
LOCATOR = struct.Struct('<8sQQII')


def _data(source, at):
    if not isinstance(source, dict) or not all(source[k] for k in ('banks','spans','aliases')):
        raise ValueError('Flash Image requires typed Tensor and control sources')
    banks, spans, aliases = source['banks'], source['spans'], source['aliases']
    bank_at = at + DATA_SOURCE.size
    span_at = bank_at + len(banks)*DATA_BANK.size
    alias_at = span_at + len(spans)*SPAN.size
    header = DATA_SOURCE.pack(0,source['pack_bytes'],source['initialized_bytes'],
                              len(banks),len(spans),len(aliases),bank_at,span_at,alias_at)
    bank_data = b''.join(DATA_BANK.pack(b['bytes'],b['first'],b['count'],b['alias'],
                                      b['aliases'],b['tier'],0) for b in banks)
    span_data = b''.join(SPAN.pack(s['offset'],s['bytes'],s['source'],s['kind'],0) for s in spans)
    alias_data = b''.join(ALIAS.pack(a['bank'],0,a['va']) for a in aliases)
    return bytearray(header+bank_data+span_data+alias_data)


def encode(*, payload_bytes, name, context, vocab, programs, data, controls, key=2):
    """Return the append-only directory suffix, with no kernel C binding."""
    if (type(payload_bytes) is not int or not 0 < payload_bytes <= 0xffffffffffffffff or
            type(key) is not int or key != 2 or
            type(context) is not int or not 2 <= context <= 0xffffffff or
            type(vocab) is not int or not 0 < vocab <= 0xffffffff or
            not isinstance(name, str) or not name or '\0' in name):
        raise ValueError('Invalid Flash Image identity')
    if not isinstance(programs, dict) or not programs['banks'] or not programs['aliases']:
        raise ValueError('Flash Image requires original Program banks and aliases')
    banks, aliases = programs['banks'], programs['aliases']
    bank_at = ROOT.size
    alias_at = bank_at + len(banks)*BANK.size
    data_at = alias_at + len(aliases)*ALIAS.size
    try:
        tensors = _data(data, data_at)
        control_at = data_at + len(tensors)
        control = _data(controls, control_at)
        name_at = control_at + len(control)
        root = ROOT.pack(b'MOSFLS01',3,ROOT.size,payload_bytes,key,context,vocab,name_at,
                         programs['bytes'],len(banks),len(aliases),bank_at,alias_at,data_at,control_at)
        bank_data = b''.join(BANK.pack(b['source'],b['bytes'],b['first'],b['count']) for b in banks)
        alias_data = b''.join(ALIAS.pack(a['bank'],0,a['va']) for a in aliases)
    except (struct.error, OverflowError) as error:
        raise ValueError('Flash directory field exceeds its wire type') from error
    label = name.encode('utf-8')+b'\0'
    size = len(root)+len(bank_data)+len(alias_data)+len(tensors)+len(control)+len(label)
    offset = (payload_bytes+7)&~7
    total = (offset+size+LOCATOR.size+511)&~511
    if total>0xffffffffffffffff:
        raise ValueError('Flash directory exceeds disk offset space')
    # Both typed sources borrow this complete initialized model input. Their
    # RAW extents remain restricted to the original prefix before directory.
    struct.pack_into('<Q',tensors,0,total)
    struct.pack_into('<Q',control,0,total)
    directory = root+bank_data+alias_data+tensors+control+label
    return (bytes(offset-payload_bytes)+directory+
            bytes(total-offset-size-LOCATOR.size)+LOCATOR.pack(b'MOSFLEND',offset,size,1,0))
