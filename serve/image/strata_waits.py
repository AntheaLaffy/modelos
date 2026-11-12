"""Recognize unchanged production wait code and partition direct graph edges.

The fingerprint is the complete 512-byte .text of Strata 0.1.45.3's original
wait_flag_ge_kernel, module-352-88.cubin. Its original ELF declares (ptr,u32)
at CB0+0x380. No GPU code is generated, modified or embedded here.
"""
import hashlib
import heapq
import json
from pathlib import Path
import struct

PLAIN_SHA = 'ce4c761466ff50c4d3ddbd2b192d7b94979b5f2a96d202de5cd4e2e25938bc5c'
CODE_BYTES = 512
PARAMETER_BASE = 0x380


def heads(config):
    if not config:
        return set()
    root = Path(config['directory'])
    manifest = json.loads((root/'image.json').read_text())
    if manifest.get('format') != 'modelos-strata-program-objects-v1':
        raise ValueError('Wait classifier requires admitted production programs')
    banks = {b['allocation']: b for b in manifest['objects']}
    result = set()
    with (root/manifest['payload']).open('rb') as stream:
        for entry in manifest['entries']:
            bank = banks[entry['allocation']]
            if entry['offset'] < 0 or entry['offset']+CODE_BYTES > bank['bytes']:
                continue
            stream.seek(bank['source_offset']+entry['offset'])
            if hashlib.sha256(stream.read(CODE_BYTES)).hexdigest() == PLAIN_SHA:
                if not any(a['va']+entry['offset'] == entry['va'] for a in bank['aliases']):
                    raise ValueError('Wait entry is not in its production bank')
                result.add(entry['va'])
    return result


def topology(qmds):
    """Bounded rank certificate; captured addresses need not be causal order."""
    indices = {address: i for i, (address, _) in enumerate(qmds)}
    if len(indices) != len(qmds):
        raise ValueError('Duplicate Program QMD address')
    edges = [[] for _ in qmds]
    degree = [0 for _ in qmds]
    for i, (_, words) in enumerate(qmds):
        for k in range(2):
            if not words[10] & (1 << (16+8*k)):
                continue
            child = indices.get(words[12+k] << 8)
            if child is None:
                raise ValueError('Unbound Program dependency')
            edges[i].append(child)
            degree[child] += 1
    ready = [i for i, n in enumerate(degree) if not n]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for child in edges[i]:
            degree[child] -= 1
            if not degree[child]:
                heapq.heappush(ready, child)
    if len(order) != len(qmds):
        raise ValueError('Cyclic Program dependencies')
    ranks = [0 for _ in qmds]
    for rank, i in enumerate(order):
        ranks[i] = rank
    return order, ranks


def classify(qmds, publications, plain_heads):
    """Return producer/consumer/publication/live-parameter descriptors.

    Original QMD addresses retain capture order; ranks prove causal order.
    All incoming root publications are propagated, including decrement edges.
    A cut is admitted only if its whole ancestry belongs to one publication.
    Unsupported topology remains on the unchanged spin path.
    """
    if not plain_heads:
        return []
    try:
        order, ranks = topology(qmds)
    except ValueError:
        return []
    indices = {address: i for i, (address, _) in enumerate(qmds)}
    edges = [[] for _ in qmds]
    parents = [[] for _ in qmds]
    owners = [0 for _ in qmds]
    inline = set()
    roots = set()
    arrivals = [[] for _ in qmds]
    for pub, block in enumerate(publications):
        words = struct.unpack('<%dI' % (len(block)//4), block)
        at = 0
        current = None
        while at < len(words):
            header = words[at]
            if not header:
                at += 1
                continue
            op, sub = header >> 29, (header >> 13) & 7
            method, count = (header & 8191)*4, (header >> 16) & 8191
            if op not in (1, 3, 5) or not count or count > len(words)-at-1:
                return []
            address = None
            if sub == 1 and method == 0x318 and count == 98:
                address = (((words[at+1] & 511) << 32) | words[at+2]) << 8
                inline.add(indices.get(address))
                current = None
            elif sub == 1 and method == 0x2b4 and count == 1:
                address = words[at+1] << 8
                current = indices.get(address)
            elif sub == 1 and method == 0x2c0 and count == 1 and current is not None:
                arrivals[current].append((pub, words[at+1]))
            if address is not None:
                if address not in indices:
                    return []
                owners[indices[address]] |= 1 << pub
                roots.add(indices[address])
            at += count+1
    for i, (_, words) in enumerate(qmds):
        for k in range(2):
            if not words[10] & (1 << (16+8*k)):
                continue
            target = indices.get(words[12+k] << 8)
            if target is None:
                return []
            action = (words[10] >> (17+8*k)) & 7
            edges[i].append(target)
            parents[target].append((i, k, action))
    for i in order:
        for target in edges[i]:
            owners[target] |= owners[i]
    result = []
    for i, (_, words) in enumerate(qmds):
        program = ((words[33] & 0x1fffff) << 32 | words[32]) << 4
        if program not in plain_heads or len(parents[i]) != 1:
            continue
        producer, edge, action = parents[i][0]
        previous = qmds[producer][1]
        mask = owners[i]
        if (edge != 0 or producer in inline or i in inline or
                (words[19] | previous[19]) & 0xc000 or
                previous[9] & 0x10000 or not words[58] & 1 or
                not mask or mask & (mask-1)):
            continue
        pub = mask.bit_length()-1
        counters = (words[4] & 65535, words[6] & 65535)
        if action == 1 and counters == (0, 0) and i not in roots:
            mode = 0
        elif action == 4 and counters == (2, 2) and arrivals[i] == [(pub, 7)]:
            mode = 1
        else:
            continue
        cb0 = ((words[43] & 0x7ffff) << 32 | words[42]) << 6
        if not cb0 or cb0+PARAMETER_BASE+12 > 1 << 57:
            continue
        result.append((producer, i, pub, cb0+PARAMETER_BASE, mode))
    # Do not modify a consumer descriptor as another cut's producer.
    consumers = {r[1] for r in result}
    return sorted((r for r in result if r[0] not in consumers), key=lambda r: ranks[r[1]])
