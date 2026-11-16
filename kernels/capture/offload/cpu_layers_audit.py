"""Audit per-layer CPU operand publication in an original raw recording.

This reads headers and annotation pointers, never substitutes a window's last
buffer version for earlier layers. Page extents must intersect the actual
recorded operand, not merely have a nearby timestamp.
"""
import argparse
import collections
import json
from pathlib import Path
import struct

HEADER = struct.Struct('<IIQQQQqII')


def audit(image):
    plans = {p['seq']: dict(p) for p in image['plan_bindings']}
    selected = {}
    for after in image['checkpoints']:
        if not after['label'].startswith('strata-window-after'):
            continue
        before = max((b for b in image['checkpoints']
            if b['label'].startswith('strata-window-before') and b['seq'] < after['seq']),
            key=lambda b:b['seq'])
        rows = [p for p in plans.values() if before['seq'] < p['seq'] < after['seq']]
        for i, p in enumerate(rows):
            p.update(window=after['label'], boundary=after['seq'],
                next_writer=rows[i+1]['seq']-1 if i+1<len(rows) else after['seq']+1,
                publications={name:[] for name in ('input','ids','output')})
            selected[p['seq']] = p
    counts = collections.Counter()
    active = None
    dispatches = {}
    raw = Path(image['raw'])
    with raw.open('rb') as f:
        while header := f.read(HEADER.size):
            if len(header) != HEADER.size:
                raise ValueError('Truncated original header')
            magic, kind, seq, a, b, c, result, error, size = HEADER.unpack(header)
            if magic != 0x31544c4d:
                raise ValueError('Foreign original record')
            counts[kind] += 1
            if kind == 45 and (seq+1 in selected or seq-1 in selected):
                if size != 32 or error or result not in (0,1):
                    raise ValueError('Invalid original dispatch annotation')
                pointers = list(struct.unpack('<4Q',f.read(size)))
                p = selected[seq+1 if result == 0 else seq-1]
                if [a,b,c] != [p['layer'],p['tokens'],p['top']] or pointers != p['info'][:4]:
                    raise ValueError('Dispatch and plan operands differ')
                dispatches[seq] = pointers
                if result:
                    active = p
                else:
                    active = None
                continue
            if kind in (8,19,23) and active is not None and seq < active['next_writer']:
                count = result if kind == 19 else size
                if count <= 0 or count > 4096:
                    raise ValueError('Invalid original page extent')
                n, k, width = active['tokens'],active['top'],active['info'][3]
                for role, address, length in [('input',active['info'][0],n*width*4),
                        ('ids',active['info'][1],n*k*4),('output',active['info'][2],n*k*width*4)]:
                    lo,hi = max(a,address),min(a+count,address+length)
                    if lo < hi:
                        active['publications'][role].append(dict(seq=seq,offset=lo-address,bytes=hi-lo))
            f.seek(size,1)
    rows=[]
    for p in selected.values():
        if p['seq']-1 not in dispatches or p['seq']+1 not in dispatches:
            raise ValueError('Missing original dispatch boundary')
        rows.append(dict(window=p['window'],layer=p['layer'],plan_seq=p['seq'],
            dispatch_begin=p['seq']-1,dispatch_end=p['seq']+1,next_writer=p['next_writer'],
            pointers=p['info'][:4],publications=p['publications'],
            has_each_operand_publication=all(p['publications'].values())))
    return dict(raw=str(raw),raw_bytes=raw.stat().st_size,records=sum(counts.values()),
        kinds=dict(counts),layers=rows,
        boundary='Publication coverage only; no numerical or every-layer execution claim. '
            'A later checkpoint cannot restore an overwritten earlier-layer operand.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.image.read_text()))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(layers=len(result['layers']),
        without_operand_publication=sum(not r['has_each_operand_publication'] for r in result['layers']))))

if __name__=='__main__':main()
