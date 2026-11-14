"""Bind linked GPU program objects into the canonical Image."""
import json
from pathlib import Path


def prepare(config):
    if config is None:
        return None, None
    root=Path(config['directory'])
    m=json.loads((root/'image.json').read_text())
    if m.get('format')!='modelos-strata-program-objects-v1':
        raise ValueError('Unsupported Strata program Image')
    payload=root/m['payload']
    if m['payload']!='programs.bin' or payload.is_symlink() or payload.stat().st_size!=m['payload_bytes']:
        raise ValueError('Changed Strata program input')
    banks=sorted(m['objects'],key=lambda b:b['source_offset']);maps=[];rows=[];cursor=0
    if not banks:
        raise ValueError('Empty Strata program Image')
    for b in banks:
        n=b['bytes']
        if b.get('kind')!='program' or b['source_offset']!=cursor or n<=0 or n&4095 or not b['aliases']:
            raise ValueError('Invalid program object geometry')
        first=len(maps)
        for a in b['aliases']:
            if a['offset']!=0 or a['bytes']!=n or a['va']<=0 or a['va']&4095 or a['va']+n>1<<47:
                raise ValueError('A partial/invalid program alias needs a separate view contract')
            maps.append((len(rows),a['va'],n))
        rows.append((cursor,n,first,len(maps)-first));cursor+=n
    if cursor!=m['payload_bytes']:
        raise ValueError('Program object coverage differs')
    ordered=sorted(maps,key=lambda x:x[1])
    if any(a[1]+a[2]>b[1] for a,b in zip(ordered,ordered[1:])):
        raise ValueError('Overlapping distinct program mappings')
    known={b['allocation']:b for b in banks}
    for e in m['entries']:
        b=known.get(e['allocation'])
        if b is None or e['offset']<0 or e['offset']+128>b['bytes'] or not any(a['va']+e['offset']==e['va'] for a in b['aliases']):
            raise ValueError('Unbound program entry')
    source=dict(bytes=cursor,
                banks=[dict(source=at,bytes=n,first=first,count=count) for at,n,first,count in rows],
                aliases=[dict(bank=i,va=va) for i,va,n in maps])
    return payload,dict(directory=str(root),producer_commit=m['producer_commit'],
                        source=source,objects=len(rows),aliases=len(maps),entries=len(m['entries']),
                        bytes=cursor,boundary=m['boundary'])
