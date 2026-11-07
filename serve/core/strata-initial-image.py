#!/usr/bin/env python3
"""Prepare fresh model-data sources; never import a live activation snapshot.

File-backed tensor bytes stay on the immutable pack. Only initial raw bytes
are materialized, in page-sized reads. Expert allocation identities come from
the production placement table and are excluded for routed demand loading.
"""
import argparse
import bisect
from collections import defaultdict,Counter
import importlib.util
import json
from pathlib import Path
import struct
import subprocess


def prepare(run,disk,output):
    run,disk,output=Path(run),Path(disk),Path(output)
    if output.exists() or not output.is_absolute() or not output.resolve().is_relative_to('/workspaces'):
        raise ValueError('Use a new output directory under /workspaces')
    root=Path(__file__).resolve().parents[2]
    if output.resolve().is_relative_to(root):
        raise ValueError('Model data does not belong in the source tree')
    plan=json.loads((run/'capture/native-plan.json').read_text())
    image=json.loads((run/'capture/image.json').read_text())
    initial=next(c for c in image['checkpoints'] if c['label'].startswith('strata-model-initial-'))
    # These are the engine's dedicated routed expert backings, not a byte-size
    # heuristic or guessed tensor address. Keep their entire banks on the
    # disk/routed path; do not recreate the captured resident cache epoch.
    expert_banks={e[t]['allocation'] for layer in plan['tier_map'] for e in layer['experts']
                  for t in ('gpu','ram') if e[t] is not None}
    intervals=defaultdict(list);excluded=Counter()
    for obj in image['model_memory'][initial['label']]:
        address,size=obj['address'],obj['bytes']
        while size:
            if obj['host']:
                found=[(n,a) for n,a in enumerate(plan['allocations']) if a['cls']==0x3e and a['cpu']<=address<a['cpu']+a['size']]
                if not found:raise ValueError('Unbound initial CPU model object')
                n,a=max(found,key=lambda pair:pair[1]['cpu']+pair[1]['size'])
                offset=address-a['cpu'];count=min(size,a['size']-offset)
            else:
                found=[m for m in plan['mappings'] if m['va']<=address<m['va']+m['bytes']]
                if not found:raise ValueError('Unbound initial GPU model object')
                m=max(found,key=lambda m:m['va']+m['bytes'])
                n=m['allocation'];offset=m['offset']+address-m['va'];count=min(size,m['va']+m['bytes']-address)
            if n in expert_banks:excluded[n]+=count
            else:intervals[n].append((offset,offset+count))
            address+=count;size-=count
    merged={}
    for n,spans in intervals.items():
        rows=[]
        for low,high in sorted(spans):
            if rows and low<=rows[-1][1]:rows[-1]=(rows[-1][0],max(rows[-1][1],high))
            else:rows.append((low,high))
        merged[n]=rows
    spec=importlib.util.spec_from_file_location('initial_reader',Path(__file__).with_name('strata-image-reader.py'))
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    output.mkdir(parents=True);records=[];totals=Counter();banks=[]
    def add(n,destination,size,kind,source):
        if records:
            old=records[-1]
            if old['allocation']==n and old['kind']==kind and old['offset']+old['bytes']==destination and (kind=='zero' or old['source']+old['bytes']==source):
                old['bytes']+=size;totals[kind]+=size;return
        records.append(dict(allocation=n,offset=destination,bytes=size,kind=kind,source=source))
        totals[kind]+=size
    with reader.ImageReader(run,initial['label'],allow_late=True,disk=disk) as source,(output/'raw.bin').open('wb') as raw:
        for n,spans in sorted(merged.items()):
            a=source.plan['allocations'][n]
            if n in source.unavailable:raise ValueError('Initial model data did not exist at initialization')
            idx=source.indices.setdefault(n,source.mapping(Path(a['index'])))
            banks.append(dict(allocation=n,backing_bytes=a['size'],host_bank=a.get('host_bank'),bank_offset=a.get('bank_offset',0),initial_spans=spans,
                aliases=[dict(va=m['va'],bytes=m['bytes'],offset=m['offset']) for m in plan['mappings'] if m['allocation']==n]))
            for low,high in spans:
                offset=low
                while offset<high:
                    page,inside=divmod(offset,4096);count=min(high-offset,4096-inside)
                    position=struct.unpack_from('<Q',idx,page*8)[0]
                    if position==(1<<64)-1:raise ValueError('Missing initial data page')
                    if position>>63:
                        at=position&((1<<63)-1);fid=struct.unpack_from('<Q',source.raw,at-16)[0]
                        file_offset=struct.unpack_from('<Q',source.raw,at)[0]+inside
                        left=count;destination=offset
                        while left:
                            k=bisect.bisect_right(source.file_starts[fid],file_offset)-1
                            extent=source.files[fid]['extents'][k]
                            size=min(left,extent['offset']+extent['bytes']-file_offset)
                            if size<=0:raise ValueError('Invalid immutable file extent')
                            zero=extent['sector']==(1<<64)-1
                            physical=0 if zero else extent['sector']*512+file_offset-extent['offset']
                            add(n,destination,size,'zero' if zero else 'pack',physical)
                            file_offset+=size;destination+=size;left-=size
                    elif position:
                        start=raw.tell();block=source.raw[position+inside:position+inside+count]
                        if len(block)!=count:raise ValueError('Truncated initial raw data')
                        raw.write(block);add(n,offset,count,'raw',start)
                    else:add(n,offset,count,'zero',0)
                    offset+=count
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    result=dict(format='modelos-strata-initial-sources-v1',model='Qwen3.8-Flash-Next IQ3_S',producer_commit=commit,
        initial=initial['label'],initial_seq=initial['seq'],source_run=str(run),source_pack=str(disk.resolve(strict=True)),
        raw='raw.bin',raw_bytes=(output/'raw.bin').stat().st_size,bytes=sum(totals.values()),source_bytes=dict(totals),
        excluded_expert_allocations=sorted(expert_banks),excluded_expert_bytes=dict(excluded),banks=banks,spans=records,
        boundary='Exact engine-owned fresh initial model spans only; pack/raw/zero sources, preserve host-bank aliases; unspecified driver/padding bytes NOT initialized; no GPU data binding, full model forward or second-model activation')
    if result['raw_bytes']!=totals['raw']:raise ValueError('Raw data coverage differs')
    (output/'image.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def logical_sources(image,catalog):
    """Use the existing immutable source1 Move view, without another reader.

    Keep physical positions as provenance and independently invert the
    admitted catalog. Duplicate logical aliases of the same physical bytes
    are equivalent; no byte or model identity is inferred from an address.
    """
    from serve.offload.catalog import HEADER,EXTENT,OBJECT
    catalog=Path(catalog)
    if not HEADER.size<=catalog.stat().st_size<=HEADER.size+8192*EXTENT.size+4096*OBJECT.size:
        raise ValueError('Invalid source catalog size')
    data=catalog.read_bytes();h=HEADER.unpack_from(data)
    magic,version,header,size,capacity,logical,count,objects,at,object_at,*reserved=h
    if magic!=b'MOSCAT02' or version!=2 or header!=128 or size!=len(data) or at!=128 or \
            not 0<count<=8192 or not 0<objects<=4096 or object_at!=at+count*EXTENT.size or \
            object_at+objects*OBJECT.size!=size or any(any(x) for x in reserved) or \
            capacity!=Path(image['source_pack']).stat().st_size:
        raise ValueError('Source view identity/geometry differs')
    extents=[EXTENT.unpack_from(data,at+i*EXTENT.size) for i in range(count)]
    end=0
    for lo,physical,n in extents:
        if lo!=end or not n or n>logical-end or physical>capacity or n>capacity-physical:
            raise ValueError('Invalid source catalog coverage')
        end+=n
    if end!=logical:raise ValueError('Incomplete source catalog')
    output=[]
    for span in image['spans']:
        if span['kind']!='pack':output.append(dict(span));continue
        remaining=span['bytes'];physical=span['source'];destination=span['offset']
        while remaining:
            matches=[(lo,pa,n) for lo,pa,n in extents if pa<=physical<pa+n]
            if not matches:raise ValueError('Initial file source outside the existing Move view')
            lo,pa,n=max(matches,key=lambda e:e[1]+e[2])
            take=min(remaining,pa+n-physical);mapped=lo+physical-pa
            # Round-trip exact physical source and destination, not a digest.
            if not lo<=mapped or mapped+take>lo+n or pa+mapped-lo!=physical:
                raise ValueError('Initial source-view translation differs')
            output.append(dict(span,offset=destination,bytes=take,source=physical,logical=mapped))
            remaining-=take;physical+=take;destination+=take
    result=dict(image,spans=output,source_catalog=str(catalog.resolve()),source_view=1,
                source_logical_bytes=logical)
    if sum(s['bytes'] for s in output)!=image['bytes']:
        raise ValueError('Initial source-view coverage differs')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--disk',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=prepare(a.run,a.disk,a.out)
    print(json.dumps({k:v for k,v in r.items() if k not in ('banks','spans')}))
