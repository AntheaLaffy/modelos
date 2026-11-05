"""Keep observed command bytes resident; replay only observed mutable blocks.

This reads copied CPU views and CUDA's submissions. It neither decodes a kernel
ABI nor emits GPU instructions, QMD fields or new dependency packets.
"""
import struct
from pathlib import Path


def updates(image,submission,captures):
    views={int(key):value for key,value in image['cpu_mappings'].items()}
    states=[next(s for s in image['checkpoints']if s['label']==capture['label']+'-'+suffix)for capture in captures for suffix in ['after','sampled']]
    cache={}
    with Path(image['raw']).open('rb')as raw:
        def page(state,memory,offset):
            key=(state['label'],memory,offset)
            if key in cache:return cache[key]
            coverage={c['mapping']:c for c in state['coverage']}
            candidates=[(i,v)for i,v in views.items()if v.get('memory')==memory and v['bytes']>=offset+4096 and i in coverage]
            if not candidates:return None
            identity,_=candidates[-1]
            with Path(coverage[identity]['index']).open('rb')as index:
                index.seek((offset//4096)*8);position=struct.unpack('<Q',index.read(8))[0]
            if position==(1<<64)-1:return None
            if position:raw.seek(position);data=raw.read(4096);assert len(data)==4096
            else:data=bytes(4096)
            cache[key]=data;return data
        result=[]
        for number,write in enumerate(submission['writes']):
            raw.seek(write['source']);original=raw.read(write['bytes']);assert len(original)==write['bytes']
            # The recorder emits complete aligned CPU pages. Unknown views stay
            # fully mutable, never optimistically immutable.
            assert write['offset']%4096==0 and write['bytes']%8==0
            begin=None
            for at in range(0,len(original),8):
                offset=write['offset']+at;block=original[at:at+8]
                observed=[page(state,write['memory'],offset&~4095)for state in states]
                mutable=any(data is None or data[offset%4096:offset%4096+8]!=block for data in observed)
                if mutable and begin is None:begin=at
                if begin is not None and(not mutable or at+8==len(original)):
                    end=at+8 if mutable else at
                    result.append(dict(write=number,offset=begin,bytes=end-begin));begin=None
        return result
