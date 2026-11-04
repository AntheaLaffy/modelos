"""Derive resident bytes and publication grouping from opaque CUDA recordings."""
import struct
from pathlib import Path


def updates(image,submissions,captures):
    views={int(key):value for key,value in image['cpu_mappings'].items()}
    states=[next(s for s in image['checkpoints']if s['label']==capture['label']+'-'+suffix)for capture in captures for suffix in ['after','sampled']]
    cache={};versions={};payloads=[]
    with Path(image['raw']).open('rb')as raw:
        for submission in submissions:
            values=[]
            for write in submission['writes']:
                raw.seek(write['source']);data=raw.read(write['bytes']);assert len(data)==write['bytes']
                assert write['offset']%4096==0 and write['bytes']%8==0
                values.append(data)
                for at in range(0,len(data),8):versions.setdefault((write['memory'],write['offset']+at),set()).add(data[at:at+8])
            payloads.append(values)
        def page(state,memory,offset):
            key=(state['label'],memory,offset)
            if key in cache:return cache[key]
            coverage={c['mapping']:c for c in state['coverage']}
            candidates=[i for i,v in views.items()if v.get('memory')==memory and v['bytes']>=offset+4096 and i in coverage]
            data=None
            if candidates:
                with Path(coverage[candidates[-1]]['index']).open('rb')as index:
                    index.seek((offset//4096)*8);position=struct.unpack('<Q',index.read(8))[0]
                if position!=(1<<64)-1:
                    if position:raw.seek(position);data=raw.read(4096);assert len(data)==4096
                    else:data=bytes(4096)
            cache[key]=data;return data
        result=[]
        for sub,(submission,values)in enumerate(zip(submissions,payloads)):
            for number,(write,original)in enumerate(zip(submission['writes'],values)):
                begin=None
                for at in range(0,len(original),8):
                    offset=write['offset']+at;block=original[at:at+8]
                    observed=[page(state,write['memory'],offset&~4095)for state in states]
                    active=any(lo<=at<hi for lo,hi in write.get('active',[[0,len(original)]]))
                    mutable=any(data is None for data in observed)or len(versions[(write['memory'],offset)])>1 or active and any(data[offset%4096:offset%4096+8]!=block for data in observed)
                    if mutable and begin is None:begin=at
                    if begin is not None and(not mutable or at+8==len(original)):
                        end=at+8 if mutable else at
                        result.append(dict(submission=sub,write=number,offset=begin,bytes=end-begin));begin=None
        return result


def coalescible(image,streams,submissions):
    """Only group one CUDA graph's same-channel, compatible publications.

    Every original PB byte must survive final materialization. Conflicting
    bytes outside PBs and GPU-owned counters reject grouping. No GPU packet is
    generated, relocated or reordered; the copied GPFIFO entries stay intact.
    """
    if len({s['channel']for s in submissions})!=1:return False,'multiple channels'
    mappings=image['checkpoints'][0]['gpu_mappings']
    def locate(address,size):
        m=next(m for m in mappings if m['va']<=address and address+size<=m['va']+m['bytes'])
        return m['memory'],m['offset']+address-m['va']
    channel=next(c for c in streams['channels']if c['handle']==submissions[0]['channel'])
    queue={channel['userd_memory'],locate(channel['fifo'],channel['entries']*8)[0]}
    allowed=[];initial={};final={};conflicts=set();entries=[]
    with Path(image['raw']).open('rb')as raw:
        def store(memory,offset,data):
            for i,value in enumerate(data):
                key=(memory,offset+i)
                if key in final and final[key]!=value:conflicts.add(key)
                final[key]=value
        for s in submissions:
            if 'completion'not in s:return False,'unknown completion'
            counters=[(s['completion']['va'],bytes.fromhex(s['completion']['before']))]
            counters += [(g['va'],bytes.fromhex(g['before']))for g in s['gpu_completions']]
            for address,data in counters:
                memory,offset=locate(address,len(data));allowed.append((memory,offset,offset+len(data)))
                for i,value in enumerate(data):
                    key=(memory,offset+i)
                    if key in initial and initial[key]!=value:return False,'counter initial states differ'
                    initial[key]=value
            for write in s['writes']:
                raw.seek(write['source']);store(write['memory'],write['offset'],raw.read(write['bytes']))
            for entry in s['entries']:
                data=bytes.fromhex(entry['bytes']);memory,offset=locate(entry['address'],len(data))
                allowed.append((memory,offset,offset+len(data)));entries.append((memory,offset,data));store(memory,offset,data)
    for memory,offset,data in entries:
        if any(final[(memory,offset+i)]!=value for i,value in enumerate(data)):return False,'overlapping command versions'
    unsafe=sum(memory not in queue and not any(m==memory and lo<=offset<hi for m,lo,hi in allowed)for memory,offset in conflicts)
    return (False,f'{unsafe} conflicting bytes outside commands/counters')if unsafe else(True,'compatible original entries')
