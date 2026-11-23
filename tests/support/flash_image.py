"""Small opaque host Image fixtures, never submitted to a GPU."""
from pathlib import Path
import struct,tempfile
from kernels.capture.image.flash_descriptor import encode as directory,CONTEXT_FIELDS

def source_catalog(capacity=1000,physical=0,key=1):
    return struct.pack('<8sII3Q2I2Q64s',b'MOSCAT02',2,128,232,capacity,100,1,1,128,152,bytes(64))+struct.pack('<3Q',0,physical,100)+struct.pack('<16s6Q4I',bytes([key])+bytes(15),0,100,100,0,0,0,0xffffffff,2,1,0)
def programs():
    return dict(bytes=4096,banks=[dict(source=0,bytes=4096,first=0,count=1)],aliases=[dict(bank=0,va=0x6000000000)])
def tensors(va,source=0):
    return dict(pack_bytes=100,initialized_bytes=1,banks=[dict(bytes=4096,first=0,count=1,alias=0,aliases=1,tier=0)],spans=[dict(offset=0,bytes=1,source=source,kind=1)],aliases=[dict(bank=0,va=va)])
def encode(**fields):
    with tempfile.TemporaryDirectory() as temporary:
        path=Path(temporary)/'opaque.bin';path.write_bytes(struct.pack('<Q',0x1000)+bytes(404))
        context=dict.fromkeys(CONTEXT_FIELDS,0);context.update(local_window=0x200000000,shared_window=0x300000000,local_bytes=4096,valid_bytes=4096,pool_bytes=4096)
        fields.setdefault('graphs',dict(payload=str(path),payload_bytes=path.stat().st_size,context=context,templates=[dict(kind=0,rows=1,qmd_offset=0,qmds=1,counters=[(0x9000,0,16,0)],fences=[(0,1,4,0)],fence_of=[0],waits=[],ranks=[0],publications=[dict(push=[dict(source_offset=392,bytes=20)],completion=dict(va=0x9000,expected=1))])]))
        return directory(**fields)

def registered_footer(geometry, cache_blob, *, mtp=True, prompt=None):
    """Real native metadata over the retained initializer's borrowed prefix.

    Return a payload length and directory suffix, optionally appending the
    supplied registered-kernel catalogue in host memory. Tensor payloads and
    disk Images are never copied; no captured control input is read.
    """
    import json
    from tools.paths import paths
    from models.flash.live import native
    from models.flash.tier import encode as experts
    from kernels.capture.image.flash_descriptor import ROOT,LOCATOR
    build=json.loads((paths['build']/'capture/flash-8k/rebuild.json').read_text())
    data=build['data']
    objects=json.loads(Path(data['source_catalog']).with_name('catalog.json').read_text())['objects']
    with Path(build['initializer']).open('rb') as original:
        original.seek(-LOCATOR.size,2);locator=LOCATOR.unpack(original.read(LOCATOR.size))
        original.seek(locator[1]);root=ROOT.unpack(original.read(ROOT.size))
    prompt_at=(data['tokenizer']['offset']+data['tokenizer']['bytes']+7)&~7
    arguments=['--max-context','8192','--spec','6','--spec-min-p','0.7']
    if mtp:arguments+=['--mtp','/model/mtp/rt']
    addition=b'';payload_bytes=root[3]
    prompt_source=dict(offset=prompt_at,bytes=data['prefill']['bytes'])
    if prompt is not None:
        # Only the metadata/kernel catalogue is appended in host memory.
        # Source Tensor payloads stay in their original borrowed prefix.
        prompt_at=(payload_bytes+7)&~7
        addition=bytes(prompt_at-payload_bytes)+prompt
        payload_bytes+=len(addition)
        prompt_source=dict(offset=prompt_at,bytes=len(prompt))
        for alias in data['source']['aliases']:alias['va']=0
    footer=directory(payload_bytes=payload_bytes,**data['description'],programs=None,
        data=data['source'],controls=None,graphs=dict(context=build['graph']['source']['context'],templates=[]),
        text=dict(offset=data['tokenizer']['offset'],bytes=data['tokenizer']['bytes']),
        prompt=prompt_source,catalog=data['catalog'],
        live=native(geometry,arguments,
                    cache_blob=cache_blob),experts=experts({},geometry,objects,native=True))
    return struct.pack('<Q',root[3])+addition+footer
