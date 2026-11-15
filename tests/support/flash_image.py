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
