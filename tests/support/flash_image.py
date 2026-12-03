"""Small opaque host Image fixtures, never submitted to a GPU."""
from pathlib import Path
import struct,tempfile
from kernels.capture.image.flash_descriptor import encode as directory,CONTEXT_FIELDS

def captured_build():
    """Receipt of the capture rebuilt with the current schema."""
    import json
    from tools.paths import paths
    return json.loads((paths['cache']/'flash-live8-captured/rebuild.json').read_text())


def captured_initializer():
    """The rebuilt capture's kind8 subrange, independent of the native initializer."""
    import os
    from contextlib import contextmanager
    from tools.paths import paths
    from kernels.capture.image.flash_parts import HEADER
    path=Path(os.environ.get('MODELOS_FLASH_PARTS',paths['cache']/'flash-live8-captured/flash-parts.raw'))
    @contextmanager
    def opened():
        with path.open('rb') as stream:
            header=HEADER.unpack(stream.read(HEADER.size))
            yield stream,header[7],header[8]
    return opened()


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

def source_weights(payload=None, *, context=8192):
    """Source weights at the replay fixture's explicit context, not deployment's."""
    import json
    from models.flash.weights import prepare
    config=json.loads(Path('kernels/capture/image/flash-source.json').read_text())['offload_data']
    arguments=list(config['arguments'])
    arguments[arguments.index('--max-context')+1]=str(context)
    return prepare(config['source_pack'],Path(config['source_catalog']).with_name('catalog.json'),
        execution={},arguments=arguments,draft_profile=config['draft_qsa'],
        native_rotary=True,payload=payload)


def registered_footer(geometry, cache_blob, *, mtp=True, prompt=None, head=True):
    """Real native metadata over the retained initializer's borrowed prefix.

    Return a payload length and directory suffix, optionally appending the
    supplied registered-kernel catalogue in host memory. Tensor payloads and
    disk Images are never copied; no captured control input is read. A native
    catalogue uses original source banks and the actual opaque head payload.
    """
    import json
    from tools.paths import paths
    from models.flash.live import native
    from models.flash.tier import encode as experts
    from kernels.capture.image.flash_descriptor import ROOT,LOCATOR
    build=captured_build()
    data=build['data']
    objects=json.loads(Path(data['source_catalog']).with_name('catalog.json').read_text())['objects']
    with captured_initializer() as (original,base,size):
        original.seek(base+size-LOCATOR.size);locator=LOCATOR.unpack(original.read(LOCATOR.size))
        original.seek(base+locator[1]);root=ROOT.unpack(original.read(ROOT.size))
        original.seek(base+locator[1]+root[18]);prompt_origin,_=struct.unpack('<QQ',original.read(16))
        original.seek(base+prompt_origin);prompt_header=original.read(96)
        weights_at,weights_size=struct.unpack_from('<QQ',prompt_header,80)
        original.seek(base+prompt_origin+weights_at);architecture_weights=original.read(weights_size)
    prompt_at=(data['tokenizer']['offset']+data['tokenizer']['bytes']+7)&~7
    arguments=['--max-context','8192','--spec','6','--spec-min-p','0.7']
    if mtp:arguments+=['--mtp','/model/mtp/rt']
    addition=b'';payload_bytes=root[3]
    prompt_source=dict(offset=prompt_at,bytes=data['prefill']['bytes'])
    if prompt is not None:
        weights_at,weights_size=struct.unpack_from('<QQ',prompt,80)
        architecture_weights=prompt[weights_at:weights_at+weights_size]
        import io
        payload=io.BytesIO()
        if head:
            _,report=source_weights(payload,context=int(arguments[arguments.index('--max-context')+1]))
            tensor_source=report['source']
        else:
            tensor_source=data['source']
        head_at=(payload_bytes+7)&~7
        head=payload.getvalue()
        for span in tensor_source['spans']:
            if span['kind']==1:span['source']+=head_at
        prompt_at=(head_at+len(head)+7)&~7
        addition=bytes(head_at-payload_bytes)+head+bytes(prompt_at-head_at-len(head))+prompt
        payload_bytes+=len(addition)
        prompt_source=dict(offset=prompt_at,bytes=len(prompt))
        tensor_source['raw_bytes']=payload_bytes
    else:
        tensor_source=data['source']
    footer=directory(payload_bytes=payload_bytes,**data['description'],programs=None,
        data=tensor_source,controls=None,graphs=dict(context=build['graph']['source']['context'],templates=[]),
        text=dict(offset=data['tokenizer']['offset'],bytes=data['tokenizer']['bytes']),
        prompt=prompt_source,catalog=data['catalog'],
        architecture_weights=architecture_weights, architecture_chunk=struct.unpack_from('<I', prompt_header if prompt is None else prompt, 72)[0],
        live=native(geometry,arguments,
                    cache_blob=cache_blob),experts=experts({},geometry,objects,native=True))
    return struct.pack('<Q',root[3])+addition+footer


def architecture_footer(parts):
    """Declare graphs over an archived parts fixture without changing its file.

    Return the retained payload length and its replacement directory suffix.
    Host tests retain the original opaque payload and use the production data
    encoder to give those unchanged banks their current graph declarations.
    """
    from kernels.capture.image.flash_descriptor import ROOT, LOCATOR
    from tools.arch.flash import catalogue, from_weights
    with open(parts, 'rb') as stream:
        header = stream.read(512)
        if header.startswith(b'MOSFLC01'):
            base, size = struct.unpack_from('<QQ', header, 48)
        else:
            base, size = 0, stream.seek(0, 2)
        stream.seek(base + size - LOCATOR.size)
        _, origin, extent, _, _ = LOCATOR.unpack(stream.read(LOCATOR.size))
        stream.seek(base + origin)
        directory = bytearray(stream.read(extent))
        root = list(ROOT.unpack_from(directory))
        prompt_at, _ = struct.unpack_from('<QQ', directory, root[18])
        stream.seek(base + prompt_at)
        prompt_header = stream.read(96)
        weights_at, weights_size = struct.unpack_from('<QQ', prompt_header, 80)
        stream.seek(base + prompt_at + weights_at)
        weights = stream.read(weights_size)
        block = struct.unpack_from('<Q', directory, root[20] + 32 + 6 * 8)[0]
        templates = struct.unpack_from('<I', directory, root[15])[0]
        pooled = root[5] // block + 2
        if templates:
            state_at, _ = struct.unpack_from('<QQ', directory, root[16])
            stream.seek(base + state_at + 96 + 36)
            pooled = struct.unpack('<I', stream.read(4))[0]
    if not templates:
        def source(at):
            _,pack,initialized,nb,ns,na,ba,sa,aa=struct.unpack_from('<QQQIIIIII',directory,at)
            banks=[]
            for i in range(nb):
                size,first,count,alias,aliases,tier,keep=struct.unpack_from('<QIIIIII',directory,ba+i*32)
                banks.append(dict(bytes=size,first=first,count=count,alias=alias,aliases=aliases,tier=tier,keep_staging=keep))
            spans=[dict(zip(('offset','bytes','source','kind','reserved'),struct.unpack_from('<QQQII',directory,sa+i*32))) for i in range(ns)]
            aliases=[dict(bank=struct.unpack_from('<I',directory,aa+i*16)[0],va=struct.unpack_from('<Q',directory,aa+i*16+8)[0]) for i in range(na)]
            return dict(pack_bytes=pack,initialized_bytes=initialized,banks=banks,spans=spans,aliases=aliases)
        def part(at):
            offset,size=struct.unpack_from('<QQ',directory,at)
            return dict(offset=offset,bytes=size)
        context=dict(zip(CONTEXT_FIELDS,struct.unpack_from('<5Q8I',directory,struct.unpack_from('<I',directory,root[15]+8)[0])))
        footer=globals()['directory'](payload_bytes=origin,key=root[4],context=root[5],vocab=root[6],
            name=directory[root[7]:].split(b'\0',1)[0].decode(),programs=None,
            data=source(root[13]),controls=source(root[14]),graphs=dict(context=context,templates=[]),
            text=part(root[17]),prompt=part(root[18]),catalog=part(root[19]),
            live=directory[root[20]:root[21]],experts=directory[root[21]:root[7]],
            architecture_weights=weights,architecture_chunk=struct.unpack_from('<I',prompt_header,72)[0])
        return struct.pack('<Q',origin)+footer
    insertion = root[22] or root[20]
    live = directory[root[20]:root[21]]
    graphs = from_weights(weights, pooled, block, chunk=struct.unpack_from('<I', prompt_header, 72)[0], live=live, captured=struct.unpack_from('<I', directory, root[15] + 12)[0] == 1)
    table = catalogue(graphs, insertion)
    delta = len(table) - (root[20] - insertion)
    directory = directory[:insertion] + table + directory[root[20]:]
    for key in (7, 20, 21):
        if root[key]:
            root[key] += delta
    root[22] = insertion
    ROOT.pack_into(directory, 0, *root)
    total = (origin + len(directory) + LOCATOR.size + 511) & ~511
    for offset in (root[13], root[14]):
        struct.pack_into('<Q', directory, offset, total)
    return (struct.pack('<Q', origin) + directory
            + bytes(total - origin - len(directory) - LOCATOR.size)
            + LOCATOR.pack(b'MOSFLEND', origin, len(directory), 1, 0))
