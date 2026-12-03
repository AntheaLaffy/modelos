"""Immutable Flash identity, Program and Tensor/control initialization directory."""
import struct

ROOT = struct.Struct('<8sIIQQQIIQIIIIIIIIIIIIII')
TEXT = struct.Struct('<QQ')
BANK = struct.Struct('<QQII')
ALIAS = struct.Struct('<IIQ')
DATA_SOURCE = struct.Struct('<QQQIIIIII')
DATA_BANK = struct.Struct('<QIIIIII')
SPAN = struct.Struct('<QQQII')
LOCATOR = struct.Struct('<8sQQII')


GRAPH_HEADER = struct.Struct('<IIII')
GRAPH_CONTEXT = struct.Struct('<5Q8I')
GRAPH = struct.Struct('<16I')
GRAPH_PUSH = struct.Struct('<IIQII')
GRAPH_COUNTER = struct.Struct('<QQII')
GRAPH_FENCE = struct.Struct('<QQII')
GRAPH_WAIT = struct.Struct('<IIIIQII')
GRAPH_INPUT = struct.Struct('<6I')
CONTEXT_FIELDS = ('local_window','shared_window','local_bytes','valid_bytes','pool_bytes',
                  'local_size_hi','local_size_lo','local_count','qmd_version','spa_version',
                  'texture_version','header_limit','sampler_limit')


def _waits(waits, controls, initialization, payload_bytes):
    """Admit immutable CB operands while their Image initializer is readable.

    Runtime control Objects may live in VRAM. Their typed wait operands belong
    to the Program directory, so preparing a Step needs no CPU control view.
    """
    if not waits:
        return b''
    from pathlib import Path
    if initialization is None or controls is None:
        raise ValueError('Wait operands require their immutable control initializer')
    path = Path(initialization)
    if path.is_symlink() or path.stat().st_size != payload_bytes:
        raise ValueError('Changed wait control initializer')
    result = bytearray()
    with path.open('rb') as stream:
        for producer, consumer, publication, parameters, mode in waits:
            aliases = [a for a in controls['aliases'] if a['va'] <= parameters and
                       parameters + 12 <= a['va'] + controls['banks'][a['bank']]['bytes']]
            if len(aliases) != 1:
                raise ValueError('Wait parameter block has no unique control alias')
            alias = aliases[0];bank = controls['banks'][alias['bank']]
            offset = parameters - alias['va']
            spans = [p for p in controls['spans'][bank['first']:bank['first']+bank['count']]
                     if p['offset'] <= offset and offset+12 <= p['offset']+p['bytes']]
            if len(spans) != 1 or spans[0]['kind'] != 1:
                raise ValueError('Wait parameter block lacks immutable raw control bytes')
            span = spans[0];source = span['source'] + offset-span['offset']
            if source < 0 or source+12 > payload_bytes:
                raise ValueError('Wait parameter initializer exceeds model input')
            stream.seek(source);data=stream.read(12)
            if len(data) != 12:
                raise ValueError('Incomplete wait parameter initializer')
            flag,value=struct.unpack('<QI',data)
            if not flag or flag & 3 or flag+4 > 1<<47 or not 0 < value < 1<<31:
                raise ValueError('Invalid immutable wait operand')
            result.extend(GRAPH_WAIT.pack(producer,consumer,publication,mode,flag,value,0))
    return result


def _graphs(source, at, controls, initialization, payload_bytes):
    """Retain replay Context, or let the owner bind registered entry windows."""
    from pathlib import Path
    templates = source['templates']
    context_at = at + GRAPH_HEADER.size
    templates_at = context_at + GRAPH_CONTEXT.size
    producer = {"composition": 0, "captured": 1}[source.get("producer", "composition")]
    blob = bytearray(GRAPH_HEADER.pack(len(templates),templates_at,context_at,producer))
    context = source.get('context')
    blob += (bytes(GRAPH_CONTEXT.size) if context is None and not templates else
             GRAPH_CONTEXT.pack(*(context[key] for key in CONTEXT_FIELDS)))
    blob += bytes(len(templates)*GRAPH.size)
    if not templates:
        return blob
    payload = Path(source['payload'])
    if payload.is_symlink() or payload.stat().st_size != source['payload_bytes']:
        raise ValueError('Changed Program template payload')

    def append(data):
        offset = at + len(blob)
        blob.extend(data)
        blob.extend(bytes((-len(blob)) & 7))
        return offset

    with payload.open('rb') as stream:
        def read(offset, size):
            if offset < 0 or size <= 0 or size > source['payload_bytes'] - offset:
                raise ValueError('Program template extent exceeds immutable payload')
            stream.seek(offset)
            data = stream.read(size)
            if len(data) != size:
                raise ValueError('Incomplete Program template payload')
            return data
        for index, t in enumerate(templates):
            qmd_at = append(read(t['qmd_offset'],t['qmds']*392))
            publications = t['publications']
            push_at = append(bytes(len(publications)*GRAPH_PUSH.size))
            counter_at = append(b''.join(GRAPH_COUNTER.pack(*row) for row in t['counters']))
            fence_at = append(b''.join(GRAPH_FENCE.pack(*row) for row in t['fences']))
            fence_of = append(struct.pack('<%dI' % len(t['fence_of']),*t['fence_of']))
            waits = append(_waits(t['waits'],controls,initialization,payload_bytes))
            ranks = append(struct.pack('<%dI' % len(t['ranks']),*t['ranks']))
            inputs = []
            for entry in t.get('inputs', []):
                constants = bytes.fromhex(entry['constants'])
                constant_at = append(constants)
                inputs.append(GRAPH_INPUT.pack(entry['qmd'], entry['role'], entry['parameter'],
                                               constant_at, len(constants), entry['parameters']))
            input_at = append(b''.join(inputs))
            for n, p in enumerate(publications):
                commands = b''.join(read(part['source_offset'],part['bytes']) for part in p['push'])
                data_at = append(commands)
                tail = p['completion']
                GRAPH_PUSH.pack_into(blob,push_at-at+n*GRAPH_PUSH.size,
                                     data_at,0,tail['va'],len(commands),tail['expected'])
            GRAPH.pack_into(blob,templates_at-at+index*GRAPH.size,
                t['kind'],t['rows'],len(t['counters']),t.get('patch_before', 0xffffffff),qmd_at,t['qmds'],push_at,len(publications),
                counter_at,fence_at,fence_of,waits,len(t['waits']),ranks,input_at,len(inputs))
    return blob


def _data(source, at):
    if (not isinstance(source, dict) or
            len({bool(source[k]) for k in ('banks','spans','aliases')}) != 1 or
            (not source['banks'] and source['initialized_bytes'] != 0)):
        raise ValueError('Flash Image requires typed Tensor and control sources')
    banks, spans, aliases = source['banks'], source['spans'], source['aliases']
    bank_at = at + DATA_SOURCE.size
    span_at = bank_at + len(banks)*DATA_BANK.size
    alias_at = span_at + len(spans)*SPAN.size
    header = DATA_SOURCE.pack(0,source['pack_bytes'],source['initialized_bytes'],
                              len(banks),len(spans),len(aliases),bank_at,span_at,alias_at)
    bank_data = b''.join(DATA_BANK.pack(b['bytes'],b['first'],b['count'],b['alias'],
                                      b['aliases'],b['tier'],int(b.get('keep_staging', True))) for b in banks)
    span_data = b''.join(SPAN.pack(s['offset'],s['bytes'],s['source'],s['kind'],0) for s in spans)
    alias_data = b''.join(ALIAS.pack(a['bank'],0,a['va']) for a in aliases)
    return bytearray(header+bank_data+span_data+alias_data)


def encode(*, payload_bytes, name, context, vocab, programs, data, controls, graphs, text=None, state=None, prompt=None, catalog=None, live=None, experts=None, key=2, initialization=None, architecture_weights=None, pooled_rows=None, architecture_chunk=None):
    """Return the append-only directory suffix, with no kernel C binding."""
    if (type(payload_bytes) is not int or not 0 < payload_bytes <= 0xffffffffffffffff or
            type(key) is not int or not 0 < key <= 0xffffffffffffffff or
            type(context) is not int or not 2 <= context <= 0xffffffff or
            type(vocab) is not int or not 0 < vocab <= 0xffffffff or
            not isinstance(name, str) or not name or '\0' in name):
        raise ValueError('Invalid Flash Image identity')
    prefix=b''
    if state is None and architecture_weights is not None and graphs.get('producer','composition') == 'composition':
        from kernels.capture.image.checkpoint import native
        checkpoint=native(architecture_weights,live,context)
        offset=(payload_bytes+7)&~7
        prefix=bytes(offset-payload_bytes)+checkpoint
        state=dict(offset=offset,bytes=len(checkpoint))
        payload_bytes+=len(prefix)
    if programs is None:
        programs = dict(bytes=0,banks=[],aliases=[])
    if (not isinstance(programs, dict) or
            bool(programs['banks']) != bool(programs['aliases']) or
            bool(programs['banks']) != bool(programs['bytes']) or
            graphs['templates'] and not programs['banks']):
        raise ValueError('Flash Program banks and templates differ')
    banks, aliases = programs['banks'], programs['aliases']
    bank_at = ROOT.size
    alias_at = bank_at + len(banks)*BANK.size
    data_at = alias_at + len(aliases)*ALIAS.size
    try:
        tensors = _data(data, data_at)
        if not data['banks']:
            raise ValueError('Flash Image requires its typed Tensor source')
        if controls is None:
            controls = dict(pack_bytes=data['pack_bytes'],initialized_bytes=0,banks=[],spans=[],aliases=[])
        if graphs['templates'] and not controls['banks']:
            raise ValueError('Flash templates require their original control banks')
        control_at = data_at + len(tensors)
        control = _data(controls, control_at)
        graphs_at = control_at + len(control)
        graph_data = _graphs(graphs,graphs_at,controls,initialization,payload_bytes)
        state_data = b''
        state_at = 0
        if state is not None:
            offset, size = state['offset'], state['bytes']
            if (type(offset) is not int or type(size) is not int or offset < 0 or offset & 7 or
                    size <= 0 or offset > payload_bytes or size > payload_bytes-offset):
                raise ValueError('Checkpoint extent exceeds immutable model input')
            state_at = graphs_at + len(graph_data)
            state_data = TEXT.pack(offset,size)
        text_data = b''
        text_at = 0
        if text is not None:
            offset, size = text['offset'], text['bytes']
            if (type(offset) is not int or type(size) is not int or offset < 0 or
                    size <= 0 or offset > payload_bytes or size > payload_bytes-offset):
                raise ValueError('Tokenizer extent exceeds immutable model input')
            text_at = graphs_at + len(graph_data) + len(state_data)
            text_data = TEXT.pack(offset,size)
        prompt_data = b''
        prompt_at = 0
        if prompt is not None:
            offset,size = prompt['offset'],prompt['bytes']
            if (type(offset) is not int or type(size) is not int or offset < 0 or offset & 7 or
                    size <= 0 or offset > payload_bytes or size > payload_bytes-offset):
                raise ValueError('Prompt catalogue exceeds immutable model input')
            prompt_at = graphs_at+len(graph_data)+len(state_data)+len(text_data)
            prompt_data = TEXT.pack(offset,size)
        catalog_data=b''
        catalog_at=0
        if catalog is not None:
            offset,size=catalog['offset'],catalog['bytes']
            if (type(offset) is not int or type(size) is not int or offset < 0 or offset & 7 or
                    size <= 0 or offset > payload_bytes or size > payload_bytes-offset):
                raise ValueError('Source catalogue exceeds immutable model input')
            catalog_at=graphs_at+len(graph_data)+len(state_data)+len(text_data)+len(prompt_data)
            catalog_data=TEXT.pack(offset,size)
        architectures = []
        if architecture_weights is not None:
            from tools.arch.flash import from_weights
            block = struct.unpack_from('<Q', live, 32 + 6 * 8)[0]
            pooled = context // block + 2 if pooled_rows is None else pooled_rows
            architectures = from_weights(architecture_weights, pooled, block, chunk=architecture_chunk, live=live, captured=graphs.get('producer', 'composition') == 'captured')
        architecture_at = graphs_at+len(graph_data)+len(state_data)+len(text_data)+len(prompt_data)+len(catalog_data)
        architecture_data = bytearray()
        if architectures:
            from tools.arch.flash import catalogue
            architecture_data = catalogue(architectures, architecture_at)
        else:
            architecture_at = 0
        catalog_data += architecture_data
        live_data = bytes(live) if live is not None else b''
        live_at = graphs_at+len(graph_data)+len(state_data)+len(text_data)+len(prompt_data)+len(catalog_data) if live_data else 0
        expert_data=bytes(experts) if experts is not None else b''
        expert_at=graphs_at+len(graph_data)+len(state_data)+len(text_data)+len(prompt_data)+len(catalog_data)+len(live_data) if expert_data else 0
        name_at = graphs_at + len(graph_data) + len(state_data) + len(text_data) + len(prompt_data) + len(catalog_data) + len(live_data) + len(expert_data)
        root = ROOT.pack(b'MOSFLS01',11,ROOT.size,payload_bytes,key,context,vocab,name_at,
                         programs['bytes'],len(banks),len(aliases),bank_at,alias_at,data_at,control_at,graphs_at,state_at,text_at,prompt_at,catalog_at,live_at,expert_at,architecture_at)
        bank_data = b''.join(BANK.pack(b['source'],b['bytes'],b['first'],b['count']) for b in banks)
        alias_data = b''.join(ALIAS.pack(a['bank'],0,a['va']) for a in aliases)
    except (struct.error, OverflowError) as error:
        raise ValueError('Flash directory field exceeds its wire type') from error
    label = name.encode('utf-8')+b'\0'
    size = len(root)+len(bank_data)+len(alias_data)+len(tensors)+len(control)+len(graph_data)+len(state_data)+len(text_data)+len(prompt_data)+len(catalog_data)+len(live_data)+len(expert_data)+len(label)
    offset = (payload_bytes+7)&~7
    total = (offset+size+LOCATOR.size+511)&~511
    if total>0xffffffffffffffff:
        raise ValueError('Flash directory exceeds disk offset space')
    # Both typed sources borrow this complete initialized model input. Their
    # RAW extents remain restricted to the original prefix before directory.
    struct.pack_into('<Q',tensors,0,total)
    struct.pack_into('<Q',control,0,total)
    directory = root+bank_data+alias_data+tensors+control+graph_data+state_data+text_data+prompt_data+catalog_data+live_data+expert_data+label
    return (prefix+bytes(offset-payload_bytes)+directory+
            bytes(total-offset-size-LOCATOR.size)+LOCATOR.pack(b'MOSFLEND',offset,size,1,0))
