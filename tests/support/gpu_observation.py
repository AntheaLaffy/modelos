"""Read-only VER3 snapshot decoding for debugger tests, never a runtime port."""
import math
import struct

DIRECT = 0xffff888000000000
ADDRESS = 0x000ffffffffff000


class OperandReader:
    """Read retained GPU mappings; restore the original PRAMIN selector."""
    def __init__(self, read, write, bar0):
        self.read, self.write = read, write
        self.bar = DIRECT+bar0
        self.selector = struct.unpack('<I', read(self.bar+0x10fd40, 4))[0]
        self.page_cache = {}

    def restore(self):
        self.write(self.bar+0x10fd40, struct.pack('<I', self.selector))
        if struct.unpack('<I', self.read(self.bar+0x10fd40, 4))[0] != self.selector:
            raise RuntimeError('Original PRAMIN selector was not restored')

    def physical(self, tier, address, size):
        if tier == 0:
            return self.read(DIRECT+address, size)
        result = bytearray()
        while len(result) < size:
            current = address+len(result)
            selected = current >> 16
            self.write(self.bar+0x10fd40, struct.pack('<I', selected))
            if struct.unpack('<I', self.read(self.bar+0x10fd40, 4))[0] != selected:
                raise RuntimeError('Original PRAMIN selector did not read back')
            count = min(size-len(result), 65536-(current & 65535))
            result.extend(self.read(self.bar+0x700000+(current & 65535), count))
        return bytes(result)

    def word(self, tier, address):
        key = (tier, address)
        if key not in self.page_cache:
            self.page_cache[key] = struct.unpack('<Q', self.physical(tier, address, 8))[0]
        return self.page_cache[key]

    def operand(self, address, size, mapping):
        if address < mapping['va'] or size > mapping['bytes']-(address-mapping['va']):
            raise ValueError('Original operand exceeds its retained Mapping')
        result = bytearray()
        while len(result) < size:
            va = address+len(result)
            tier, physical, leaf = translate(va, mapping, self.word)
            count = min(size-len(result), 4096, leaf-(va & (leaf-1)))
            result.extend(self.physical(tier, physical, count))
        return bytes(result)


def stage_views(base, *, layers, hidden, intermediate, packed, gates, value, query=0, key=0):
    """The optional original scratch prefix, geometry from this live Image."""
    names = [
        ('model.input_embeds', hidden), ('model.layers.0.input_layernorm.output', hidden),
        ('model.layers.0.linear_attn.output', hidden), ('model.layers.0.post_attention_layernorm.output.0', hidden),
        ('model.layers.0.linear_attn.in_proj_qkvz.output.0', packed),
        ('model.layers.0.linear_attn.in_proj_ba.output.0', gates),
        ('model.layers.0.linear_attn.attn.output', value), ('model.layers.0.linear_attn.norm.output', value),
        ('model.layers.0.mlp.gate_up_proj.output.0', intermediate*2)]
    for layer in range(layers):
        names.extend([(f'model.layers.{layer}.output', hidden), (f'model.layers.{layer}.residual', hidden)])
    if layers > 3 and query and key:
        names.extend([
            ('model.layers.3.input_layernorm.output.0', hidden),
            ('model.layers.3.qkv_proj.output.0', 2*(query+key)),
            ('model.layers.3.attn.input', query), ('model.layers.3.attn.output', query),
            ('model.layers.3.o_proj.input', query), ('model.layers.3.o_proj.output.0', hidden),
            ('model.layers.3.post_attention_layernorm.output.0', hidden),
            ('model.layers.3.mlp.gate_up_proj.output.0', 2*intermediate),
            ('model.layers.3.mlp.act_fn.output', intermediate)])
    result = []
    offset = 0
    for i, (name, columns) in enumerate(names):
        offset = (offset+255)&~255
        size = columns*2
        result.append(dict(name='stage-%03d.bf16'%i, source_name=name, address=base+offset, bytes=size))
        offset += size
    return result


def fault_values(read32, read_ram):
    """Read the original VF MMU fault registers and retained DMA notifications.

    NVIDIA Blackwell gb100/dev_vm.h defines two buffers at VF+0x3000,
    stride32: nonreplayable0 and replayable1. ADDR/INST/INFO/STATUS are
    VF+0x3080..0x3094. C369's eight original words are retained even if the
    producer already cleared VALID. This observer never acknowledges GET,
    clears STATUS, alters a selector, or interprets a fault as completion.
    """
    vf = 0xb80000
    regs = {name: read32(vf+offset) for name,offset in (
        ('address_lo',0x3080),('address_hi',0x3084),
        ('instance_lo',0x3088),('instance_hi',0x308c),
        ('info',0x3090),('status',0x3094))}
    result = dict(registers=regs, address=(regs['address_hi']<<32)|(regs['address_lo']&~4095),
        instance=(regs['instance_hi']<<32)|(regs['instance_lo']&~4095),
        engine=regs['instance_lo']&511, fault_type=regs['info']&31,
        access_type=regs['info']>>16&15, info_valid=bool(regs['info']>>31), buffers=[])
    for index in (0,1):
        base = vf+0x3000+index*32
        words = {name:read32(base+offset) for name,offset in
            (('lo',0),('hi',4),('get',8),('put',12),('size',16))}
        physical = (words['hi']<<32)|(words['lo']&~4095)
        count = words['size']&0xfffff
        item = dict(index=index, registers=words, physical=physical, entries=count)
        result['buffers'].append(item)
        try:
            if words['lo']&7 not in (5,7) or not physical or not count:
                raise ValueError('Original ring has no physical SYS DMA view')
            slot = ((words['put']&0xfffff)-1)%count
            address = physical+slot*32
            raw = read_ram(address,32)
            w = struct.unpack('<8I',raw)
            item['latest'] = dict(slot=slot, physical=address, raw=raw.hex(), words=list(w),
                valid=bool(w[7]>>31), address=(w[3]<<32)|(w[2]&~4095),
                instance=(w[1]<<32)|(w[0]&~4095), engine=w[6]&511, info=w[7])
        except Exception as error:
            item['observation_error'] = repr(error)
    return result


def top_values(data, sampled, candidates=()):
    values = struct.unpack('<' + str(len(data)//4) + 'f', data)
    order = sorted(range(len(values)), key=lambda i:
        (not math.isnan(values[i]), -values[i] if not math.isnan(values[i]) else 0, i))
    best = order[:2]
    gap = values[best[0]]-values[best[1]] if len(best)==2 else None
    if gap is not None and not math.isfinite(gap):
        gap = None
    return dict(sampled_token=sampled, top_two=[dict(token=i, value=values[i]) for i in best],
        gap=gap, first_maximal=best[0], candidates=[dict(token=i,value=values[i])
            for i in candidates if 0 <= i < len(values)], nan_count=sum(math.isnan(v) for v in values))



def sampled_product(current):
    """The actual Product variant, so hidden prompt retirements are not outputs."""
    try:
        return int(current['encoding']['product']['Tokens']['__0'])
    except (KeyError, ValueError, TypeError):
        return None


def kernel_parameters(push, descriptors, base, program, parameter_base, parameter_bytes):
    """Follow the current CPU command roots and return one original entry's banks.

    These unpublished source bytes retain the completed Program's actual CB0
    relocations. No device read, reconstruction of model layout or code change.
    """
    words = struct.unpack('<%dI' % (len(push)//4), push)
    roots = []
    at = 0
    while at < len(words):
        header = words[at]
        count = header >> 16 & 8191
        if at+count+1 > len(words):
            raise ValueError('Truncated original command packet')
        if header >> 29 == 1 and (header & 8191)*4 == 0x2b4:
            roots.extend(word << 8 for word in words[at+1:at+1+count])
        at += count+1
    def span(address, count):
        offset = address-base
        if offset < 0 or count > len(descriptors)-offset:
            raise ValueError('Original descriptor operand outside retained source')
        return descriptors[offset:offset+count]
    result = []
    seen = set()
    for address in roots:
        while address:
            if address in seen:
                raise ValueError('Original command descriptor cycle or duplicate root')
            seen.add(address)
            bits = int.from_bytes(span(address,384),'little')
            field = lambda hi,lo: bits >> lo & ((1 << (hi-lo+1))-1)
            if field(471,468) != 5:
                raise ValueError('Original root is not a QMDv5')
            if field(1076,1024) << 4 == program:
                cb0 = field(1394,1344) << 6
                result.append(dict(qmd=address,cb0=cb0,
                    parameters=span(cb0+parameter_base,parameter_bytes)))
            address = field(415,384) << 8 if field(336,336) else 0
    return result


def hybrid_operand_views(embedding, quantization):
    """Read original indexSelect and FP4-quantizer ABI fields, not model layouts."""
    if len(embedding)!=672 or len(quantization)!=52:
        raise ValueError('Original embedding/quantizer parameter extent differs')
    wide=lambda p,at:struct.unpack_from('<Q',p,at)[0]
    word=lambda p,at:struct.unpack_from('<I',p,at)[0]
    rows=word(embedding,440)
    hidden=word(embedding,656)
    vocab=wide(embedding,664)
    b,m,k,pk=struct.unpack_from('<4I',quantization)
    layout=word(quantization,48)
    if not all((rows,hidden,vocab,b,m,k,pk)) or pk<k or pk%16:
        raise ValueError('Original observed operand shape is incomplete')
    if layout==0:
        sf_rows=(m+127)//128*128
    elif layout==1:
        sf_rows=(m+7)//8*8
    elif layout==2:
        sf_rows=m
    else:
        raise ValueError('Unknown original scale layout')
    sf_columns=((pk+63)//64*64 if layout!=2 else pk)//16
    views=[dict(name='input-ids.i64',address=wide(embedding,432),bytes=rows*8),
        dict(name='head-input.bf16',address=wide(quantization,16),bytes=b*m*k*2),
        dict(name='head-packed.u8',address=wide(quantization,32),bytes=b*m*pk//2),
        dict(name='head-scales.e4m3',address=wide(quantization,40),bytes=b*sf_rows*sf_columns)]
    scale=wide(quantization,24)
    if scale:
        views.append(dict(name='head-input-scale.f32',address=scale,bytes=4))
    return dict(rows=rows,hidden=hidden,vocabulary=vocab,embedding_weight=wide(embedding,216),
        quantization=dict(batches=b,rows=m,columns=k,padded_columns=pk,layout=layout),views=views)


def hybrid_logit_shape(parameters, operands):
    """The native flat cast spans rows*vocab; readback word0 selects row0."""
    if len(parameters) != 48:
        raise ValueError('Original cast parameter extent differs')
    columns, stride = struct.unpack_from('<II', parameters, 8)
    output_stride = struct.unpack_from('<I', parameters, 24)[0]
    vocabulary = operands['vocabulary']
    quant = operands['quantization']
    rows = quant['batches']*quant['rows']
    if not vocabulary or not rows or columns != rows*vocabulary or stride != columns or output_stride != columns:
        raise ValueError('Original flat cast and actual head shape differ')
    return dict(vocabulary=vocabulary,logit_rows=rows,logit_observed_row=0,cast_elements=columns)


def work_values(batch):
    """Actual typed Work slice, independent of client connection order."""
    return [{name:int(batch['data_ptr'][i][name]) for name in ('request','position','count','token')}
            for i in range(int(batch['length']))]


def hybrid_stage_row(work, embedding_rows, head_rows=None):
    """Identify the existing last-logical-row copies, including padded sinks."""
    if not work:
        raise ValueError('Observed Program has no retained Work')
    prompt = head_rows is None or embedding_rows != head_rows
    if prompt:
        row = sum(w['count'] for w in work)-1
        selected = work[-1]
    else:
        row = embedding_rows-1
        selected = work[row] if row < len(work) else None
    result = dict(mode='prefill' if prompt else 'decode',stage_row=row,stage_work=selected,
        stage_position=None if selected is None else selected['position']+selected['count']-1,
        logits_row=0,logits_work=work[0])
    if selected is None:
        result['unavailable_reason'] = 'Stage copy is the original padded sink row, not a live Request'
    if head_rows is None:
        result.update(logits_row=None,logits_work=None)
    return result


def program_values(current, read):
    """Inspect this artifact's typed current Program and its original CE slot.

    Called at the original retire entry after Step drainage. No method, kernel
    call or data write is performed; unavailable fields are observation data.
    """
    result = {}
    try:
        encoding = current['encoding']
        result.update(encoding_reused=bool(current['reused']),
            program={field:int(encoding[field]) for field in ('root','kernels','roots','copies')})
    except Exception as error:
        return dict(program_observation_error=repr(error))
    try:
        slot = encoding['input']['Some']['__0']
        address = int(current['storage']['push_words']['data_ptr']) + int(slot['at'])*4
        words = struct.unpack('<23I', read(address, 23*4))
        result['metadata_publication'] = dict(
            command_cpu=address,engine_class=words[1],
            source=words[3]<<32 | words[4],destination=words[5]<<32 | words[6],
            bytes=words[8],release=words[12]<<32 | words[13],value=words[14])
    except Exception as error:
        result['metadata_observation_error'] = repr(error)
    return result


def translate(va, mapping, read_word):
    """Decode the stopped owner's actual Mapping/root, including its 4K tail.

    `read_word(tier, physical)` only reads existing table words. It creates no
    mappings, translations, allocation, fence or permission to run a device.
    """
    offset = va-mapping['va']
    if not 0 <= offset < mapping['bytes']:
        raise ValueError('Observation outside its retained Mapping')
    large = mapping['granule']==2<<20 and offset < mapping['bytes']//(2<<20)*(2<<20)
    tier, table = mapping['root_tier'], mapping['root_address']
    for depth, shift in enumerate((56,47,38,29,21)):
        index = va>>shift & (1 if depth==0 else 255 if depth==4 else 511)
        slot = table+index*(16 if depth==4 else 8)
        entry = read_word(tier,slot)
        if depth==4 and large:
            if read_word(tier,slot+8) != 0:
                raise ValueError('Expected large leaf has a live small directory')
            leaf = 2<<20
            break
        if entry & 1:
            raise ValueError('Unexpected leaf in observation page walk')
        if depth==4:
            if entry:
                raise ValueError('Unexpected 64K directory in this Mapping')
            entry = read_word(tier,slot+8)
        aperture = entry>>1 & 3
        if aperture==0:
            raise ValueError('Missing page-table child')
        tier, table = (1 if aperture==1 else 0), entry & ADDRESS
    else:
        entry = read_word(tier,table+((va>>12)&511)*8)
        leaf = 4096
    if not entry & 1:
        raise ValueError('Missing page-table leaf')
    aperture = entry>>1 & 3
    if aperture not in (0,2,3):
        raise ValueError('Unknown leaf aperture')
    return (1 if aperture==0 else 0), (entry & ADDRESS)+(va & (leaf-1)), leaf
