"""Pack an architecture's named BF16 objects from a checkpoint, without a CUDA graph.

Offsets describe immutable input bytes only. The serving owner chooses every
RAM/VRAM/VA placement and KV extent at runtime. No GPU address is in this pack.
"""

import json
from contextlib import ExitStack
import math
from pathlib import Path
import struct
import subprocess


def producer_commit():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate checkpoint/config field: " + name)
        result[name] = value
    return result


def read_json(data):
    def invalid(value):
        raise ValueError("Non-finite JSON number: " + value)

    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid)


def groups(config):
    hidden=config['hidden_size'];intermediate=config['intermediate_size']
    head=config['head_dim'];query=config['num_attention_heads']*head
    kv=config['num_key_value_heads']*head;vocab=config['vocab_size']
    result={}
    def add(target,sources):result[target]=sources
    add('model.embed_tokens.weight',[('model.embed_tokens.weight',[vocab,hidden])])
    for layer in range(config['num_hidden_layers']):
        base=f'model.layers.{layer}.'
        for name,shape in [('input_layernorm.weight',[hidden]),('post_attention_layernorm.weight',[hidden]),
            ('self_attn.q_norm.weight',[head]),('self_attn.k_norm.weight',[head]),
            ('self_attn.o_proj.weight',[hidden,query]),('mlp.down_proj.weight',[hidden,intermediate])]:
            add(base+name,[(base+name,shape)])
        add(base+'self_attn.qkv_proj.weight',[(base+f'self_attn.{kind}_proj.weight',[width,hidden])
            for kind,width in [('q',query),('k',kv),('v',kv)]])
        add(base+'mlp.gate_up_proj.weight',[(base+f'mlp.{kind}_proj.weight',[intermediate,hidden]) for kind in ['gate','up']])
    add('model.norm.weight',[('model.norm.weight',[hidden])])
    if not config['tie_word_embeddings']:
        add('lm_head.weight',[('lm_head.weight',[vocab,hidden])])
    return result


def layout(config, tensors, data_bytes):
    """Validate all storage extents and return named input-object declarations."""
    wanted = groups(config)
    if not isinstance(tensors, dict):
        raise ValueError("Checkpoint tensors must be named objects")
    source_names = {name for sources in wanted.values() for name, _ in sources}
    if set(tensors) - source_names - {"lm_head.weight"} or source_names - set(tensors):
        raise ValueError("Missing or unknown checkpoint tensors")
    extents = []
    for name, tensor in tensors.items():
        if not isinstance(tensor, dict):
            raise ValueError("Invalid checkpoint tensor descriptor")
        if tensor.get("dtype") != "BF16":
            raise ValueError("Non-BF16 tensor: " + name)
        shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int for n in offsets)
        ):
            raise ValueError("Invalid checkpoint tensor declaration")
        lo, hi = offsets
        if lo < 0 or hi > data_bytes or hi - lo != 2 * math.prod(shape) or lo & 1:
            raise ValueError("Checkpoint tensor exceeds its storage: " + name)
        extents.append((lo, hi))
    end = 0
    for lo, hi in sorted(extents):
        if lo != end:
            raise ValueError("Overlapping or missing checkpoint tensor extents")
        end = hi
    if end != data_bytes:
        raise ValueError("Unaccounted checkpoint storage")
    if "lm_head.weight" in tensors and tensors["lm_head.weight"]["shape"] != [
        config['vocab_size'],config['hidden_size'],
    ]:
        raise ValueError("Incorrect tied head shape")
    result, cursor = {}, 0
    for target, sources in wanted.items():
        shape = list(sources[0][1])
        shape[0] = sum(s[0] for _, s in sources)
        chunks = []
        for name, expected in sources:
            tensor = tensors[name]
            if tensor["shape"] != expected:
                raise ValueError("Wrong source tensor shape: " + name)
            lo, hi = tensor["data_offsets"]
            chunks.append(dict(name=name, offset=lo, bytes=hi - lo))
        cursor = (cursor + 4095) & ~4095
        size = sum(chunk["bytes"] for chunk in chunks)
        result[target] = dict(
            offset=cursor, bytes=size, shape=shape, dtype="BF16", sources=chunks
        )
        cursor += size
    if config['tie_word_embeddings']:
        result["lm_head.weight"] = dict(alias_of="model.embed_tokens.weight",
            shape=[config['vocab_size'],config['hidden_size']],dtype="BF16")
    return result, cursor


def copy_ranges(source, destination, base, chunks):
    """Stream exact source bytes in semantic concatenation order."""
    for chunk in chunks:
        source.seek(base + chunk["offset"])
        remaining = chunk["bytes"]
        while remaining:
            data = source.read(min(1 << 20, remaining))
            if not data:
                raise ValueError("Checkpoint changed/truncated while packing")
            destination.write(data)
            remaining -= len(data)


def prepare(checkpoint, configuration, output):
    """Stream a single checkpoint or indexed shards into named model objects."""
    checkpoint,configuration,output=map(Path,(checkpoint,configuration,output))
    config=read_json(configuration.read_bytes())
    if checkpoint.suffix=='.json':
        index=read_json(checkpoint.read_bytes())
        names=sorted(set(index['weight_map'].values()))
        for name in names:
            if Path(name).name!=name:raise ValueError('Checkpoint shard must be a local file name')
        paths=[checkpoint.parent/name for name in names]
    else:paths=[checkpoint]
    with ExitStack() as stack:
        tensors={};sources={};virtual=0;files=[]
        for path in paths:
            stream=stack.enter_context(path.open('rb'));raw=stream.read(8)
            if len(raw)!=8:raise ValueError('Truncated safetensors header: '+str(path))
            header_bytes=struct.unpack('<Q',raw)[0];total=path.stat().st_size
            if not 0<header_bytes<=total-8:raise ValueError('Invalid safetensors header length')
            header=read_json(stream.read(header_bytes));header.pop('__metadata__',None)
            for name,row in header.items():
                if name in tensors:raise ValueError('Duplicate checkpoint tensor: '+name)
                lo,hi=row['data_offsets']
                if lo<0 or hi<lo or hi>total-8-header_bytes:raise ValueError('Tensor exceeds its checkpoint shard: '+name)
                tensors[name]=dict(row,data_offsets=[virtual+lo,virtual+hi])
                sources[name]=(stream,8+header_bytes,virtual,path.name)
            files.append(dict(path=str(path.resolve()),bytes=total))
            virtual+=total-8-header_bytes
        objects,size=layout(config,tensors,virtual)
        output.mkdir(parents=True,exist_ok=False);partial=output/'weights.bin.next'
        try:
            with partial.open('xb') as payload:
                for obj in objects.values():
                    if 'alias_of' in obj:continue
                    payload.write(bytes(obj['offset']-payload.tell()))
                    for chunk in obj['sources']:
                        stream,base,origin,name=sources[chunk['name']]
                        local=dict(chunk,offset=chunk['offset']-origin)
                        copy_ranges(stream,payload,base,[local])
                        chunk['file']=name;chunk['file_offset']=local['offset']
                if payload.tell()!=size:raise ValueError('Native weight pack extent mismatch')
            manifest=dict(format='modelos-native-weights-v1',producer_commit=producer_commit(),configuration=config,
                checkpoint=dict(path=str(checkpoint.resolve()),bytes=checkpoint.stat().st_size,files=files),
                payload=dict(file='weights.bin',bytes=size),objects=objects,
                boundary='Named immutable BF16 input objects streamed from checkpoint shards; no GPU VA, KV allocation, kernel export or serving qualification')
            partial.replace(output/'weights.bin')
            (output/'weights.json.next').write_text(json.dumps(manifest,indent=2)+'\n')
            (output/'weights.json.next').replace(output/'weights.json');return manifest
        except BaseException:
            partial.unlink(missing_ok=True);(output/'weights.bin').unlink(missing_ok=True)
            (output/'weights.json.next').unlink(missing_ok=True);raise
