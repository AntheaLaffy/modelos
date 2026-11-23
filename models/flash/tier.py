"""Original Expert geometry and placement profile from this Image's initialization."""
import json
import struct
import argparse
import importlib.util
from pathlib import Path
from kernels.capture.image.catalog import key
from kernels.capture.offload.initial_sources import Initial
from tools.paths import paths

HEADER=struct.Struct('<8sIIQ6I16s')
FORMAT=struct.Struct('<4I8Q2I')
INITIAL=struct.Struct('<IIIi8Q4I')


def profile_ranks(arguments, experts):
    """Original Strata ranking: one-based preferred, zero when unprofiled."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--expert-profile')
    args, _ = parser.parse_known_args(arguments)
    if args.expert_profile is None:
        return {}
    # Use the upstream profile reader, including its declared model format.
    source = paths['offload_source']
    spec = importlib.util.spec_from_file_location('strata_profile', source/'tools/make_profile.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    ranked = reader.read_profile(source/args.expert_profile, experts)
    return {pair: rank for rank, pair in enumerate(ranked, 1)}


def encode(manifest,geometry,objects, *, arguments=(), native=False):
    if native:
        return native_catalogue(geometry,objects,arguments=arguments)
    state=json.loads(Path(manifest['source_state']).read_text())
    initial=Initial(state)
    if (initial.cp['label'],initial.cp['seq'])!=(manifest['initial'],manifest['initial_seq']):
        raise ValueError('Expert profile differs from the selected initialization')
    layers,experts=geometry['layers'],geometry['experts']
    ranks=profile_ranks(arguments,experts)
    # A load-complete checkpoint can precede every residency observation (a capture whose prompt is read
    # batched has no one-token Verify::run at position 0): the layer's earliest map is then the placement
    # the load produced, as in Initial.
    latest={}
    for row in state['tier_maps']:
        latest.setdefault(row['layer'],row)
        if row['seq']<=initial.cp['seq']:latest[row['layer']]=row
    if set(latest)!=set(range(layers)):
        raise ValueError('Expert profile does not cover the selected model layers')
    formats=bytearray();pcie=bytearray();entries=bytearray();keys=bytearray()
    for layer in range(layers):
        row=latest[layer];s=row['shape']
        if len(s)!=20 or len(row['experts'])!=experts or (s[0],s[1])!=(geometry['n'],geometry['ff']):
            raise ValueError('Expert source shape differs from the selected model weights')
        for name,kind,shape in [('gate',s[2],[s[0],s[1],experts]),
                                ('up',s[2],[s[0],s[1],experts]),
                                ('down',s[3],[s[1],s[0],experts])]:
            name='tensor/blk.'+str(layer)+'.ffn_'+name+'_exps.weight'
            obj=objects[name]
            if obj['dtype']!=kind or obj['shape']!=shape:
                raise ValueError('Expert catalogue shape differs from the captured CPU format')
            keys+=key(name,objects)
        formats+=FORMAT.pack(*s[:4],*s[6:16])
        pcie+=struct.pack('<I',s[19])
        for number,expert in enumerate(row['experts']):
            ram,gpu=expert['ram'],expert['gpu'];blob=s[11]
            flags=int(bool(ram))|int(bool(gpu))*2
            ra=ga=ro=go=ram_va=0
            if ram:
                binding=initial.binding(ram,blob,True)
                if binding is None:raise ValueError('Expert RAM source is outside the captured mapping')
                ra,ro=binding
                views={a['va']+ro-a['offset'] for a in initial.aliases.get(ra,[])
                       if a['offset']<=ro and ro+blob<=a['offset']+a['bytes']}
                if len(views)!=1:raise ValueError('Expert RAM source lacks one captured GPU view')
                ram_va=views.pop()
            if gpu:
                binding=initial.binding(gpu,blob,False)
                if binding is None:raise ValueError('Expert GPU source is outside the captured mapping')
                ga,go=binding
            if not flags or bool(gpu)!=(expert['slot']>=0):
                raise ValueError('Expert profile lacks a typed initial backing')
            entries+=INITIAL.pack(flags,ra,ga,expert['slot'],ro,go,gpu,ram_va,0,blob,0,0,0,0,
                                  ranks.get((layer,number),0),0)
    formats_at=HEADER.size;pcie_at=formats_at+len(formats)
    initial_at=(pcie_at+len(pcie)+7)&~7;keys_at=initial_at+len(entries)
    total=keys_at+len(keys)
    result=HEADER.pack(b'MOSEXPR1',1,HEADER.size,total,layers,experts,formats_at,pcie_at,initial_at,keys_at,
                       key('tensor/per_layer_token_embd.weight',objects))
    result+=formats+pcie+bytes(initial_at-pcie_at-len(pcie))+entries+keys
    return result


def native_catalogue(geometry,objects, *, arguments=()):
    """Original GGUF expert formats, initially disk-backed and unfilled.

    No capture, RAM/VRAM pointer, cache residency or completed transfer is
    represented. The normal source catalogue and activation own every fill.
    """
    from kernels.capture.expert_format import formats as original_formats
    from kernels.capture.image.catalog import tensor_bytes
    layers,experts=geometry['layers'],geometry['experts']
    n,ff=geometry['n'],geometry['ff']
    declarations=[];keys=bytearray()
    for layer in range(layers):
        roles=[]
        for name,shape in [('gate',[n,ff,experts]),('up',[n,ff,experts]),('down',[ff,n,experts])]:
            name=f'tensor/blk.{layer}.ffn_{name}_exps.weight'
            obj=objects[name]
            if obj['shape']!=shape or obj['bytes']!=tensor_bytes(obj['dtype'],shape):
                raise ValueError('Expert source differs from its declared tensor geometry')
            roles.append(obj['dtype']);keys+=key(name,objects)
        if roles[0]!=roles[1]:
            raise ValueError('Original Expert format requires one gate/up type')
        declarations.append((roles[0],roles[2],n,ff))
    unique=list(dict.fromkeys(declarations))
    layouts=dict(zip(unique,original_formats(unique),strict=True))
    ranks=profile_ranks(arguments,experts)
    formats=bytearray();entries=bytearray()
    for layer,shape in enumerate(declarations):
        layout=layouts[shape]
        formats+=FORMAT.pack(*layout)
        for expert in range(experts):
            entries+=INITIAL.pack(0,0,0,-1,0,0,0,0,0,layout[9],0,0,0,0,
                                  ranks.get((layer,expert),0),0)
    pcie=bytes(layers*4) # Policy supplies the split; no captured calibration.
    formats_at=HEADER.size;pcie_at=formats_at+len(formats)
    initial_at=(pcie_at+len(pcie)+7)&~7;keys_at=initial_at+len(entries)
    total=keys_at+len(keys)
    return (HEADER.pack(b'MOSEXPR1',2,HEADER.size,total,layers,experts,formats_at,pcie_at,initial_at,keys_at,
                        key('tensor/per_layer_token_embd.weight',objects))+
            formats+pcie+bytes(initial_at-pcie_at-len(pcie))+entries+keys)
