# SPDX-License-Identifier: MIT
"""Decode original SGLang GDN specialization and ABI evidence, without a GPU."""
import argparse
import json
from pathlib import Path
import struct
import functools
import subprocess

from kernels.capture.recording.inventory import elf_sections, parameter_layout

ENTRIES = (
    '_fused_qkvzba_causal_conv1d_update_contiguous_kernel',
    'fused_recurrent_gated_delta_rule_packed_decode_kernel',
    '_layer_norm_fwd_1pass_kernel',
)
# Native Buffer field order. Each comes from an actual Torch view, not raw
# launch-parameter pointer scanning. Last two outputs reuse dead QKV/B scratch.
VIEWS = (
    (0, 'mixed_qkvz'), (0, 'mixed_ba'), (0, 'conv_state'),
    (1, 'h0'), (1, 'ht'), (1, 'ssm_state_indices'),
    (0, 'conv_weight'), (1, 'A_log'), (1, 'dt_bias'), (2, 'W'),
    (0, 'mixed_qkv'), (0, 'z'), (0, 'b'), (0, 'a'),
    (1, 'o'), (2, 'Y'), (2, 'Rstd'),
)
WIDTHS = {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int32': 4}


def span(tensor):
    shape, stride = tensor['shape'], tensor['stride']
    width = WIDTHS[tensor['dtype']]
    if len(shape) != len(stride) or any(n <= 0 for n in shape) or any(n < 0 for n in stride):
        raise ValueError('Invalid original GDN tensor view')
    return width * (1 + sum((n-1)*s for n, s in zip(shape, stride)))


def packed(parameters):
    end = max(row['offset'] + row['size'] for row in parameters)
    result = bytearray(end)
    for row in parameters:
        data = bytes.fromhex(row['hex'])
        if len(data) != row['size']:
            raise ValueError('Incomplete original parameter bytes')
        result[row['offset']:row['offset']+len(data)] = data
    return bytes(result)


def decode(inventory):
    data = json.loads(Path(inventory).read_text())
    launches, logical = [], []
    for name in ENTRIES:
        launch = next(row for row in data['launches'] if row['name'] == name)
        # Join on the observed function, not a cache filename or source name.
        tensor = next(row for row in data['triton'] if row['name'] == name
                      and row['function'] == launch['function'] and row['pid'] == launch['pid'])
        if len(launch['module_paths']) != 1:
            raise ValueError('GDN original entry module identity is unresolved: '+name)
        module = Path(launch['module_paths'][0])
        layout = parameter_layout(elf_sections(module)[0], name)
        witness = [(row['index'], row['offset'], row['size']) for row in launch['parameters']]
        if layout != witness:
            raise ValueError('Original GDN parameter ABI differs from its ELF: '+name)
        launches.append(launch)
        logical.append(tensor)
    c, r, n = [row['arguments'] for row in logical]
    words = [r['H'], r['HV'], r['K'], r['V'], c['KERNEL_WIDTH'], c['NUM_STATE_SLOTS'],
             c['BLOCK_SIZE'], r['BV'], *[row['block'][0] for row in launches],
             launches[1]['dynamic_shared'], struct.unpack('<I', struct.pack('<f', r['scale']))[0],
             struct.unpack('<I', struct.pack('<f', n['eps']))[0]]
    rows = c['mixed_qkv']['shape'][0]
    if (r['mixed_qkv']['pointer'] != c['mixed_qkv']['pointer']
            or n['X']['pointer'] != r['o']['pointer']
            or n['Z']['pointer'] != c['z']['pointer']):
        raise ValueError('Observed GDN stages do not have matching producer/consumer views')
    views = [logical[index]['arguments'][name] for index, name in VIEWS]
    raw = bytearray(struct.pack('<8s15I', b'MOSGDN01', *words, rows))
    for tensor in views:
        raw += struct.pack('<QQ', tensor['pointer'], span(tensor))
    for launch in launches:
        parameters = packed(launch['parameters'])
        raw += struct.pack('<8I', *launch['grid'], *launch['block'], launch['dynamic_shared'], len(parameters))
        raw += parameters
    report = dict(format='modelos-qwen35-gdn-source-v1', inventory=str(Path(inventory).resolve()),
                  specialization=words, rows=rows,
                  views=[dict(name=name, **view) for (_, name), view in zip(VIEWS, views)],
                  entries=[dict(name=row['name'], module=row['module_paths'][0], grid=row['grid'],
                                block=row['block'], shared=row['dynamic_shared'],
                                parameters=row['parameters']) for row in launches],
                  boundary='Original tensor views joined to witnessed entry function and ELF ABI; no GPU, transformed weight export or native inference')
    return bytes(raw), report


@functools.cache
def gemv_specialization(name):
    text=subprocess.check_output(['c++filt',name],text=True).strip()
    fields=text.split('sm120_fp8_gemv_kernel<',1)[1].split('>',1)[0].split(',')
    # The original declaration is N,K,rows_per_warp,K_unroll,num_warps,PDL.
    return tuple(int(value.strip().removesuffix('u')) for value in fields[:5])


def fp8_context(inventory,*,linear_variants=False):
    data=json.loads(Path(inventory).read_text())
    root=Path(data['run'])
    if linear_variants:
        source=json.loads((root/'linears/linears.json').read_text())
        if not source.get('complete'):raise ValueError('Original linear source manifest is incomplete')
        tensors=dict(tensors=[t for case in source['cases'] for t in case['tensors']])
    else:
        tensors=json.loads(next((root/'tensors').glob('*.json')).read_text())
    events=[json.loads(line) for path in root.glob('graphs-*.jsonl') for line in path.open()]
    return data,tensors,events


def source_graphs(events,*,linear_variants=False):
    prefix='linear-' if linear_variants else 'production-'
    replayed={(r['pid'],r['executable']) for r in events if r['event']=='graph_replay' and r['phase'].startswith(prefix)}
    graphs=[r for r in events if r['event']=='graph_nodes' and (r['pid'],r['executable']) in replayed
            and (not linear_variants or r['phase'].startswith('linear-'))]
    if not graphs:raise ValueError('No original replayed source graph')
    return graphs if linear_variants else graphs[:1]


def decode_fp8(inventory,projection=0,*,context=None):
    data,tensors,events=context or fp8_context(inventory)
    replayed={(r['pid'],r['executable']) for r in events if r['event']=='graph_replay' and r['phase'].startswith('production-')}
    graph=next(r for r in events if r['event']=='graph_nodes' and (r['pid'],r['executable']) in replayed)
    indices=[i for i,n in enumerate(graph['nodes']) if 'sm120_fp8_gemv_kernel' in n.get('name','')]
    index=indices[projection]
    gemv=graph['nodes'][index];quant=graph['nodes'][index-1]
    if quant.get('name')!='_static_quant_fp8':raise ValueError('Original GEMV has no adjacent static quant producer')
    q,g=packed(quant['parameters']),packed(gemv['parameters'])
    qp=struct.unpack_from('<3Q',q);gp=struct.unpack_from('<4Q',g)
    # Source entry order is output, input, weight, alpha.
    if qp[1]!=gp[1]:raise ValueError('Original quant/GEMV producer-consumer views differ')
    stride,columns,minimum,maximum=struct.unpack_from('<4I',q,24)
    weight=next(t for t in tensors['tensors'] if t['address']==gp[2] and t['dtype']=='torch.float8_e4m3fn' and len(t['shape'])==2)
    n,inner,rows_per_warp,unroll,warps=gemv_specialization(gemv['name'])
    if inner!=columns or n*inner!=__import__('math').prod(weight['shape']):raise ValueError('Original GEMV specialization differs from its producer/weight view')
    triton=next(t for t in data['triton'] if t['name']==quant['name'] and t['function']==quant['function'] and t['pid']==graph['pid'])
    words=[quant['grid'][0],columns,stride,triton['arguments']['BLOCK'],quant['block'][0],minimum,maximum,
           inner,n,rows_per_warp*warps,gemv['block'][0],gemv['dynamic_shared']]
    elements=(words[0]-1)*stride+columns
    views=[(qp[0],elements*2),(qp[1],elements),(qp[2],4),(gp[2],weight['bytes']),(gp[3],4),(gp[0],n*2)]
    raw=bytearray(struct.pack('<8s12I',b'MOSFP801',*words))
    for address,size in views:raw+=struct.pack('<QQ',address,size)
    entries=[]
    for node in [quant,gemv]:
        source=next(r for r in data['launches'] if r.get('function')==node['function'] and r['pid']==graph['pid'] and r['name']==node['name'] and r['parameters'])
        module=Path(source['module_paths'][0])
        layout=parameter_layout(elf_sections(module)[0],node['name'])
        if layout!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original FP8 node differs from ELF parameter table')
        parameters=packed(node['parameters'])
        raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(parameters))+parameters
        entries.append(dict(name=node['name'],module=str(module),grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],parameters=node['parameters']))
    report=dict(format='modelos-qwen35-fp8-source-v1',inventory=str(Path(inventory).resolve()),rows=words[0],specialization=words,
                views=[dict(address=a,bytes=n) for a,n in views],entries=entries,
                sources={role:[t['name'] for t in tensors['tensors'] if t['address']==pointer] for role,pointer in
                         [('input_scale',qp[2]),('weight',gp[2]),('alpha',gp[3])]},
                boundary='Original graph-instantiation parameters, used by a production B1 replay, joined to loaded tensor and original ELF metadata; no native inference')
    return bytes(raw),report


def decode_fp8_bank(inventory):
    context=fp8_context(inventory)
    data,tensors,events=context
    replayed={(r['pid'],r['executable']) for r in events if r['event']=='graph_replay' and r['phase'].startswith('production-')}
    graph=next(r for r in events if r['event']=='graph_nodes' and (r['pid'],r['executable']) in replayed)
    count=sum('sm120_fp8_gemv_kernel' in n.get('name','') for n in graph['nodes'])
    raw=bytearray(struct.pack('<8sI',b'MOSFP8B1',count));cases=[]
    for index in range(count):
        packet,report=decode_fp8(inventory,index,context=context)
        raw+=struct.pack('<I',len(packet))+packet
        cases.append(report)
    return bytes(raw),dict(format='modelos-qwen35-fp8-bindings-v1',inventory=str(Path(inventory).resolve()),
                           rows=1,cases=cases,entries=[entry for case in cases for entry in case['entries']],
                           boundary='Every original single-row FP8 projection of the production-replayed decode template; source tensor/scale/alpha bindings and parameter banks, no native inference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=['gdn','fp8','fp8-bank'], default='gdn')
    args = parser.parse_args()
    raw, report = {'gdn':decode,'fp8':decode_fp8,'fp8-bank':decode_fp8_bank}[args.kind](args.inventory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(bytes=len(raw), rows=report['rows'], entries=len(report['entries']), boundary=report['boundary'])))


if __name__ == '__main__':
    main()
