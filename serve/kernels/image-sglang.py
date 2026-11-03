"""SGLang input/KV layout adapter. GPU programs and submissions stay opaque."""
import importlib.util
import json
from pathlib import Path
import struct


def contract(run, image, state, mappings):
    paths=sorted(run.glob('slots-*-prompt-a-*.json'))
    if not paths:return ['#define STATE_HAS_REQUEST 0']
    slots=json.loads(paths[0].read_text())
    if not any(k.endswith('.buffers.input_ids') for k in slots):return ['#define STATE_HAS_REQUEST 0']
    spec=importlib.util.spec_from_file_location('state_reader',Path(__file__).with_name('image-state.py'))
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)

    def tensor(suffix):
        values=[v for k,v in slots.items() if k.endswith(suffix) and v['device']!='cpu']
        assert values and len({v['va'] for v in values})==1, ('Ambiguous SGLang input',suffix)
        return max(values,key=lambda v:v['bytes'])

    def value(tensor, fmt):
        return struct.unpack(fmt,reader.gpu_bytes(image,state,tensor['va'],struct.calcsize(fmt)))[0]

    names=('.buffers.input_ids','.buffers.positions','.buffers.seq_lens','.buffers.out_cache_loc',
           '.attn_backend.kv_indptr','.attn_backend.cuda_graph_kv_indices',
           '.req_to_token_pool.req_to_token','.token_to_kv_pool_allocator.free_pages')
    tensors=[tensor(n) for n in names]
    assert all(v['shape']==[1] and v['dtype']=='torch.int64' for v in tensors[:4]), 'The first request adapter supports B1'
    initial=value(tensors[0],'<q');position=value(tensors[1],'<q');seq=value(tensors[2],'<q');cache=value(tensors[3],'<q')
    request=value(tensor('.buffers.req_pool_indices'),'<q')
    table=tensors[6];free=tensors[7]
    assert table['dtype']=='torch.int32' and table['stride'][1]==1
    assert free['dtype']=='torch.int64' and value(free,'<q')==cache+1, 'Need an adapter for this paged KV layout'
    assert tensors[4]['dtype']=='torch.int32' and tensors[5]['dtype']=='torch.int64'
    reference=json.loads((run/'reference.json').read_text())[0]
    assert initial==reference['output_ids'][0] and position==len(reference['input_ids']) and seq==position+1
    outputs=reference['output_ids']
    assert position+len(outputs)<=tensors[5]['shape'][0] and len(outputs)<=free['shape'][0]
    assert 0<=request<table['shape'][0] and position+len(outputs)<table['shape'][1]
    splits=value(tensor('.attn_backend.cuda_graph_num_kv_splits'),'<i')
    logits=tensor('.attn_backend.cuda_graph_attn_logits')
    # Upstream get_num_kv_splits_triton remains saturated for this B1 interval:
    # its core-count cap is monotone and ceil(L/ceil(L/S)) == S for L>S*(S-1).
    assert splits==logits['shape'][2] and seq>splits*(splits-1), 'Need the captured adaptive-split metadata sequence'
    lines=['#define STATE_HAS_REQUEST 1',f'#define STATE_REQUEST_OUTPUTS {len(outputs)}U',
           f'#define STATE_INITIAL_TOKEN {initial}ULL',f'#define STATE_INITIAL_POSITION {position}ULL',
           f'#define STATE_INITIAL_CACHE {cache}ULL',f'#define STATE_REQUEST_ROW {request}ULL',
           f'#define STATE_REQUEST_STRIDE {table["stride"][0]}ULL','static const struct state_input state_inputs[]={']
    for v in tensors:
        m=next(m for m in mappings if m['va']<=v['va'] and v['va']+v['bytes']<=m['va']+m['bytes'])
        lines.append('{%d,%dULL},'%(m['allocation'],m['offset']+v['va']-m['va']))
    lines += ['};','static const NvU64 state_reference[]={'+','.join(str(t)+'ULL' for t in outputs)+'};']
    return lines