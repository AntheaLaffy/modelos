"""SGLang input/KV layout adapter. GPU programs and submissions stay opaque."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths

import importlib.util
import json
from pathlib import Path
import struct
import re
import os
import subprocess


def batch_order(run,phase,reference,initial=None,sampled=None):
    inputs=reference['input_ids']
    if not inputs or not isinstance(inputs[0],list):return [0]
    size=len(inputs);groups={}
    slots=json.loads(sorted(run.glob('slots-*-'+phase+'-*.json'))[0].read_text())
    for name,value in slots.items():
        match=re.match(r'(.*\.reqs)\.(\d+)\.origin_input_ids$',name)
        if match:groups.setdefault(match[1],{})[int(match[2])]=value['values']
    preferred=sorted(groups,key=lambda p:(not p.startswith('forward_batch_generation.batch.'),not p.startswith('run_batch.batch.'),p))
    for name in preferred:
        rows=groups[name]
        if set(rows)!=set(range(size)):continue
        unused=list(range(size));order=[]
        for i in range(size):
            matches=[j for j in unused if inputs[j]==rows[i]]
            if not matches:break
            j=matches[0];order.append(j);unused.remove(j)
        if len(order)==size:return order
    if initial is not None and sampled is not None:
        unused=list(range(size));order=[]
        for a,b in zip(initial,sampled):
            matches=[j for j in unused if reference['output_ids'][j][:2]==[a,b]]
            # This is a prefix multiset, not an asserted request identity.
            # Native validation resolves complete streams without feeding reference tokens.
            assert matches, 'Captured input/output prefixes do not match the reference multiset'
            j=matches[0];order.append(j);unused.remove(j)
        if len(order)==size:return order
    raise ValueError('No mechanically named batch request ordering')


def recorded_contract(run,image,state,mappings,payload,path):
    records=json.loads(path.read_text());frames=records['frames']
    reference=json.loads((run/'reference.json').read_text())[0]
    rows=reference['output_ids']
    inputs=reference['input_ids']
    if not isinstance(rows[0],list):rows=[rows];inputs=[inputs]
    batch=len(rows);outputs=len(rows[0])
    input_bytes=records['input_ids_bytes']//batch
    assert len(frames)==outputs-1 and records['input_ids_bytes']==input_bytes*batch and input_bytes in (4,8)
    # Recorded IDs establish the source contract, but are never copied into
    # the native input stream: native feedback supplies every generated ID.
    observed=sorted(tuple(frame['input_ids'][b] for frame in frames) for b in range(batch))
    assert observed==sorted(tuple(row[:-1]) for row in rows), 'Source input stream differs from its HTTP output'
    def binding(va,size):
        m=next(m for m in mappings if m['va']<=va and va+size<=m['va']+m['bytes'])
        return m['allocation'],m['offset']+va-m['va']
    spec=importlib.util.spec_from_file_location('recorded_reader',Path(__file__).with_name('image-state.py'))
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    initial=list(struct.unpack('<'+('i' if input_bytes==4 else 'q')*batch,reader.gpu_bytes(image,state,records['input_ids_va'],input_bytes*batch)))
    assert initial==frames[0]['input_ids']
    lines=['#define STATE_HAS_REQUEST 1','#define STATE_INPUT_RECORDS 1',f'#define STATE_REQUEST_BATCH {batch}U',f'#define STATE_INPUT_TOKEN_BYTES {input_bytes}U',
           f'#define STATE_REQUEST_OUTPUTS {outputs}U',f'#define STATE_INITIAL_POSITION {len(inputs[0])}ULL',
           'static const struct state_input state_inputs[]={{%d,%dULL}};'%binding(records['input_ids_va'],input_bytes*batch)]
    chunks=[];steps=[]
    with Path(payload).open('ab') as output,Path(records['data']).open('rb') as source:
        for frame in frames:
            first=len(chunks)
            for update in frame['updates']:
                va,size=update['va'],update['bytes']
                assert va+size<=records['input_ids_va'] or va>=records['input_ids_va']+input_bytes*batch, 'Recorded metadata overlaps native token feedback'
                a,o=binding(va,size);source.seek(update['source']);data=source.read(size);assert len(data)==size
                chunks.append((a,o,output.tell(),size));output.write(data)
            steps.append((first,len(chunks)-first))
    lines+=['static const struct state_chunk state_input_chunks[]={']
    lines+=['{%d,%dULL,%dULL,%dULL},'%c for c in chunks]
    lines+=['};','static const unsigned state_input_steps[][2]={']
    lines+=['{%d,%d},'%step for step in steps]
    lines+=['};']
    for name,data in [('state_initial_tokens',initial),('state_reference',[rows[b][t] for t in range(outputs) for b in range(batch)])]:
        lines.append('static const NvU64 %s[]={%s};'%(name,','.join(str(v)+'ULL' for v in data)))
    return lines


def contract(run, image, state, mappings, payload=None):
    if image.get('sampled_output_gate',[{}])[0].get('reference_index')==0:
        return ['#define STATE_HAS_REQUEST 0']
    record_paths=list(run.glob('input-slots-*-'+state['label'].rsplit('-',1)[0]+'.json'))
    if record_paths:
        assert len(record_paths)==1 and payload is not None
        return recorded_contract(run,image,state,mappings,payload,record_paths[0])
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

    def values(tensor, code, count=None, offset=0):
        count=tensor['bytes']//struct.calcsize(code) if count is None else count
        data=reader.gpu_bytes(image,state,tensor['va']+offset,count*struct.calcsize(code))
        return list(struct.unpack('<'+code*count,data))

    def scalar(name):
        items=[v['values'] for k,v in slots.items() if k.endswith('.attn_backend.'+name)]
        assert items and all(v==items[0] for v in items), ('Missing backend metadata',name)
        return items[0]

    engine_entry='capture.entry_method' in slots
    prefix='.forward_batch.' if engine_entry else '.buffers.'
    names=(prefix+'input_ids',prefix+'positions',prefix+'seq_lens',prefix+'out_cache_loc',
           '.attn_backend.kv_indptr','.attn_backend.cuda_graph_kv_indices',
           '.req_to_token_pool.req_to_token','.token_to_kv_pool_allocator.free_pages',
           '.attn_backend.cuda_graph_num_kv_splits')
    tensors=[tensor(n) for n in names];batch=tensors[0]['shape'][0]
    assert all(v['shape']==[batch] and v['dtype']=='torch.int64' for v in tensors[:4]), 'Need decode input slots'
    initial=values(tensors[0],'q');positions=values(tensors[1],'q');sequences=values(tensors[2],'q');caches=values(tensors[3],'q')
    assert len(set(positions))==1 and all(s==positions[0]+1 for s in sequences), 'Need an uneven-length input adapter'
    position=positions[0];seq=sequences[0];requests=values(tensor(prefix+'req_pool_indices'),'q')
    table=tensors[6];free=tensors[7]
    assert table['dtype']=='torch.int32' and table['stride'][1]==1 and free['dtype']=='torch.int64'
    assert tensors[4]['dtype']=='torch.int32' and tensors[5]['dtype']=='torch.int64'
    reference=json.loads((run/'reference.json').read_text())[0]
    if not isinstance(reference['output_ids'][0],list):
        order=[0];rows=[reference['output_ids']];inputs=[reference['input_ids']]
    else:
        order=next(g['order'] for g in image['sampled_output_gate'] if g['phase']=='prompt-a');rows=[reference['output_ids'][i] for i in order];inputs=[reference['input_ids'][i] for i in order]
    outputs=len(rows[0]);assert len(rows)==batch and all(len(r)==outputs for r in rows)
    assert initial==[r[0] for r in rows] and all(position==len(p) for p in inputs)
    assert batch*(position+outputs)<=tensors[5]['shape'][0] and batch*outputs<=free['shape'][0]
    assert all(0<=r<table['shape'][0] for r in requests) and position+outputs<table['shape'][1]
    current_splits=values(tensors[8],'i');max_splits=tensor('.attn_backend.cuda_graph_attn_logits')['shape'][2]
    if engine_entry:
        split_rows=[[0]*batch]*(outputs-1)
    elif batch==1 and current_splits==[max_splits] and seq>max_splits*(max_splits-1):
        split_rows=[current_splits]*(outputs-1)
        if not any(k.endswith('.attn_backend.page_size') for k in slots):
            assert values(free,'q',1)[0]==caches[0]+1, 'Need a paged KV layout adapter'
    else:
        assert scalar('page_size')==1 and not scalar('enable_deterministic'), 'Need the engine metadata adapter for this mode'
        if scalar('static_kv_splits'):
            split_rows=[current_splits]*(outputs-1)
        else:
            # Execute the installed production metadata kernel in Triton's CPU
            # interpreter; no replacement arithmetic or GPU kernel is authored.
            python=json.loads((run/'engine.json').read_text())['python'] if (run/'engine.json').exists() else str(paths['venvs']/'perf-sglang/bin/python')
            arguments=dict(batch=batch,seq=seq,steps=outputs-1,heads=scalar('num_head'),kv_heads=scalar('num_kv_head'),
                           splits=scalar('max_kv_splits'),cores=scalar('device_core_count'))
            script="""import importlib.util,importlib.metadata,json,sys,torch
p=json.load(sys.stdin)
f=importlib.metadata.distribution('sglang').locate_file('sglang/kernels/ops/attention/metadata.py')
s=importlib.util.spec_from_file_location('production_metadata',f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=[]
for step in range(p['steps']):
 out=torch.empty((p['batch'],),dtype=torch.int32);seq=torch.full((p['batch'],),p['seq']+step,dtype=torch.int64)
 m.get_num_kv_splits_triton[(1,)](out,seq,p['batch'],1,p['heads'],p['kv_heads'],p['splits'],p['cores'],MAX_NUM_SEQ=max(256,1<<(p['batch']-1).bit_length()))
 r.append(out.tolist())
print(json.dumps(r))
"""
            result=subprocess.run([python,'-c',script],input=json.dumps(arguments),text=True,capture_output=True,
                                  env=dict(os.environ,TRITON_INTERPRET='1'),check=True)
            split_rows=json.loads(result.stdout)
    assert engine_entry or split_rows[0]==current_splits, ('Production metadata does not match the captured slot',split_rows[0],current_splits)
    if engine_entry:
        prefix=[]
        for row in requests:prefix.extend(values(table,'i',seq,4*row*table['stride'][0]))
    else:
        indptr=values(tensors[4],'i',batch+1);assert indptr==[i*seq for i in range(batch+1)]
        prefix=values(tensors[5],'q',batch*seq)
    for b,row in enumerate(requests):
        source=values(table,'i',seq,4*row*table['stride'][0])
        assert prefix[b*seq:(b+1)*seq]==source and source[-1]==caches[b], 'Need a different KV translator'
    free_slots=values(free,'q',batch*(outputs-1))
    lines=['#define STATE_HAS_REQUEST 1',f'#define STATE_METADATA_IN_IMAGE {int(engine_entry)}',f'#define STATE_REQUEST_BATCH {batch}U',f'#define STATE_REQUEST_OUTPUTS {outputs}U',
           f'#define STATE_INITIAL_POSITION {position}ULL',f'#define STATE_REQUEST_STRIDE {table["stride"][0]}ULL',
           'static const struct state_input state_inputs[]={']
    for v in tensors:
        m=next(m for m in mappings if m['va']<=v['va'] and v['va']+v['bytes']<=m['va']+m['bytes'])
        lines.append('{%d,%dULL},'%(m['allocation'],m['offset']+v['va']-m['va']))
    lines+=['};']
    for name,data,ctype in [('state_initial_tokens',initial,'NvU64'),('state_initial_caches',caches,'NvU64'),
                            ('state_request_rows',requests,'NvU64'),('state_free_slots',free_slots,'NvU64'),
                            ('state_initial_kv',prefix,'NvU64'),('state_splits',sum(split_rows,[]),'NvU32'),
                            ('state_reference',[rows[b][step] for step in range(outputs) for b in range(batch)],'NvU64')]:
        lines.append('static const %s %s[]={%s};'%(ctype,name,','.join(str(v)+'ULL' for v in data)))
    return lines
