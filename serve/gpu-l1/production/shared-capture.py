#!/usr/bin/env python3
"""Storage/bucket adapter over the existing production composition. No GPU math.

All buckets share weights, metadata and per-Request KV arenas. Prefill attention
reads the new QKV view directly, so scatter KV stores never need resident rows.
"""
import argparse,ctypes as C,importlib.util,inspect,json,struct,sys,textwrap
from pathlib import Path
import torch

repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo/'serve/kernels'))
spec=importlib.util.spec_from_file_location('shared_production',repo/'serve/kernels/compose-batch.py')
batch=importlib.util.module_from_spec(spec);sys.modules[spec.name]=batch;spec.loader.exec_module(batch)
from split_plan import uniform
MAX=16;PROMPT=128;SEQUENCE=256;CAPACITY=MAX*(SEQUENCE+PROMPT)+1
LAYOUT={'ids':0,'position':128,'slot':256,'indptr':384,'lengths':456,'indices':520}
PL={'ids':0,'position':16384,'slot':32768,'qo':49152,'kv':49288}
META_BYTES=262912;PREFILL_BYTES=65536
transitions=[]

# Configure the existing strided production attention API and KV extent.
# This extends the production forward, so its text is rewritten here: the KV
# extent becomes this adapter's shared arena and the prefill KV slices move to
# the shared model's own widths, which also serve as the extent mutation point.
source=textwrap.dedent(inspect.getsource(batch.Qwen.forward))
source=source.replace('self.sequence * self.batch + 1','self.kv[0].shape[1]')
assert 'self.kv[0].shape[1]' in source
source=source.replace('self.kv[i][0][1:n + 1], self.kv[i][1][1:n + 1]',
    "a['qkv'][:, self.query:self.query + self.kv_width].view(n, KV_HEADS, HEAD_DIM),"
    " a['qkv'][:, self.query + self.kv_width:self.query + 2 * self.kv_width].view(n, KV_HEADS, HEAD_DIM)")
start=source.index('    if not extend:\n');end=source.index('    for i in range(self.layers):',start)
source=source[:start]+source[end:] # partition metadata comes from each Request
# Reuse the accepted M2048 CUTLASS arithmetic for small arrivals. Only its
# launch grid is cropped; inputs/outputs keep the full scratch allocation.
source=source.replace("        return call(label, lambda: torch.mm(x, weight.t(), out=out))", """        if extend and self.batch < MAX and label != 'lm_head':
            row=r.prefill_gemms[label]
            fields=struct.unpack('<7i',bytes.fromhex(row['parameters'][0]['hex'])[:28])
            # fields[0] is the captured M tile; the launch grid crops it.
            assert fields[5]==1 and row['grid'][2]==1
            tile_m=fields[0]//fields[3]
            grid=[((n+tile_m-1)//tile_m)*(1<<fields[6]),row['grid'][1],1]
            return call(label, lambda: r.packed(label,row,[],grid))
        return call(label, lambda: torch.mm(x, weight.t(), out=out))""")
ns=vars(batch).copy();ns['MAX']=MAX;exec(compile(source,'shared-production-forward','exec'),ns);batch.Qwen.forward=ns['forward']

class Phase:
    def __init__(self,r,path):self.runtime=r;self.path=path
    def write_text(self,value):
        if value.startswith('warmup'):value='construct%d/'%self.runtime.epoch+value
        return self.path.write_text(value)

class Runtime(batch.Runtime):
    def __init__(self,run):
        super().__init__(run)
        self.epoch=0;self.phase=Phase(self,self.phase)
        self.shared={}
        self.meta=super().tensor('metadata',torch.zeros(META_BYTES//8,device='cuda',dtype=torch.int64))
        self.pmeta=super().tensor('prefill.metadata',torch.zeros(PREFILL_BYTES//8,device='cuda',dtype=torch.int64))
        self.splits=super().tensor('shared.splits',torch.zeros(MAX,device='cuda',dtype=torch.int32))
        self.kv=[super(Runtime,self).tensor('shared.kv.%d'%i,torch.zeros(
            (2,CAPACITY,batch.KV_HEADS,batch.HEAD_DIM),
            device='cuda',dtype=torch.bfloat16))for i in range(batch.LAYERS)]
    def tensor(self,name,tensor):
        if name=='metadata':return self.meta
        if name=='prefill.metadata':return self.pmeta
        if name=='splits':return self.splits
        if name.startswith('kv.'):return self.kv[int(name.split('.')[1])]
        if name.startswith(('model.','lm_head.'))or name=='rope':
            if name in self.shared:return self.shared[name]
            self.shared[name]=tensor
        return super().tensor(name,tensor)
    def observed(self,phase,prefix=False):
        if phase.startswith('warmup'):phase='construct%d/'%self.epoch+phase
        return super().observed(phase,prefix)
    def export(self):
        self.layout={'batch_size':MAX,'metadata_bytes':META_BYTES,'metadata_layout':LAYOUT,'prefill_layout':PL}
        super().export()
        p=self.run/'schedule.json';s=json.loads(p.read_text())
        s.update(shared_kv=True,decode_buckets=sorted(models),prefill_buckets=sorted(prefills),
                 split_gpu=self.splits.data_ptr(),split_policy={'batch':MAX,'cores':170,'cap':8},
                 kv_capacity=CAPACITY,request_stride=SEQUENCE,max_prompt=PROMPT,
                 kv=[dict(k=t[0].data_ptr(),v=t[1].data_ptr())for t in self.kv])
        p.write_text(json.dumps(s,indent=2)+'\n')

def model(runtime,size):
    runtime.epoch=size;runtime.phase.write_text('construct%d/init'%size)
    m=batch.Qwen(runtime,size);raw=runtime.meta.view(torch.uint8)
    for key,count,dtype in [('ids',size,torch.int64),('position',size,torch.int64),('slot',size,torch.int64),
       ('indptr',size+1,torch.int32),('lengths',size,torch.int32),('indices',MAX*256,torch.int64)]:
        width=torch.empty((),dtype=dtype).element_size();m.b[key]=raw[LAYOUT[key]:LAYOUT[key]+count*width].view(dtype)
    m.b['splits']=runtime.splits[:size];m.decode_layout=LAYOUT;m.metadata_bytes=META_BYTES
    raw=runtime.pmeta.view(torch.uint8);n=size*128
    for key,count,dtype in [('ids',n,torch.int64),('position',n,torch.int64),('slot',n,torch.int64),('qo',size+1,torch.int64),('kv',size+1,torch.int32)]:
        width=torch.empty((),dtype=dtype).element_size();m.p[key]=raw[PL[key]:PL[key]+count*width].view(dtype)
    return m

def upload(address,data):
    buf=C.create_string_buffer(bytes(data));rt.api('cuMemcpyHtoD_v2',[C.c_uint64,C.c_void_p,C.c_size_t],address,C.cast(buf,C.c_void_p),len(data))
def write(data,offset,values,fmt='q'):
    struct.pack_into('<%d%s'%(len(values),fmt),data,offset,*values)
def choose(options,n):return next(b for b in sorted(options)if b>=n)
def prefill(owners,inputs,record=False):
    size=choose(prefills,len(owners));data=bytearray(PREFILL_BYTES)
    ids=[];slots=[]
    for row in range(size):
        ids+=inputs[row]if row<len(owners)else [0]*128
        base=owners[row]*256 if row<len(owners)else MAX*256+row*128
        slots+=list(range(base+1,base+129))
    for key,values in [('ids',ids),('position',list(range(128))*size),('slot',slots),('qo',[i*128 for i in range(size+1)])]:write(data,PL[key],values)
    upload(rt.pmeta.data_ptr(),data)
    return prefills[size].forward('prefill_%d_p0'%(size*128)if record else 'execute',extend=True,record=record)[:len(owners)]
def decode(owners,tokens,positions,record=False,size=None):
    size=size or choose(models,len(owners));transitions.append(size);data=bytearray(META_BYTES);indices=[];lengths=[];used=[]
    for row in range(size):
        live=row<len(owners);pos=positions[row]if live else positions[0];length=pos+1;lengths.append(length)
        base=owners[row]*256 if live else MAX*256+row*128
        used.append(base+pos+1 if live else base+1)
        indices+=list(range(base+1,base+length+1))if live else [base+1]*length
    offsets=[0]
    for n in lengths:offsets.append(offsets[-1]+n)
    for key,values,fmt in [('ids',tokens+[0]*(size-len(tokens)),'q'),('position',positions+[positions[0]]*(size-len(positions)),'q'),('slot',used,'q'),('indptr',offsets,'i'),('lengths',lengths,'i'),('indices',indices,'q')]:write(data,LAYOUT[key],values,fmt)
    upload(rt.meta.data_ptr(),data)
    split_data=struct.pack('<%di'%MAX,*([uniform(n,MAX)for n in lengths]+[2]*(MAX-size)))
    upload(rt.splits.data_ptr(),split_data)
    if size==MAX:return models[MAX].forward('decode_%d'%size if record else 'execute',record=record)[:len(owners)]
    # Bucket graphs share the accepted B16 arithmetic and parameter storage.
    # Only row-independent KV-store and attention grids shrink. Their inactive
    # rows never touch Request KV; no resident data or graph state is rebuilt.
    phase='decode_%d'%size
    for node in rt.decode_template:
        label=node['label'];grid=list(node['grid'])
        if label.endswith(('/kv_store','/attention')):grid[0]=size
        row=dict(node,name=node['entry'],modules=[node['module']],dynamic_shared=node['shared'])
        rt.phase.write_text(phase+'/'+label if record else 'execute')
        rt.packed(label,row,[],grid)
    torch.cuda.synchronize()
    if record:rt.import_frame(phase)
    return models[MAX].b['ids'][:len(owners)].cpu().tolist()

def main():
    global rt,models,prefills
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--buckets',default='16',help='decode capacities; prefill keeps qualified buckets 1/16');a=p.parse_args()
    buckets=sorted(set(map(int,a.buckets.split(','))));assert max(buckets)==MAX and all(1<=b<=MAX and b&(b-1)==0 for b in buckets)
    rt=Runtime(a.run);models={b:model(rt,b)for b in sorted({1,*buckets})};prefills={b:models[b]for b in (1,MAX)};models={b:models[b]for b in buckets}
    for b,m in prefills.items():
        if b<MAX:
            for key in ['residual','hidden','qkv','attn','gate_up','act']:
                m.p[key]=prefills[MAX].p[key][:b*128]
    binding=json.loads(Path('/workspaces/serve/production-b16/binding.json').read_text());snapshot=Path(binding['snapshot'])
    original=json.loads((snapshot/'result.json').read_text())['cases'][0]
    inputs=[original['input_ids'][i*128:(i+1)*128]for i in range(MAX)]
    expected=[original['output_ids'][i*128:(i+1)*128]for i in range(MAX)]
    for b in sorted(prefills,reverse=True):
        for _ in range(2):prefill(list(range(b)),inputs[:b])
        prefill(list(range(b)),inputs[:b],record=True)
        if b==MAX:
            rt.prefill_gemms={row['phase'].split('/',1)[1]:row for row in rt.observed('prefill_2048_p0/',prefix=True) if 'cutlass' in row['name'] and row['phase'].endswith(('/qkv','/attn_out','/gate_up','/down'))}
            assert len(rt.prefill_gemms)==112,len(rt.prefill_gemms)
    for b in sorted(models,reverse=True):
        for _ in range(2):decode(list(range(b)),[x[0]for x in expected[:b]],[128]*b,size=b)
        decode(list(range(b)),[x[0]for x in expected[:b]],[128]*b,record=True,size=b)
        if b==MAX:rt.decode_template=rt.frames['decode_%d'%MAX]
    rt.schedule=rt.frames.pop('decode_%d'%MAX);rt.record=False
    outputs=[[t]for t in prefill(list(range(MAX)),inputs)]
    for pos in range(128,255):
        got=decode(list(range(MAX)),[x[-1]for x in outputs],[pos]*MAX)
        for out,t in zip(outputs,got):out.append(t)
    assert outputs==expected,('uniform token gate',[(i,next((j for j,(x,y)in enumerate(zip(a,b))if x!=y),None))for i,(a,b)in enumerate(zip(outputs,expected))if a!=b])
    sequential=[prefill([i],[inputs[i]])for i in range(MAX)]
    for pos in range(128,255):
        got=decode(list(range(MAX)),[x[-1]for x in sequential],[pos]*MAX)
        for out,t in zip(sequential,got):out.append(t)
    assert sequential==expected,('singleton prefill gate',[(i,next((j for j,(x,y)in enumerate(zip(a,b))if x!=y),None))for i,(a,b)in enumerate(zip(sequential,expected))if a!=b])
    if len(models)>1:
        adaptive=[[t]for t in prefill(list(range(MAX)),inputs)]
        cycle=sorted(models)
        for pos in range(128,255):
            size=cycle[(pos-128)%len(cycle)]
            for first in range(0,MAX,size):
                owners=list(range(first,first+size))
                out=decode(owners,[adaptive[i][-1]for i in owners],[pos]*size,size=size)
                for i,t in zip(owners,out):adaptive[i].append(t)
        assert adaptive==expected,('adaptive token gate',[(i,next((j for j,(x,y)in enumerate(zip(a,b))if x!=y),None))for i,(a,b)in enumerate(zip(adaptive,expected))if a!=b])
    # A live Request keeps both prefix and decode KV while one newcomer joins.
    transitions.clear()
    tokens=prefill([0],[inputs[0]]);got=[tokens[0]]
    for pos in range(128,134):tokens=decode([0],tokens,[pos]);got+=tokens
    before=[t[:,1:136].clone()for t in rt.kv]
    new=prefill([1],[inputs[1]])
    assert all(torch.equal(old,t[:,1:136])for old,t in zip(before,rt.kv)),'resident KV changed during newcomer prefill'
    del before
    assert new==expected[1][:1],('newcomer first token',new)
    second=new.copy()
    for pos in range(134,255):
        live=pos<149
        out=decode([0,1]if live else[0],[got[-1],second[-1]]if live else[got[-1]],[pos,pos-6]if live else[pos])
        got.append(out[0])
        if live:second.append(out[1])
    assert got==expected[0]and second==expected[1][:16],('staggered token gate',got,second)
    switched=[b for i,b in enumerate(transitions)if not i or transitions[i-1]!=b]
    if len(models)>1:assert switched==[1,2,1],switched
    rt.export()
    row=dict(original,output_ids=sum(outputs,[]),exact=True)
    (a.run/'result.json').write_text(json.dumps({'cases':[row],'sglang_qualified':True,'resident_kv_preserved':True,'late_tokens':len(got)+len(second),'bucket_transitions':switched,'decode_plan':'shared-B16-arithmetic-cropped-KV-attention'},indent=2)+'\n')
    # The binder also consumes the recorded atomic HTTP reference.
    reference=Path(binding.get('sglang_reference',str(snapshot/'sglang-reference.json')))
    r=json.loads(reference.read_text());r['source_run']=str(a.run);(a.run/'sglang-reference.json').write_text(json.dumps(r,indent=2)+'\n')
    print('SHARED_KV_GATE tokens=2048 late=144 resident_kv_unchanged=1 buckets='+a.buckets,flush=True)

if __name__=='__main__':main()
