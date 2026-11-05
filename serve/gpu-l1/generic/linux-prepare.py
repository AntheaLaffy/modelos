#!/usr/bin/env python3
"""Bind retained stock-CUDA graphs to the exact image's Rust core and inputs."""
import argparse,ctypes,importlib.util,json,os,shutil,struct,subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]

def live_metadata(worker):
    """Read the production recorder's live aliases without copying GPU bytes."""
    spec=importlib.util.spec_from_file_location('live_image_state',REPO/'serve/kernels/image-state.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    recorded=reader.compile_state(worker,metadata_only=True)
    resources=[];calls={}
    for r in reader.records(Path(recorded['raw'])):
        if r['kind']==1:calls[r['seq']]=dict(command=r['b']&255,input={},output={})
        elif r['kind']in(11,12):calls[r['seq']]['input'if r['kind']==11 else'output'][r['c']]=r['data']
        elif r['kind']==2:
            call=calls.pop(r['seq'],None)
            if not call:continue
            top=call['output'].get(0,b'')
            if call['command']==0x2b and len(top)==48 and struct.unpack_from('<I',top,40)[0]==0:
                client,parent,handle,cls=struct.unpack_from('<4I',top)
                resources.append(dict(client=client,parent=parent,handle=handle,cls=cls,params=call['input'].get(1,b'').hex()))
    return recorded,resources

def prepare(image,worker,out,metadata_only=False,runtime_bindings=False):
    spec=importlib.util.spec_from_file_location('family_install',HERE/'install.py');layout=importlib.util.module_from_spec(spec);spec.loader.exec_module(layout)
    programs=json.loads(next(worker.glob('programs-*.json')).read_text());programs=sorted(programs.values(),key=lambda p:(p['kind']!='prefill',p['tokens'],p['batch']))
    assert all('linux_model_graph'in p and'linux_sampler_graph'in p for p in programs)
    maximum=max(p['tokens']//p['batch']for p in programs if p['kind']=='prefill');batch=max(p['batch']for p in programs);slots=max(16,batch);sequence=maximum+128
    table=layout.slot_find(programs[0]['slots'],['req_to_token'],['runner.req_to_token_pool','batch.req_to_token_pool'],True)
    if runtime_bindings:recorded,resources=dict(cpu_mappings={},final_gpu_mappings=[]),[]
    elif metadata_only:recorded,resources=live_metadata(worker)
    else:
        recorded=json.loads((image/'capture/image.json').read_text())
        resources=json.loads((image/'capture/streams.json').read_text())['resources']
    cpu_maps=list(recorded.get('final_cpu_mappings',recorded['cpu_mappings']).values())
    gpu_maps=recorded['final_gpu_mappings']if'final_gpu_mappings'in recorded else recorded['checkpoints'][-1]['gpu_mappings']
    timers={r['handle']for r in resources if r['cls']==0xc661 and not any(bytes.fromhex(r['params']))}
    timer=next((m['cpu']for m in cpu_maps if m.get('memory')in timers and m['bytes']>=0x88),0)
    if metadata_only and not runtime_bindings:assert timer, 'Fresh Linux control is missing the common USERMODE GPU clock'
    # The recorder already owns ordinary stock-driver CPU BAR aliases. Linux
    # can use those too: API-copy overhead alone must not become an OS result.
    bar=[]
    for mapping in gpu_maps:
        candidates=[m for m in cpu_maps if m.get('memory')==mapping['memory']and m['bytes']>=mapping['offset']+mapping['bytes']and(m['prot']&1)]
        if candidates:
            cpu=min(candidates,key=lambda m:m['bytes'])
            bar.append((mapping['va'],cpu['cpu']+mapping['offset'],mapping['bytes']))
    def bind(slot):
        if slot is None:return '{0}'
        width={'torch.int64':8,'torch.int32':4,'torch.bool':1}[slot['dtype']]
        return '{0,%d,%dULL,%d}'%(width,slot['va'],slot['bytes']//width)
    config=programs[0]['attention_config'];assert all(p['attention_config']==config for p in programs)
    lines=['/* Original live tensor VAs and opaque retained CUDA child graphs. */',
      '#define GENERIC_BATCH %d\n#define GENERIC_SLOTS %d\n#define GENERIC_MAX_PROMPT %d\n#define GENERIC_SEQUENCE %d\n#define GENERIC_MAX_TOKENS %d\n#define GENERIC_TABLE_STRIDE %d\n#define GENERIC_MAX_SPLITS %d\n#define GENERIC_STATIC_SPLITS %d'%(batch,slots,maximum,sequence,max(p['tokens']for p in programs),table['stride'][0],config['max_splits'],config['static_splits']),
      'enum {'+','.join('GENERIC_'+r for r in layout.ROLES)+',GENERIC_ROLES};',
      'struct generic_slot {unsigned allocation,width;NvU64 offset;unsigned elements;};',
      'struct generic_program {unsigned phase,batch,tokens,first;struct generic_slot output,inputs[GENERIC_ROLES];};',
      'static const struct generic_slot generic_table='+bind(table)+';',
      'static const struct generic_program generic_programs[]={']
    for index,program in enumerate(programs):
        inputs=[]
        for role,suffixes in layout.ROLES.items():
            prefixes=['batch.']if program['kind']=='prefill'and role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS','EXTEND_LENGTHS','EXTEND_OFFSETS','PREFIX_LENGTHS']else['buffers.']if role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']else['attention.','runner.attn_backend.']
            inputs.append(bind(layout.slot_find(program['slots'],suffixes,prefixes,role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']or(program['kind']=='decode'and role in ['INDPTR','INDICES','SPLITS']))))
        lines.append('{%d,%d,%d,%d,%s,{%s}},'%(program['kind']=='decode',program['batch'],program['tokens'],index,bind(program['linux_output']),','.join(inputs)))
    lines+=['};','#define LINUX_GPU_TIMER %dULL'%timer,
      'static const NvU64 linux_host_outputs[]={'+','.join(str(p['linux_output'].get('cpu',0))+'ULL'for p in programs)+'};',
      'static const NvU64 linux_graphs[][2]={'+','.join('{%dULL,%dULL}'%(p['linux_model_graph'],p['linux_sampler_graph'])for p in programs)+'};',
      'static const struct {NvU64 device,cpu,bytes;} linux_bar[]={'+','.join('{%dULL,%dULL,%dULL}'%row for row in bar)+'};']
    import sys
    sys.path.insert(0,str(HERE.parent/'production'));from split_plan import uniform
    lines+=['static const unsigned char generic_uniform[GENERIC_SLOTS+1][GENERIC_SEQUENCE+1]={{0},'+','.join('{'+','.join(str(max(1,uniform(n,b,config['cores'],config['max_splits'],config['heads'],config['kv_heads'])))for n in range(sequence+1))+'}'for b in range(1,slots+1))+'};']
    if runtime_bindings:
        lines=[line.replace('static const struct generic_slot generic_table','static struct generic_slot generic_table').replace('static const struct generic_program generic_programs','static struct generic_program generic_programs').replace('static const NvU64 linux_host_outputs','static NvU64 linux_host_outputs').replace('static const NvU64 linux_graphs','static NvU64 linux_graphs')for line in lines]
    out.mkdir(parents=True,exist_ok=True);(out/'linux-data.h').write_text('\n'.join(lines)+'\n')
    # Reuse the input preparation and KV-bank implementation verbatim from the
    # native adapter. Only the memory-write primitive and replay backend differ.
    source=(HERE/'engine.h').read_text();declarations=source[source.index('static u32 generic_owner'):source.index('bool modelos_l1_serving')]
    functions=source[source.index('static void generic_copy'):source.index(' wmb();u64 start=ktime_get_ns();')]
    functions=functions.replace(' u64 prepared=generic_prepare(p);','')
    functions+=' return linux_execute(p,phase,count,out);\n}\n'
    lifetime=source[source.index('int mos_engine_reserve'):source.index('int mos_engine_unload')]
    (out/'linux-input.h').write_text(declarations+functions+lifetime)
    native=image/'linux/init/modelos_serve';core=out/'core';shutil.copytree(native/'core',core,dirs_exist_ok=True)
    shutil.copyfile(native/'core.h',out/'core.h')
    env=dict(os.environ,RUSTC_BOOTSTRAP='1',TMPDIR='/workspaces/serve/tmp',CARGO_HOME='/workspaces/serve/cargo-home',CARGO_TARGET_DIR=str(out/'rust'),RUSTFLAGS='-Zunstable-options -Cpanic=immediate-abort -Crelocation-model=pic -Cjump-tables=no -Cforce-frame-pointers=yes')
    subprocess.run(['cargo','build','--release','--target=x86_64-unknown-linux-gnu','-Zbuild-std=core','--manifest-path='+str(core/'freestanding/Cargo.toml')],env=env,check=True)
    include='/workspaces/build/perf/cuda/nvidia/cu13/include'
    library=out/'libmodelos-linux.so'
    command=['cc','-O3','-shared','-fPIC','-pthread','-Wall','-Wextra','-I'+str(out),'-I'+include,str(HERE/'linux-server.c'),str(out/'rust/x86_64-unknown-linux-gnu/release/libmodelos_kernel_core.a'),'-Wl,-Bsymbolic','-ldl','-o',str(library)]
    if runtime_bindings:command+=['-DMODELOS_LINUX_RUNTIME_BINDINGS']
    if os.environ.get('MODELOS_TEXT_RUNTIME'):
        runtime=Path(os.environ['MODELOS_TEXT_RUNTIME']).resolve();source=Path(os.environ.get('MODELOS_TEXT_SOURCE',str(REPO/'serve/cpu-text'))).resolve()
        command+=['-DMODELOS_NATIVE_TEXT','-I'+str(source),str(source/'http-service.c'),str(source/'posix-platform.c'),'-L'+str(runtime),'-Wl,-rpath,'+str(runtime),'-lmodelos-text']
    subprocess.run(command,env=env,check=True)
    print('LINUX_RUST_CONTROL_BUILT',library,flush=True)
    return library

def bind_live(library,worker):
    """Bind current stock-CUDA graph handles/VAs into a precompiled CPU core."""
    spec=importlib.util.spec_from_file_location('cold_family_layout',HERE/'install.py');layout=importlib.util.module_from_spec(spec);spec.loader.exec_module(layout)
    programs=sorted(json.loads(next(Path(worker).glob('programs-*.json')).read_text()).values(),key=lambda p:(p['kind']!='prefill',p['tokens'],p['batch']))
    class Slot(ctypes.Structure):
        _fields_=[('allocation',ctypes.c_uint),('width',ctypes.c_uint),('offset',ctypes.c_uint64),('elements',ctypes.c_uint)]
    class Program(ctypes.Structure):
        _fields_=[('phase',ctypes.c_uint),('batch',ctypes.c_uint),('tokens',ctypes.c_uint),('first',ctypes.c_uint),('output',Slot),('inputs',Slot*len(layout.ROLES))]
    def slot(value):
        if value is None:return Slot()
        width={'torch.int64':8,'torch.int32':4,'torch.bool':1}[value['dtype']]
        return Slot(0,width,value['va'],value['bytes']//width)
    rows=(Program*len(programs))();graphs=(ctypes.c_uint64*(2*len(programs)))();outputs=(ctypes.c_uint64*len(programs))()
    for i,p in enumerate(programs):
        rows[i].phase=p['kind']=='decode';rows[i].batch=p['batch'];rows[i].tokens=p['tokens'];rows[i].first=i;rows[i].output=slot(p['linux_output'])
        for j,(role,suffixes)in enumerate(layout.ROLES.items()):
            prefixes=['batch.']if p['kind']=='prefill'and role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS','EXTEND_LENGTHS','EXTEND_OFFSETS','PREFIX_LENGTHS']else['buffers.']if role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']else['attention.','runner.attn_backend.']
            rows[i].inputs[j]=slot(layout.slot_find(p['slots'],suffixes,prefixes,role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']or(p['kind']=='decode'and role in ['INDPTR','INDICES','SPLITS'])))
        graphs[2*i]=p['linux_model_graph'];graphs[2*i+1]=p['linux_sampler_graph'];outputs[i]=p['linux_output'].get('cpu',0)
    table=slot(layout.slot_find(programs[0]['slots'],['req_to_token'],['runner.req_to_token_pool','batch.req_to_token_pool'],True))
    library.modelos_linux_bind.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    status=library.modelos_linux_bind(rows,len(programs),ctypes.sizeof(Program),ctypes.byref(table),graphs,outputs)
    assert status==0,('live CUDA binding layout rejected',status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('worker',type=Path);p.add_argument('output',type=Path);a=p.parse_args();prepare(a.image.resolve(),a.worker.resolve(),a.output.resolve())
