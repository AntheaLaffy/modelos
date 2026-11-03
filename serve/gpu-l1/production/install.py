#!/usr/bin/env python3
"""Install the accepted production bundle behind the existing Rust TCP core.

Use a private Linux/output copy; never mutate kernels lane's tree or bundle.
The kernels binder is reused to bind original cubins, constants and parameters.
"""
import argparse,importlib.util,json,re,shutil,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('bundle',type=Path);a=p.parse_args()
repo=Path(__file__).resolve().parents[3];root=a.root.resolve();src=root/'linux';out=root/'native'
kconfig=src/'init/Kconfig';text=kconfig.read_text();text=text.replace('depends on MODELOS_L1_QWEN && MODELOS_SERVE','depends on MODELOS_L1 && MODELOS_SERVE');kconfig.write_text(text)
if (a.bundle/'schedule.json').exists():
    captured=json.loads((a.bundle/'schedule.json').read_text())
    qualification=json.loads((a.bundle/'result.json').read_text())
    assert qualification['cases'] and all(c.get('exact')for c in qualification['cases']),'Raw capture must pass its SGLang gate before binding'
    binding={'snapshot':str(a.bundle.resolve()),'batch_size':captured.get('batch_size',1)}
else:binding=json.loads((a.bundle/'binding.json').read_text())
batch=binding['batch_size'];assert batch in (1,4,16)
schedule=json.loads((Path(binding['snapshot'])/'schedule.json').read_text());shared=schedule.get('shared_kv',False)
sys.path.insert(0,str(repo/'serve/kernels'))
spec=importlib.util.spec_from_file_location('bind_compose',repo/'serve/kernels/bind-compose.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=root;sys.argv=[str(repo/'serve/kernels/bind-compose.py'),binding['snapshot']]
if binding.get('sglang_reference'):sys.argv.append(binding['sglang_reference'])
m.main()
new=json.loads((root/'binding.json').read_text())
if 'modules_sha256' in binding:assert new['modules_sha256']==binding['modules_sha256']
binding=new
if shared:
 binding['admission']='continuous';binding['shared_kv']=True
 (root/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
launch=src/'init/modelos_l1/launch.c';text=launch.read_text()
begin=text.index('#ifdef CONFIG_MODELOS_L1_TCP\n  if(n>16)');end=text.index('#endif',begin)+len('#endif')
text=text[:begin]+text[end:]
# Remove the obsolete Alpin service implementation, retain the production submitter.
begin=text.index('#ifdef CONFIG_MODELOS_L1_TCP\n',text.index('static NV_STATUS benchmark')) if 'static NV_STATUS benchmark' in text else -1
assert begin>0
end=text.index('\nNV_STATUS modelos_l1_launch(',begin)
text=text[:begin]+'\n#include "production-engine.h"\n'+text[end:]
text=text.replace('service_resources=*r;c->r=&service_resources;','production_resources=*r;c->r=&production_resources;')
text=text.replace(' s=production_fixture(c);',' production_arguments(c);s=NV_OK;production_service=c;return s;')
launch.write_text(text)
fixture=(out/'init/modelos_l1/l1-production-fixture.h').read_text()
copies=re.findall(r'^memcpy\(\(char \*\)c->r->host.cpu\+0x[0-9a-f]+,arguments_\d+,sizeof\(arguments_\d+\)\);',fixture,re.M)
assert len(copies)==new['node_count'],len(copies)
frames=[]
for name,index in new['frames'].items():
 match=re.fullmatch(r'prefill_(\d+)_p(\d+)',name)
 if match:frames.append('if(count==%s&&prefix==%s)return %d;'%(*match.groups(),index))
engine='static void production_arguments(struct executor *c){\n'+'\n'.join(copies)+'\nwmb();}\n'
engine+='static int production_prefill_root(unsigned count,unsigned prefix){' + ''.join(frames)+'return -1;}\n'
if batch>1:
    engine+='\n'.join(line.replace('COMPOSE_','PRODUCTION_') for line in fixture.splitlines() if line.startswith('#define COMPOSE_'))+'\n'
engine+=(repo/'serve/gpu-l1/production'/('shared-engine.h' if shared else 'engine.h' if batch==1 else 'batch-engine.h')).read_text()
schedule=json.loads((Path(binding['snapshot'])/'schedule.json').read_text())
maximum=schedule.get('max_prompt',128)
if batch==1 and maximum>128:
    layout=schedule['prefill_layout'];size=schedule['prefill_metadata_bytes']//8
    engine=engine.replace('prompt_ids[128]','prompt_ids[%d]'%maximum)
    engine=engine.replace('NvU64 metadata[512]={0};','static NvU64 metadata[%d];memset(metadata,0,sizeof(metadata));'%size)
    for old,new in [('metadata[128+p]','metadata[%d+p]'%(layout['position']//8)),('metadata[256+p]','metadata[%d+p]'%(layout['slot']//8)),('metadata[385]','metadata[%d]'%(layout['qo']//8+1)),('metadata[386]','metadata[%d]'%(layout['kv']//8))]:engine=engine.replace(old,new)
(src/'init/modelos_l1/production-engine.h').write_text(engine)
# Keep the accepted trace allocation addresses. The snapshot owns scratch/KV;
# no legacy eight-arena Alpin pool or legacy model upload is needed.
r=src/'init/modelos_l1/replay.c';text=r.read_text();text=text.replace('if(IS_ENABLED(CONFIG_MODELOS_L1_TCP))l1_streams=4;','if(IS_ENABLED(CONFIG_MODELOS_L1_TCP))l1_streams=1;')
text=re.sub(r'c->resources\[L1_STATE_GPU\].value=.*?;', 'c->resources[L1_STATE_GPU].value=c->resources[L1_GPU_BIAS].value+0x60000000ULL;',text)
text=re.sub(r'c->resources\[L1_STATE_BYTES\].value=.*?;', 'c->resources[L1_STATE_BYTES].value=0x4000000ULL;',text)
r.write_text(text)
core=src/'init/modelos_serve';(core/'core/src').mkdir(parents=True,exist_ok=True);(core/'core/freestanding').mkdir(exist_ok=True)
for source,target in [('freestanding/Cargo.toml','core/freestanding/Cargo.toml'),('kernel.rs','core/kernel.rs'),('src/objects.rs','core/src/objects.rs'),('core.h','core.h'),('transport.c','core_transport.c'),('Makefile.kernel','core/Makefile.kernel')]:shutil.copyfile(repo/'serve/core'/source,core/target)
transport=core/'core_transport.c';text=transport.read_text();begin=text.index('/* Instance-private AlpinDale binding');end=text.index('void __noreturn mos_panic',begin);text=text[:begin]+text[end:];text=text.replace('image=alpin-hybrid','image=sglang-production');
if batch>1:
    begin=text.index('int modelos_serve_worker(');end=text.index('static int connection_main',begin)
    text=text[:begin]+(repo/'serve/gpu-l1/production/batch-worker.c').read_text()+'\n'+text[end:]
    text='#define PRODUCTION_BATCH %d\n'%batch+text.replace('max_batch=1','max_batch=%d'%batch)
text=text.replace('#define MAX_PROMPT 1024','#define MAX_PROMPT %d'%max(1024,maximum))
transport.write_text(text)
(core/'Makefile').write_text('include $(src)/core/Makefile.kernel\n')
weights=list(bytes.fromhex(binding['memory_sha256']));code=list(bytes.fromhex(binding['modules_sha256']))
if batch>1:
    bridge=core/'core/kernel.rs';text=bridge.read_text()
    text=text.replace('phase: u32, w: *const Work','phase: u32, count: u32, w: *const Work')
    text=text.replace('w.len() != 1','w.is_empty() || w.len() > %d'%batch)
    text=text.replace('mos_engine_batch(p as u32, w.as_ptr()', 'mos_engine_batch(p as u32, w.len() as u32, w.as_ptr()')
    begin=text.index('        Ok(1) => {');end=text.index('        Err(e) =>',begin)
    text=text[:begin]+'        Ok(n) => { for i in 0..n {out.add(i).write(events[i].unwrap());} n as i32 },\n'+text[end:]
    bridge.write_text(text)
    header=core/'core.h';text=header.read_text().replace('mos_engine_batch(u32 phase,const', 'mos_engine_batch(u32 phase,u32 count,const');header.write_text(text)
weights_bound=max(3 if batch==1 else 4,(binding['local_bytes']+(1<<30)-1)//(1<<30));limit=weights_bound+batch
(core/'core/image.rs').write_text(f'const IMAGE_ID:Identity=Identity{{weights:{weights},code:{code},layout:2,platform:120,adapter:1}};\n'+
 f'const IMAGE_BOUNDS:Envelope=Envelope{{host:{limit}<<30,device:{limit}<<30,weights_host:{weights_bound}<<30,weights_device:{weights_bound}<<30,request_host:1<<30,request_device:1<<30,max_prompt:{maximum},max_output:128,max_sequence:{max(256,maximum+128)},vocab:151936,max_batch:{batch},prefill_quantum:{maximum}}};\n')
print('PRODUCTION_TCP_INSTALLED',root)
