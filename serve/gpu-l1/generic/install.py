#!/usr/bin/env python3
"""Bind named production inputs to Rust objects; keep GPU programs opaque."""
import argparse,hashlib,json,math,os,re,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]

ROLES={'IDS':['input_ids'],'POSITIONS':['positions'],'CACHES':['out_cache_loc'],
 'LENGTHS':['seq_lens'],'REQUESTS':['req_pool_indices'],
 'EXTEND_LENGTHS':['extend_seq_lens'],'EXTEND_OFFSETS':['extend_start_loc'],
 'PREFIX_LENGTHS':['extend_prefix_lens'],'INDPTR':['kv_indptr'],
 'INDICES':['cuda_graph_kv_indices','kv_indices'],'SPLITS':['cuda_graph_num_kv_splits','num_kv_splits'],
 'UNEVEN':['cuda_graph_uneven_batch','uneven_batch'],'QO':['qo_indptr']}

def slot_find(slots,suffixes,prefixes,required=False):
    for suffix in suffixes:
        for prefix in prefixes:
            found=[v for name,v in slots.items()if name.startswith(prefix)and name.endswith('.'+suffix)and v.get('bytes',0)]
            if not found:continue
            assert len({x['va']for x in found})==1,(prefix,suffix,found)
            return max(found,key=lambda v:v['bytes'])
    assert not required,(prefixes,suffixes)
    return None

def install(root):
    manifest=json.loads((root/'family.json').read_text());batch=manifest['batch_size'];slots=max(16,batch)
    image=json.loads((root/'capture/image.json').read_text());state=image['checkpoints'][0]
    # Rebind typed RM resources when rebuilding the CPU runtime. Opaque GPU
    # payloads and their offsets stay immutable, including existing images.
    import importlib.util
    spec=importlib.util.spec_from_file_location('family_native_bindings',REPO/'serve/kernels/image-native.py');native_bindings=importlib.util.module_from_spec(spec);spec.loader.exec_module(native_bindings)
    header=root/'state-data.h';old=header.read_text();start=old.index('#define STATE_HAS_CHANNELS');end=old.index('#define STATE_HAS_SUBMISSIONS',start)
    updated=old[:start]+'\n'.join(native_bindings.resource_data(root/'capture',image))+'\n'+old[end:]
    if updated!=old:
        temporary=header.with_suffix('.h.rebind');temporary.write_text(updated);temporary.replace(header)
    identities={b['memory']:b['allocation']for b in manifest['bindings']if b['memory']}
    def bind(value):
        if value is None:return '{0}'
        m=next(m for m in state['gpu_mappings']if m['va']<=value['va']and value['va']+value['bytes']<=m['va']+m['bytes'])
        width={'torch.int64':8,'torch.int32':4,'torch.bool':1}[value['dtype']]
        return '{%d,%d,%dULL,%d}'%(identities[m['memory']],width,m['offset']+value['va']-m['va'],value['bytes']//width)
    quantum=max(p['tokens']//p['batch']for p in manifest['programs']if p['kind']=='prefill')
    maximum=manifest.get('max_request_prompt',quantum);sequence=maximum+128
    config=manifest['programs'][0].get('attention_config',dict(max_splits=8,static_splits=False,cores=170,heads=16,kv_heads=8))
    assert all(p.get('attention_config',config)==config for p in manifest['programs'])
    all_slots=manifest['programs'][0]['slots'];table=slot_find(all_slots,['req_to_token'],['runner.req_to_token_pool','batch.req_to_token_pool'],True)
    assert table['dtype']=='torch.int32'and table['shape'][0]>slots and table['stride'][1]==1
    free=slot_find(all_slots,['free_pages'],['runner.token_to_kv_pool_allocator.'],True)
    assert free['shape'][0]>slots*sequence,'Need disjoint Request KV capacity'
    pointers=slot_find(all_slots,['k_data_ptrs'],['runner.token_to_kv_pool_allocator.'],True)
    for p in manifest['programs']:
        assert slot_find(p['slots'],['k_data_ptrs'],['runner.token_to_kv_pool_allocator.'],True)['va']==pointers['va'],'Programs do not share KV storage'
    lines=['/* Generated typed input layout, never GPU program bytes. */',
      '#define GENERIC_BATCH %d\n#define GENERIC_SLOTS %d\n#define GENERIC_MAX_PROMPT %d\n#define GENERIC_SEQUENCE %d\n#define GENERIC_MAX_TOKENS %d\n#define GENERIC_TABLE_STRIDE %d\n#define GENERIC_MAX_SPLITS %d\n#define GENERIC_STATIC_SPLITS %d'%(batch,slots,maximum,sequence,max(p['tokens']for p in manifest['programs']),table['stride'][0],config['max_splits'],config['static_splits']),
      'enum {'+','.join('GENERIC_'+r for r in ROLES)+',GENERIC_ROLES};',
      '#define GENERIC_DEFAULT_QUANTUM %d'%quantum,
      'struct generic_slot {unsigned allocation,width;NvU64 offset;unsigned elements;};',
      'struct generic_reset {NvU64 va;unsigned char before[8];};',
      'struct generic_program {unsigned phase,batch,tokens,first,count,reset_first,resets,patch_first,patches,resident,grouped,prefix,command_first,commands;struct generic_slot output,device_output,inputs[GENERIC_ROLES];};',
      'struct generic_patch {unsigned submission,write,offset,bytes;};',
      'struct generic_command {unsigned allocation;NvU64 offset;const unsigned char *bytes;};',
      'static const struct generic_slot generic_table='+bind(table)+';']
    spec=importlib.util.spec_from_file_location('captured_command_versions',HERE/'command-state.py');commands_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(commands_module)
    streams=json.loads((root/'capture/streams.json').read_text())
    command_versions=commands_module.versions(image,streams,manifest['programs'])
    resets=[];programs=[];patches=[];commands=[]
    for p,versions in zip(manifest['programs'],command_versions):
        prefix=p.get('prefix_lengths')or[0]*p['batch']
        assert len(set(prefix))==1,'A mixed-prefix frame needs a typed per-row program contract'
        inputs=[]
        for role,suffixes in ROLES.items():
            prefixes=['batch.']if p['kind']=='prefill'and role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS','EXTEND_LENGTHS','EXTEND_OFFSETS','PREFIX_LENGTHS']else['buffers.']if role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']else['attention.','runner.attn_backend.']
            if p['kind']=='prefill'and role in ['INDPTR','INDICES','QO']:
                prefixes=['runner.attn_backend.forward_metadata.','runner.attn_backend.']
                if role=='INDICES':suffixes=['kv_indices']
            value=slot_find(p['slots'],suffixes,prefixes,role in ['IDS','POSITIONS','CACHES','LENGTHS','REQUESTS']or(p['kind']=='decode'and role in ['INDPTR','INDICES','SPLITS'])or(any(prefix)and role in ['INDPTR','INDICES','PREFIX_LENGTHS','EXTEND_LENGTHS','EXTEND_OFFSETS','QO']))
            inputs.append(bind(value))
        first=len(resets);resets+=p['resets']
        patch_first=len(patches);patches+=p.get('resident_updates',[])
        command_first=len(commands)
        for address,data in sorted(versions.items()):
            mapping=next(m for m in state['gpu_mappings']if m['va']<=address and address+len(data)<=m['va']+m['bytes'])
            name='generic_command_bytes_%d'%len(commands)
            lines.append('static const unsigned char %s[384]={%s};'%(name,','.join(map(str,data))))
            commands.append('{%d,%dULL,%s}'%(identities[mapping['memory']],mapping['offset']+address-mapping['va'],name))
        programs.append('{%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,{%s}}'%(p['kind']=='decode',p['batch'],p['tokens'],p['first'],p['count'],first,len(p['resets']),patch_first,len(patches)-patch_first,bool(p.get('joined_graph')),bool(p.get('grouped')),prefix[0],command_first,len(commands)-command_first,bind(p['output']),bind(p.get('device_output',p['output'])),','.join(inputs)))
    lines+=['static const struct generic_reset generic_resets[]={'+','.join('{%dULL,{%s}}'%(r['va'],','.join(map(str,bytes.fromhex(r['before']))))for r in resets)+'};',
            'static const struct generic_patch generic_patches[]={'+','.join('{%d,%d,%d,%d}'%(p['submission'],p['write'],p['offset'],p['bytes'])for p in patches)+'};',
            'static const struct generic_program generic_programs[]={'+','.join(programs)+'};',
            'static const struct generic_command generic_commands[]={'+','.join(commands)+'};']
    sys.path.insert(0,str(REPO/'serve/gpu-l1/production'));from split_plan import uniform
    lines+=['static const unsigned char generic_uniform[GENERIC_SLOTS+1][GENERIC_SEQUENCE+1]={'+','.join('{'+','.join(str(max(1,uniform(n,b,config['cores'],config['max_splits'],config['heads'],config['kv_heads'])))for n in range(sequence+1))+'}'for b in range(1,slots+1))+'};']
    # Index zero is unused; preserve direct indexing by physical graph bucket.
    lines[-1]=lines[-1].replace('={','={{0},',1)
    src=root/'linux';out=root/'native';target=out/'init/modelos_l1';target.mkdir(parents=True,exist_ok=True)
    (target/'family-data.h').write_text('\n'.join(lines)+'\n');shutil.copyfile(HERE/'engine.h',target/'generic-engine.h')
    restore=(REPO/'serve/kernels/image-restore.h').read_text();anchor='static NV_STATUS state_image_restore(struct l1_context *c)'
    restore=restore.replace(anchor,'#include "generic-engine.h"\n'+anchor).replace('status=state_replay_streams(c,source)','status=generic_attach(c,source)')
    (target/'image-restore.h').write_text(restore);shutil.copyfile(root/'state-data.h',target/'state-data.h')
    replay=Path('/workspaces/kernels/linux/init/modelos_l1/replay.c').read_text()
    anchor='NV_STATUS modelos_l1_resources(nvidia_stack_t *stack';replay=replay.replace(anchor,'#include "image-restore.h"\n'+anchor)
    replay=replay.replace(' L1_TRY("resource-trace",l1_replay(&c,NULL));',' L1_TRY("resource-trace",l1_replay(&c,NULL));\n return state_image_restore(&c);')
    replay=replay.replace('if(op->out==L1_VIRT)c->virt=r->value;','if(op->out==L1_VIRT){c->virt=r->value;return NV_OK;}')
    (src/'init/modelos_l1/replay.c').write_text(replay)
    kconfig=src/'init/Kconfig';kconfig.write_text(kconfig.read_text().replace('depends on MODELOS_L1_QWEN && MODELOS_SERVE','depends on MODELOS_L1 && MODELOS_SERVE'))
    core=src/'init/modelos_serve';(core/'core/freestanding').mkdir(parents=True,exist_ok=True);(core/'core/src').mkdir(exist_ok=True)
    for source,dest in [('freestanding/Cargo.toml','core/freestanding/Cargo.toml'),('kernel.rs','core/kernel.rs'),('src/objects.rs','core/src/objects.rs'),('src/step.rs','core/src/step.rs'),('src/memory.rs','core/src/memory.rs'),('core.h','core.h'),('transport.c','core_transport.c'),('Makefile.kernel','core/Makefile.kernel')]:shutil.copyfile(REPO/'serve/core'/source,core/dest)
    objects=core/'core/src/objects.rs';objects.write_text(objects.read_text().replace('pub const SLOTS: usize = 16;',f'pub const SLOTS: usize = {slots};'))
    bridge=core/'core/kernel.rs';text=bridge.read_text().replace('phase: u32, w: *const Work','phase: u32, count: u32, w: *const Work').replace('w.len() != 1','w.is_empty() || w.len() > %d'%batch).replace('mos_engine_batch(p as u32, w.as_ptr()','mos_engine_batch(p as u32, w.len() as u32, w.as_ptr()')
    shutil.copyfile(HERE/'gpu-step.rs',core/'core/gpu-step.rs')
    text=text.replace('mod objects;', 'mod objects;\n#[path = "src/memory.rs"]\nmod memory;\n#[path = "src/step.rs"]\nmod step;').replace('struct Gpu;', 'include!("gpu-step.rs");').replace('        Gpu,', '        Gpu::new(),')
    text=text.replace('    fn release(&mut self, w: Work)', '    fn prefill_quantum(&mut self, requested:u32, _initial:u32, work:&[Work]) -> Result<u32> {\n        extern "C" {fn mos_engine_prefill_quantum(requested:u32,count:u32,work:*const Work)->i32;}\n        let n=unsafe {mos_engine_prefill_quantum(requested,work.len() as u32,work.as_ptr())};\n        if n<=0 {Err(Error::Invalid)} else {Ok(n as u32)}\n    }\n    fn release(&mut self, w: Work)')
    text=text.replace('    fn release(&mut self, w: Work)', '    fn submit_batch(&mut self, phase: Phase, work: &[Work], output: &mut [u32]) -> Result<bool> {\n        extern "C" { fn mos_engine_async() -> i32; }\n        if unsafe { mos_engine_async() } == 0 { self.run_batch(phase, work, output)?; return Ok(true); }\n        self.post_gpu(phase, work)\n    }\n    fn poll_batch(&mut self, output: &mut [u32]) -> Result<bool> {\n        self.poll_gpu(output)\n    }\n    fn release(&mut self, w: Work)')
    start=text.index('        Ok(1) => {');end=text.index('        Err(e) =>',start);text=text[:start]+'        Ok(n) => {for i in 0..n {out.add(i).write(events[i].unwrap());} n as i32},\n'+text[end:];bridge.write_text(text)
    header=core/'core.h';header.write_text(header.read_text().replace('mos_engine_batch(u32 phase,const','mos_engine_batch(u32 phase,u32 count,const'))
    (out/'init/modelos_serve').mkdir(exist_ok=True);shutil.copyfile(header,out/'init/modelos_serve/core.h')
    transport=core/'core_transport.c';text=transport.read_text();start=text.index('/* Instance-private AlpinDale binding');end=text.index('void __noreturn mos_panic',start);text=text[:start]+text[end:];text=text.replace('connections[16]',f'connections[{slots}]').replace('events[16]',f'events[{slots}]').replace('i<16;i++',f'i<{slots};i++').replace('#define MAX_PROMPT 1024',f'#define MAX_PROMPT {maximum}');text=text.replace('image=alpin-hybrid max_batch=1','image=generic-sglang max_batch=%d'%batch).replace('kernel_listen(listener,8)',f'kernel_listen(listener,{max(8,slots)})').replace('>32)',f'>{max(32,2*slots+8)})');transport.write_text(text)
    (core/'Makefile').write_text('include $(src)/core/Makefile.kernel\n')
    shutil.copyfile(REPO/'serve/core/owner-transport.h',core/'owner-transport.h')
    transport.write_text('#define MODELOS_CORE_OWNER_TCP 1\n'+transport.read_text())
    text_runtime=os.environ.get('MODELOS_TEXT_RUNTIME')
    if text_runtime:
        runtime=Path(text_runtime).resolve();assert (runtime/'text-aot.o').is_file()
        asset=Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json')
        component=Path(os.environ.get('MODELOS_TEXT_SOURCE',str(REPO/'serve/cpu-text'))).resolve()
        for name in ['kernel-platform.c','bridge.h','http-service.h']:shutil.copyfile(component/name,core/name)
        object_source=core/'text-aot.bin';object_source.unlink(missing_ok=True);object_source.symlink_to(runtime/'text-aot.o')
        # Rebinding a symlink to an older immutable component does not make
        # Kbuild's timestamp dependency newer. Recopy the selected component.
        (out/'init/modelos_serve/text_aot.o').unlink(missing_ok=True)
        (core/'text-asset.h').write_text('#define MODELOS_TEXT_ASSET_PHYS 0x300000000ULL\n#define MODELOS_TEXT_ASSET_BYTES %dULL\n'%asset.stat().st_size)
        with (core/'Makefile').open('a')as makefile:
            makefile.write('obj-y += kernel-platform.o text_aot.o\nquiet_cmd_text_aot = AOT $@\n      cmd_text_aot = cp $(src)/text-aot.bin $@\n$(obj)/text_aot.o: $(src)/text-aot.bin FORCE\n\t$(call if_changed,text_aot)\ntargets += text_aot.o\n')
        text=transport.read_text();text=text.replace('int modelos_serve_network(void *unused) {','extern int modelos_text_gateway_start(void);\nint modelos_serve_network(void *unused) {')
        text=text.replace(' pr_info("SERVE_READY port=7373', ' if(modelos_text_gateway_start())return -ENODEV;\n pr_info("SERVE_READY port=7373')
        transport.write_text(text)
        manifest.update(native_text_gateway=True,text_asset=str(asset),text_asset_phys=0x300000000,text_asset_bytes=asset.stat().st_size,text_runtime=str(runtime))
    owner_http=os.environ.get('MODELOS_OWNER_HTTP')=='1'
    if owner_http:
        assert text_runtime,'Owner HTTP requires the production text runtime'
        shutil.copyfile(REPO/'serve/core/http-owner.c',transport)
        shutil.copyfile(REPO/'serve/cpu-text/owner-platform.c',core/'kernel-platform.c')
        shutil.copyfile(REPO/'serve/net/net.h',core/'net.h')
        stack=Path(os.environ.get('MODELOS_NET_STACK','/workspaces/net/stack/net-stack.o')).resolve();assert stack.is_file()
        stack_link=core/'net-stack.bin';stack_link.unlink(missing_ok=True);stack_link.symlink_to(stack)
        with (core/'Makefile').open('a')as makefile:
            makefile.write('obj-y += net_stack.o\nquiet_cmd_net_stack = NET $@\n      cmd_net_stack = cp $(src)/net-stack.bin $@\n$(obj)/net_stack.o: $(src)/net-stack.bin FORCE\n\t$(call if_changed,net_stack)\ntargets += net_stack.o\n')
        # Reuse the published M2 NIC from the public Linux fork; no new driver.
        nic=Path(os.environ.get('MODELOS_POLL_NET_SOURCE',str(src)))
        for name in ['Kconfig','Makefile','poll.c']:
            target=src/'drivers/modelos-net'/name;target.parent.mkdir(exist_ok=True)
            source=nic/'drivers/modelos-net'/name
            if source.resolve()!=target.resolve():shutil.copyfile(source,target)
        if (nic/'include/linux/modelos_net.h').resolve()!=(src/'include/linux/modelos_net.h').resolve():shutil.copyfile(nic/'include/linux/modelos_net.h',src/'include/linux/modelos_net.h')
        for file,line in [(src/'drivers/Kconfig','source "drivers/modelos-net/Kconfig"\n'),(src/'drivers/Makefile','obj-$(CONFIG_MODELOS_POLL_NET) += modelos-net/\n')]:
            text=file.read_text()
            if line.strip()not in text:file.write_text(text+'\n'+line)
        kconfig=src/'init/Kconfig';kconfig.write_text(kconfig.read_text().replace('depends on MODELOS && NET && INET && VIRTIO_NET','depends on MODELOS && ((NET && INET && VIRTIO_NET) || MODELOS_POLL_NET)'))
    manifest['owner_http']=owner_http
    def digest(path):
        with path.open('rb')as f:return list(hashlib.file_digest(f,'sha256').digest())
    weights=digest(root/'memory.bin');code=digest(root/'state-data.h')
    (core/'core/image.rs').write_text(f'const IMAGE_ID:Identity=Identity{{weights:{weights},code:{code},layout:3,platform:120,adapter:2}};\n'+f'const IMAGE_BOUNDS:Envelope=Envelope{{host:24<<30,device:30<<30,weights_host:12<<30,weights_device:12<<30,request_host:1<<20,request_device:1<<27,max_prompt:{maximum},max_output:128,max_sequence:{sequence},vocab:151936,max_batch:{batch},prefill_quantum:{quantum}}};\n')
    manifest.update(provider='generic-restore',admission='continuous',atomic_batch_admission=True,accounting=True,reserved_bytes=(manifest['payload_bytes']+4095)//4096*4096,data_phys=0x100000000,snapshot=str(root),source=str(root/'capture'),memory_sha256=bytes(weights).hex(),modules_sha256=bytes(code).hex())
    # Rebuilding the CPU runtime must retain the image's text service boundary.
    if (root/'text-reference.json').exists():manifest['text_reference']=str(root/'text-reference.json')
    (root/'binding.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('GENERIC_SERVICE_INSTALLED',root,'batch',batch,'programs',len(programs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);install(p.parse_args().root.resolve())
