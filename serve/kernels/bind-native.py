#!/usr/bin/env python3
"""Bind an unchanged, witnessed Triton prefill entry to the L1 SM120 ABI.

This arithmetic fixture is deliberately separate from Qwen token acceptance.
Only the native loader overlay changes; no upstream kernel source is patched.
"""
import ast
import difflib
import hashlib
import json
import os
import copy
from pathlib import Path
import struct
import subprocess
import sys

from inventory import elf_sections

REPO=Path(__file__).resolve().parents[2]
BASE=Path('/workspaces/kernels')

def field(blob,hi,lo,value):
    n=int.from_bytes(blob,'little')
    mask=((1<<(hi-lo+1))-1)<<lo
    return ((n&~mask)|((value<<lo)&mask)).to_bytes(len(blob),'little')

def replace_source(name,original,new):
    target=BASE/'linux/init/modelos_l1'/name
    temporary=target.with_suffix('.new')
    temporary.write_text(new)
    temporary.replace(target)  # Break the read-only source hard link first.
    patch=''.join(difflib.unified_diff(original.splitlines(True),new.splitlines(True),
            fromfile='a/init/modelos_l1/'+name,tofile='b/init/modelos_l1/'+name,n=0))
    (BASE/(name+'.patch')).write_text(patch)

def main():
    inv=json.loads((REPO/'docs/kernels/inventory.json').read_text())
    is_copy=os.getenv('MODELOS_KERNEL_FIXTURE')=='copy'
    candidates=[x for x in inv['triton'] if x['name']=='_fwd_kernel' and
                x['source'].endswith('/attention/extend_attention.py') and x['phase']=='128-128-b1']
    assert candidates,'No witnessed 128-token B1 prefill entry; never bind a cache-only candidate'
    if is_copy:
        candidates=[x for x in inv['triton'] if x['name']=='_small_copy_kernel' and x['constants'].get('(6,)') in ('(64, 64, 64)',[64,64,64])]
    row=copy.deepcopy(candidates[0]);source_row=copy.deepcopy(row)
    cubin=Path(inv['run'])/'triton'/row['hash']/(row['name']+'.cubin')
    assert hashlib.sha256(cubin.read_bytes()).hexdigest()==row['cubin_sha256']
    compiler_cubin=cubin
    entry=row['name']
    launches=[x for x in inv['launches'] if x['name']==entry and x['phase']==row['phase'] and
              x['grid']==row['grid'] and len(x.get('entry_payload_hashes',[]))==1 and x['parameters']]
    assert launches,'Missing matching CUDA launch/parameter witness'
    launch=launches[0]
    cubin=Path(launch['modules'][0]['path'])
    sections,relocations=elf_sections(cubin)
    code=sections['.text.'+entry]['data']
    assert not [x for x in relocations if x['target']=='.text.'+entry],relocations
    assert not any(x.startswith('.nv.constant') and not x.startswith('.nv.constant0.') and v['bytes'] for x,v in sections.items()),'Extra constant bank needs explicit loading'
    assert launch['registers']==row['registers'] and launch['dynamic_shared']==row['shared']
    if is_copy:
        pointer_names=['source%d'%i for i in range(3)]+['dest%d'%i for i in range(3)]
        scalar_names=['size%d'%i for i in range(3)]+['cols%d'%i for i in range(3)]+['stride%d'%i for i in range(6)]
        row['signature']={n:'*i64' for n in pointer_names}|{n:'i32' for n in scalar_names}
        row['arguments']={n:{'shape':[32],'stride':[1],'dtype':'torch.int64'} for n in pointer_names}
        row['arguments'].update({n:32 if n.startswith(('size','cols')) else 0 for n in scalar_names})
        row['constants']={}
    names=list(row['signature'])
    const_indices={ast.literal_eval(k)[0] for k in row['constants']}
    runtime_names=[n for i,n in enumerate(names) if i not in const_indices and row['signature'][n]!='constexpr']
    params=launch['parameters']
    assert len(params) in (len(runtime_names),len(runtime_names)+2),(runtime_names,params)
    runtime_names += ['__global_scratch','__profile_scratch'][:len(params)-len(runtime_names)]
    offset=0x100000
    buffers={};bindings=[]
    for name,p in zip(runtime_names,params):
        if name.startswith('__'):
            assert int.from_bytes(bytes.fromhex(p['hex']),'little')==0,(name,p)
            bindings.append((p['offset'],p['size'],0,False,name))
            continue
        value=row['arguments'][name]
        if row['signature'][name].startswith('*'):
            assert isinstance(value,dict) and 'shape' in value,(name,value)
            offset=(offset+255)&~255
            if name in ('Q_Extend','K_Extend','V_Extend','O_Extend'):
                assert value['dtype']=='torch.bfloat16',(name,value)
                size=(1+sum((d-1)*s for d,s in zip(value['shape'],value['stride'])))*2
                fill=0x3f80 if name=='V_Extend' else 0x7fc1 if name=='O_Extend' else 0
            else:
                assert (is_copy and name.startswith(('source','dest'))) or name in ('qo_indptr','kv_indptr','kv_indices','K_Buffer','V_Buffer','window_kv_offset_ptr','Aux0'),name
                size=256;fill=0
            buffers[name]={'offset':offset,'bytes':size,'fill_bf16':fill,**value}
            bindings.append((p['offset'],p['size'],offset,True,name))
            offset+=size
        else:
            assert p['size']<=8 and len(bytes.fromhex(p['hex']))==p['size'],p
            bindings.append((p['offset'],p['size'],int(value) if is_copy else int.from_bytes(bytes.fromhex(p['hex']),'little'),False,name))
    assert offset<8*1024*1024,offset
    host_bytes=1<<(offset-1).bit_length()
    output=None if is_copy else buffers['O_Extend']
    if not is_copy:assert output['stride']==[2048,128,1] and output['shape']==[128,16,128],output
    template={'qmd_template':json.loads((REPO/'docs/kernels/stock-abi.json').read_text())['qmd_hex']}
    q=bytes.fromhex(template['qmd_template'])
    for hi,lo,v in [(1136,1128,row['registers']), (1162,1152,(1024+row['shared']+127)//128),
                    (1279,1248,row['grid'][0]),(1295,1280,row['grid'][1]),(1327,1312,row['grid'][2]),
                    (1103,1088,row['block'][0]),(1119,1104,row['block'][1]),(1127,1120,row['block'][2])]:
        q=field(q,hi,lo,v)
    if 1024+row['shared']>16384:
        policy=json.loads((REPO/'serve/gpu-l1/throughput/shared-policies.json').read_text())['large']
        for hi,lo,key in [(1168,1163,'min'),(1174,1169,'max'),(1180,1175,'target')]:
            q=field(q,hi,lo,policy[key])
    const=sections['.nv.constant0.'+entry]['data']
    assert len(const)<=2048 and all(0x380+o+n<=2048 for o,n,_,_,_ in bindings)
    out=BASE/'native/init/modelos_l1'
    lines=['#define L1_LAUNCH_IS_QWEN 0','#define L1_LAUNCH_IS_OPTIM 0','#define L1_LAUNCH_IS_PARALLEL 0']
    for name,data in [('production_code',code),('production_constant',const)]:
        lines.append('static const unsigned char '+name+'[]={'+','.join(map(str,data))+'};')
    lines.append('static const struct l1_launch_node graph_nodes[]={{.name="%s",.code=production_code,.constant=production_constant,.code_bytes=sizeof(production_code),.constant_bytes=sizeof(production_constant),.registers=%d,.shared_bytes=%d,.next=-1,.qmd={%s}}};'%(entry,row['registers'],row['shared'],','.join(map(str,struct.unpack('<96I',q)))))
    (out/'l1-launch.h').write_text('\n'.join(lines)+'\n')
    fixture=['static NV_STATUS production_fixture(struct executor *c) {',
             'unsigned char *host=c->r->host.cpu;unsigned char cb[2048];',
             'if(c->r->host.bytes<%d)return NV_ERR_INVALID_ARGUMENT;'%host_bytes,
             'memset(host+0x100000,0,%d);'%(host_bytes-0x100000)]
    for name,b in buffers.items():
        if b['fill_bf16']:
            fixture.append('for(unsigned i=0;i<%d;i++)((NvU16*)(host+%d))[i]=%d;'%(b['bytes']//2,b['offset'],b['fill_bf16']))
    qo=0 if is_copy else buffers['qo_indptr']['offset']
    if not is_copy:assert buffers['qo_indptr']['dtype']=='torch.int64'
    if is_copy:
        for i in range(3):fixture.append('for(unsigned j=0;j<32;j++)((NvU64*)(host+%d))[j]=j*3+7;'%buffers['source%d'%i]['offset'])
    fixture+=[';' if is_copy else '((NvU64*)(host+%d))[1]=128;'%qo,
              'memcpy(cb,host+0x60000,sizeof(cb));']
    for o,n,v,pointer,name in bindings:
        expression='c->r->host.gpu+%d'%v if pointer else str(v)+'ULL'
        fixture.append('{NvU64 value=%s;memcpy(cb+%d,&value,%d);} /* %s */'%(expression,0x380+o,n,name))
    fixture_start=len(fixture)
    fixture+=['store(c,0x60000,cb,sizeof(cb));wmb();',
              'for(unsigned repeat=0;repeat<3;repeat++){',
              'NvU64 start=ktime_get_ns();NvU32 completion=submit(c,0,true);NV_STATUS s=wait_counter(release_ptr(c),completion);if(s!=NV_OK)return s;',
              'for(unsigned i=0;i<262144;i++)if(READ_ONCE(((NvU16*)(host+%d))[i])!=0x3f80){pr_err("L1_PRODUCTION_BAD index=%%u got=%%x\\n",i,((NvU16*)(host+%d))[i]);return NV_ERR_INVALID_DATA;}'%(0 if is_copy else output['offset'],0 if is_copy else output['offset']),
              'pr_info("L1_PRODUCTION_PREFILL_PASS repeat=%u tokens=128 heads=16 dim=128 words=262144 cpl=0 mm=none no_libcuda=1 elapsed_ns=%llu\\n",repeat,ktime_get_ns()-start);',
              '}return NV_OK;}']
    if is_copy:
        # Replace only the operator-specific verification, retaining the common
        # launch path and exact production instruction/parameter ABI.
        checks=[]
        for i in range(3):
            checks.append('for(unsigned j=0;j<32;j++)if(READ_ONCE(((NvU64*)(host+%d))[j])!=j*3+7)return NV_ERR_INVALID_DATA;'%buffers['dest%d'%i]['offset'])
        fixture[fixture_start+3:fixture_start+5]=checks+['pr_info("L1_PRODUCTION_COPY_PASS repeat=%u words=96 cpl=0 mm=none no_libcuda=1 elapsed_ns=%llu\\n",repeat,ktime_get_ns()-start);']
    (out/'l1-production-fixture.h').write_text('\n'.join(fixture)+'\n')
    original=(Path('/workspaces/src/linux-serve/init/modelos_l1/launch.c')).read_text()
    new=original.replace('NvU32 cb[256]={0}','NvU32 cb[512]={0}')
    new=new.replace('field(q,1199,1184,0);field(q,1215,1200,0);','field(q,1199,1184,0);field(q,1215,1200,100);')
    marker=' push[words++]=0x20022000|(0x7b0/4);'
    assert marker in new
    new=new.replace(marker,' NvU64 tls=c->r->local.gpu+0x200000;\n push[words++]=0x20022000|(0x790/4);push[words++]=tls>>32;push[words++]=(NvU32)tls;\n push[words++]=0x20032000|(0x2e4/4);push[words++]=0;push[words++]=0x4b0000;push[words++]=0x55;\n'+marker)
    new=new.replace('#if L1_LAUNCH_IS_OPTIM\n','#include "l1-production-fixture.h"\n#if L1_LAUNCH_IS_OPTIM\n',1)
    old='s=smoke(c,0,3);if(s==NV_OK)pr_info("L1_GRAPH_PASS launches=3 nodes=3 words=96 cpl=0 mm=none no_libcuda=1\\n");'
    assert old in new
    new=new.replace(old,'s=production_fixture(c);')
    replace_source('launch.c',original,new)
    original=Path('/workspaces/src/linux-serve/init/modelos_l1/replay.c').read_text()
    old='if(IS_ENABLED(CONFIG_MODELOS_L1_LAUNCH))c->resources[L1_HOST_BYTES].value=0x100000;'
    assert old in original
    replace_source('replay.c',original,original.replace(old,old.replace('0x100000',hex(host_bytes))).replace('if(size<=0x200000)memset_io((void __iomem *)m->cpu,0,size);','memset_io((void __iomem *)m->cpu,0,min_t(NvU64,size,0x200000));'))
    plan_path=out/'l1-plan.h'
    plan=plan_path.read_text()
    before='.gpu={.slot=L1_GPU_BIAS,.field=0,.add=16777216ULL}'
    after='.gpu={.slot=L1_GPU_BIAS,.field=0,.add=67108864ULL}'
    assert plan.count(before)==1
    plan=plan.replace(before,after)
    local_old='.gpu={.slot=L1_GPU_BIAS,.field=0,.add=33554432ULL},.size={.slot=-1,.add=2097152ULL}'
    local_new='.gpu={.slot=L1_GPU_BIAS,.field=0,.add=268435456ULL},.size={.slot=-1,.add=536870912ULL}'
    assert plan.count(local_old)==1
    plan_path.write_text(plan.replace(local_old,local_new))
    (BASE/'plan.patch').write_text(''.join(difflib.unified_diff(plan.splitlines(True),plan_path.read_text().splitlines(True),fromfile='a/l1-plan.h',tofile='b/l1-plan.h',n=0)))
    manifest={'entry':entry,'source_launch':source_row,'fixture_launch':row,'fixture_marker':'L1_PRODUCTION_COPY_PASS' if is_copy else 'L1_PRODUCTION_PREFILL_PASS','bindings':bindings,'buffers':buffers,
              'cubin':str(cubin),'cubin_sha256':hashlib.sha256(cubin.read_bytes()).hexdigest(),
              'compiler_cubin':str(compiler_cubin),'compiler_cubin_sha256':row['cubin_sha256'],
              'driver_containers':launch['module_hashes'],'entry_payload_sha256':launch['entry_payload_hashes'][0],
              'local_memory':{'high_shift4':100,'non_throttled_c':0x55,'per_tpc_bytes':0x4b0000,'allocation_bytes':0x20000000,'gpu_base':0x10000000,'tls_offset':0x200000,'evidence':'stock control events.bin, actual QMD and methods 0x790/0x2e4; no kernel edit'},
              'host_bytes':host_bytes,'host_gpu_base':0x4000000,
              'address_plan_change':'host arena moved from 0x1000000; growing it in place overlaps recorded error memory at 0x1100000',
              'text_sha256':hashlib.sha256(code).hexdigest(),'kernel_patch':'none',
              'fixture':'3 x 32 int64 copy, input[i]=3*i+7; compare every output' if is_copy else 'Q=K=0,V=1,prefix length=0,causal 128-token B1; all outputs exactly BF16 1',
              'scope':'arithmetic/loader fixture, not a Qwen serving path or token gate',
              'qmd_resource_template':'recorded stock production prefill QMD; native runtime rebuilds addresses, dependencies and release controls',
              'base_source_sha256':{n:hashlib.sha256((Path('/workspaces/src/linux-serve/init/modelos_l1')/n).read_bytes()).hexdigest() for n in ('launch.c','replay.c')},
              'kernel_only_source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/workspaces/src/linux-serve',text=True).strip()}
    (REPO/'docs/kernels/native-binding.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('KERNEL_NATIVE_BOUND',entry,manifest['cubin_sha256'],len(params),offset)

if __name__=='__main__':
    main()
