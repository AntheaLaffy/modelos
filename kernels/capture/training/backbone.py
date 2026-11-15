"""Execute and export a reusable dense backbone adjoint on the native tape."""
from functools import partial
import copy
import json
import math
from pathlib import Path


def run(config,output):
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config
    from eval.result import source_identity
    from kernels.capture.training.head_backward import validate_config,TOLERANCE
    from kernels.capture.training.loss_backward import export,save_tensor
    from kernels.capture.training.projection_backward import layer_derivative
    from kernels.capture.training.reference import versions,write

    mode=validate_config(config)
    image=json.loads(Path(mode['image']).read_text());geometry=image['configuration']
    state_path=Path(mode['state']);state=json.loads(state_path.read_text())
    receipt=json.loads(Path(mode['inputs_receipt']).read_text());saved=receipt['saved_layout']
    tensors={t['name']:t for t in image['layout']['tensors']}
    hidden=geometry['hidden_size'];layers=geometry['num_hidden_layers']
    rows=Path(mode['gradient']).stat().st_size//(2*hidden)
    qwidth=geometry['num_attention_heads']*geometry['head_dim']
    kvwidth=geometry['num_key_value_heads']*geometry['head_dim'];packed=qwidth+2*kvwidth
    rank=next(p['padded_shape'][0] for p in state['parameters'] if p['matrix']=='a')
    legacy_bytes=rows*(hidden+2*rank)*2
    raw_view=next(v for v in receipt['views'] if v['name']=='raw_qkv_layers')
    saved_by_name={v['name']:v for v in saved['views']}
    settings=dict(scale=state['alpha']/state['rank'],query_width=qwidth,key_width=kvwidth)
    dimensions=dict(query_heads=geometry['num_attention_heads'],key_value_heads=geometry['num_key_value_heads'],head_dim=geometry['head_dim'])
    output=Path(output);output.mkdir()
    result=dict(pass_=False,packages=versions(),boundary='Complete dense backbone adjoint on the actual native forward tape, from native final-norm Gradient through all trainable Q/V adapters. Native execution, optimizer update and loss curve pending.')
    try:
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        def read(path,offset,shape,dtype=torch.bfloat16):
            count=math.prod(shape);element=4 if dtype==torch.float32 else 2
            mapped=torch.from_file(str(path),shared=False,size=offset//element+count,dtype=dtype)
            return mapped[offset//element:].reshape(shape).cuda()
        rope_offset=image['layout']['rope_offset']
        rope=read(mode['payload'],rope_offset,(rows,geometry['head_dim']),torch.float32)
        def arguments_for(layer,upstream):
            args=[];names=[];operands={}
            def add(name,value,source,offset=0,dependency=None):
                args.append(value);names.append(name);operands[name]=(source,offset,dependency)
            base=layer*legacy_bytes
            for name,offset,shape in [('hidden',base,(rows,hidden)),('query_z',base+rows*hidden*2,(rows,rank)),('value_z',base+rows*(hidden+rank)*2,(rows,rank))]:
                add(name,read(mode['inputs'],offset,shape),'MOS_TRAINING_TAPE',offset)
            def weight(name,suffix):
                tensor=tensors[f'model.layers.{layer}.'+suffix]
                add(name,read(mode['payload'],tensor['offset'],tensor['shape']),'MOS_TRAINING_WEIGHT',tensor['offset'])
            weight('qkv_weight','self_attn.qkv_proj.weight')
            parameters={p['matrix']+p['target']:p for p in state['parameters'] if p['layer']==layer}
            for name,key in [('query_a','aq'),('query_b','bq'),('value_a','av'),('value_b','bv')]:
                parameter=parameters[key]
                add(name,read(state_path.parent/state['payload']['file'],parameter['offset'],parameter['padded_shape']),'MOS_TRAINING_PARAMETER',parameter['offset'])
            add('upstream',upstream,'MOS_TRAINING_NORM_GRADIENT' if layer==layers-1 else 'MOS_TRAINING_PROGRAM_GRADIENT',0,None if layer==layers-1 else f'backbone_layer_{layer+1}')
            raw_offset=layer*rows*packed*2
            add('raw',read(mode['raw_inputs'],raw_offset,(rows,packed)),'MOS_TRAINING_TAPE',raw_view['offset']+raw_offset)
            for name in ('rotated_qkv','input_hidden','input_residual','post_hidden','post_residual','gate_up'):
                view=saved_by_name[name];offset=layer*saved['layer_bytes']+view['offset']
                add(name,read(mode['saved_inputs'],offset,view['shape']),'MOS_TRAINING_TAPE',saved['offset']+offset)
            for name,suffix in [('down_weight','mlp.down_proj.weight'),('gate_up_weight','mlp.gate_up_proj.weight'),('output_weight','self_attn.o_proj.weight'),('post_norm_weight','post_attention_layernorm.weight'),('input_norm_weight','input_layernorm.weight'),('query_weight','self_attn.q_norm.weight'),('key_weight','self_attn.k_norm.weight')]:weight(name,suffix)
            add('rope',rope,'MOS_TRAINING_WEIGHT',rope_offset)
            operands['projection_gradient']=('MOS_TRAINING_OUTPUT',0,None)
            metadata=dict(layer=layer,operands=operands,output_buffer='projection_gradient',receipt=f'BACKBONE_{layer}',
                kernel_role='first_layer_backward' if layer==0 else 'layer_backward')
            return tuple(args),tuple(names),metadata
        functions={kind:partial(layer_derivative,settings=settings,dimensions=dimensions,epsilon=geometry['rms_norm_eps'],include_input_norm=(kind=='layer')) for kind in ('layer','first')}
        compiled={kind:torch.compile(function,fullgraph=True,dynamic=False) for kind,function in functions.items()}
        upstream=read(mode['gradient'],0,(rows,hidden));eager_upstream=upstream
        save_tensor(output/'native-upstream.bf16',upstream)
        descriptions={};metadata=[];elements=different=failures=nonfinite=0;maximum=0.0;repeated_exact=True
        layout=[];cursor=0
        for name,shape in [('hidden',(rows,hidden)),('query_a',(rank,hidden)),('query_b',(qwidth,rank)),('value_a',(rank,hidden)),('value_b',(kvwidth,rank))]:
            size=math.prod(shape)*2;layout.append(dict(name=name,offset=cursor,bytes=size,shape=list(shape)));cursor+=size
        def append(stream,value):
            for part in value.detach().reshape(-1).split(1<<19):stream.write(part.contiguous().view(torch.uint16).cpu().numpy().tobytes())
        with compiler_config.patch(emulate_precision_casts=True,compile_threads=1,use_static_cuda_launcher=False,use_fast_triton_launcher=False,max_autotune=True,max_autotune_gemm_backends='TRITON',
                **{'triton.enable_persistent_tma_matmul':False,'triton.enable_host_side_tma':False,'triton.use_block_ptr':False,'triton.num_decompose_k_splits':0}), (output/'backbone-cuda.bf16').open('wb') as cuda_file,(output/'backbone-reference.bf16').open('wb') as reference_file:
            for layer in reversed(range(layers)):
                kind='first' if layer==0 else 'layer'
                arguments,names,entry=arguments_for(layer,upstream)
                eager_arguments=(*arguments[:8],eager_upstream,*arguments[9:])
                expected=functions[kind](*eager_arguments)
                previous=set(codecache.PyCodeCache.modules)
                actual=compiled[kind](*arguments);torch.cuda.synchronize()
                if kind not in descriptions:
                    directory=output/kind;directory.mkdir()
                    description,repeated=export(codecache,previous,compiled[kind],arguments,directory,input_names=names,output_name='projection_gradient')
                    repeated_exact &= bool(torch.equal(actual,repeated))
                    descriptions[kind]=dict(description,producer_commit=source_identity()['commit'],output_layout=layout)
                error=(actual.float()-expected.float()).abs();finite=torch.isfinite(actual)&torch.isfinite(expected)
                valid=finite&(error<=TOLERANCE['absolute']+TOLERANCE['relative']*expected.float().abs())
                elements+=actual.numel();different+=int((actual!=expected).sum());failures+=int((~valid).sum());nonfinite+=int((~finite).sum())
                observed=float(error.max());maximum=max(maximum,observed) if math.isfinite(observed) else float('nan')
                append(cuda_file,actual);append(reference_file,expected)
                metadata.append(entry)
                upstream=actual[0,:rows*hidden].reshape(rows,hidden).clone()
                eager_upstream=expected[0,:rows*hidden].reshape(rows,hidden).clone()
        comparison=dict(elements=elements,mismatches=different,mismatch_rate=different/elements if elements else None,failures=failures,nonfinite=nonfinite,max_absolute=maximum if math.isfinite(maximum) else None,tolerance=TOLERANCE)
        for kind,description in descriptions.items():
            write(output/kind/(kind+'.json'),dict(description,comparison=comparison))
        manifest=dict(format='modelos-backbone-adjoint-v1',producer_commit=source_identity()['commit'],image_producer_commit=image['producer_commit'],state_producer_commit=state['producer_commit'],
            input_producer_commit=source_identity()['commit'] if config.get('after_modelos') else mode['producer_commit'],layers=metadata,
            variants={kind:dict(directory=kind,description=kind+'.json',role='first_layer_backward' if kind=='first' else 'layer_backward') for kind in descriptions},
            output_layout=layout,output_bytes=layers*cursor,logical_parameter_elements=state['logical_parameters'],comparison=comparison,repeated_exact=repeated_exact,
            boundary='All-layer adjoint on actual native activations. Layer zero stops at normalized embedding input because embedding weights are frozen. Every layer returns four padded trainable parameter gradients; no native parameter update or loss curve claimed.')
        write(output/'backbone.json',manifest)
        result.update(pass_=True,comparison=comparison,repeated_exact=repeated_exact,layers=layers,logical_parameter_elements=state['logical_parameters'],programs=sum(d['programs'] for d in descriptions.values()),
            artifacts={str(p.relative_to(output)):None for p in output.rglob('*') if p.is_file()})
        write(output/'done.json',result);return result
    except BaseException as error:
        result.update(error=repr(error),artifacts={str(p.relative_to(output)):None for p in output.rglob('*') if p.is_file()})
        write(output/'done.json',result);raise


def native_programs(directory):
    """Instantiate logical layer groups with shared compiled kernel roles."""
    from kernels.capture.training.loss_image import program_description
    directory=Path(directory);evidence=json.loads((directory/'backbone.json').read_text())
    variants={kind:program_description(directory/info['directory'],info['description']) for kind,info in evidence['variants'].items()}
    programs=[]
    for layer in evidence['layers']:
        description=copy.deepcopy(variants['first' if layer['layer']==0 else 'layer'])
        description.update(layer)
        programs.append((f"backbone_layer_{layer['layer']}",description))
    return programs


def prepare(source,compiled,output):
    from kernels.capture.training.loss_image import _assemble,_compiled_module,compiler_roles
    compiled=Path(compiled);evidence=json.loads((compiled/'backbone.json').read_text())
    modules=[]
    for variant in evidence['variants'].values():
        directory=compiled/variant['directory'];description=json.loads((directory/variant['description']).read_text())
        roles=compiler_roles(description,variant['role'])
        calls={call['program']:call for call in description['observed_calls']}
        modules.extend(_compiled_module(directory,description,call,roles[index]) for index,call in calls.items())
    return _assemble(source,output,modules,dict(backbone_programs=dict(compiled=str(compiled),producer_commit=evidence['producer_commit'])))


def collect(vm,probe,log):
    """Read fenced layer extents in logical order and compare without a layout gate."""
    import filecmp
    import re
    import shutil
    from kernels.capture.training.backward import metrics_files
    mode=probe['backbone_gradient'];root=Path(mode['compiled'])
    evidence=json.loads((root/'backbone.json').read_text())
    rows=re.findall(r'M7_TRAINING_BACKBONE_(\d+)_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=(\d+) width=(\d+) dtype=BF16 retained_ram=1 compute_fenced=1',log)
    extents=[dict(layer=int(layer),physical=int(address,16),bytes=int(size)) for layer,address,size,_,_ in rows]
    result=dict(pass_=True,completed=False,layers=len(extents),extents=extents,
        boundary='Native all-layer backbone on owner-leased operands, separately fenced and retired layer Gradients. No optimizer transition or loss curve claimed.')
    if not extents:return result
    contiguous=all(a['physical']+a['bytes']==b['physical'] for a,b in zip(extents,extents[1:]))
    result['contiguous_receipt']=contiguous
    path=vm.run_dir/'training-backbone-gradient.bf16';size=sum(row['bytes'] for row in extents)
    reads=[dict(physical=extents[0]['physical'],bytes=size,file=path)] if contiguous else [
        dict(physical=row['physical'],bytes=row['bytes'],file=vm.run_dir/('training-backbone-layer-'+str(row['layer'])+'.bf16'))
        for row in extents]
    result['readbacks']=[]
    for read in reads:
        reply=vm.qmp('human-monitor-command',{'command-line':f'pmemsave 0x{read["physical"]:x} {read["bytes"]} {json.dumps(str(read["file"]))}'})
        result['readbacks'].append(dict(physical=read['physical'],bytes=read['bytes'],file=read['file'].name,
            observed_bytes=read['file'].stat().st_size,qmp_reply=reply))
    if not contiguous:
        with path.open('wb') as output:
            for read in reads:
                with read['file'].open('rb') as source:shutil.copyfileobj(source,output,1<<20)
    comparison=metrics_files(path,root/'backbone-reference.bf16',evidence['comparison']['tolerance'])
    result.update(file=path.name,bytes=size,comparison=comparison,completed=path.stat().st_size==evidence['output_bytes'] and len(extents)==len(evidence['layers']) and all(row['observed_bytes']==row['bytes'] for row in result['readbacks']),
        native_cuda_exact=filecmp.cmp(path,root/'backbone-cuda.bf16',shallow=False),
        upstream_gradient_input_exact=filecmp.cmp(vm.run_dir/'training-final-norm-gradient.bf16',root/'native-upstream.bf16',shallow=False),
        logical_parameter_elements=evidence['logical_parameter_elements'],compute_fenced=True,readback_fenced=True,
        mmu_retired=all(f'M7_TRAINING_BACKBONE_{row["layer"]}_GRADIENT_RETIRED' in log for row in extents),
        producer_commit=evidence['producer_commit'])
    (vm.run_dir/'training-backbone-gradient.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
