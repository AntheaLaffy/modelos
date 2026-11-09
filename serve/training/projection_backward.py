"""Compile the frozen QKV and trainable adapter adjoint from native tape values."""
from functools import partial
import json
from pathlib import Path


def projection(x, zq, zv, weight, aq, bq, av, bv, *, scale, query_width, key_width):
    """Use saved native z for B's gradient and its linear adjoint for x/A."""
    import torch
    base=torch.mm(x,weight.T)
    def delta(a,b,saved):
        linear=torch.mm(x,a.T)
        # The tape supplies the actual forward value. Its tangent remains the
        # linear map's tangent, without recomputing or substituting activations.
        z=saved+(linear-linear.detach())
        return torch.mm(z,b.T)
    query=(base[:,:query_width].float()+scale*delta(aq,bq,zq).float()).to(x.dtype)
    value=(base[:,query_width+key_width:].float()+scale*delta(av,bv,zv).float()).to(x.dtype)
    return torch.cat((query,base[:,query_width:query_width+key_width],value),dim=-1)


def derivative(x,zq,zv,weight,aq,bq,av,bv,upstream,**settings):
    import torch
    _,pullback=torch.func.vjp(lambda x,aq,bq,av,bv:projection(x,zq,zv,weight,aq,bq,av,bv,**settings),x,aq,bq,av,bv)
    return torch.cat([part.reshape(-1) for part in pullback(upstream)]).reshape(1,-1)


def run(config,output):
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config
    from serve.eval.result import source_identity
    from serve.training.attention_backward import comparison
    from serve.training.head_backward import validate_config,TOLERANCE
    from serve.training.loss_backward import export,save_tensor
    from serve.training.reference import recipe,versions,write

    mode=validate_config(config)
    image=json.loads(Path(mode['image']).read_text())
    state_path=Path(mode['state'])
    state=json.loads(state_path.read_text())
    geometry=image['configuration']
    layer=geometry['num_hidden_layers']-1
    records=[p for p in state['parameters'] if p['layer']==layer]
    parameters={p['matrix']+p['target']:p for p in records}
    weight=next(t for t in image['layout']['tensors'] if t['name']==f'model.layers.{layer}.self_attn.qkv_proj.weight')
    packed_width,hidden_width=weight['shape']
    rows=Path(mode['gradient']).stat().st_size//(2*packed_width)
    rank=parameters['aq']['padded_shape'][0]
    layer_bytes=rows*(hidden_width+2*rank)*2
    tape_offset=layer*layer_bytes
    settings=dict(scale=state['alpha']/state['rank'],query_width=geometry['num_attention_heads']*geometry['head_dim'],key_width=geometry['num_key_value_heads']*geometry['head_dim'])
    output=Path(output);output.mkdir()
    result=dict(pass_=False,packages=versions(),expected_packages=recipe()['packages'],boundary='Stock autograd and compiled QKV/LoRA adjoint on actual native x/z tape, actual native QK norm/RoPE upstream and retained adapter parameters. Native full backbone, parameter update and complete loss curve pending.')
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        def read(path,offset,shape):
            count=1
            for dimension in shape:count*=dimension
            mapped=torch.from_file(str(path),shared=False,size=offset//2+count,dtype=torch.bfloat16)
            return mapped[offset//2:].reshape(shape).cuda()
        x=read(mode['inputs'],tape_offset,(rows,hidden_width))
        zq=read(mode['inputs'],tape_offset+rows*hidden_width*2,(rows,rank))
        zv=read(mode['inputs'],tape_offset+rows*(hidden_width+rank)*2,(rows,rank))
        w=read(mode['payload'],weight['offset'],weight['shape'])
        aq,bq,av,bv=[read(state_path.parent/state['payload']['file'],parameters[name]['offset'],parameters[name]['padded_shape']) for name in ('aq','bq','av','bv')]
        upstream=read(mode['gradient'],0,(rows,packed_width))
        native_forward=read(mode['attention_output'],0,(rows,packed_width))
        leaves=[part.detach().requires_grad_(True) for part in (x,aq,bq,av,bv)]
        eager_forward=projection(leaves[0],zq,zv,w,*leaves[1:],**settings)
        torch.autograd.backward(eager_forward,upstream)
        expected=torch.cat([part.grad.reshape(-1) for part in leaves]).reshape(1,-1)
        arguments=(x,zq,zv,w,aq,bq,av,bv,upstream)
        names=('hidden','query_z','value_z','qkv_weight','query_a','query_b','value_a','value_b','raw_qkv_gradient')
        compiled=torch.compile(partial(derivative,**settings),fullgraph=True,dynamic=False)
        with compiler_config.patch(emulate_precision_casts=True,compile_threads=1,
                use_static_cuda_launcher=False,use_fast_triton_launcher=False,max_autotune=True,max_autotune_gemm_backends='TRITON',
                **{'triton.enable_persistent_tma_matmul':False,'triton.enable_host_side_tma':False,'triton.use_block_ptr':False,'triton.num_decompose_k_splits':0}):
            previous=set(codecache.PyCodeCache.modules)
            actual=compiled(*arguments);torch.cuda.synchronize()
            save_tensor(output/'qkv-reference.bf16',expected)
            save_tensor(output/'qkv-cuda.bf16',actual)
            save_tensor(output/'native-upstream.bf16',upstream)
            save_tensor(output/'qkv-forward.bf16',eager_forward.detach())
            description,repeated=export(codecache,previous,compiled,arguments,output,input_names=names,output_name='projection_gradient')
        cursor=0;layout=[]
        for name,part in zip(('hidden','query_a','query_b','value_a','value_b'),leaves):
            layout.append(dict(name=name,offset=cursor,bytes=part.numel()*2,shape=list(part.shape)))
            cursor+=part.numel()*2
        numeric=comparison(actual,expected,TOLERANCE)
        manifest=dict(format='modelos-qkv-gradient-compiled-v1',producer_commit=source_identity()['commit'],
            input_producer_commit=source_identity()['commit'] if config.get('after_modelos') else mode['producer_commit'],
            image_producer_commit=image['producer_commit'],state_producer_commit=state['producer_commit'],
            weight=weight,parameters={name:dict(parameters[key]) for name,key in zip(('query_a','query_b','value_a','value_b'),('aq','bq','av','bv'))},
            tape=dict(hidden=tape_offset,query_z=tape_offset+rows*hidden_width*2,value_z=tape_offset+rows*(hidden_width+rank)*2),
            output_layout=layout,settings=settings,comparison=numeric,native_forward_comparison=comparison(eager_forward.detach(),native_forward,TOLERANCE),
            repeated_exact=bool(torch.equal(actual,repeated)),**description)
        write(output/'qkv.json',manifest)
        result.update(pass_=True,comparison=numeric,native_forward_comparison=manifest['native_forward_comparison'],repeated_exact=manifest['repeated_exact'],programs=description['programs'],output_layout=layout,
            artifacts={p.name:None for p in output.iterdir() if p.is_file()})
        write(output/'done.json',result)
        return result
    except BaseException as error:
        result.update(error=repr(error),artifacts={p.name:None for p in output.iterdir() if p.is_file()})
        write(output/'done.json',result)
        raise
