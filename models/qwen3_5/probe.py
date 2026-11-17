# SPDX-License-Identifier: MIT
"""Capture original post-load linear specializations at an explicit row count.

The stock engine owns loading, transforms, methods, CUDA and graph capture.
This offline producer calls its existing methods; it adds no GPU arithmetic.
"""
import json
from pathlib import Path


def selection(model,prefixes):
    """One actual loaded module for each method/storage/geometry variant."""
    import torch
    selected={}
    for name,module in model.named_modules():
        if not any(name.startswith(prefix) for prefix in prefixes):continue
        method=getattr(module,'quant_method',None);weight=getattr(module,'weight',None)
        if not callable(getattr(method,'apply',None)) or not isinstance(weight,torch.Tensor) or weight.ndim!=2:continue
        inner=next((getattr(module,field) for field in ('input_size_per_partition','input_size','embedding_dim')
                    if isinstance(getattr(module,field,None),int)),None)
        if inner is None:raise ValueError('Loaded original linear lacks declared input size: '+name)
        key=(type(method).__module__,type(method).__name__,str(weight.dtype),tuple(weight.shape),tuple(weight.stride()),inner)
        if key not in selected:selected[key]=dict(name=name,module=module,method=method,inner=inner,names=[])
        selected[key]['names'].append(name)
    if not selected:raise ValueError('No original loaded linear modules selected')
    return list(selected.values())


def tensor_view(name,tensor):
    count=1+sum((n-1)*s for n,s in zip(tensor.shape,tensor.stride()))
    return dict(name=name,address=tensor.data_ptr(),bytes=count*tensor.element_size(),
                shape=list(tensor.shape),stride=list(tensor.stride()),dtype=str(tensor.dtype))


def payload(path,tensor,*,chunk_bytes=8<<20):
    """Write logical sample bytes without a second full-size Python copy."""
    import torch
    if chunk_bytes<=0:raise ValueError('Sample chunk size must be positive')
    value=tensor.detach().to(device='cpu').contiguous()
    raw=memoryview(value.view(torch.uint8).numpy()).cast('B')
    with Path(path).open('xb') as stream:
        for at in range(0,len(raw),chunk_bytes):stream.write(raw[at:at+chunk_bytes])
    return value


def capture(model,root,*,rows,prefixes,phase_file=None):
    import torch
    if rows<=0:raise ValueError('Source row count must be positive')
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    phase=Path(phase_file) if phase_file is not None else root.parent/'phase';previous=phase.read_text();cases=[]
    report=dict(format='modelos-original-linear-variants-v1',complete=False,rows=rows,cases=cases,
        boundary='Original loaded quant_method.apply, captured at selected row count; input/output samples and tensor identities only, no second weight export or native inference')
    manifest=root/'linears.json'
    def save():manifest.write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        with torch.inference_mode():
            for i,item in enumerate(selection(model,prefixes)):
                module,method=item['module'],item['method'];weight=module.weight
                x=torch.full((rows,item['inner']),0.125,dtype=torch.bfloat16,device=weight.device)
                phase.write_text(f'linear-B{rows}-I{i}-warmup')
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):result=method.apply(module,x,None)
                torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
                del result
                graph=torch.cuda.CUDAGraph();tag=f'linear-B{rows}-I{i}'
                phase.write_text(tag+'-template')
                with torch.cuda.graph(graph,stream=stream):result=method.apply(module,x,None)
                if not isinstance(result,torch.Tensor):raise ValueError('Original linear returned another output type: '+item['name'])
                case=dict(name=item['name'],equivalent_modules=item['names'],method=type(method).__module__+'.'+type(method).__name__,
                          template_phase=tag+'-template',input=tensor_view('input',x),output=tensor_view('output',result),
                          tensors=[],samples=[],repeat_mismatches=None)
                for leaf,tensor in [*module.named_parameters(recurse=False,remove_duplicate=False),
                                    *module.named_buffers(recurse=False,remove_duplicate=False),*vars(module).items()]:
                    if isinstance(tensor,torch.Tensor) and tensor.numel():
                        name=item['name']+'.'+leaf
                        if not any(v['name']==name for v in case['tensors']):case['tensors'].append(tensor_view(name,tensor))
                payload(root/(tag+'-input.bin'),x)
                samples=[]
                for repeat in range(2):
                    phase.write_text(tag+f'-R{repeat}');graph.replay();torch.cuda.synchronize()
                    filename=tag+f'-output{repeat}.bin';samples.append(payload(root/filename,result))
                    case['samples'].append(filename)
                case['repeat_mismatches']=int(torch.count_nonzero(samples[0]!=samples[1]).item())
                case['output_elements']=samples[0].numel();case['nonfinite']=[int(torch.count_nonzero(~torch.isfinite(s)).item()) for s in samples]
                cases.append(case);save()
                del graph,result,x,samples,stream
        report['complete']=True;save()
        print('MODELOS_LINEAR_CAPTURE complete variants=%d rows=%d'%(len(cases),rows),flush=True)
        return report
    except Exception as error:
        report['error']=repr(error);save();raise
    finally:
        phase.write_text(previous)
