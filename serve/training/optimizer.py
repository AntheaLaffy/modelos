"""Compile the pinned PyTorch AdamW pointwise graph for the native interface.

Runs only in the canonical stock CUDA guest. Operations follow torch.optim's
noncapturable, unfused, non-foreach AdamW, preserving each BF16 cast. No GPU
kernel source is authored here; TorchInductor generates the Triton program.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BLOCK = 8192
TOLERANCE = dict(absolute=1e-8, relative=0.01)


def validate_config(config):
    from serve.training.reference import verify

    verify(config)
    return config["optimizer"]


def moment_values(gradient, first, second, settings, step):
    import torch

    beta1, beta2 = settings["betas"]
    first = torch.lerp(first, gradient, 1 - beta1)
    second = torch.addcmul(second * beta2, gradient, gradient, value=1 - beta2)
    denominator = second.sqrt() / ((1 - beta2**step) ** 0.5)
    return first, second, denominator + settings["eps"]


def parameter_value(parameter, first, denominator, settings, step):
    import torch

    parameter = parameter * (1 - settings["lr"] * settings["weight_decay"])
    return torch.addcdiv(parameter, first, denominator,
                        value=-settings["lr"] / (1 - settings["betas"][0] ** step))


def pointwise_moments(packed, settings, step):
    import torch

    _, gradient, first, second = packed.unbind(0)
    return torch.stack(moment_values(gradient, first, second, settings, step))


def pointwise_update(packed, settings, step):
    parameter, first, _, denominator = packed.unbind(0)
    return parameter_value(parameter, first, denominator, settings, step).unsqueeze(0)


def comparison(actual, expected):
    import torch

    a, b = actual.float(), expected.float()
    difference = (a - b).abs()
    valid = torch.isfinite(a) & torch.isfinite(b)
    valid &= difference <= TOLERANCE["absolute"] + TOLERANCE["relative"] * b.abs()
    valid &= (b != 0) | (a == 0)
    result = dict(
        pass_=bool(valid.all()),
        failures=int((~valid).sum()),
        elements=actual.numel(),
        max_absolute=float(difference.max()),
        exact=bool(torch.equal(actual, expected)),
        tolerance=TOLERANCE,
    )
    return result


def native_snapshot(mode, reference, output):
    """Use the retained native Gradients in one unmodified stock AdamW step."""
    import math
    import torch
    from safetensors.torch import save_file
    from serve.training.reference import write

    source=mode['native_gradient']
    state_path=Path(source['state']);state=json.loads(state_path.read_text())
    backbone=json.loads(Path(source['backbone']).read_text())
    receipt=json.loads(Path(source['receipt']).read_text())
    layout={row['name']:row for row in backbone['output_layout']}
    layers={row['layer']:row for row in backbone['layers']}
    layer_offsets={};cursor=0
    for row in receipt['extents']:
        layer_offsets[row['layer']]=cursor;cursor+=row['bytes']
    def read(path, offset, shape):
        path=Path(path);count=math.prod(shape);size=count*2
        capacity=path.stat().st_size
        if offset<0 or offset%2 or offset>capacity or size>capacity-offset:
            raise ValueError('Training tensor exceeds source extent: '+str(path))
        mapped=torch.from_file(str(path),shared=False,size=offset//2+count,dtype=torch.bfloat16)
        return mapped[offset//2:].reshape(shape)
    parameters=[];before={};bindings=[]
    settings=reference['settings']['optimizer']
    for row in state['parameters']:
        name=row['name'];shape=row['shape'];padded=row['padded_shape']
        def logical(path, offset):
            return read(path,offset,padded)[:shape[0],:shape[1]].contiguous().cuda()
        weight=logical(state_path.parent/state['payload']['file'],row['offset'])
        parameter=torch.nn.Parameter(weight);parameters.append(parameter)
        operand=next(name for name,binding in layers[row['layer']]['operands'].items()
            if binding[0]=='MOS_TRAINING_PARAMETER' and binding[1]==row['offset'])
        gradient_offset=layer_offsets[row['layer']]+layout[operand]['offset']
        parameter.grad=logical(source['gradient'],gradient_offset)
        moments=[logical(state_path.parent/state['optimizer_payload']['file'],row['moments'][kind]['offset'])
                 for kind in ['first','second']]
        step=state.get('optimizer_step_observations',{}).get(name,state['step'])
        step_device=parameter.device if settings.get('capturable') or settings.get('fused') else 'cpu'
        before[name+'.before']=parameter.detach().cpu().clone()
        before[name+'.gradient']=parameter.grad.cpu().clone()
        before[name+'.optimizer_before.step']=torch.tensor(float(step))
        before[name+'.optimizer_before.exp_avg']=moments[0].cpu().clone()
        before[name+'.optimizer_before.exp_avg_sq']=moments[1].cpu().clone()
        bindings.append(dict(name=name,parameter=parameter,moments=moments,step=torch.tensor(float(step),device=step_device),
                             gradient_offset=gradient_offset,shape=shape))
    optimizer=torch.optim.AdamW(parameters,**settings)
    for row in bindings:
        optimizer.state[row['parameter']].update(step=row['step'],exp_avg=row['moments'][0],exp_avg_sq=row['moments'][1])
    optimizer.step();torch.cuda.synchronize()
    for row in bindings:
        name=row['name'];parameter=row['parameter'];after=optimizer.state[parameter]
        before[name+'.after']=parameter.detach().cpu().clone()
        for key in ['step','exp_avg','exp_avg_sq']:
            before[name+'.optimizer_after.'+key]=after[key].cpu().clone()
    path=output/'native-step.safetensors';save_file(before,str(path))
    write(output/'native-step.json',dict(source=source,parameters=len(bindings),
        elements=sum(math.prod(row['shape']) for row in bindings),
        bindings=[{key:value for key,value in row.items() if key in ['name','gradient_offset','shape']} for row in bindings],
        input_completed=receipt.get('completed'),
        boundary='One original torch.optim.AdamW CUDA update on actual native all-layer Gradients and retained native initializer weights/moments; stock result for the next native comparison, not a native parameter transition or loss curve'))
    return path


def mutate_moments(gradient, first, second, denominator, settings, step):
    values=moment_values(gradient,first,second,settings,step)
    first.copy_(values[0]);second.copy_(values[1]);denominator.copy_(values[2])
    return denominator


def mutate_parameter(parameter, first, denominator, settings, step):
    parameter.copy_(parameter_value(parameter,first,denominator,settings,step))
    return parameter


def tensor_span(tensor):
    if not tensor.numel():return 0,0
    distances=[(size-1)*stride*tensor.element_size() for size,stride in zip(tensor.shape,tensor.stride())]
    return sum(min(0,d) for d in distances),sum(max(0,d) for d in distances)+tensor.element_size()


def export_mutations(reference, mode, output, step_override=None):
    """Compile direct persistent-Tensor updates on the Image's padded layout."""
    import os
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache,config as compiler_config
    from serve.eval.result import source_identity,save
    from serve.training.reference import versions,write
    output=Path(output);output.mkdir()
    os.link(mode['snapshot'],output/'input.safetensors')
    os.link(mode['native_layout'],output/'parameter-layout.json')
    layout=json.loads(Path(mode['native_layout']).read_text())
    settings=reference['settings']['optimizer'];compiled={};kernels={};names={};cases=[]
    torch.set_num_threads(4)
    def store(path,value):
        with path.open('wb') as stream:
            for part in value.detach().reshape(-1).split(1<<19):
                stream.write(part.cpu().contiguous().view(torch.uint16).numpy().tobytes())
    with compiler_config.patch(emulate_precision_casts=True,compile_threads=1,use_static_cuda_launcher=False,use_fast_triton_launcher=False), safe_open(mode['snapshot'],framework='pt',device='cpu') as snapshot,torch.no_grad():
        for parameter_index,row in enumerate(layout['parameters']):
            prefix=row['name'];shape=tuple(row['shape']);padded=tuple(row['padded_shape'])
            def thin(value):return value[:shape[0],:shape[1]]
            def full(value):
                result=torch.zeros(padded,dtype=torch.bfloat16,device='cuda')
                thin(result).copy_(value.cuda());return result
            state={name:full(snapshot.get_tensor(prefix+suffix)) for name,suffix in [
                ('parameter','.before'),('gradient','.gradient'),('first','.optimizer_before.exp_avg'),('second','.optimizer_before.exp_avg_sq')]}
            state['denominator']=torch.zeros_like(state['parameter'])
            step=snapshot.get_tensor(prefix+'.optimizer_after.step').item() if step_override is None else step_override
            if step_override is None:
                expected={name:full(snapshot.get_tensor(prefix+suffix)) for name,suffix in [
                    ('parameter','.after'),('first','.optimizer_after.exp_avg'),('second','.optimizer_after.exp_avg_sq')]}
            else:
                # Exercise this recipe Step's bias correction against original
                # AdamW. These fixed example Gradients establish a Program ABI,
                # never a replacement for each live native Step's Gradients.
                parameter=torch.nn.Parameter(thin(state['parameter']).clone())
                parameter.grad=thin(state['gradient']).clone()
                optimizer=torch.optim.AdamW([parameter],**settings)
                optimizer.state[parameter].update(step=torch.tensor(float(step-1)),
                    exp_avg=thin(state['first']).clone(),exp_avg_sq=thin(state['second']).clone())
                optimizer.step();torch.cuda.synchronize()
                after=optimizer.state[parameter]
                expected=dict(parameter=full(parameter),first=full(after['exp_avg']),second=full(after['exp_avg_sq']))
            denominator=thin(expected['second']).sqrt()/((1-settings['betas'][1]**step)**0.5)
            expected['denominator']=full(denominator+settings['eps'])
            for stage,active,written,function in [
                ('moments',['gradient','first','second','denominator'],['first','second','denominator'],mutate_moments),
                ('update',['parameter','first','denominator'],['parameter'],mutate_parameter)]:
                key=(stage,shape,padded,step)
                if key not in compiled:
                    compiled[key]=torch.compile(lambda *args,function=function,step=step:function(*args,settings,step),fullgraph=True,dynamic=False)
                    names[key]=stage+'_'+str(sum(name.startswith(stage+'_') for name in kernels))
                artifact=names[key];call=compiled[key]
                previous=set(codecache.PyCodeCache.modules)
                saved={name:state[name].clone() for name in active} if artifact not in kernels else None
                call(*(thin(state[name]) for name in active));torch.cuda.synchronize()
                if artifact not in kernels:
                    kernels[artifact]=extract(codecache,call,tuple(thin(saved[name]) for name in active),output,artifact,previous,
                        elements=shape[0]*shape[1],input_views=saved)
                    kernels[artifact]['written_buffers']=written
                    kernels[artifact]['buffer_views']={name:dict(shape=list(padded),bytes=value.numel()*value.element_size()) for name,value in saved.items()}
                index=len(cases);checks={}
                for name in written:
                    actual=state[name].cpu();target=expected[name].cpu();checks[name]=comparison(actual,target)
                    store(output/('native-adam-'+str(index)+'-'+name+'-cuda.bf16'),actual)
                    store(output/('native-adam-'+str(index)+'-'+name+'-reference.bf16'),target)
                cases.append(dict(index=index,parameter_index=parameter_index,parameter=prefix,stage=stage,kernel=artifact,
                    step=step,shape=list(shape),padded_shape=list(padded),written_buffers=written,comparison=checks))
                save(output/'native-adam-cases.json',dict(cases=cases))
    manifest=dict(format='modelos-adamw-mutation-v1',producer_commit=source_identity()['commit'],reference_producer_commit=mode['producer_commit'],
        reference_snapshot=str(output/'input.safetensors'),parameter_layout=str(output/'parameter-layout.json'),parameters=layout['parameters'],
        settings=settings,packages=versions(),expected_packages=reference.get('packages'),kernels=kernels,cases=cases,tolerance=TOLERANCE,
        boundary='Compiler-authored in-place parameter/moment/denominator programs on the native padded Tensor layout. Inputs and stock expected updates come from the completed actual-native-gradient AdamW snapshot. No native optimizer transition or loss curve yet.')
    write(output/'native-adam.json',manifest)
    checks=[check for case in cases for check in case['comparison'].values()]
    done=dict(pass_=True,comparison_pass=all(check['pass_'] for check in checks),cases=len(cases),kernel_count=len(kernels),
        exact_buffers=sum(check['exact'] for check in checks),buffers=len(checks),max_absolute=max(check['max_absolute'] for check in checks),
        artifacts={path.name:None for path in output.iterdir() if path.is_file()},boundary=manifest['boundary'])
    write(output/'done.json',done);return done



def export_recipe_mutations(reference, mode, output):
    """Compile the optimizer coefficients used by each Step of one recipe."""
    from serve.eval.result import source_identity
    from serve.training.reference import write
    output=Path(output);output.mkdir()
    steps=[]
    manifest=dict(format='modelos-adamw-recipe-programs-v1',producer_commit=source_identity()['commit'],
        reference_producer_commit=mode['producer_commit'],settings=reference['settings']['optimizer'],steps=steps,
        boundary='Original AdamW and compiled mutation ABIs at every recipe optimizer Step, using the retained native Gradient example. No continuous native state evolution or training loss curve is claimed.')
    for step in range(1,reference['settings']['steps']+1):
        directory='step-'+str(step)
        result=export_mutations(reference,mode,output/directory,step_override=step)
        steps.append(dict(step=step,directory=directory,**result))
        write(output/'native-adam-recipe.json',manifest)
    done=dict(pass_=True,steps=len(steps),cases=sum(row['cases'] for row in steps),
        kernel_count=sum(row['kernel_count'] for row in steps),
        comparison_pass=all(row['comparison_pass'] for row in steps),
        max_absolute=max(row['max_absolute'] for row in steps),boundary=manifest['boundary'])
    write(output/'done.json',done);return done


def run(config, output):
    from serve.training.reference import verify, versions, write

    from serve.eval.result import source_identity, save

    producer = source_identity()["commit"]
    reference = verify(config)
    mode = validate_config(config)
    if mode.get("native_layout"):
        return (export_recipe_mutations if mode.get("recipe") else export_mutations)(reference,mode,output)
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    output = Path(output)
    output.mkdir()
    settings = reference["settings"]["optimizer"]
    if mode.get("native_gradient"):
        mode=dict(mode,snapshot=str(native_snapshot(mode,reference,output)))
    cases = []
    torch.set_num_threads(4)
    compiled_stages = {}
    artifacts = {}
    artifact_names = {}
    # Export needs Triton's CompiledKernel, not host static/fast wrappers.
    with compiler_config.patch(
        emulate_precision_casts=True,
        compile_threads=1,
        use_static_cuda_launcher=False,
        use_fast_triton_launcher=False,
    ):
        with safe_open(mode["snapshot"], framework="pt", device="cpu") as snapshot:
            # Tensor names, extents and step scalars belong to the retained
            # reference. Different adapter shapes reuse a compiled size/step
            # variant; the final partial chunk has its own observed ABI.
            names = sorted(name[:-len(".before")] for name in snapshot.keys()
                           if name.endswith(".before"))
            observed_steps = {}
            for prefix in names:
                adapter, _, parameter = prefix.rpartition(".")
                tensors = [snapshot.get_tensor(prefix + suffix).flatten()
                    for suffix in (".before", ".gradient", ".optimizer_before.exp_avg",
                        ".optimizer_before.exp_avg_sq", ".after",
                        ".optimizer_after.exp_avg", ".optimizer_after.exp_avg_sq")]
                before = snapshot.get_tensor(prefix + ".optimizer_before.step").item()
                after = snapshot.get_tensor(prefix + ".optimizer_after.step").item()
                observed_steps[prefix] = dict(before=before, after=after)
                count = tensors[0].numel()
                if any(t.numel() != count for t in tensors):
                    raise ValueError("Optimizer parameter/moment extents differ: " + prefix)
                for start in range(0, count, BLOCK):
                    elements = min(BLOCK, count-start)
                    packed = torch.stack([t[start:start+elements] for t in tensors[:4]])
                    expected = torch.stack([t[start:start+elements] for t in tensors[4:]])
                    denominator = expected[2].sqrt() / ((1-settings["betas"][1]**after)**0.5)
                    denominator = denominator + settings["eps"]
                    first_expected = torch.stack((expected[1],expected[2],denominator))
                    for stage, function in (("moments",pointwise_moments),("update",pointwise_update)):
                        key = (stage, after, elements)
                        if key not in compiled_stages:
                            compiled_stages[key] = torch.compile(
                                lambda value, function=function, step=after: function(value,settings,step),
                                fullgraph=True,dynamic=False)
                        compiled = compiled_stages[key]
                        index = len(cases)
                        device_input = packed.cuda()
                        previous_modules = set(codecache.PyCodeCache.modules)
                        actual = compiled(device_input)
                        torch.cuda.synchronize()
                        if key not in artifact_names:
                            artifact_names[key] = stage if stage not in artifacts else f"{stage}-step{after:g}-elements{elements}"
                        artifact = artifact_names[key]
                        if artifact not in artifacts:
                            artifacts[artifact] = extract(codecache,compiled,device_input,
                                output,artifact,previous_modules,elements=elements)
                        actual = actual.cpu()
                        for name,tensor in (("input",packed),("reference",first_expected if stage=="moments" else expected[:1]),("cuda",actual)):
                            (output/f"optimizer-{index}-{name}.bin").write_bytes(
                                tensor.contiguous().view(torch.uint16).numpy().tobytes())
                        cases.append(dict(index=index,adapter=adapter,parameter=parameter,offset=start,
                            stage=stage,kernel=artifact,step=after,prior_index=index-1 if stage=="update" else None,
                            prior_prefix=elements*2 if stage=="update" else 0,elements=elements,
                            comparison=comparison(actual,first_expected if stage=="moments" else expected[:1])))
                        save(output/"optimizer-cases.json",dict(cases=cases))
                        if stage=="moments":
                            # Transport actual device bytes into the update,
                            # preserving the eager BF16 moment rounding.
                            packed = torch.cat((packed[:1],actual),dim=0)
    passed = all(c["comparison"]["pass_"] for c in cases)
    manifest = dict(
        format="modelos-adamw-compiled-v2",
        producer_commit=producer,
        reference_snapshot=mode["snapshot"],
        reference_producer_commit=mode["producer_commit"],
        torch_source=str(Path(torch.__file__).parent / "optim/adam.py"),
        settings=settings,
        optimizer_steps=observed_steps,
        step=next(iter(observed_steps.values()))["after"] if len({s["after"] for s in observed_steps.values()})==1 else None,
        packages=versions(), expected_packages=reference.get("packages"),
        tolerance=TOLERANCE,
        kernels=artifacts,
        cases=cases,
        boundary="TorchInductor AdamW component on retained parameter, gradient and moment tensors at their recorded optimizer steps; no native optimizer or training loss curve",
    )
    write(output / "optimizer.json", manifest)
    done = dict(
        pass_=True,
        comparison_pass=passed,
        cases=len(cases),
        kernel_count=len(artifacts),
        tolerance=TOLERANCE,
        max_absolute=max(c["comparison"]["max_absolute"] for c in cases),
        exact_cases=sum(c["comparison"]["exact"] for c in cases),
        artifacts={path.name:None for path in output.iterdir() if path.is_file()},
        boundary=manifest["boundary"],
    )
    write(output / "done.json", done)
    return done


def native_programs(directory, backbone):
    """Bind mutation ABIs to parameter/moment objects and the live Gradients."""
    import copy
    from serve.training.loss_image import resolve_program_abi
    directory=Path(directory);evidence=json.loads((directory/'native-adam.json').read_text())
    backward=json.loads((Path(backbone)/'backbone.json').read_text())
    layers={row['layer']:row for row in backward['layers']};views={row['name']:row for row in backward['output_layout']}
    indices={name:index for index,name in enumerate(evidence['kernels'])}
    buffers={};operands={};calls=[];workspace=0
    for case in evidence['cases']:
        parameter=evidence['parameters'][case['parameter_index']]
        kernel=evidence['kernels'][case['kernel']];rename={}
        gradient_name=next(name for name,binding in layers[parameter['layer']]['operands'].items()
            if binding[0]=='MOS_TRAINING_PARAMETER' and binding[1]==parameter['offset'])
        sources=dict(parameter=('MOS_TRAINING_PARAMETER',parameter['offset'],None),
            first=('MOS_TRAINING_FIRST_MOMENT',parameter['offset'],None),second=('MOS_TRAINING_SECOND_MOMENT',parameter['offset'],None),
            gradient=('MOS_TRAINING_PROGRAM_GRADIENT',views[gradient_name]['offset'],'backbone_layer_'+str(parameter['layer'])),
            denominator=('MOS_TRAINING_WORKSPACE',0,None))
        for name,view in kernel['buffer_views'].items():
            key=name+'_'+str(case['parameter_index']);rename[name]=key;buffers[key]=dict(view);operands[key]=sources[name]
            if name=='denominator':workspace=max(workspace,view['bytes'])
        arguments=copy.deepcopy(kernel['parameters'])
        for argument in arguments:
            if 'buffer' in argument:argument['buffer']=rename[argument['buffer']]
        calls.append(dict(program=indices[case['kernel']],cubin=kernel['cubin'],entry=kernel['entry'],parameters=arguments,
            grid=kernel['grid'],block=kernel['block'],dynamic_shared=kernel['dynamic_shared']))
    description=dict(producer_commit=evidence['producer_commit'],buffers=buffers,operands=operands,observed_calls=calls,
        output_buffer=None,receipt='ADAMW',workspace_bytes=workspace,kernel_role='adamw',mutates=True)
    return [('adamw_update',resolve_program_abi(directory,description))]


def prepare_mutations(source, compiled, backbone, output):
    from serve.training.loss_image import _assemble,_compiled_module,compiler_roles
    description=native_programs(compiled,backbone)[0][1]
    roles=compiler_roles(description,'adamw');calls={call['program']:call for call in description['observed_calls']}
    modules=[_compiled_module(compiled,description,call,roles[index]) for index,call in calls.items()]
    return _assemble(source,output,modules,dict(optimizer_programs=dict(compiled=str(compiled),backbone=str(backbone),producer_commit=description['producer_commit'])))


def collect_mutations(vm, probe, log):
    import filecmp,re
    from serve.training.backward import metrics_files
    root=Path(probe['optimizer']['compiled']);evidence=json.loads((root/'native-adam.json').read_text())
    results=[]
    for parameter,component,address,size in re.findall(r'M7_TRAINING_STATE parameter=(\d+) component=(\d+) physical=([0-9a-f]+) bytes=(\d+) compute_fenced=1',log):
        index,part=int(parameter),int(component);name=['parameter','first','second'][part]
        stage='update' if part==0 else 'moments'
        case=next(case for case in evidence['cases'] if case['parameter_index']==index and case['stage']==stage)
        path=vm.run_dir/('training-state-'+parameter+'-'+name+'.bf16')
        reply=vm.qmp('human-monitor-command',{'command-line':f'pmemsave 0x{int(address,16):x} {size} {json.dumps(str(path))}'})
        tag='native-adam-'+str(case['index'])+'-'+name
        results.append(dict(parameter=index,component=name,file=path.name,bytes=int(size),observed_bytes=path.stat().st_size,qmp_reply=reply,
            native_cuda_exact=filecmp.cmp(path,root/(tag+'-cuda.bf16'),shallow=False),
            comparison=metrics_files(path,root/(tag+'-reference.bf16'),evidence['tolerance'])))
    result=dict(pass_=True,completed=len(results)==len(evidence['parameters'])*3 and all(row['bytes']==row['observed_bytes'] for row in results),
        tensors=len(results),native_cuda_exact=all(row['native_cuda_exact'] for row in results) if results else None,results=results,
        boundary='Actual persistent parameter and two Adam moments after the native mutation Program fence. One restored-state optimizer transition; no eight-step curve claimed.')
    (vm.run_dir/'training-optimizer.json').write_text(json.dumps(result,indent=2)+'\n');return result


def extract(
    codecache,
    compiled,
    device_input,
    output,
    stage,
    previous_modules,
    *,
    elements=BLOCK,
    input_views=None,
):
    candidates = []
    for module in codecache.PyCodeCache.modules:
        if module in previous_modules:
            continue
        for value in vars(module).values():
            if getattr(value, "compile_results", None) and getattr(value, "fn", None):
                if all(value is not other for other in candidates):
                    candidates.append(value)
    if len(candidates) != 1 or len(candidates[0].compile_results) != 1:
        descriptions = [
            dict(entry=x.fn.__name__, configurations=len(x.compile_results)) for x in candidates
        ]
        write_abi(
            output,
            stage,
            dict(
                error="Expected one generated pointwise optimizer kernel", candidates=descriptions
            ),
        )
        (output / f"optimizer-{stage}-triton.py").write_text(
            "\n\n".join(x.fn.src for x in candidates)
        )
        raise ValueError(
            f"Optimizer stage {stage}: expected one kernel/configuration, got {descriptions}"
        )
    runner = candidates[0]
    result = runner.compile_results[0]
    kernel = result.kernel
    (output / f"optimizer-{stage}.cubin").write_bytes(kernel.asm["cubin"])
    # Retain generated source before ABI/numeric checks, including failures.
    (output / f"optimizer-{stage}-triton.py").write_text(runner.fn.src + "\n")
    captured = []
    original = runner.run

    def inspect_arguments(*args, **kwargs):
        captured.append(args)
        return original(*args, **kwargs)

    runner.run = inspect_arguments
    try:
        second = compiled(*device_input) if input_views is not None else compiled(device_input)
        import torch

        torch.cuda.synchronize()
    finally:
        runner.run = original
    if len(captured) != 1:
        raise ValueError("Expected one optimizer call in the compiled wrapper")
    parameters = []
    descriptions = []
    extent = None
    for arg in captured[0]:
        if isinstance(arg, torch.Tensor):
            descriptor = None
            views = (
                [(name, tensor, 0) for name, tensor in input_views.items()]
                if input_views is not None
                else [("input", device_input, 0)]
            )
            for name, tensor, guard in [*views, ("output", second, 128)]:
                offset = arg.data_ptr() - tensor.data_ptr()
                if (
                    arg.dtype == torch.bfloat16
                    and offset + tensor_span(arg)[0] >= tensor_span(tensor)[0]
                    and offset + tensor_span(arg)[1] <= tensor_span(tensor)[1]
                ):
                    descriptor = dict(buffer=name, add=guard + offset, bytes=8)
                    break
            descriptions.append(
                dict(
                    shape=list(arg.shape),
                    stride=list(arg.stride()),
                    dtype=str(arg.dtype),
                    semantic=descriptor,
                )
            )
            if descriptor is None:
                write_abi(output, stage, descriptions)
                raise ValueError("Unexpected hidden optimizer tensor operand")
            parameters.append(descriptor)
        elif type(arg) is int:
            parameters.append(dict(i32=arg, bytes=4))
            descriptions.append(dict(i32=arg))
            extent = arg
        else:
            raise ValueError("Unexpected optimizer ABI argument")
    write_abi(output, stage, descriptions)
    buffers = {x["buffer"] for x in parameters if "buffer" in x}
    required = set(input_views) if input_views is not None else {"input", "output"}
    if extent is None or buffers != required:
        raise ValueError("Optimizer ABI must cover declared input and output views")
    if kernel.metadata.global_scratch_size or kernel.metadata.profile_scratch_size:
        raise ValueError("Optimizer scratch storage requires explicit model objects")
    parameters += [dict(u64=0, bytes=8), dict(u64=0, bytes=8)]
    block = result.config.kwargs["XBLOCK"]
    artifact = dict(
        entry=kernel.metadata.name,
        cubin=f"optimizer-{stage}.cubin",
        parameters=parameters,
        grid=[(extent + block - 1) // block, 1, 1],
        block=[kernel.metadata.num_warps * 32, 1, 1],
        dynamic_shared=kernel.metadata.shared,
        elements=elements,
        input_bytes=sum(t.numel() * t.element_size() for t in input_views.values())
        if input_views is not None
        else device_input.numel() * device_input.element_size(),
        output_bytes=second.numel() * second.element_size(),
        bf16_intermediate_casts=True,
    )
    write_abi(output, stage, dict(operands=descriptions, kernel=artifact))
    return artifact


def write_abi(output, stage, descriptions):
    # Shape/semantic offsets only; do not retain CUDA addresses or cache keys.
    (output / f"optimizer-{stage}-abi.json").write_text(json.dumps(descriptions, indent=2) + "\n")


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(run(config, Path(sys.argv[2]))))
