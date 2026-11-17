# SPDX-License-Identifier: MIT
"""Stream the original loaded model's physical tensor spans as builder inputs."""
import json
import importlib
import os
from pathlib import Path
import sys


def capture(model, root, prefixes, *, chunk_bytes=8 << 20):
    """Read tensor storage without changing layout, values, aliases or modules.

    The source model is already post-processed by its original loader. Only a
    chunk is copied to CPU at a time. Source spans that overlap share payload
    bytes; Tensor shape/stride and the original address remain observations.
    """
    import torch
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, tensor in [*model.named_parameters(remove_duplicate=False),
                         *model.named_buffers(remove_duplicate=False)]:
        if any(name.startswith(prefix) for prefix in prefixes):
            tensors[name] = tensor
    # Some upstream caches and derived scales are ordinary tensor attributes.
    for module_name, module in model.named_modules():
        for leaf, tensor in vars(module).items():
            name = module_name + '.' + leaf if module_name else leaf
            if isinstance(tensor, torch.Tensor) and any(name.startswith(prefix) for prefix in prefixes):
                tensors.setdefault(name, tensor)
    records = []
    for name, tensor in tensors.items():
        if tensor.numel() == 0:
            continue
        if tensor.layout != torch.strided or any(step < 0 for step in tensor.stride()):
            raise ValueError('Unsupported original tensor storage: '+name)
        count = 1 + sum((n-1)*step for n, step in zip(tensor.shape, tensor.stride()))
        records.append(dict(name=name, address=tensor.data_ptr(), bytes=count*tensor.element_size(),
                            dtype=str(tensor.dtype), shape=list(tensor.shape), stride=list(tensor.stride()),
                            device=str(tensor.device), tensor=tensor, elements=count))
    records.sort(key=lambda row:(row['address'], -row['bytes'], row['name']))
    if not records:
        raise ValueError('No original tensors match the selected module prefixes')
    path = root / ('tensors-%d.bin' % os.getpid())
    extents = []
    with path.open('xb') as output:
        for row in records:
            lo, size = row['address'], row['bytes']
            if extents and lo <= extents[-1]['address'] + extents[-1]['bytes']:
                extent = extents[-1]
                skip = min(size, extent['address'] + extent['bytes'] - lo)
            else:
                padding = (-output.tell()) % 4096
                output.write(bytes(padding))
                extent = dict(address=lo, bytes=0, offset=output.tell(), device=row['device'])
                extents.append(extent)
                skip = 0
            row['offset'] = extent['offset'] + lo - extent['address']
            tensor = row['tensor'].detach()
            width = tensor.element_size()
            if skip % width:
                raise ValueError('Overlapping tensor storage has incompatible element alignment')
            flat = tensor.as_strided((row['elements'],), (1,))
            step = max(1, chunk_bytes // width)
            for start in range(skip // width, row['elements'], step):
                count = min(step, row['elements']-start)
                cpu = flat.narrow(0, start, count).to(device='cpu')
                output.write(cpu.view(torch.uint8).numpy().tobytes())
            extent['bytes'] = max(extent['bytes'], lo+size-extent['address'])
        size = output.tell()
    report = dict(format='modelos-original-tensors-v1', complete=True,
                  model=type(model).__module__+'.'+type(model).__name__, prefixes=prefixes,
                  payload=dict(file=path.name, bytes=size), extents=extents,
                  tensors=[{k:v for k,v in row.items() if k not in ('tensor','elements')} for row in records],
                  boundary='Read-only original loaded tensor storage, chunked D2H where needed; no model arithmetic or native inference')
    path.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def install(root, configuration):
    """Observe a named original loader's return, outside CUDA callbacks."""
    previous = sys.getprofile()
    method = configuration['method']

    def observe(frame, event, result):
        if event == 'return' and frame.f_code.co_name == method.rsplit('.', 1)[-1]:
            owner = frame.f_locals.get('self')
            actual = frame.f_globals.get('__name__', '')+'.'+type(owner).__name__+'.'+frame.f_code.co_name
            if actual == method:
                sys.setprofile(previous)
                try:
                    model = owner
                    for field in configuration['attribute'].split('.'):
                        model = getattr(model, field)
                    if configuration.get('producer'):
                        module,function=configuration['producer'].rsplit('.',1)
                        report=getattr(importlib.import_module(module),function)(model,Path(root)/configuration['directory'],
                            **configuration.get('arguments',{}))
                    else:
                        report = capture(model, Path(root)/'tensors', configuration['prefixes'])
                        print('MODELOS_TENSOR_CAPTURE complete tensors=%d bytes=%d' %
                              (len(report['tensors']), report['payload']['bytes']), flush=True)
                except Exception as error:
                    # Observation failure stays explicit; the original engine
                    # continues and partial raw evidence is never deleted.
                    path = Path(root)/('tensor-error-%d.json' % os.getpid())
                    path.write_text(json.dumps(dict(method=method, error=repr(error)))+'\n')
                    print('MODELOS_TENSOR_CAPTURE_ERROR '+repr(error), flush=True)
        if previous:
            previous(frame, event, result)
    sys.setprofile(observe)
    return observe
