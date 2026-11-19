# SPDX-License-Identifier: MIT
"""Read actual original eager-prefill boundaries through its existing loader hook."""
import json
from pathlib import Path


class Capture:
    def __init__(self, model, root, *, phases, rows=128, tail_rows=2):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.phase = self.root.parent/'phase'
        self.phases = tuple(phases)
        self.rows, self.tail_rows = rows, tail_rows
        self.active = None
        self.handles = []
        self.report = dict(format='modelos-original-stages-v1', complete=False,
            rows=rows, tail_rows=tail_rows, phases=list(phases), captures=[],
            boundary='Read-only actual original eager-prefill operands, last two token rows; no model/kernel/settings changes, no timing qualification or numerical gate')
        modules = dict(model.named_modules())
        if 'model' not in modules:
            raise ValueError('Original model layer stack is absent')
        selected = {name: module for name, module in modules.items()
            if name in ('model', 'model.embed_tokens', 'model.norm', 'lm_head')
            or (name.startswith('model.layers.') and len(name.split('.')) == 3)
            or name.startswith(('model.layers.0.', 'model.layers.3.', 'model.layers.63.'))}
        self.report['modules'] = {name: type(module).__module__+'.'+type(module).__name__
                                  for name,module in selected.items()}
        for name,module in selected.items():
            self.handles.append(module.register_forward_pre_hook(self.pre(name), with_kwargs=True))
            self.handles.append(module.register_forward_hook(self.post(name), with_kwargs=True))
        self.save()

    def save(self):
        (self.root/'stages.json').write_text(json.dumps(self.report, indent=2)+'\n')

    def write(self, name, value):
        import torch
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return
            original_shape, original_stride = list(value.shape), list(value.stride())
            original_address = value.data_ptr()
            observed_rows = self.active['rows']
            axis = next((i for i,n in enumerate(value.shape[:2]) if n == observed_rows), None)
            start = 0
            if axis is not None:
                start = max(0, observed_rows-self.tail_rows)
                value = value.narrow(axis, start, observed_rows-start)
            row = dict(name=name, dtype=str(value.dtype), shape=original_shape, stride=original_stride,
                address=original_address, saved_address=value.data_ptr(), token_axis=axis,
                token_start=start, saved_shape=list(value.shape))
            # Bound observation storage, not inference or numerical agreement.
            # Large non-token workspaces stay named metadata instead of copied.
            if value.numel()*value.element_size() > 8 << 20:
                row['omitted'] = 'non-token operand exceeds observer transfer chunk'
            else:
                cpu = value.detach().contiguous().to(device='cpu')
                payload = cpu.view(torch.uint8).numpy().tobytes()
                filename = '%04d.bin' % len(self.active['tensors'])
                (self.root/self.active['directory']/filename).write_bytes(payload)
                row.update(file=self.active['directory']+'/'+filename, bytes=len(payload))
            self.active['tensors'].append(row)
        elif isinstance(value, (tuple,list)):
            for index,item in enumerate(value): self.write(name+'.'+str(index), item)
        elif isinstance(value, dict):
            for key,item in value.items(): self.write(name+'.'+str(key), item)

    def fail(self, error):
        if self.active is not None:
            self.active['error'] = repr(error)
            self.active = None
        self.report['error'] = repr(error)
        self.save()

    def pre(self, name):
        def observe(module, args, kwargs):
            try:
                if name == 'model':
                    import torch
                    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                        return
                    phase = self.phase.read_text().strip()
                    ids = kwargs.get('input_ids', args[0] if args else None)
                    if ids is None:
                        ids = getattr(kwargs.get('forward_batch'), 'input_ids', None)
                    if phase not in self.phases or not isinstance(ids, torch.Tensor) or ids.numel() <= 1:
                        return
                    if any(row['phase'] == phase for row in self.report['captures']):
                        return
                    directory = 'capture-%d' % len(self.report['captures'])
                    (self.root/directory).mkdir()
                    self.active = dict(phase=phase, directory=directory, complete=False, tensors=[], rows=ids.numel(),
                        input_ids=ids.detach().to(device='cpu').reshape(-1).tolist())
                    self.report['captures'].append(self.active)
                    positions = kwargs.get('positions', args[1] if len(args)>1 else None)
                    if isinstance(positions, torch.Tensor):
                        self.active['positions'] = positions.detach().to(device='cpu').tolist()
                    self.save()
                if self.active is None: return
                if name == 'model': self.write(name+'.input_embeds', kwargs.get('input_embeds'))
                self.write(name+'.input', kwargs.get('hidden_states', args[0] if args else None))
            except Exception as error: self.fail(error)
        return observe

    def post(self, name):
        def observe(module, args, kwargs, output):
            if self.active is None: return
            try:
                self.write(name+'.output', output)
                batch = kwargs.get('forward_batch')
                stream = getattr(batch, 'residual_stream', None)
                if stream is not None:
                    self.write(name+'.residual', getattr(stream, 'residual', None))
                    self.active.setdefault('residual_updates', {})[name] = type(getattr(stream, 'pending', None)).__name__
                if name == 'model':
                    self.active['complete'] = True
                    self.active = None
                    self.report['complete'] = len(self.report['captures']) == len(self.phases) and all(
                        row['complete'] for row in self.report['captures'])
                    self.save()
                    if self.report['complete']:
                        for handle in self.handles: handle.remove()
                elif name.startswith('model.layers.') and len(name.split('.')) == 3:
                    self.save()
            except Exception as error: self.fail(error)
        return observe


def install(model, root, **configuration):
    observer = Capture(model, root, **configuration)
    print('MODELOS_STAGE_CAPTURE installed modules=%d' % len(observer.report['modules']), flush=True)
    return observer.report
