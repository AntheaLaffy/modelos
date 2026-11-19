# SPDX-License-Identifier: MIT
"""Observe original boundaries through existing loader and CUDA graph hooks."""
import json
from pathlib import Path


class Capture:
    def __init__(self, model, root, *, phases, rows=128, tail_rows=2, decode_positions=(), decode_rows=1):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.phase = self.root.parent/'phase'
        self.phases = tuple(phases)
        self.rows, self.tail_rows = rows, tail_rows
        self.active = None
        self.handles = []
        self.decode_positions = tuple(decode_positions)
        self.decode_rows = decode_rows
        self.graph_current = None
        self.graph_active = None
        self.graph_templates = {}
        # Graphs keep writing these snapshot tensors even after collection
        # finishes. Keep their owners through the source process's lifetime.
        self.graph_storage = []
        self.graph_handles = []
        self.report = dict(format='modelos-original-stages-v1', complete=False,
            rows=rows, tail_rows=tail_rows, phases=list(phases), captures=[],
            boundary='Read-only actual original eager-prefill operands, last two token rows; no model/kernel/settings changes, no timing qualification or numerical gate')
        if self.decode_positions:
            from torch.cuda import graphs
            self.report.update(decode_positions=list(self.decode_positions), decode_rows=decode_rows,
                boundary='Source keeps decode CUDA-graph execution and existing settings. Extra diagnostic tensor copies are captured at original module boundaries; original compute operations are unchanged. Replay-end CPU reads wait for those copies. No performance qualification or numerical gate. Snapshot owners remain alive while graphs can write them.')
            self.graph_handles = [
                graphs.register_graph_capture_start_hook(self.graph_start),
                graphs.register_graph_capture_end_hook(self.graph_end),
                graphs.register_graph_replay_end_hook(self.graph_replayed)]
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

    def graph_start(self, graph):
        self.graph_current = id(graph)
        self.graph_active = None

    def graph_end(self, graph):
        self.graph_current = None
        self.graph_active = None

    def graph_write(self, name, value):
        """Capture ordered copies, never a CPU read/synchronization in capture."""
        import torch
        if isinstance(value, torch.Tensor) and value.numel():
            row = dict(name=name, shape=list(value.shape), stride=list(value.stride()),
                address=value.data_ptr(), dtype=str(value.dtype))
            if value.numel()*value.element_size() > 8 << 20:
                row['omitted'] = 'non-token operand exceeds observer transfer chunk'
            else:
                # A retained clone has its own graph-pool storage. Merely
                # retaining the original view would lose in-place boundaries.
                row['snapshot'] = value.detach().clone()
            self.graph_active['views'].append(row)
        elif isinstance(value, (tuple,list)):
            for index,item in enumerate(value): self.graph_write(name+'.'+str(index), item)
        elif isinstance(value, dict):
            for key,item in value.items(): self.graph_write(name+'.'+str(key), item)

    def graph_replayed(self, graph):
        if self.report['complete']:
            return
        template = self.graph_templates.get(id(graph))
        if template is None:
            return
        try:
            phase = self.phase.read_text().strip()
            if phase not in self.phases:
                return
            # Replay is enqueued at this hook. The source's original stream
            # orders these synchronous CPU copies after its graph execution.
            position_tensor = template['positions'].detach().to(device='cpu')
            positions = position_tensor.tolist()
            axes = position_tensor.reshape(-1).tolist()
            # Text MRoPE has three equal axes; retain them all while deriving
            # the actual single-token position. Never invent a vision position.
            if not axes or len(set(axes)) != 1 or axes[0] not in self.decode_positions:
                return
            position = axes[0]
            if any(row['phase']==phase and row.get('position')==position
                   for row in self.report['captures']):
                return
            directory = 'capture-%d' % len(self.report['captures'])
            (self.root/directory).mkdir()
            self.active = dict(phase=phase, directory=directory, complete=False, tensors=[], rows=template['ids'].numel(),
                execution='original CUDA graph with diagnostic boundary copies',
                position=position, positions=positions, input_ids=template['ids'].detach().to(device='cpu').reshape(-1).tolist())
            self.report['captures'].append(self.active)
            for view in template['views']:
                if 'snapshot' in view:
                    self.write(view['name'], view['snapshot'])
                    self.active['tensors'][-1].update(shape=view['shape'], stride=view['stride'],
                        address=view['address'], diagnostic_copy=True)
                else:
                    self.active['tensors'].append(dict(view))
            if not any(view['name']=='model.input_embeds' for view in self.active['tensors']):
                embedded = next((view for view in self.active['tensors']
                    if view['name']=='model.embed_tokens.output'), None)
                if embedded is not None:
                    self.active['tensors'].append(dict(embedded, name='model.input_embeds',
                        alias_of='model.embed_tokens.output'))
            self.active['complete'] = 'error' not in template
            if 'error' in template:
                self.active['error'] = template['error']
            self.active = None
            self.report['complete'] = all(any(row['phase']==phase and row.get('position')==position
                and row['complete'] for row in self.report['captures'])
                for phase in self.phases for position in self.decode_positions)
            self.save()
            if self.report['complete']:
                # Leave graph hooks registered: they retain this observer and
                # all graph-written allocations until the source shuts down.
                for handle in self.handles: handle.remove()
        except Exception as error:
            self.fail(error)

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
                token_start=self.active.get('position',0)+start, saved_shape=list(value.shape))
            if self.active.get('execution') and observed_rows > 1:
                row.update(row_kind='batch', row_start=start, token_start=self.active['position'])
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
        if self.graph_active is not None:
            self.graph_active['error'] = repr(error)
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
                        if self.decode_positions and self.graph_current is not None:
                            ids = kwargs.get('input_ids', args[0] if args else None)
                            if ids is None:
                                ids = getattr(kwargs.get('forward_batch', args[2] if len(args)>2 else None), 'input_ids', None)
                            positions = kwargs.get('positions', args[1] if len(args)>1 else None)
                            if isinstance(ids, torch.Tensor) and ids.numel()==self.decode_rows and isinstance(positions, torch.Tensor):
                                self.graph_active = dict(ids=ids, positions=positions, views=[])
                                self.graph_templates[self.graph_current] = self.graph_active
                                self.graph_storage.append(self.graph_active)
                                self.graph_write(name+'.input_embeds', kwargs.get('input_embeds', args[3] if len(args)>3 else None))
                        return
                    if self.decode_positions:
                        return
                    phase = self.phase.read_text().strip()
                    ids = kwargs.get('input_ids', args[0] if args else None)
                    if ids is None:
                        ids = getattr(kwargs.get('forward_batch', args[2] if len(args)>2 else None), 'input_ids', None)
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
                if self.graph_active is not None:
                    if name == 'model': self.graph_write(name+'.input_embeds', kwargs.get('input_embeds', args[3] if len(args)>3 else None))
                    self.graph_write(name+'.input', kwargs.get('hidden_states', args[0] if args else None))
                    return
                if self.active is None: return
                if name == 'model': self.write(name+'.input_embeds', kwargs.get('input_embeds'))
                self.write(name+'.input', kwargs.get('hidden_states', args[0] if args else None))
            except Exception as error: self.fail(error)
        return observe

    def post(self, name):
        def observe(module, args, kwargs, output):
            if self.graph_active is not None:
                try:
                    self.graph_write(name+'.output', output)
                    batch = kwargs.get('forward_batch')
                    stream = getattr(batch, 'residual_stream', None)
                    if stream is not None:
                        self.graph_write(name+'.residual', getattr(stream, 'residual', None))
                except Exception as error:
                    self.fail(error)
                return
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
