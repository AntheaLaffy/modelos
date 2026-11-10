#!/usr/bin/env python3
"""Build a batched launch set using SGLang's unchanged attention and helpers."""
import ctypes as C
import importlib.util
import json
from pathlib import Path
import struct
import sys

import torch
import triton

from compose import REPO, u64

spec = importlib.util.spec_from_file_location('prefill', Path(__file__).with_name('compose-prefill.py'))
prefill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefill)


class Runtime(prefill.ProductionRuntime):
    def export(self):
        super().export()
        path = self.run / 'schedule.json'
        data = json.loads(path.read_text())
        data.update(self.layout)
        path.write_text(json.dumps(data, indent=2) + '\n')


class Qwen(prefill.ProductionQwen):
    def __init__(self, runtime, batch):
        super().__init__(runtime)
        self.batch = batch
        r = runtime
        capacity = self.sequence * batch + 1
        self.kv = [r.tensor('kv.' + str(i), torch.zeros((2, capacity, self.config['num_key_value_heads'],
                                                          self.config['head_dim']), dtype=torch.bfloat16, device='cuda'))
                   for i in range(self.layers)]
        self.b = {}
        for name, width, dtype in [('residual', self.hidden, torch.bfloat16), ('hidden', self.hidden, torch.bfloat16),
                                   ('qkv', self.query + 2 * self.kv_width, torch.bfloat16), ('attn', self.query, torch.bfloat16),
                                   ('gate_up', 2 * self.intermediate, torch.bfloat16), ('act', self.intermediate, torch.bfloat16),
                                   ('logits', self.vocab, torch.bfloat16), ('logits_fp32', self.vocab, torch.float32)]:
            self.b[name] = r.tensor(name, torch.empty((batch, width), dtype=dtype, device='cuda'))
        for name, shape, dtype in [('mid', (batch, self.config['num_attention_heads'],
                                            self.config['num_key_value_heads'], self.config['head_dim']), torch.float32),
                                   ('lse', (batch, self.config['num_attention_heads'],
                                            self.config['num_key_value_heads']), torch.float32),
                                   ('splits', (batch,), torch.int32),
                                   ('uneven', (1,), torch.int32), ('sampling_counter', (batch,), torch.int64),
                                   ('sampling_zero', (batch,), torch.int64)]:
            self.b[name] = r.tensor(name, torch.zeros(shape, dtype=dtype, device='cuda'))
        self.b['rope'] = r.buffers['rope']
        layout = {'ids': 0, 'position': batch * 8, 'slot': batch * 16, 'indptr': batch * 24}
        layout['lengths'] = (layout['indptr'] + (batch + 1) * 4 + 7) // 8 * 8
        layout['indices'] = (layout['lengths'] + batch * 4 + 7) // 8 * 8
        size = (layout['indices'] + batch * self.sequence * 8 + 255) // 256 * 256
        metadata = r.tensor('metadata', torch.zeros(size // 8, dtype=torch.int64, device='cuda'))
        raw = metadata.view(torch.uint8)
        for name, count, dtype in [('ids', batch, torch.int64), ('position', batch, torch.int64),
                                    ('slot', batch, torch.int64), ('indptr', batch + 1, torch.int32),
                                    ('lengths', batch, torch.int32), ('indices', batch * self.sequence, torch.int64)]:
            width = torch.empty((), dtype=dtype).element_size()
            self.b[name] = raw[layout[name]:layout[name] + count * width].view(dtype)
        self.metadata_bytes = size
        self.decode_layout = layout
        rows = batch * 128
        self.p = {}
        pmeta = r.tensor('prefill.metadata', torch.zeros(512 * batch, dtype=torch.int64, device='cuda'))
        self.p.update(ids=pmeta[:rows], position=pmeta[rows:rows * 2], slot=pmeta[rows * 2:rows * 3],
                      qo=pmeta[rows * 3:rows * 3 + batch + 1],
                      kv=pmeta[rows * 3 + batch + 1:].view(torch.int32)[:batch + 1])
        for name, width in [('residual', self.hidden), ('hidden', self.hidden),
                            ('qkv', self.query + 2 * self.kv_width), ('attn', self.query),
                            ('gate_up', 2 * self.intermediate), ('act', self.intermediate)]:
            self.p[name] = r.tensor('prefill.' + name, torch.empty((rows, width), dtype=torch.bfloat16, device='cuda'))
        self.last_indices = r.tensor('prefill.last_indices', torch.arange(127, rows, 128, dtype=torch.int64, device='cuda'))
        r.layout = {'batch_size': batch, 'metadata_bytes': size, 'metadata_layout': layout,
                    'prefill_layout': {'ids': 0, 'position': rows * 8, 'slot': rows * 16,
                                       'qo': rows * 24, 'kv': rows * 24 + (batch + 1) * 8}}
        r.phase.write_text('warmup_batch_sampling')
        for _ in range(2):
            self.b['logits_fp32'].copy_(self.b['logits'])
            torch.argmax(self.b['logits_fp32'], dim=-1, out=self.b['ids'])
        torch.cuda.synchronize()
        self.cast, self.argmax = r.observed('warmup_batch_sampling')[-2:]
        assert 'ArgMaxOps' in self.argmax['name'] and self.argmax['parameters'][0]['size'] == 1064
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
        from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
        self.decode_attention = decode_attention_fwd
        self.extend_attention = extend_attention_fwd
        self.split_kernel = get_num_kv_splits_triton
        self.cores = torch.cuda.get_device_properties(0).multi_processor_count
        r.record = False

    def upload(self, name, data):
        staging = (C.c_ubyte * len(data)).from_buffer_copy(data)
        self.rt.api('cuMemcpyHtoD_v2', [C.c_uint64, C.c_void_p, C.c_size_t],
                    self.rt.buffers[name].data_ptr(), C.cast(staging, C.c_void_p), len(data))

    def sample(self):
        r, b = self.rt, self.b
        args = []
        for _, size, _, _, name in self.copy_binding['bindings']:
            value = (b['sampling_zero'].data_ptr() if name == 'source0' else
                     b['sampling_counter'].data_ptr() if name == 'dest0' else
                     self.batch if name in ('size0', 'cols0') else 1 if name.startswith('cols') else 0)
            args.append(value.to_bytes(size, 'little'))
        for tag, operation in [('reset', lambda: r.launch('sampling/reset', self.copy_row, args, [1, 1, 1])),
                                ('cast', lambda: r.packed('sampling/cast', self.cast, [])),
                                ('argmax', lambda: r.packed('sampling/argmax', self.argmax, [(0, 1040, u64(b['sampling_counter']))]))]:
            if self.capture_phase:
                r.phase.write_text(self.capture_phase + '/sampling/' + tag)
            operation()
        return b['ids'].cpu().tolist()

    def forward(self, phase, extend=False, record=False):
        r, p, b = self.rt, self.p, self.b
        a = p if extend else b
        n = self.batch * 128 if extend else self.batch
        self.capture_phase = phase if record else None
        if not record:
            r.phase.write_text(phase)

        def call(label, operation):
            if record:
                r.phase.write_text(phase + '/' + label)
            return operation()

        def linear(label, x, weight, out):
            return call(label, lambda: torch.mm(x, weight.t(), out=out))

        def norm(label, weight, first=False):
            key = 'rmsnormRMSNormKernel' if first else 'fused_add_rmsnormFusedAddRMSNormKernel'
            writes = [(0, 0, u64(a['residual'] if first else a['hidden'])), (0, 8, struct.pack('<q', n)),
                      (3, 0, struct.pack('<q', n))]
            writes += ([(1, 0, u64(weight)), (2, 0, u64(a['hidden'])), (2, 8, struct.pack('<q', n))] if first else
                       [(1, 0, u64(a['residual'])), (1, 8, struct.pack('<q', n)), (2, 0, u64(weight))])
            call(label, lambda: r.packed(label, self.rows[key], writes, [n, 1, 1]))

        call('embedding', lambda: torch.index_select(self.w['model.embed_tokens.weight'], 0, a['ids'], out=a['residual']))
        if not extend:
            call('kv_splits', lambda: self.split_kernel[(1,)](b['splits'], b['lengths'], self.batch, 1, 16, 8,
                 8, self.cores, MAX_NUM_SEQ=triton.next_power_of_2(self.batch), uneven_batch_ptr=b['uneven']))
        for i in range(self.layers):
            w, label = f'model.layers.{i}.', f'layer{i}/'
            norm(label + 'input_norm', self.w[w + 'input_layernorm.weight'], first=i == 0)
            linear(label + 'qkv', a['hidden'], self.w[w + 'self_attn.qkv'], a['qkv'])
            call(label + 'qknorm', lambda: r.packed(label, self.rows['fused_qknorm_half_warp'],
                 [(0, 0, u64(a['qkv'])), (0, 8, u64(a['qkv'])), (0, 48, u64(self.w[w + 'self_attn.q_norm.weight'])),
                  (0, 56, u64(self.w[w + 'self_attn.k_norm.weight'])), (0, 64, struct.pack('<I', n))], [3 * n, 1, 1]))
            call(label + 'rope', lambda: r.packed(label, self.rows['fused_rope_kernel'],
                 [(0, 0, u64(a['qkv'])), (0, 8, u64(a['qkv'])), (0, 16, u64(b['rope'])),
                  (0, 24, u64(a['position'])), (0, 64, struct.pack('<I', n))], [3 * n, 1, 1]))
            call(label + 'kv_store', lambda: r.packed(label, self.rows['store_kvcache_kernel'],
                 [(0, 0, u64(a['qkv'].data_ptr() + 2 * self.query)),
                  (0, 8, u64(a['qkv'].data_ptr() + 2 * self.query + self.kv_width)),
                  (0, 16, u64(self.kv[i][0])), (0, 24, u64(self.kv[i][1])), (0, 32, u64(a['slot'])),
                  (0, 80, struct.pack('<I', n)), (0, 88, struct.pack('<q', self.sequence * self.batch + 1))], [n, 1, 1]))
            if extend:
                call(label + 'attention', lambda: self.extend_attention(
                     a['qkv'][:, :self.query].view(n, self.config['num_attention_heads'], self.config['head_dim']),
                     self.kv[i][0][1:n + 1], self.kv[i][1][1:n + 1],
                     a['attn'].view(n, self.config['num_attention_heads'], self.config['head_dim']),
                     self.kv[i][0], self.kv[i][1], p['qo'], p['kv'], b['indices'], None, True, None, 128, 1.0, 1.0, page_size=1))
            else:
                call(label + 'attention', lambda: self.decode_attention(
                     a['qkv'][:, :self.query].view(n, self.config['num_attention_heads'], self.config['head_dim']),
                     self.kv[i][0], self.kv[i][1],
                     a['attn'].view(n, self.config['num_attention_heads'], self.config['head_dim']), b['indptr'], b['indices'],
                     b['mid'], b['lse'], b['splits'], 8, 128 ** -.5, 1.0, 1.0, page_size=1, uneven_batch=b['uneven']))
            linear(label + 'attn_out', a['attn'], self.w[w + 'self_attn.o_proj.weight'], a['hidden'])
            norm(label + 'post_norm', self.w[w + 'post_attention_layernorm.weight'])
            linear(label + 'gate_up', a['hidden'], self.w[w + 'mlp.gate_up'], a['gate_up'])
            call(label + 'silu', lambda: r.packed(label, self.rows['act_and_mul_kernel'],
                 [(0, 0, u64(a['gate_up'])), (0, 8, u64(a['act'])), (0, 20, struct.pack('<I', n))], [n, 1, 1]))
            linear(label + 'down', a['act'], self.w[w + 'mlp.down_proj.weight'], a['hidden'])
        norm('final_norm', self.w['model.norm.weight'])
        if extend:
            call('lm_head_select', lambda: torch.index_select(p['hidden'], 0, self.last_indices, out=b['hidden']))
        linear('lm_head', b['hidden'], self.w.get('lm_head.weight', self.w['model.embed_tokens.weight']), b['logits'])
        result = call('sampling', self.sample)
        torch.cuda.synchronize()
        if record:
            r.import_frame(phase)
        r.phase.write_text('execute')
        return result

    def prefill(self, inputs, record=False):
        rows = self.batch * 128
        data = bytearray(4096 * self.batch)
        for offset, values in [(0, sum(inputs, [])), (rows * 8, list(range(128)) * self.batch),
                                (rows * 16, list(range(1, rows + 1))), (rows * 24, [128 * s for s in range(self.batch + 1)])]:
            struct.pack_into('<%dq' % len(values), data, offset, *values)
        self.upload('prefill.metadata', data)
        return self.forward('prefill_%d_p0' % rows if record else 'warmup', extend=True, record=record)

    def step(self, tokens, position, record=False):
        layout, batch = self.decode_layout, self.batch
        data = bytearray(self.metadata_bytes)
        indices = []
        for s in range(batch):
            indices.extend(range(s * 128 + 1, (s + 1) * 128 + 1))
            indices.extend(batch * 128 + t * batch + s + 1 for t in range(position - 127))
        for key, values, fmt in [('ids', tokens, 'q'), ('position', [position] * batch, 'q'),
                                ('slot', [128 * batch + (position - 128) * batch + s + 1 for s in range(batch)], 'q'),
                                ('indptr', [s * (position + 1) for s in range(batch + 1)], 'i'),
                                ('lengths', [position + 1] * batch, 'i'), ('indices', indices, 'q')]:
            struct.pack_into('<%d%s' % (len(values), fmt), data, layout[key], *values)
        self.upload('metadata', data)
        result = self.forward('decode' if record else 'execute', record=record)
        if record:
            self.rt.schedule = self.rt.frames.pop('decode')
            self.rt.export()
        return result


def main():
    run, batch = Path(sys.argv[1]), int(sys.argv[2])
    assert batch in (4, 16)
    runtime = Runtime(run)
    model = Qwen(runtime, batch)
    cases = [c for c in json.loads((REPO / 'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases'] if c['shape'] == [128, 128]][:batch]
    inputs = [c['input_ids'] for c in cases]
    for _ in range(2):
        tokens = model.prefill(inputs)
        model.step(tokens, 128)
    tokens = model.prefill(inputs, record=True)
    output = [[t] for t in tokens]
    for index in range(1, 128):
        tokens = model.step(tokens, index + 127, record=index == 1)
        for s, token in enumerate(tokens):
            output[s].append(token)
    row = {'case': 0, 'batch_size': batch, 'input_ids': sum(inputs, []), 'output_ids': sum(output, []),
           'expected_ids': sum([c['output_ids'] for c in cases], []), 'prefix_tokens': 0,
           'output_length': 128}
    (run / 'result.json').write_text(json.dumps({'boundary': 'stock CUDA batched production composition; not ModelOS', 'cases': [row]}, indent=2) + '\n')
    print('BATCH_COMPOSE_COMPLETE', batch, len(row['output_ids']), flush=True)


if __name__ == '__main__':
    main()
