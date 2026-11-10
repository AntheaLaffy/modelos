#!/usr/bin/env python3
"""Compose production GEMM and Triton prefill with the copied decode path."""
import copy
import ctypes as C
import json
from pathlib import Path
import struct
import sys
import time

import torch

from compose import Qwen, REPO, Runtime, u64


class ProductionRuntime(Runtime):
    def __init__(self, run):
        super().__init__(run)
        self.frames = {}

    def import_frame(self, phase):
        nodes = []
        for row in self.observed(phase + '/', prefix=True):
            self.function(row)
            nodes.append({'label': row['phase'][len(phase) + 1:], 'entry': row['name'],
                          'module': row['modules'][0], 'grid': row['grid'], 'block': row['block'],
                          'shared': row['dynamic_shared'],
                          **self.resources[(row['modules'][0]['path'], row['name'])],
                          'parameters': row['parameters']})
        assert len(nodes) >= 300 and 'ArgMaxOps' in nodes[-1]['entry'], (phase, len(nodes))
        self.frames[phase] = nodes

    def export(self):
        super().export()
        path = self.run / 'schedule.json'
        data = json.loads(path.read_text())
        data['frames'] = self.frames
        data['prefill_metadata_gpu'] = self.buffers['prefill.metadata'].data_ptr()
        data['prefill_metadata_bytes'] = self.buffers['prefill.metadata'].numel() * 8
        path.write_text(json.dumps(data, indent=2) + '\n')


class ProductionQwen(Qwen):
    def __init__(self, runtime):
        super().__init__(runtime)
        r = self.rt
        self.p = {}
        metadata = r.tensor('prefill.metadata', torch.zeros(512, dtype=torch.int64, device='cuda'))
        self.p.update(ids=metadata[:128], position=metadata[128:256], slot=metadata[256:384],
                      qo=metadata[384:386], kv=metadata[386:387].view(torch.int32))
        for name, width in [('residual', self.hidden), ('hidden', self.hidden),
                            ('qkv', self.query + 2 * self.kv_width), ('attn', self.query),
                            ('gate_up', 2 * self.intermediate), ('act', self.intermediate)]:
            self.p[name] = r.tensor('prefill.' + name, torch.empty((128, width), dtype=torch.bfloat16, device='cuda'))

    def prefill(self, ids, prefix=0, record=False):
        full_length = len(ids)
        ids = ids[prefix:]
        r, p, n = self.rt, self.p, len(ids)
        assert 1 < n <= 128
        phase = 'prefill_%d_p%d' % (full_length, prefix) if record else 'prefill_warmup'
        metadata = bytearray(4096)
        for offset, values in [(0, ids), (1024, range(prefix, prefix + n)),
                               (2048, range(prefix + 1, prefix + n + 1)), (3072, [0, n])]:
            struct.pack_into('<%dq' % len(values), metadata, offset, *values)
        struct.pack_into('<ii', metadata, 3088, 0, prefix)
        staging = (C.c_ubyte * len(metadata)).from_buffer(metadata)
        r.api('cuMemcpyHtoD_v2', [C.c_uint64, C.c_void_p, C.c_size_t],
              r.buffers['prefill.metadata'].data_ptr(), C.cast(staging, C.c_void_p), len(metadata))
        previous = r.record
        r.record = False

        def call(label, fn):
            r.phase.write_text(phase + '/' + label)
            fn()

        def linear(label, x, weight, output):
            call(label, lambda: torch.mm(x, weight.t(), out=output))

        def norm(label, x, weight, out=None, residual=None):
            key = 'rmsnormRMSNormKernel' if residual is None else 'fused_add_rmsnormFusedAddRMSNormKernel'
            row = copy.deepcopy(self.rows[key])
            writes = [(0, 0, u64(x)), (0, 8, struct.pack('<q', n)), (3, 0, struct.pack('<q', n))]
            writes += [(1, 0, u64(weight)), (2, 0, u64(out))] if residual is None else [(1, 0, u64(residual)), (2, 0, u64(weight))]
            writes.append((2 if residual is None else 1, 8, struct.pack('<q', n)))
            call(label, lambda: r.packed(label, row, writes, [n, 1, 1]))

        call('embedding', lambda: torch.index_select(self.w['model.embed_tokens.weight'], 0, p['ids'][:n], out=p['residual'][:n]))
        for i in range(self.layers):
            w = f'model.layers.{i}.'
            label = f'layer{i}/'
            if i == 0:
                norm(label + 'input_norm', p['residual'][:n], self.w[w + 'input_layernorm.weight'], out=p['hidden'][:n])
            else:
                norm(label + 'input_norm', p['hidden'][:n], self.w[w + 'input_layernorm.weight'], residual=p['residual'][:n])
            linear(label + 'qkv', p['hidden'][:n], self.w[w + 'self_attn.qkv'], p['qkv'][:n])
            call(label + 'qknorm', lambda: r.packed(label + 'qknorm', self.rows['fused_qknorm_half_warp'],
                 [(0, 0, u64(p['qkv'])), (0, 8, u64(p['qkv'])), (0, 48, u64(self.w[w + 'self_attn.q_norm.weight'])),
                  (0, 56, u64(self.w[w + 'self_attn.k_norm.weight'])), (0, 64, struct.pack('<I', n))], [3 * n, 1, 1]))
            call(label + 'rope', lambda: r.packed(label + 'rope', self.rows['fused_rope_kernel'],
                 [(0, 0, u64(p['qkv'])), (0, 8, u64(p['qkv'])), (0, 16, u64(self.b['rope'])),
                  (0, 24, u64(p['position'])), (0, 64, struct.pack('<I', n))], [3 * n, 1, 1]))
            call(label + 'kv_store', lambda: r.packed(label + 'kv_store', self.rows['store_kvcache_kernel'],
                 [(0, 0, u64(p['qkv'].data_ptr() + 2 * self.query)),
                  (0, 8, u64(p['qkv'].data_ptr() + 2 * self.query + self.kv_width)),
                  (0, 16, u64(self.kv[i][0])), (0, 24, u64(self.kv[i][1])), (0, 32, u64(p['slot'])),
                  (0, 80, struct.pack('<I', n)), (0, 88, struct.pack('<q', self.sequence + 1))], [n, 1, 1]))
            call(label + 'attention', lambda: r.triton(label + 'attention', '_fwd_kernel',
                 {'Q_Extend': p['qkv'][:n, :self.query].view(n, self.config['num_attention_heads'], self.config['head_dim']),
                  'K_Extend': self.kv[i][0][prefix + 1:prefix + n + 1], 'V_Extend': self.kv[i][1][prefix + 1:prefix + n + 1],
                  'O_Extend': p['attn'][:n].view(n, self.config['num_attention_heads'], self.config['head_dim']),
                  'K_Buffer': self.kv[i][0], 'V_Buffer': self.kv[i][1],
                  'qo_indptr': p['qo'], 'kv_indptr': p['kv'], 'kv_indices': self.b['indices']}, [1, 16, (n + 63) // 64]))
            linear(label + 'attn_out', p['attn'][:n], self.w[w + 'self_attn.o_proj.weight'], p['hidden'][:n])
            norm(label + 'post_norm', p['hidden'][:n], self.w[w + 'post_attention_layernorm.weight'], residual=p['residual'][:n])
            linear(label + 'gate_up', p['hidden'][:n], self.w[w + 'mlp.gate_up'], p['gate_up'][:n])
            call(label + 'silu', lambda: r.packed(label + 'silu', self.rows['act_and_mul_kernel'],
                 [(0, 0, u64(p['gate_up'])), (0, 8, u64(p['act'])), (0, 20, struct.pack('<I', n))], [n, 1, 1]))
            linear(label + 'down', p['act'][:n], self.w[w + 'mlp.down_proj.weight'], p['hidden'][:n])
        norm('final_norm', p['hidden'][:n], self.w['model.norm.weight'], residual=p['residual'][:n])
        call('lm_head', lambda: self.linear('lm_head', p['hidden'][n - 1:n],
             self.w.get('lm_head.weight', self.w['model.embed_tokens.weight']), self.b['logits']))
        call('sampling', self.sample)
        torch.cuda.synchronize()
        if record:
            r.import_frame(phase)
        r.record = previous
        r.phase.write_text('execute')
        return self.b['ids'].item()


def main():
    run = Path(sys.argv[1])
    runtime = ProductionRuntime(run)
    model = ProductionQwen(runtime)
    refs = json.loads((REPO / 'docs/minimal-serve/reference.json').read_text())['cases']
    timed = json.loads((REPO / 'docs/gpu-serve/l1-throughput-reference.json').read_text())['cases']
    refs += [c for c in timed if len(c['input_ids']) == 128 and len(c['output_ids']) == 128][:1]
    # Warm each production GEMM dispatch before reading its launch parameters.
    cached = []
    for case in refs:
        ids = case['input_ids']
        prefix = max([0, *[next((j for j, (a, b) in enumerate(zip(ids, old)) if a != b), min(len(ids), len(old))) for old in cached]])
        case['prefix_tokens'] = prefix
        cached.append(ids)
    unique = {(len(c['input_ids']), c['prefix_tokens']): c for c in refs}
    for case in unique.values():
        model.prefill(case['input_ids'], case['prefix_tokens'])
        model.prefill(case['input_ids'], case['prefix_tokens'])
    for case in unique.values():
        model.prefill(case['input_ids'], case['prefix_tokens'], record=True)
    results = []
    for index, case in enumerate(refs):
        start = time.monotonic()
        token = model.prefill(case['input_ids'], case['prefix_tokens'])
        ids = [token]
        for output in range(1, len(case['output_ids'])):
            token = model.step(token, len(case['input_ids']) + output - 1)
            ids.append(token)
        prefix = next((i for i, (a, b) in enumerate(zip(ids, case['output_ids'])) if a != b), len(ids))
        results.append({'case': index, 'input_ids': case['input_ids'], 'output_ids': ids,
                        'prefix_tokens': case['prefix_tokens'],
                        'expected_ids': case['output_ids'], 'matching_prefix': prefix,
                        'exact': ids == case['output_ids'], 'seconds': time.monotonic() - start})
        (run / 'result.json').write_text(json.dumps({'boundary': 'stock CUDA production prefill composition; not ModelOS', 'cases': results}, indent=2) + '\n')
        print('PRODUCTION_COMPOSE_CASE', index, prefix, flush=True)


if __name__ == '__main__':
    main()
