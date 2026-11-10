#!/usr/bin/env python3
"""Builder control for a Qwen forward made from witnessed production cubins.

No GPU arithmetic is implemented here. The host binds captured parameter ABIs;
PyTorch owns storage and runs its production cast/argmax at the output boundary.
This stock-CUDA control is not a ModelOS execution result.
"""
import ast
import copy
import ctypes as C

import json
from pathlib import Path
import struct
import sys
import time

import torch
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[2]
MODEL = Path('/workspaces/models/qwen3-0.6b/hf')
INV = json.loads((REPO / 'docs/kernels/inventory.json').read_text())
# The checkpoint's own geometry; adapters that outlive one forward read these.
CONFIG = json.loads((MODEL / 'config.json').read_text())
HIDDEN = CONFIG['hidden_size']
INTERMEDIATE = CONFIG['intermediate_size']
LAYERS = CONFIG['num_hidden_layers']
VOCAB = CONFIG['vocab_size']
QUERY = CONFIG['num_attention_heads'] * CONFIG['head_dim']
KV_WIDTH = CONFIG['num_key_value_heads'] * CONFIG['head_dim']
KV_HEADS = CONFIG['num_key_value_heads']
HEAD_DIM = CONFIG['head_dim']
# The one captured run's serving context; its KV cache holds context+1 slots.
CONTEXT = 2048


def u64(v):
    return struct.pack('<Q', v.data_ptr() if hasattr(v, 'data_ptr') else v)


class Runtime:
    def __init__(self, run):
        self.run = run
        self.driver = C.CDLL('libcuda.so.1')
        self.modules = {}
        self.functions = {}
        self.resources = {}
        self.schedule = []
        self.record = True
        self.buffers = {}
        self.phase = run / 'phase'

    def api(self, name, types, *args):
        fn = getattr(self.driver, name)
        fn.argtypes = types
        fn.restype = C.c_int
        result = fn(*args)
        if result:
            raise RuntimeError(f'{name}: CUDA status={result}')

    def tensor(self, name, tensor):
        self.buffers[name] = tensor
        return tensor

    def select(self, text, predicate=lambda r: True):
        rows = [r for r in INV['launches'] if text in r['name'] and predicate(r)]
        assert rows, text
        assert all(r['identity'] in ('exact module', 'identical entry payload; distinct containers') for r in rows)
        return copy.deepcopy(rows[0])

    def function(self, row):
        key = (row['modules'][0]['path'], row['name'])
        if key in self.functions:
            return self.functions[key]
        path = Path(key[0])
        if key[0] not in self.modules:
            blob = path.read_bytes()

            data = C.create_string_buffer(blob)
            module = C.c_void_p()
            self.api('cuModuleLoadData', [C.POINTER(C.c_void_p), C.c_void_p], C.byref(module), C.cast(data, C.c_void_p))
            self.modules[key[0]] = (module, data)
        function = C.c_void_p()
        self.api('cuModuleGetFunction', [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
                 C.byref(function), self.modules[key[0]][0], row['name'].encode())
        if row['dynamic_shared']:
            maximum = max([row['dynamic_shared'], *[r['dynamic_shared'] for r in INV['launches'] if r['name'] == row['name']]])
            self.api('cuFuncSetAttribute', [C.c_void_p, C.c_int, C.c_int], function, 8, maximum)
        self.functions[key] = function
        resources = {}
        for name, attribute in [('registers', 4), ('static_shared', 1), ('local_bytes', 3)]:
            value = C.c_int()
            self.api('cuFuncGetAttribute', [C.POINTER(C.c_int), C.c_int, C.c_void_p],
                     C.byref(value), attribute, function)
            resources[name] = value.value
        self.resources[key] = resources
        return function

    def launch(self, label, row, arguments, grid=None):
        function = self.function(row)
        assert len(arguments) == len(row['parameters']), label
        args = [(C.c_ubyte * len(b)).from_buffer_copy(b) for b in arguments]
        pointers = (C.c_void_p * len(args))(*[C.cast(v, C.c_void_p) for v in args])
        grid = grid or row['grid']
        if self.record:
            self.phase.write_text('compose/' + label)
        self.api('cuLaunchKernel', [C.c_void_p, *([C.c_uint] * 7), C.c_void_p,
                                   C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
                 function, *grid, *row['block'], row['dynamic_shared'], None, pointers, None)
        if self.record:
            self.api('cuCtxSynchronize', [])
            self.schedule.append({'label': label, 'entry': row['name'], 'module': row['modules'][0],
                                  'grid': grid, 'block': row['block'], 'shared': row['dynamic_shared'],
                                  **self.resources[(row['modules'][0]['path'], row['name'])],
                                  'parameters': [{'offset': p['offset'], 'size': len(b), 'hex': b.hex()}
                                                 for p, b in zip(row['parameters'], arguments)]})

    def packed(self, label, row, writes, grid=None):
        args = [bytearray.fromhex(p['hex']) for p in row['parameters']]
        for arg, offset, data in writes:
            assert offset + len(data) <= len(args[arg]), (label, arg, offset)
            args[arg][offset:offset + len(data)] = data
        self.launch(label, row, [bytes(b) for b in args], grid)

    def triton(self, label, name, values, grid=None):
        # Compiler metadata belongs to the first compilation, whereas launch
        # witnesses also cover later cache hits at the requested workload.
        grids = {tuple(r['grid']) for r in INV['launches'] if r['name'] == name
                 and r['phase'] == '128-128-b1'}
        metadata = next(r for r in INV['triton'] if r['name'] == name and r['grid'][0] == 1
                        and tuple(r['grid']) in grids)
        row = self.select(name, lambda r: r['name'] == name and r['grid'] == metadata['grid']
                          and r['phase'] == '128-128-b1')
        constants = {ast.literal_eval(k)[0] for k in metadata['constants']}
        names = [n for i, n in enumerate(metadata['signature']) if i not in constants
                 and metadata['signature'][n] != 'constexpr']
        args = []
        for n, p in zip(names, row['parameters']):
            v = values.get(n, metadata['arguments'][n])
            dtype = metadata['signature'][n]
            if dtype.startswith('*'):
                assert hasattr(v, 'data_ptr'), (n, v)
                args.append(u64(v))
            elif dtype == 'fp32':
                args.append(struct.pack('<f', v))
            else:
                args.append(int(v).to_bytes(p['size'], 'little', signed=v < 0))
        args += [bytes.fromhex(p['hex']) for p in row['parameters'][len(names):]]
        assert all(not int.from_bytes(b, 'little') for b in args[len(names):])
        self.launch(label, row, args, grid)

    def observed(self, phase, prefix=False):
        """Resolve ordinary framework launches after their lazy modules are loaded."""
        from inventory import elf_sections, parameter_layout, entry_payload
        if not hasattr(self, '_observed_modules'):
            self._observed_modules = {}
        modules = self._observed_modules
        for path in sorted(self.run.glob('module-*.cubin')):
            if path not in modules:
                modules[path] = elf_sections(path)
        result = []
        for path in self.run.glob('cupti-*.jsonl'):
            for text in path.read_text().splitlines():
                row = json.loads(text)
                matches_phase = row.get('phase', '').startswith(phase) if prefix else row.get('phase') == phase
                if row.get('event') != 'launch' or not matches_phase or not row.get('parameters'):
                    continue
                matches = []
                layout = [(p['index'], p['offset'], p['size']) for p in row['parameters']]
                for module, (sections, _) in modules.items():
                    if '.text.' + row['name'] in sections and parameter_layout(sections, row['name']) == layout:
                        matches.append((module, entry_payload(sections, row['name'])))
                assert matches and len({h for _, h in matches}) == 1, row['name']
                module, payload_source = matches[0]
                row['modules'] = [{'path': str(module)}]
                result.append(row)
        return result

    def export(self):
        """Retain the exact launch set and its live CUDA allocation contents once."""
        assert any(n['label'].startswith('sampling/') for n in self.schedule), 'Missing production sampling launches'
        ranges = {}
        queried = set()
        get_range = self.driver.cuMemGetAddressRange_v2
        get_range.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64]
        get_range.restype = C.c_int
        def allocation(pointer, required=False):
            if pointer in queried:
                return
            queried.add(pointer)
            base, size = C.c_uint64(), C.c_size_t()
            status = get_range(C.byref(base), C.byref(size), pointer)
            if status:
                assert not required and status in (1, 500), (hex(pointer), status)
                return
            ranges[base.value] = size.value
        for tensor in self.buffers.values():
            allocation(tensor.data_ptr(), True)
        nodes = [*self.schedule, *[node for frame in getattr(self, 'frames', {}).values() for node in frame]]
        for node in nodes:
            for param in node['parameters']:
                data = bytes.fromhex(param['hex'])
                for offset in range(0, len(data) - 7, 4):
                    pointer = struct.unpack_from('<Q', data, offset)[0]
                    if 0x100000000 <= pointer < (1 << 49):
                        allocation(pointer)
        records = []
        staging = C.create_string_buffer(8 * 1024 * 1024)
        with (self.run / 'memory.bin.partial').open('wb') as output:
            for base, size in sorted(ranges.items()):
                begin = output.tell()
                for offset in range(0, size, len(staging)):
                    count = min(len(staging), size - offset)
                    self.api('cuMemcpyDtoH_v2', [C.c_void_p, C.c_uint64, C.c_size_t],
                             C.cast(staging, C.c_void_p), base + offset, count)
                    blob = staging.raw[:count]
                    output.write(blob)
                records.append({'gpu': base, 'bytes': size, 'blob_offset': begin})
                print('COMPOSE_SNAPSHOT', hex(base), size, flush=True)
        (self.run / 'memory.bin.partial').rename(self.run / 'memory.bin')
        snapshot = {'boundary': 'stock CUDA builder export; not ModelOS', 'complete': True, 'nodes': self.schedule, 'allocations': records, 'metadata_gpu': self.buffers['metadata'].data_ptr(), 'buffers': {name: {'pointer': t.data_ptr(), 'shape': list(t.shape), 'stride': list(t.stride()), 'dtype': str(t.dtype), 'bytes': t.numel() * t.element_size()} for name, t in self.buffers.items()}}
        (self.run / 'schedule.json').write_text(json.dumps(snapshot, indent=2) + '\n')


class Qwen:
    """One forward of a checkpoint, with every shape read from its config."""

    def __init__(self, runtime):
        self.rt = r = runtime
        self.config = c = CONFIG
        self.hidden = hidden = HIDDEN
        self.intermediate = intermediate = INTERMEDIATE
        self.layers = LAYERS
        self.vocab = VOCAB
        self.query = QUERY
        self.kv_width = KV_WIDTH
        self.sequence = CONTEXT
        weights = {}
        for path in MODEL.glob('*.safetensors'):
            weights.update(load_file(path, device='cpu'))
        self.w = {}
        for name, value in weights.items():
            if any(name.endswith('.' + p + '.weight') for p in ['q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj']):
                continue
            self.w[name] = r.tensor(name, value.cuda())
        for layer in range(self.layers):
            base = f'model.layers.{layer}.'
            for target, parts in [('self_attn.qkv', ['q_proj', 'k_proj', 'v_proj']),
                                  ('mlp.gate_up', ['gate_proj', 'up_proj'])]:
                group = 'self_attn.' if target.startswith('self_attn') else 'mlp.'
                fused = torch.cat([weights[base + group + p + '.weight'] for p in parts], dim=0).cuda()
                self.w[base + target] = r.tensor(base + target, fused)
        del weights
        self.b = {}
        meta = r.tensor('metadata', torch.zeros(4, dtype=torch.int64, device='cuda'))
        self.b.update(ids=meta[:1], position=meta[1:2], slot=meta[2:3], indptr=meta[3:].view(torch.int32))
        for name, shape, dtype in [
                ('sampling_zero', (1,), torch.int64), ('sampling_counter', (1,), torch.int64),
                ('splits', (1,), torch.int32), ('uneven', (1,), torch.int32),
                ('residual', (1, hidden), torch.bfloat16), ('hidden', (1, hidden), torch.bfloat16),
                ('qkv', (1, self.query + 2 * self.kv_width), torch.bfloat16),
                ('attn', (1, self.query), torch.bfloat16),
                ('gate_up', (1, 2 * intermediate), torch.bfloat16),
                ('act', (1, intermediate), torch.bfloat16),
                ('logits', (1, self.vocab), torch.bfloat16),
                ('logits_fp32', (1, self.vocab), torch.float32),
                ('mid', (1, c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']), torch.float32),
                ('lse', (1, c['num_attention_heads'], c['num_key_value_heads']), torch.float32)]:
            self.b[name] = r.tensor(name, torch.zeros(shape, dtype=dtype, device='cuda'))
        self.b['indices'] = r.tensor('indices', torch.arange(1, self.sequence + 1, dtype=torch.int64, device='cuda'))
        self.b['splits'].fill_(8)
        self.kv = [r.tensor('kv.' + str(i), torch.zeros((2, self.sequence + 1, c['num_key_value_heads'], c['head_dim']),
                                                        dtype=torch.bfloat16, device='cuda')) for i in range(self.layers)]
        # SGLang constructs this cache under its CUDA default-device context.
        # CPU sin/cos introduces a different BF16 inference trajectory.
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        with torch.device('cuda'):
            rope = RotaryEmbedding(128, 128, 2048, 1000000, True, torch.bfloat16)
        self.b['rope'] = r.tensor('rope', rope.cos_sin_cache.cuda())
        self.rows = {}
        for key in ['indexSelectSmallIndex', 'gemvx', 'fused_qknorm_half_warp',
                    'fused_rope_kernel', 'act_and_mul_kernel', 'store_kvcache_kernel']:
            self.rows[key] = r.select(key, lambda a: a['phase'] == '128-128-b1'
                                      and a['static_shared'] == 0)
        for key in ['rmsnormRMSNormKernel', 'fused_add_rmsnormFusedAddRMSNormKernel']:
            self.rows[key] = r.select(key, lambda a: a['grid'][0] == 1
                                      and int.from_bytes(bytes.fromhex(a['parameters'][3]['hex']), 'little') == 1)
        # The compact inventory deduplicates launch geometry, so the down and
        # attention-output projections share one row there. Read each complete
        # production parameter template from the original graph extraction.
        self.linears = {}
        def flatten(nodes):
            for node in nodes:
                yield node
                yield from flatten(node.get('children', []))
        for path in Path(INV['run']).glob('graphs-*.jsonl'):
            for line in path.open():
                event = json.loads(line)
                if event['event'] != 'graph_nodes':
                    continue
                for node in flatten(event['nodes']):
                    if node.get('name') != self.rows['gemvx']['name'] or not node.get('parameters'):
                        continue
                    dimensions = struct.unpack_from('<III', bytes.fromhex(node['parameters'][0]['hex']), 64)
                    if dimensions not in self.linears:
                        self.linears[dimensions] = dict(node, modules=self.rows['gemvx']['modules'])
        head = r.select('gemvx', lambda a: a['phase'] == '128-128-b1' and a['grid'][0] == 18992)
        self.linears[(self.hidden, self.vocab, self.hidden)] = head
        # PyTorch loads its CUDA modules lazily during the first driver launch.
        # Warm the exact sampling shape so its ELF ABI exists before observation.
        r.phase.write_text('warmup_sampling')
        for _ in range(2):
            self.b['logits_fp32'].copy_(self.b['logits'])
            torch.argmax(self.b['logits_fp32'], dim=-1, out=self.b['ids'])
        torch.cuda.synchronize()
        sampler = r.observed('warmup_sampling')
        assert len(sampler) == 2 and 'direct_copy_kernel_cuda' in sampler[0]['name'] and 'ArgMaxOps' in sampler[1]['name']
        self.cast, self.argmax = sampler
        assert self.argmax['parameters'][0]['size'] == 1064 and self.argmax['grid'][0] == 1
        # Reduce.cuh's ReduceOp tail: semaphores, base_idx, two bools, noutputs.
        # Give its four-byte semaphore an owned eight-byte slot, permitting an
        # unchanged captured int64 copy kernel to reset it without over-writing
        # an adjacent allocation. The argmax arithmetic itself is unchanged.
        self.copy_binding = json.loads((REPO / 'docs/kernels/native-copy-binding.json').read_text())
        self.copy_row = r.select('_small_copy_kernel', lambda a: str(Path(self.copy_binding['cubin'])) in a['module_paths'])

    def linear(self, label, x, weight, out):
        n, k = weight.shape
        row = self.linears[(k, n, k)]
        self.rt.packed(label, row, [(0, 0, u64(weight)), (0, 16, u64(x)), (0, 32, u64(out)),
                                   (0, 48, u64(out))])

    def norm(self, label, x, weight, out=None, residual=None):
        key = 'rmsnormRMSNormKernel' if residual is None else 'fused_add_rmsnormFusedAddRMSNormKernel'
        writes = [(0, 0, u64(x))]
        if residual is None:
            writes += [(1, 0, u64(weight)), (2, 0, u64(out))]
        else:
            writes += [(1, 0, u64(residual)), (2, 0, u64(weight))]
        self.rt.packed(label, self.rows[key], writes)

    def step(self, token, position):
        r, b = self.rt, self.b
        metadata = C.create_string_buffer(struct.pack('<qqqii', token, position, position + 1, 0, position + 1))
        r.api('cuMemcpyHtoD_v2', [C.c_uint64, C.c_void_p, C.c_size_t],
              r.buffers['metadata'].data_ptr(), C.cast(metadata, C.c_void_p), 32)
        self.rt.packed('embedding', self.rows['indexSelectSmallIndex'],
                       [(0, 0, u64(b['residual'])), (1, 0, u64(self.w['model.embed_tokens.weight'])), (2, 0, u64(b['ids']))])
        for i in range(self.layers):
            p = f'model.layers.{i}.'
            label = f'layer{i}/'
            if i == 0:
                self.norm(label + 'input_norm', b['residual'], self.w[p + 'input_layernorm.weight'], out=b['hidden'])
            else:
                self.norm(label + 'input_norm', b['hidden'], self.w[p + 'input_layernorm.weight'], residual=b['residual'])
            self.linear(label + 'qkv', b['hidden'], self.w[p + 'self_attn.qkv'], b['qkv'])
            r.packed(label + 'qknorm', self.rows['fused_qknorm_half_warp'],
                     [(0, 0, u64(b['qkv'])), (0, 8, u64(b['qkv'])),
                      (0, 48, u64(self.w[p + 'self_attn.q_norm.weight'])),
                      (0, 56, u64(self.w[p + 'self_attn.k_norm.weight'])), (0, 64, struct.pack('<I', 1))], [3, 1, 1])
            r.packed(label + 'rope', self.rows['fused_rope_kernel'],
                     [(0, 0, u64(b['qkv'])), (0, 8, u64(b['qkv'])), (0, 16, u64(b['rope'])),
                      (0, 24, u64(b['position'])), (0, 64, struct.pack('<I', 1))], [3, 1, 1])
            # KV-store is bound below from its upstream, captured ABI.
            self.store(label, i)
            values = {'Q': b['qkv'][:, :self.query].view(1, self.config['num_attention_heads'], self.config['head_dim']),
                      'K_Buffer': self.kv[i][0], 'V_Buffer': self.kv[i][1],
                      'kv_indptr': b['indptr'], 'kv_indices': b['indices'], 'Att_Out': b['mid'], 'Att_Lse': b['lse'],
                      'num_kv_splits': b['splits'], 'uneven_batch': b['uneven']}
            r.triton(label + 'decode1', '_fwd_grouped_kernel_stage1', values)
            r.triton(label + 'decode2', '_fwd_kernel_stage2', {'Mid_O': b['mid'], 'Mid_O_1': b['lse'],
                     'O': b['attn'].view(1, self.config['num_attention_heads'], self.config['head_dim']),
                     'kv_indptr': b['indptr'], 'num_kv_splits': b['splits']})
            self.linear(label + 'attn_out', b['attn'], self.w[p + 'self_attn.o_proj.weight'], b['hidden'])
            self.norm(label + 'post_norm', b['hidden'], self.w[p + 'post_attention_layernorm.weight'], residual=b['residual'])
            self.linear(label + 'gate_up', b['hidden'], self.w[p + 'mlp.gate_up'], b['gate_up'])
            r.packed(label + 'silu', self.rows['act_and_mul_kernel'],
                     [(0, 0, u64(b['gate_up'])), (0, 8, u64(b['act'])), (0, 20, struct.pack('<I', 1))], [1, 1, 1])
            self.linear(label + 'down', b['act'], self.w[p + 'mlp.down_proj.weight'], b['hidden'])
        self.norm('final_norm', b['hidden'], self.w['model.norm.weight'], residual=b['residual'])
        self.linear('lm_head', b['hidden'], self.w.get('lm_head.weight', self.w['model.embed_tokens.weight']), b['logits'])
        result = self.sample()
        if r.record:
            r.export()
            r.phase.write_text('execute')
            r.record = False
        return result

    def sample(self):
        r, b = self.rt, self.b
        copy_args = []
        for _, size, _, _, name in self.copy_binding['bindings']:
            if name == 'source0':
                value = b['sampling_zero'].data_ptr()
            elif name == 'dest0':
                value = b['sampling_counter'].data_ptr()
            elif name == 'size0' or name.startswith('cols'):
                value = 1
            else:
                value = 0
            copy_args.append(value.to_bytes(size, 'little'))
        r.launch('sampling/reset', self.copy_row, copy_args, [1, 1, 1])
        r.packed('sampling/cast', self.cast, [])
        r.packed('sampling/argmax', self.argmax, [(0, 1040, u64(b['sampling_counter']))])
        result = b['ids'].item()
        return result

    def store(self, label, i):
        b = self.b
        self.rt.packed(label + 'kv_store', self.rows['store_kvcache_kernel'],
                       [(0, 0, u64(b['qkv'].data_ptr() + 2 * self.query)), (0, 8, u64(b['qkv'].data_ptr() + 2 * self.query + self.kv_width)),
                        (0, 16, u64(self.kv[i][0])), (0, 24, u64(self.kv[i][1])),
                        (0, 32, u64(b['slot'])), (0, 80, struct.pack('<I', 1)),
                        (0, 88, struct.pack('<q', self.sequence + 1))], [1, 1, 1])


def main():
    run = Path(sys.argv[1])
    r = Runtime(run)
    model = Qwen(r)
    refs = json.loads((REPO / 'docs/minimal-serve/reference.json').read_text())['cases']
    results = []
    for case_index, case in enumerate(refs):
        start = time.monotonic()
        for pos, token in enumerate(case['input_ids']):
            next_id = model.step(token, pos)
        ids = [next_id]
        for n in range(1, len(case['output_ids'])):
            next_id = model.step(next_id, len(case['input_ids']) + n - 1)
            ids.append(next_id)
        prefix = next((i for i, (a, b) in enumerate(zip(ids, case['output_ids'])) if a != b), len(ids))
        row = {'case': case_index, 'output_ids': ids, 'expected_ids': case['output_ids'],
               'matching_prefix': prefix, 'exact': ids == case['output_ids'], 'seconds': time.monotonic() - start}
        results.append(row)
        print('COMPOSE_CASE', case_index, row['exact'], prefix, flush=True)
        (run / 'result.json').write_text(json.dumps({'boundary': 'stock CUDA composition; not ModelOS', 'cases': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
