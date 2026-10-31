#!/usr/bin/env python3
"""Check real C layer outputs, KV positions and argmax against HF FP32."""
import ctypes as c
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from transformers import AutoModelForCausalLM

out = Path('/workspaces/repository/docs/test-results/evidence')
out.mkdir(parents=True, exist_ok=True)
libpath = '/workspaces/build/engine-probe.so'
subprocess.run(['gcc', '-shared', '-fPIC', '-O3', '-mavx2', '-mfma',
                '-ffp-contract=off', '-fno-math-errno', '-fno-strict-aliasing',
                '-Iserve', 'tests/engine_probe.c', 'serve/qwen_fp.c', '-o', libpath], check=True)
lib = c.CDLL(libpath)
for name, args, result in [
    ('open', [c.c_char_p], c.c_int), ('alloc', [c.c_uint], c.c_void_p),
    ('bytes', [c.c_uint], c.c_ulonglong), ('guard', [c.c_void_p], c.c_int),
    ('free', [c.c_void_p], None), ('begin', [c.c_void_p, c.c_uint], None),
    ('layer', [c.c_void_p, c.c_uint, c.c_uint], None),
    ('hidden', [c.c_void_p], c.POINTER(c.c_float)),
    ('token', [c.c_void_p], c.c_uint), ('logit', [c.c_void_p], c.c_float),
]:
    fn = getattr(lib, 'probe_' + name)
    fn.argtypes, fn.restype = args, result
assert lib.probe_open(b'/workspaces/models/qwen3-0.6b/qwen3-bf16.bin') == 0
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
model = AutoModelForCausalLM.from_pretrained('/workspaces/models/qwen3-0.6b/hf',
    torch_dtype=torch.float32, attn_implementation='eager').eval()
reference = json.loads(Path('docs/minimal-serve/reference.json').read_text())
tokens = reference['cases'][0]['input_ids'][:3]
hidden = {}
def hook(index):
    def capture(module, inputs, output):
        hidden[index] = (output[0] if isinstance(output, tuple) else output).detach().numpy().copy()
    return capture
for i, layer in enumerate(model.model.layers):
    layer.register_forward_hook(hook(i))
with torch.inference_mode():
    expected = model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0].numpy()
report = {'hidden_atol': 0.0005, 'hidden_rtol': 0.0005, 'logit_atol': 0.005,
          'input_ids': tokens, 'layers': [], 'arena_capacities': [], 'pass': False}
try:
    # Exercise minimum useful, intermediate and maximum KV layouts with real layers.
    for capacity in (3, 64, 256):
        state = lib.probe_alloc(capacity)
        assert state
        try:
            size = lib.probe_bytes(capacity)
            assert size - lib.probe_bytes(0) == 2 * 28 * capacity * 1024 * 4
            for pos, token in enumerate(tokens):
                lib.probe_begin(state, token)
                for layer in range(28):
                    lib.probe_layer(state, layer, pos)
                    actual = np.ctypeslib.as_array(lib.probe_hidden(state), shape=(1024,))
                    target = hidden[layer][0, pos]
                    delta = float(np.max(np.abs(actual - target)))
                    report['layers'].append(dict(capacity=capacity, position=pos, layer=layer, max_abs=delta))
                    assert np.allclose(actual, target, atol=0.0005, rtol=0.0005), report['layers'][-1]
                    assert lib.probe_guard(state), ('arena guard', capacity, pos, layer)
                actual_token = lib.probe_token(state)
                assert actual_token == int(expected[pos].argmax()), (capacity, pos, actual_token)
                assert abs(lib.probe_logit(state) - float(expected[pos].max())) <= 0.005
            report['arena_capacities'].append(dict(capacity=capacity, bytes=size, guard_intact=True))
        finally:
            lib.probe_free(state)
    report['pass'] = True
finally:
    (out/'numerics.json').write_text(json.dumps(report, indent=2) + '\n')
print('NUMERICS_PASS layers=252 capacities=3,64,256 positions=0,1,2')
