#!/usr/bin/env python3
"""Derive an explicit FP32-activation mode; keep upstream weight/GEMV/scheduler code."""
import difflib
from pathlib import Path
import re
import shutil

root = Path('/workspaces/megakernel')
source = root / 'qwen-padded'
target = root / 'qwen-fp32'
shutil.copytree(source, target, dirs_exist_ok=True)
file = target / 'csrc/kernel.cu'
before = file.read_text()
text = before
names = ('k_cache', 'v_cache', 'layer_k_cache', 'layer_v_cache', 'kc', 'vc', 'k_pos', 'v_pos',
         'cos_table', 'sin_table', 'cos_pos', 'sin_pos', 'hidden_out', 'hidden_buffer')
text = re.sub(r'\b__nv_bfloat16(\s*\*\s*(?:__restrict__\s*)?)(' + '|'.join(names) + r')\b', r'float\1\2', text)
text = text.replace('const __nv_bfloat16 *__restrict__ input,', 'const void *__restrict__ input,')
text = text.replace('float *__restrict__ v_out) {', 'float *__restrict__ v_out, bool input_is_bf16) {')
for index in ('i', 'i1'):
    text = text.replace(f'__bfloat162float(__ldg(input + {index}))',
                        f'(input_is_bf16 ? __bfloat162float(__ldg((const __nv_bfloat16 *)input + {index})) : __ldg((const float *)input + {index}))')
text = text.replace('const __nv_bfloat16 *layer_input = (layer == 0) ? embed_row : hidden_buffer;',
                    'const void *layer_input = (layer == 0) ? (const void *)embed_row : (const void *)hidden_buffer;')
assert text.count('g_q, g_k, g_v);') == 2
text = text.replace('g_q, g_k, g_v);', 'g_q, g_k, g_v, layer == 0);')
for name in ('cos_pos', 'sin_pos'):
    text = text.replace(f'__bfloat162float(__ldg({name} + i))', f'__ldg({name} + i)')
text = text.replace('kc[i] = __float2bfloat16(kf);', 'kc[i] = kf;')
text = text.replace('vc[i] = __float2bfloat16(v_head[i]);', 'vc[i] = v_head[i];')
for name in ('k', 'v'):
    pattern = (r'uint2 ' + name + r'_u2 =\s*__ldg\(reinterpret_cast<const uint2 \*>\(' + name + r'_pos \+ q_idx\)\);\s*'
               r'__nv_bfloat16 \*' + name + r'_ptr = reinterpret_cast<__nv_bfloat16 \*>\(&' + name + r'_u2\);')
    text, count = re.subn(pattern, f'float4 {name}_vec = __ldg(reinterpret_cast<const float4 *>({name}_pos + q_idx));', text)
    assert count == 1, (name, count)
    for i, field in enumerate('xyzw'):
        text = text.replace(f'__bfloat162float({name}_ptr[{i}])', f'{name}_vec.{field}')
text = text.replace('hidden_out[m] = __float2bfloat16(sum + g_residual[m]);', 'hidden_out[m] = sum + g_residual[m];')
for i in ('i', 'i1'):
    text = text.replace(f'__bfloat162float(hidden_buffer[{i}])', f'hidden_buffer[{i}]')
for name in ('cos_table', 'sin_table'):
    text = text.replace(f'(const __nv_bfloat16 *){name}', f'(const float *){name}')
for name in ('k_cache', 'v_cache', 'hidden_buffer'):
    text = text.replace(f'(__nv_bfloat16 *){name}', f'(float *){name}')
# Reuse the completed generation, rather than clearing it while peer CTAs run.
for name in ('ldg_decode_kernel_persistent', 'ldg_decode_kernel_direct'):
    begin = text.index(name + '(')
    begin = text.index('  if (block_id == 0 && threadIdx.x == 0) {', begin)
    end = text.index('  AtomicGridSync grid{', begin)
    end = text.index('};', end) + 2
    text = text[:begin] + '''  if (block_id == 0 && threadIdx.x == 0) {
    atomicExch(kv_flag, 0u);
    atomicExch(attn_flag, 0u);
  }
  __syncthreads();
  unsigned int initial_generation = threadIdx.x == 0 ? atomicAdd(barrier_sense, 0u) : 0u;
  AtomicGridSync grid{barrier_counter, barrier_sense, (unsigned int)gridDim.x,
                      initial_generation};
  grid.sync();''' + text[end:]
file.write_text(text)
patch = Path('/workspaces/repository/serve/megakernel/qwen-fp32-activations.patch')
patch.write_text(''.join(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
                                           fromfile='a/csrc/kernel.cu', tofile='b/csrc/kernel.cu')))
print('QWEN_FP32_SOURCE_READY', patch)
