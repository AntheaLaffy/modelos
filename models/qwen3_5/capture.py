# SPDX-License-Identifier: MIT
"""Decode original SGLang GDN specialization and ABI evidence, without a GPU."""
import argparse
import json
from pathlib import Path
import struct

from kernels.capture.recording.inventory import elf_sections, parameter_layout

ENTRIES = (
    '_fused_qkvzba_causal_conv1d_update_contiguous_kernel',
    'fused_recurrent_gated_delta_rule_packed_decode_kernel',
    '_layer_norm_fwd_1pass_kernel',
)
# Native Buffer field order. Each comes from an actual Torch view, not raw
# launch-parameter pointer scanning. Last two outputs reuse dead QKV/B scratch.
VIEWS = (
    (0, 'mixed_qkvz'), (0, 'mixed_ba'), (0, 'conv_state'),
    (1, 'h0'), (1, 'ht'), (1, 'ssm_state_indices'),
    (0, 'conv_weight'), (1, 'A_log'), (1, 'dt_bias'), (2, 'W'),
    (0, 'mixed_qkv'), (0, 'z'), (0, 'b'), (0, 'a'),
    (1, 'o'), (2, 'Y'), (2, 'Rstd'),
)
WIDTHS = {'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int32': 4}


def span(tensor):
    shape, stride = tensor['shape'], tensor['stride']
    width = WIDTHS[tensor['dtype']]
    if len(shape) != len(stride) or any(n <= 0 for n in shape) or any(n < 0 for n in stride):
        raise ValueError('Invalid original GDN tensor view')
    return width * (1 + sum((n-1)*s for n, s in zip(shape, stride)))


def packed(parameters):
    end = max(row['offset'] + row['size'] for row in parameters)
    result = bytearray(end)
    for row in parameters:
        data = bytes.fromhex(row['hex'])
        if len(data) != row['size']:
            raise ValueError('Incomplete original parameter bytes')
        result[row['offset']:row['offset']+len(data)] = data
    return bytes(result)


def decode(inventory):
    data = json.loads(Path(inventory).read_text())
    launches, logical = [], []
    for name in ENTRIES:
        launch = next(row for row in data['launches'] if row['name'] == name)
        # Join on the observed function, not a cache filename or source name.
        tensor = next(row for row in data['triton'] if row['name'] == name
                      and row['function'] == launch['function'] and row['pid'] == launch['pid'])
        if len(launch['module_paths']) != 1:
            raise ValueError('GDN original entry module identity is unresolved: '+name)
        module = Path(launch['module_paths'][0])
        layout = parameter_layout(elf_sections(module)[0], name)
        witness = [(row['index'], row['offset'], row['size']) for row in launch['parameters']]
        if layout != witness:
            raise ValueError('Original GDN parameter ABI differs from its ELF: '+name)
        launches.append(launch)
        logical.append(tensor)
    c, r, n = [row['arguments'] for row in logical]
    words = [r['H'], r['HV'], r['K'], r['V'], c['KERNEL_WIDTH'], c['NUM_STATE_SLOTS'],
             c['BLOCK_SIZE'], r['BV'], *[row['block'][0] for row in launches],
             launches[1]['dynamic_shared'], struct.unpack('<I', struct.pack('<f', r['scale']))[0],
             struct.unpack('<I', struct.pack('<f', n['eps']))[0]]
    rows = c['mixed_qkv']['shape'][0]
    if (r['mixed_qkv']['pointer'] != c['mixed_qkv']['pointer']
            or n['X']['pointer'] != r['o']['pointer']
            or n['Z']['pointer'] != c['z']['pointer']):
        raise ValueError('Observed GDN stages do not have matching producer/consumer views')
    views = [logical[index]['arguments'][name] for index, name in VIEWS]
    raw = bytearray(struct.pack('<8s15I', b'MOSGDN01', *words, rows))
    for tensor in views:
        raw += struct.pack('<QQ', tensor['pointer'], span(tensor))
    for launch in launches:
        parameters = packed(launch['parameters'])
        raw += struct.pack('<8I', *launch['grid'], *launch['block'], launch['dynamic_shared'], len(parameters))
        raw += parameters
    report = dict(format='modelos-qwen35-gdn-source-v1', inventory=str(Path(inventory).resolve()),
                  specialization=words, rows=rows,
                  views=[dict(name=name, **view) for (_, name), view in zip(VIEWS, views)],
                  entries=[dict(name=row['name'], module=row['module_paths'][0], grid=row['grid'],
                                block=row['block'], shared=row['dynamic_shared'],
                                parameters=row['parameters']) for row in launches],
                  boundary='Original tensor views joined to witnessed entry function and ELF ABI; no GPU, transformed weight export or native inference')
    return bytes(raw), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw, report = decode(args.inventory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(raw)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(bytes=len(raw), rows=report['rows'], entries=len(report['entries']), boundary=report['boundary'])))


if __name__ == '__main__':
    main()
