# SPDX-License-Identifier: MIT
"""Original first-layer kernels over observed stock operands, under CUDA.

This is a component observer, not a model runtime. Shapes, CUBINs and arguments
come from the native completed Program; weights stay in the sole model Image.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.qwen3_5.head_control import Cuda, comparison
from tests.support.gpu_observation import kernel_parameters


def row_view(capture, name, position, *, batch_row=None):
    """Select an actual saved token row, never assume its nominal corpus shape."""
    view = next(v for v in capture['tensors'] if v['name'] == name)
    shape = view['saved_shape']
    axis = view['token_axis']
    if view['dtype'] != 'torch.bfloat16' or axis is None or any(n != 1 for n in shape[:axis]):
        raise ValueError('Component needs a dense BF16 token-row observation: '+name)
    if view.get('row_kind') == 'batch':
        if batch_row is None or capture.get('position') != position:
            raise ValueError('Batch decode needs an actual Request row and matching token position')
        index = batch_row-view['row_start']
    else:
        index = position-view['token_start']
    if not 0 <= index < shape[axis]:
        raise ValueError('Actual position is outside saved token rows')
    size = math.prod(shape[axis+1:])*2
    return dict(file=view['file'], offset=index*size, bytes=size, name=name, position=position, batch_row=batch_row)


def launch_description(entry, bank, descriptors, base, manifest):
    raw = descriptors[bank['qmd']-base:bank['qmd']-base+384]
    if len(raw) != 384:
        raise ValueError('Original QMD extent is incomplete')
    bits = int.from_bytes(raw, 'little')
    field = lambda hi, lo: bits >> lo & ((1 << (hi-lo+1))-1)
    module = next(x for x in manifest['layout']['programs'] if x['entry'] == entry['name'])
    return dict(name=entry['name'], module=dict(offset=module['offset'], bytes=module['bytes']),
        grid=[field(1279,1248), field(1295,1280), field(1327,1312)],
        block=[field(1103,1088), field(1119,1104), field(1127,1120)],
        shared=field(1162,1152)*128-entry['resources']['shared_section_bytes'],
        parameters=bank['parameters'].hex(), qmd=bank['qmd'])


def plan(native_observation, original_stages, image):
    observed, stages, image = map(Path, (native_observation, original_stages, image))
    actual = json.loads((observed/'result.json').read_text())
    registry = json.loads((observed/'registry.json').read_text())
    source = json.loads((stages/'stages.json').read_text())
    manifest = json.loads(image.with_name('image.json').read_text())
    capture = source['captures'][0]
    position = actual['work']['position']
    if not actual['observed'] or actual['work']['count'] != 1 or not capture['complete']:
        raise ValueError('Need a completed sampled single-row Program and original capture')
    ids = struct.unpack('<Q', (observed/'input-ids.cpu.i64').read_bytes())
    if capture['input_ids'][position] != ids[0]:
        raise ValueError('Original and native observed token positions differ')
    descriptors = (observed/'descriptors.bin').read_bytes()
    push = (observed/'push.bin').read_bytes()
    base = registry['descriptor_va']
    def first(predicate):
        entry = next(e for e in registry['entries'] if predicate(e['name']))
        r = entry['resources']
        banks = kernel_parameters(push, descriptors, base, r['program'], r['parameter_base'], r['parameter_bytes'])
        return launch_description(entry, banks[0], descriptors, base, manifest)
    norm = first(lambda n: 'kernelsrmsnormRMSNormKernel' in n)
    quant = first(lambda n: n == '_static_quant_fp8')
    projection = first(lambda n: 'sm120_fp8_gemv_kernelILj16384ELj5120E' in n)
    # Preserve original rows/strides/epsilon and specialization launch. Only
    # borrowed allocation addresses change when the CUDA driver owns them.
    nraw, qraw = bytes.fromhex(norm['parameters']), bytes.fromhex(quant['parameters'])
    if len(nraw) != 52 or len(qraw) != 56 or struct.unpack_from('<Q', nraw, 8)[0] != 1:
        raise ValueError('Original norm/quantizer call is not the sampled row ABI')
    if struct.unpack_from('<II', qraw, 24) != (5120,5120):
        raise ValueError('Original first projection input extent differs')
    prefix = 'model.layers.0.linear_attn.in_proj_qkvz'
    names = ['model.layers.0.input_layernorm.weight', prefix+'.weight', prefix+'.input_scale', prefix+'.sm120_fp8_alpha']
    tensors = {t['name']: dict(offset=t['offset'], bytes=t['bytes'])
               for t in manifest['layout']['tensors'] if t['name'] in names}
    if len(tensors) != len(names):
        raise ValueError('Same Image first-layer tensors are missing')
    views = {key: row_view(capture, name, position) for key, name in (
        ('embedding', 'model.input_embeds'), ('normalized', 'model.layers.0.input_layernorm.output'),
        ('projected', prefix+'.output.0'))}
    if [views[k]['bytes'] for k in ('embedding','normalized','projected')] != [10240,10240,32768]:
        raise ValueError('Actual original first-layer tensor row extent differs')
    return dict(format='modelos-original-stage-control-v1', image=str(image.resolve()),
        data_disks=[dict(path=str(image.resolve()), device='vda', readonly=True)],
        original_stages=str(stages.resolve()), native_observation=str(observed.resolve()),
        source_phase=capture['phase'], source_rows=capture['rows'], position=position,
        token=ids[0], norm=norm, quantizer=quant, projection=projection, tensors=tensors, views=views,
        boundary='Original native norm/static-FP8-quantizer/SM120-GEMV CUBINs and actual sampled CB0/QMD scalars, same Image weights, actual stock source row. Stock125-row prefill versus native1-row shape; differences report only, no model execution, gate or timing qualification.')


def freeze(inputs, storage):
    return plan(**inputs)


def bf16_difference(raw, reference):
    result = comparison(raw, reference)
    decode = lambda data: [struct.unpack('<f', struct.pack('<I', x[0] << 16))[0]
                           for x in struct.iter_unpack('<H', data)]
    values, other = decode(raw), decode(reference)
    differences = [abs(a-b) for a,b in zip(values, other) if math.isfinite(a) and math.isfinite(b)]
    return dict(result, elements=len(values), element_differences=sum(a != b for a,b in zip(values, other)),
        nonfinite=sum(not math.isfinite(a) for a in values), max_finite_abs=max(differences, default=None),
        mean_finite_abs=sum(differences)/len(differences) if differences else None)


def worker(config, output):
    import ctypes as c
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cuda, ctx = Cuda(), c.c_void_p()
    result = dict(complete=False, boundary=config['boundary'], position=config['position'])
    try:
        cuda.call('cuInit', [c.c_uint], 0)
        device = c.c_int()
        cuda.call('cuDeviceGet', [c.POINTER(c.c_int), c.c_int], c.byref(device), 0)
        cuda.call('cuCtxCreate_v2', [c.POINTER(c.c_void_p), c.c_uint, c.c_int], c.byref(ctx), 0, device)
        addresses = {}
        with Path('/dev/vda').open('rb') as image:
            functions = {key: cuda.load(image, config[key]) for key in ('norm','quantizer','projection')}
            for name, row in config['tensors'].items():
                address = cuda.allocate(row['bytes'])
                addresses[name] = address
                image.seek(row['offset'])
                for at in range(0, row['bytes'], 8 << 20):
                    raw = image.read(min(8 << 20, row['bytes']-at))
                    if not raw: raise EOFError('Same Image tensor is truncated')
                    cuda.upload(address+at, raw)
        source = {}
        for name, view in config['views'].items():
            with (Path(config['original_stages'])/view['file']).open('rb') as f:
                f.seek(view['offset'])
                source[name] = f.read(view['bytes'])
            if len(source[name]) != view['bytes']: raise EOFError('Original observed row is truncated')
            addresses[name] = cuda.allocate(view['bytes'])
            cuda.upload(addresses[name], source[name])
        addresses['native_norm'] = cuda.allocate(10240)
        addresses['quantized'] = cuda.allocate(5120)
        addresses['native_projection'] = cuda.allocate(32768)
        def launch(key, patches):
            raw = bytearray.fromhex(config[key]['parameters'])
            for at, name in patches:
                struct.pack_into('<Q', raw, at, addresses[name])
            cuda.launch(functions[key], config[key], bytes(raw))
        launch('norm', [(0,'embedding'), (16,'model.layers.0.input_layernorm.weight'), (24,'native_norm')])
        raw = cuda.download(addresses['native_norm'], 10240)
        (output/'native-norm.bf16').write_bytes(raw)
        result['norm'] = bf16_difference(raw, source['normalized'])
        prefix = 'model.layers.0.linear_attn.in_proj_qkvz'
        for tag, name in [('native_norm', 'native_norm'), ('source_norm', 'normalized')]:
            launch('quantizer', [(0,name), (8,'quantized'), (16,prefix+'.input_scale')])
            (output/(tag+'-quantized.e4m3')).write_bytes(cuda.download(addresses['quantized'], 5120))
            launch('projection', [(0,'native_projection'), (8,'quantized'), (16,prefix+'.weight'), (24,prefix+'.sm120_fp8_alpha')])
            raw = cuda.download(addresses['native_projection'], 32768)
            (output/(tag+'-projection.bf16')).write_bytes(raw)
            result[tag+'_projection'] = bf16_difference(raw, source['projected'])
        result['complete'] = True
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        if ctx.value:
            for module in reversed(cuda.modules): cuda.driver.cuModuleUnload(module)
            for at in reversed(cuda.allocations): cuda.driver.cuMemFree_v2(c.c_uint64(at))
            cuda.driver.cuCtxDestroy_v2(ctx)
        (output/'done.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan','worker'])
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    a = parser.parse_args()
    config = json.loads(a.inputs.read_text())
    if a.mode == 'plan': print(json.dumps(plan(**config), indent=2))
    else: worker(config, a.output)


if __name__ == '__main__': main()
