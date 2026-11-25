"""A full-weight fine-tune's native Image, assembled the way `capture image` assembles its base.

A full-weight fine-tune keeps its base checkpoint's architecture, so it runs its base
Image's Programs. Its Image is the base recipe with the fine-tune's own inputs: the
weight bank `capture weights` packs from the fine-tune's checkpoint, rotary rows built
on the CPU from the fine-tune's configuration (as both base Images record), and the
base Image's Program bank with its numerical and execution records, copied unchanged
from the published base disk. The runtime directory is published as `capture image
--catalog` publishes it, under the fine-tune's own catalogue row. The base Image is
only read.

    ./modelos capture weights CHECKPOINT CONFIG --output WEIGHTS
    ./modelos capture finetune BASE --weights WEIGHTS --catalog CATALOG --output IMAGE

The layout is the base Image's: the same weight tensors at the same offsets, the
rotary table sized by the fine-tune's `max_position_embeddings`, and the Program bank
moved whole behind it with every Program row moved by the same amount. The bank keeps
the base's own packing, which predates `native_image.layout`'s rule that the last
module ends the bank, so it is not laid out again.
"""
import json
from pathlib import Path

# The configuration the base Image's tensors and Programs were built for. A fine-tune
# that differs in one of these is another architecture, not a fine-tune.
ARCHITECTURE = ('architectures', 'model_type', 'hidden_size', 'intermediate_size',
                'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
                'vocab_size', 'tie_word_embeddings', 'rope_theta', 'rope_scaling', 'rms_norm_eps',
                'hidden_act', 'attention_bias', 'use_sliding_window', 'torch_dtype')
ROTARY = 'rotary.cos_sin'


def check_architecture(config, base):
    differs = [key for key in ARCHITECTURE if config.get(key) != base.get(key)]
    if differs:
        raise ValueError('Fine-tune architecture differs from its base Image: ' + ', '.join(differs))


def derived_layout(model, weights):
    """The base Image's layout with the fine-tune's rotary table and the bank behind it."""
    from kernels.capture.image.native_image import PAGE, align
    base = model['layout']
    config = weights['configuration']
    if weights.get('format') != 'modelos-native-weights-v1' or weights['payload']['bytes'] != base['weights_bytes']:
        raise ValueError('Fine-tune weight pack differs from its base Image')
    objects = weights['objects']
    rows = [row for row in base['tensors'] if row['name'] != ROTARY]
    if {row['name'] for row in rows} != set(objects) or len(rows) != len(base['tensors']) - 1:
        raise ValueError('Fine-tune tensor schema differs from its base Image')
    for row in rows:
        named = objects[row['name']]
        stored = objects[named['alias_of']] if 'alias_of' in named else named
        if (row['offset'] != base['weights_offset'] + stored['offset'] or row['bytes'] != stored['bytes']
                or row['shape'] != named['shape'] or row['dtype'] != named['dtype']):
            raise ValueError('Fine-tune weight layout differs from its base Image: ' + row['name'])
    rope_offset = align(PAGE + base['weights_bytes'])
    if base['weights_offset'] != PAGE or base['rope_offset'] != rope_offset:
        raise ValueError('Base Image weight bank is not at its own page')
    rope_bytes = config['max_position_embeddings'] * config['head_dim'] * 4
    programs_offset = align(rope_offset + rope_bytes)
    shift = programs_offset - base['programs_offset']
    tensors = [dict(row, offset=rope_offset, bytes=rope_bytes,
                    shape=[config['max_position_embeddings'], config['head_dim']])
               if row['name'] == ROTARY else row for row in base['tensors']]
    return dict(base, rope_offset=rope_offset, rope_bytes=rope_bytes, programs_offset=programs_offset,
                bytes=align(programs_offset + base['programs_bytes']), tensors=tensors,
                programs=[dict(row, offset=row['offset'] + shift) for row in base['programs']])


def prepare(base, weights_dir, catalog, output):
    from kernels.capture.image.metadata import producer_commit, read_json
    from kernels.capture.image.native_descriptor import append_to_unpublished, read_published
    from kernels.capture.image.native_image import (
        PAGE, apply_catalog, copy_input, input_view, rotary_rows, transport_header,
        verify_program_payload)
    base, weights_dir, output = map(Path, (base, weights_dir, output))
    model = json.loads((base / 'image.json').read_text())
    source = base / model['payload']['file']
    if source.parent != base or source.stat().st_size != model['payload']['bytes']:
        raise ValueError('Missing or changed base Image')
    with source.open('rb') as stream:
        read_published(model, stream)
    weights = read_json((weights_dir / 'weights.json').read_bytes())
    config = weights['configuration']
    check_architecture(config, model['configuration'])
    image = derived_layout(model, weights)
    records = {key: model[key] for key in ('numerical', 'execution') if key in model}
    weight_input = input_view(weights_dir, weights, weights=True)
    output.mkdir(parents=True, exist_ok=False)
    partial = output / 'image.bin.next'
    try:
        with partial.open('w+b') as stream:
            stream.write(bytes(PAGE))
            copy_input(weight_input[0], stream, offset=weight_input[1], count=weight_input[2])
            stream.write(bytes(image['rope_offset'] - stream.tell()))
            for data in rotary_rows(config):
                stream.write(data)
            if stream.tell() != image['rope_offset'] + image['rope_bytes']:
                raise ValueError('Rotary cache extent mismatch')
            stream.write(bytes(image['programs_offset'] - stream.tell()))
            copy_input(source, stream, offset=model['layout']['programs_offset'],
                       count=model['layout']['programs_bytes'])
            if stream.tell() != image['programs_offset'] + image['programs_bytes']:
                raise ValueError('Native model program extent mismatch')
            stream.write(bytes(image['bytes'] - stream.tell()))
            verify_program_payload(stream, image['programs'], image['bytes'])
            stream.seek(0)
            stream.write(transport_header(dict(layout=image, **records)))
        manifest = dict(
            format='modelos-native-image-v1', producer_commit=producer_commit(),
            configuration=config, **records, layout=image,
            checkpoint={key: value for key, value in weights['checkpoint'].items()
                        if key in ('path', 'bytes')},
            rotary_source='CPU float32 source construction; numerical differences are observations',
            inputs=dict(weights=str(weights_dir / 'weights.json'), programs=str(base / 'image.json')),
            base_image=dict(directory=str(base), catalog=model.get('catalog')),
            payload=dict(file='image.bin', bytes=image['bytes']),
            boundary=("a fine-tune's weights with its base Image's unchanged Program bank and "
                      "numerical and execution records; no GPU layout, graph, launch or "
                      "inference qualification"))
        manifest = apply_catalog(manifest, catalog)
        with partial.open('r+b') as stream:
            manifest = append_to_unpublished(stream, manifest)
        partial.replace(output / 'image.bin')
        (output / 'image.json').write_text(json.dumps(manifest, indent=2) + '\n')
        return manifest
    except BaseException:
        partial.unlink(missing_ok=True)
        (output / 'image.bin').unlink(missing_ok=True)
        (output / 'image.json').unlink(missing_ok=True)
        raise
