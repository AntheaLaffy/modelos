"""Re-encode selected input directories without copying model Images.

This uses the same serializers and admitted original data as publication.
Outputs stay in memory, so a running canonical Image is never replaced by a
verification job and original recordings/reference responses are untouched.
"""
import io
import json
from pathlib import Path
from kernels.capture.program import emit


def selected(manifest):
    from tools.build import native_images, graph_images
    from kernels.capture.image.native_descriptor import read_published
    from kernels.capture.image.native_image import layout, HEADER, PAGE
    from kernels.capture.image.model_disk import reference_input
    value = json.loads(Path(manifest).read_text())
    rows, tokenizer, _ = native_images(value)
    boot = value['native_boot']
    with io.BytesIO() as stream:
        program = emit(boot['program']['directory'], stream, boot['program'].get('parameters'))
        if len(stream.getbuffer()) != program['bytes']:
            raise ValueError('Named bootstrap serialization length differs')
    models = []
    for row in rows:
        model = row['manifest']
        config, original = model['configuration'], model['layout']
        objects = {t['name']: dict(t, offset=t['offset']-PAGE)
                   for t in original['tensors'] if t['name'] != 'rotary.cos_sin'}
        if config['tie_word_embeddings']:
            objects['lm_head.weight'] = dict(alias_of='model.embed_tokens.weight',
                shape=[config['vocab_size'], config['hidden_size']], dtype='BF16')
        weights = dict(format='modelos-native-weights-v1',configuration=config,
            payload=dict(bytes=original['weights_bytes']),objects=objects)
        logical = max(p['offset']+p['bytes'] for p in original['programs'])-original['programs_offset']
        programs = dict(format='modelos-native-programs-v1',
            payload=dict(bytes=logical),
            programs=[dict(p, offset=p['offset']-original['programs_offset']) for p in original['programs']])
        if 'family' in original:
            programs['family'] = original['family']
        rebuilt = layout(weights, programs)
        if any(rebuilt[k] != v for k,v in original.items() if k not in ('bytes', 'programs_bytes')):
            raise ValueError('Rebuilt model layout differs from the selected original')
        padding = original['programs_bytes']-logical
        if not 0 <= padding < PAGE:
            raise ValueError('Declared program bank exceeds its page padding')
        with Path(row['disk']['path']).open('rb') as stream:
            stream.seek(original['programs_offset']+logical)
            if stream.read(padding) != bytes(padding):
                raise ValueError('Unaccounted nonzero bytes after original ELF modules')
            header = read_published(model, stream)
        models.append(dict(path=row['disk']['path'],version=HEADER.unpack(header)[1],
            tensors=len(rebuilt['tensors']),programs=len(rebuilt['programs']),
            directory_reencoded=True,bank_padding_bytes=padding,body_rebuilt=False))
    graphs = graph_images(value, rows)
    reference, case = reference_input(value)
    return dict(pass_=True,bootstrap=program,models=models,
        graph_inputs=[dict(path=r['parts_disk']['path'],bytes=r['parts_disk']['bytes']) for r in graphs],
        tokenizer=str(tokenizer),reference=str(reference),
        boundary='Actual selected kernels/capture/environment/layout/directory serializers and original input admission; no model body rewrite, fresh GPU capture, guest or numerical pass')
