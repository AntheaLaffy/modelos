"""Reject ModelOS measurements against a carrier for another checkpoint."""
import json
from pathlib import Path


def validate_closed_references(scene):
    """Closed ModelOS cases consume their own references, not the open pool."""
    if scene.get('engine') not in ('modelos', 'modelos-control'):
        return
    if any(scene.get(key) for key in ('scene', 'cold_start', 'cold_sample', 'lifecycle', 'replay', 'replays')):
        return  # These clients obtain references at their own boundary.
    shapes = scene.get('closed_shapes', [])
    if not shapes:
        return
    pools = {}
    for name in ('corpus', 'long_corpus'):
        path = scene.get(name)
        if not path:
            continue
        with Path(path).open() as stream:
            for line in stream:
                case = json.loads(line)
                pools.setdefault(case['shape'], []).append(case)
    engine = scene.get('reference_engine') or 'modelos'
    for shape, batch in shapes:
        # Match the production client's selected prefix and batch filter.
        group = [c for c in pools.get(shape, [])
                 if c.get('batch', batch) == batch][:batch]
        if len(group) != batch:
            raise ValueError(f'Missing closed-loop cases: {shape} B{batch}')
        for case in group:
            reference = case.get('references', {}).get(engine)
            if not isinstance(reference, dict) or not isinstance(reference.get('output_ids'), list) or not isinstance(reference.get('output_text'), str):
                raise ValueError(f'Missing closed-loop {engine} reference: {shape} B{batch}; corpus/long_corpus must contain original-worker outputs. reference_corpus alone supplies only the open-loop pool')


def validate_expected_model(scene, build_dir):
    expected=scene.get('expected_model')
    if expected is None:return
    if scene.get('engine') not in ('modelos','modelos-control') or not isinstance(expected,dict):
        raise ValueError('expected_model requires a ModelOS scene and explicit identity')
    if not expected.get('catalog') or not expected.get('configuration'):
        raise ValueError('Expected model needs catalog identity and checkpoint dimensions')
    receipt=json.loads((Path(build_dir)/'build-done.json').read_text())
    if receipt.get('pass_') is not True:raise ValueError('Canonical Image build did not pass')
    for key,value in expected['catalog'].items():
        if receipt.get('catalog',{}).get(key)!=value:
            raise ValueError(f'ModelOS scene expects {expected["catalog"]}, carrier has {receipt.get("catalog")}; rebuild the canonical Image with matching checkpoint inputs before measurement')
    directory=receipt.get('native_model',{}).get('directory')
    if not directory:raise ValueError('Carrier has no native checkpoint identity')
    model=json.loads((Path(directory)/'image.json').read_text())
    for key,value in expected['configuration'].items():
        if model.get('configuration',{}).get(key)!=value:
            raise ValueError('Carrier checkpoint dimension differs: '+key)
    from serve.image.native_admission import reject_retired_programs
    reject_retired_programs(model)
