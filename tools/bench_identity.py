"""Reject ModelOS measurements against a carrier for another checkpoint."""
import json
from pathlib import Path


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
    # These retained pre-policy entries came from the removed custom helpers
    # and stand-ins. Never reactivate them to obtain a fresh floor number.
    retired={'image_rms_norm','image_add_rms_norm','image_silu_mul','qkv_norm_rope_store','unsplit'}
    found={p['entry'] for p in model['layout']['programs']} & retired
    if found:raise ValueError('Carrier still contains retired custom GPU entries: '+', '.join(sorted(found)))
