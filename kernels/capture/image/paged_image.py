"""Typed input contracts for the original 8B family; no device computation."""
import json
from pathlib import Path

from kernels.capture.image.native_rotary import admit
from kernels.capture.image.paged_programs import FAMILY, validate_configuration

ROTARY_SOURCE_CLASS = 'vllm.model_executor.layers.rotary_embedding.base.RotaryEmbedding'
NUMERICAL = dict(format='modelos-vllm8b-numerics-v1', family=FAMILY,
    backend='vllm-fa2', max_kv_splits=32, device_sms=170)


def validate_numerical(value):
    if not isinstance(value, dict) or any(type(value.get(k)) is not type(v) or value[k]!=v
            for k,v in NUMERICAL.items()):
        raise ValueError('Missing or changed vLLM8B numerical input contract')
    return dict(NUMERICAL)


def read_numerical(path):
    if path is None:
        raise ValueError('Missing vLLM8B numerical input contract')
    return validate_numerical(json.loads(Path(path).read_text()))


def admit_rotary(directory, configuration):
    validate_configuration(configuration)
    if directory is None:
        raise ValueError('vLLM8B requires original source-produced BF16 rotary input')
    path, meta, pin = admit(directory, dtype='BF16')
    expected = dict(engine='vllm', version='0.32.0', device='cuda', device_sms=170,
        source_class=ROTARY_SOURCE_CLASS)
    if (meta.get('format')!='modelos-vllm8b-rotary-v1' or meta.get('family')!=FAMILY
            or meta.get('pass_') is not True or meta.get('shape')!=[40960,128]
            or meta.get('producer')!=expected):
        raise ValueError('Missing original vLLM8B rotary producer receipt')
    validate_configuration(meta.get('configuration', {}))
    # Admission checks original-producer data/receipt consistency. It does NOT
    # establish numerical parity; standard complete requests qualify that later.
    return path, meta, pin
