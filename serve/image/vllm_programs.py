"""Qwen3-8B original vLLM program identities, not a launch/replay schedule.

All bytes come from unchanged production modules. The catalogue is separate
from the legacy SGLang role table; the live owner must bind SHA AND entry.
"""
import hashlib
from pathlib import Path

from serve.image.native_model import read_json
from serve.image.native_programs import pack

CONTRACT = read_json(Path(__file__).with_name('vllm8b-programs.json').read_bytes())
FAMILY = CONTRACT['family']
SPECS = tuple(CONTRACT['programs'])
CONFIGURATION = dict(model_type='qwen3', num_hidden_layers=36, hidden_size=4096,
    intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8,
    head_dim=128, vocab_size=151936, max_position_embeddings=40960,
    rope_theta=1000000, rms_norm_eps=1e-6, tie_word_embeddings=False,
    hidden_act='silu')


def validate_configuration(config):
    for key, expected in CONFIGURATION.items():
        actual = config.get(key)
        if (isinstance(expected, bool) and type(actual) is not bool
                or isinstance(expected, int) and not isinstance(expected, bool) and type(actual) is not int
                or actual != expected):
            raise ValueError('Unsupported vLLM8B model configuration: '+key)
    for key in ('attention_bias', 'use_sliding_window'):
        if config.get(key, False) is not False:
            raise ValueError('Unsupported vLLM8B model configuration: '+key)
    for key in ('rope_scaling', 'sliding_window'):
        if config.get(key) is not None:
            raise ValueError('Unsupported vLLM8B model configuration: '+key)
    if any(config.get(key, 'bfloat16') != 'bfloat16' for key in ('torch_dtype', 'dtype')):
        raise ValueError('Unsupported vLLM8B weight dtype')


def validate_programs(programs, config):
    validate_configuration(config)
    if programs.get('format') != 'modelos-native-programs-v1' or programs.get('family') != FAMILY:
        raise ValueError('Missing explicit original vLLM8B family')
    rows = programs.get('programs', [])
    expected = {s['role']: s for s in SPECS}
    if len(rows) != len(expected) or {r['role'] for r in rows} != set(expected):
        raise ValueError('Missing, duplicate or foreign vLLM8B program')
    for row in rows:
        for key, value in expected[row['role']].items():
            if type(row.get(key)) is not type(value) or row[key] != value:
                raise ValueError('Changed original vLLM8B program '+row['role']+': '+key)
    return {s['role']: s['entry'] for s in SPECS}


def collect(module_directories, fault_directory):
    """Resolve PINNED whole-module hashes within explicit retained inputs.

    No recursive search, compiler/cache substitution, source execution, GPU
    context, captured parameters or automatic capture is used.
    """
    wanted = {s['sha256'] for s in SPECS if not s.get('function_only')}
    found = {}
    for directory in map(Path, module_directories):
        for path in sorted(directory.glob('module-*.cubin')):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in wanted:
                found.setdefault(digest, path)
    fault = Path(fault_directory)
    for spec, name in zip(SPECS[-2:], ('fault.cubin', 'fault-asm.cubin')):
        path = fault/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError('Changed original NVIDIA function module: '+spec['role'])
        found[spec['sha256']] = path
    missing = {s['sha256'] for s in SPECS}-found.keys()
    if missing:
        raise ValueError('Missing original vLLM8B whole modules: '+','.join(sorted(missing)))
    return [dict(s, path=found[s['sha256']], provenance=dict(
        boundary='unchanged original production ELF; no captured arguments or graph',
        input=str(found[s['sha256']]))) for s in SPECS]


def prepare(module_directories, fault_directory, output):
    return pack(collect(module_directories, fault_directory), output, family=FAMILY)
