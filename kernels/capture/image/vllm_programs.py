"""Qwen3-8B original vLLM program identities, not a launch/replay schedule.

All bytes come from unchanged production modules. The catalogue is separate
from the legacy SGLang role table; the live owner binds original module/file origin AND entry.
"""
from pathlib import Path

from kernels.capture.image.metadata import read_json
from kernels.capture.image.native_programs import pack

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
    """Select named ORIGINAL retained module files, without a content digest.

    The catalogue names its source run/file explicitly. Entry/resource ABI is
    checked by the real ELF loader; a producer path is not an authenticity or
    numerical-correctness claim. No compiler, context or capture is invoked.
    """
    suffixes = {'vllm032-r8': 'core-qwen8b-codex-vllm-capture-r8/kernel-capture',
        'compose-20261103': '20261103T040556Z-compose-batch'}
    roots = {}
    for group, suffix in suffixes.items():
        matches = [Path(p).resolve() for p in module_directories
            if Path(p).resolve().as_posix().endswith('/'+suffix)]
        if len(matches) != 1:
            raise ValueError('Missing original producer directory: '+group)
        roots[group] = matches[0]
    roots['nvidia-runtime'] = Path(fault_directory).resolve()
    entries = []
    for spec in SPECS:
        path = roots[spec['source_group']]/spec['source_file']
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing original native module: '+spec['origin'])
        entries.append(dict(spec, path=path, provenance=dict(
            boundary='unchanged original production ELF; no captured arguments or graph',
            input=str(path))))
    return entries


def prepare(module_directories, fault_directory, output):
    return pack(collect(module_directories, fault_directory), output, family=FAMILY)
