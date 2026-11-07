"""Original-worker numerical identity, separate from performance baselines.

The command is provenance, never a replayed serving program. Owners still
choose every Step's membership, placement, lengths and actual kernel launches.
"""

import json
from pathlib import Path


def from_command(command):
    if not isinstance(command, str):
        raise ValueError("Missing original worker command")
    argv = json.loads(command)
    if not isinstance(argv, list) or not all(isinstance(v, str) for v in argv):
        raise ValueError("Missing original worker command")
    values = []
    for flag in ("--attention-backend", "--triton-attention-num-kv-splits"):
        if argv.count(flag) != 1:
            raise ValueError("Ambiguous original attention configuration")
        index = argv.index(flag)
        if index + 1 == len(argv):
            raise ValueError("Incomplete original attention configuration")
        values.append(argv[index + 1])
    if values != ["triton", "2"]:
        raise ValueError("Different frozen control attention configuration")
    return dict(backend="triton", max_kv_splits=2, original_command=command)


def validate(numerical):
    if not isinstance(numerical, dict):
        raise ValueError("Missing original numerical configuration")
    expected = from_command(numerical.get("original_command"))
    if any(numerical.get(k) != v for k, v in expected.items()):
        raise ValueError("Missing or changed original numerical configuration")
    return expected


def oracle_arguments(numerical):
    """Only the pinned numerical settings; never a baseline command change."""
    validate(numerical)
    return ["--attention-backend", "triton", "--triton-attention-num-kv-splits", "2"]


def read(path):
    return from_command(Path(path).read_text())
