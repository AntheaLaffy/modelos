"""Strict JSON and source labels shared by immutable Image producers."""
import json
from pathlib import Path
import subprocess


def producer_commit():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
        text=True,
    ).strip()

def unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate checkpoint/config field: " + name)
        result[name] = value
    return result

def read_json(data):
    def invalid(value):
        raise ValueError("Non-finite JSON number: " + value)

    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid)
