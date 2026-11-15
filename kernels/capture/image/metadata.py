"""Strict JSON and source labels shared by immutable Image producers."""
import json
from pathlib import Path
import subprocess


def producer_commit():
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"],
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


def source_arguments(directory):
    """Read one original-engine run configuration, with explicit format names."""
    paths=[Path(directory)/name for name in ("config.json","capture-config.json")]
    paths=[p for p in paths if p.is_file()]
    if len(paths)!=1:
        raise ValueError("One source run configuration is required")
    config=read_json(paths[0].read_text())
    args=config.get("args")
    if not isinstance(args,list) or not args or any(type(a) is not str for a in args):
        raise ValueError("Source configuration lacks original argument strings")
    return args
