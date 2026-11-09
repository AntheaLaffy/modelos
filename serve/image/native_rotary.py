"""Admit source-produced CUDA rotary input bytes, without device addresses."""

import json
from pathlib import Path


def admit(directory):
    directory = Path(directory)
    manifest = directory / "rotary.json"
    meta = json.loads(manifest.read_text())
    payload = meta.get("payload", {})
    shape = meta["shape"]
    size = shape[0] * shape[1] * 4
    if meta["dtype"] != "F32" or payload["bytes"] != size:
        raise ValueError("Rotary coefficient layout does not describe F32 storage")
    path = directory / payload["file"]
    if path.parent != directory or path.stat().st_size != size:
        raise ValueError("Missing or truncated source CUDA rotary coefficients")
    return path, meta, str(manifest.resolve())
