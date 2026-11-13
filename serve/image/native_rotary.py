"""Admit source-produced CUDA rotary input bytes, without device addresses."""

import json
import hashlib
from pathlib import Path


def admit(directory, *, dtype="F32"):
    directory = Path(directory)
    manifest = directory / "rotary.json"
    meta = json.loads(manifest.read_text())
    payload = meta.get("payload", {})
    shape = meta["shape"]
    if dtype not in ("F32", "BF16") or not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int or n<=0 for n in shape):
        raise ValueError("Invalid rotary coefficient shape or dtype")
    size = shape[0] * shape[1] * (4 if dtype=="F32" else 2)
    if meta["dtype"] != dtype or type(payload["bytes"]) is not int or payload["bytes"] != size:
        raise ValueError("Rotary coefficient layout does not describe "+dtype+" storage")
    path = directory / payload["file"]
    if path.parent != directory or path.stat().st_size != size:
        raise ValueError("Missing or truncated source CUDA rotary coefficients")
    if "sha256" in payload and hashlib.sha256(path.read_bytes()).hexdigest() != payload["sha256"]:
        raise ValueError("Changed source rotary SHA256")
    return path, meta, str(manifest.resolve())
