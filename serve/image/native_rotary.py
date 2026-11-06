"""Admit source-produced CUDA rotary input bytes, without device addresses."""

import json
from pathlib import Path
import re

from serve.image.native_model import digest

CONFIGURATION = dict(head_size=128, rotary_dim=128, max_position_embeddings=40960,
                     base=1000000, is_neox_style=True)
BYTES = 40960 * 128 * 4


def admit(directory):
    directory = Path(directory)
    manifest = directory / "rotary.json"
    meta = json.loads(manifest.read_text())
    payload = meta.get("payload", {})
    if (meta.get("format") != "modelos-source-cuda-rotary-v1" or meta.get("pass_") is not True
        or meta.get("configuration") != CONFIGURATION or meta.get("dtype") != "F32"
        or meta.get("shape") != [40960,128] or payload.get("file") != "rotary.bin"
        or payload.get("bytes") != BYTES or type(meta.get("device_cores")) is not int
        or not 1 <= meta["device_cores"] <= 65535
        or not re.fullmatch(r"[0-9a-f]{64}", meta.get("source_sha256", ""))
        or not all(isinstance(meta.get(k), str) and meta[k] for k in ("source_sha256","sglang","torch","cuda"))):
        raise ValueError("Unsupported source CUDA rotary input")
    path = directory / payload["file"]
    if path.stat().st_size != BYTES or digest(path) != payload.get("sha256"):
        raise ValueError("Missing or changed source CUDA rotary coefficients")
    return path, meta, digest(manifest)
