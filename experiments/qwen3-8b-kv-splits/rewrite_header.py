#!/usr/bin/env python3
"""Write a new attention split policy into an existing native Image in place,
and give an Image prepared without the CUDA rotary producer the device
resource count measured on the same GPU by another Image's producer run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.image.native_image import HEADER  # noqa: E402
from serve.image.native_numerics import read  # noqa: E402

image_dir, policy = Path(sys.argv[1]), sys.argv[2]
measured = Path(sys.argv[3]) if len(sys.argv) > 3 else None
numerical = read(policy)
manifest_path = image_dir / "image.json"
manifest = json.loads(manifest_path.read_text())
with (image_dir / "image.bin").open("r+b") as stream:
    values = list(HEADER.unpack(stream.read(HEADER.size)))
    if values[0] != b"MOSNAT01" or values[15] != 1:
        raise ValueError("Not a native Image with the Triton numerical backend")
    before = values[16]
    values[16] = numerical["max_kv_splits"]
    stream.seek(0)
    stream.write(HEADER.pack(*values))
manifest["numerical"] = numerical
if measured is not None:
    producer = json.loads(measured.read_text())["rotary_producer"]
    manifest["device_cores"] = producer["device_cores"]
    manifest["device_cores_source"] = (
        f"CUDA rotary producer record in {measured} (same GPU; torch {producer['torch']}, "
        f"CUDA {producer['cuda']})")
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(dict(image=str(image_dir), max_kv_splits_before=before,
                      max_kv_splits=numerical["max_kv_splits"],
                      device_cores=manifest.get("device_cores"))))
