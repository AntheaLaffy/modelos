"""Untimed original-worker outputs for uncaptured native model shapes.

The existing stock guest and frozen SGLang command own execution. This module
only freezes public model/input bytes and validates complete batch responses.
"""

import hashlib
import json
import os
from pathlib import Path
import urllib.request


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(source):
    if source.get("format") != "modelos-native-uncaptured-inputs-v1":
        raise ValueError("Unsupported native model oracle input")
    cases = source.get("cases", [])
    if not cases:
        raise ValueError("Missing uncaptured model inputs")
    for case in cases:
        b, n, out = case["batch"], case["input_length"], case["outputs"]
        if (type(b) is not int or not 1 <= b <= 64 or type(n) is not int or not 1 <= n <= 1024
            or type(out) is not int or not 1 <= out <= 128 or len(case["text"]) != b
            or len(case["input_ids"]) != b or any(not isinstance(t, str) or not t for t in case["text"])
            or any(len(row) != n or any(type(t) is not int or not 0 <= t < 151936 for t in row)
                   for row in case["input_ids"])):
            raise ValueError("Invalid native model oracle shape/input")
    return cases


def freeze(config, storage):
    path = Path(config["manifest"])
    if digest(path) != config["sha256"]:
        raise ValueError("Native model oracle inputs changed")
    source = json.loads(path.read_text())
    numerical = source.get("numerical")
    if numerical is not None:
        from serve.image.native_numerics import validate as validate_numerics
        validate_numerics(numerical)
    validate(source)
    model = source["model"]
    directory = Path(model["directory"]).resolve()
    files = model["files"]
    required = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
    if not required.issubset(files):
        raise ValueError("Incomplete original-worker model input")
    target = storage / "native-model-worker"
    target.mkdir()
    for name, pin in files.items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid original-worker file name")
        src = (directory / name).resolve()
        if not src.is_file() or digest(src) != pin:
            raise ValueError("Original-worker model input changed: " + name)
        # These are immutable input bytes, never runtime caches. No full model
        # copy is made, and the job rechecks every inode's content after use.
        os.link(src, target / name)
        if digest(target / name) != pin:
            raise ValueError("Original-worker input changed while freezing")
    frozen = storage / "native-model-oracle.json"
    frozen.write_text(json.dumps(source, indent=2) + "\n")
    result = dict(manifest=str(frozen), sha256=digest(frozen), model=str(target), files=files)
    if numerical is not None:
        result["numerical"] = numerical
    return result


def verify(config):
    if digest(config["manifest"]) != config["sha256"]:
        raise ValueError("Frozen native oracle manifest changed")
    for name, pin in config["files"].items():
        if digest(Path(config["model"]) / name) != pin:
            raise ValueError("Frozen original-worker model changed: " + name)
    source = json.loads(Path(config["manifest"]).read_text())
    if source.get("numerical") != config.get("numerical"):
        raise ValueError("Changed original-worker numerical configuration")
    if config.get("numerical") is not None:
        from serve.image.native_numerics import validate as validate_numerics
        validate_numerics(config["numerical"])
    return validate(source)


def parse_batch(case, raw):
    rows = raw if isinstance(raw, list) else [raw]
    if len(rows) != case["batch"]:
        raise ValueError("Original worker returned a partial batch")
    outputs, texts = [], []
    for row in rows:
        meta = row["meta_info"]
        reason = meta["finish_reason"]
        reason = reason.get("type") if isinstance(reason, dict) else reason
        ids, text = row.get("output_ids"), row.get("text")
        if (reason not in ("length", "stop") or meta.get("completion_tokens") != case["outputs"]
            or meta.get("prompt_tokens") != case["input_length"] or not isinstance(text, str)
            or not isinstance(ids, list) or len(ids) != case["outputs"]
            or any(type(t) is not int or not 0 <= t < 151936 for t in ids)):
            raise ValueError("Original worker returned incomplete token/text output")
        outputs.append(ids)
        texts.append(text)
    return dict(case, output_ids=outputs, output_text=texts,
                reference_boundary="untimed original SGLang worker; complete actual batch", original_worker_batch=len(rows))


def query(base, config, output):
    cases = verify(config)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    records = []
    for index, case in enumerate(cases):
        with opener.open(base + "/flush_cache", timeout=120) as response:
            response.read()
        body = dict(text=case["text"], stream=False,
                    sampling_params=dict(temperature=0, max_new_tokens=case["outputs"], ignore_eos=True))
        request = urllib.request.Request(base + "/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with opener.open(request, timeout=120) as response:
            raw = json.load(response)
        (output / f"original-worker-{index}.json").write_text(json.dumps(raw, indent=2) + "\n")
        records.append(parse_batch(case, raw))
    verify(config)
    result = dict(format="modelos-native-original-worker-v1", pass_=True, cases=records,
                  inputs_sha256=config["sha256"], model_files=config["files"],
                  numerical=config.get("numerical"),
                  boundary="untimed SGLang original-worker outputs; no native execution or performance claim")
    (output / "model-oracle.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def rotary(output):
    """Execute the pinned engine's coefficient construction, not a capture."""
    import inspect
    import importlib.metadata
    import torch
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

    output = Path(output)
    output.mkdir(exist_ok=False)
    source = Path(inspect.getfile(RotaryEmbedding))
    configuration = dict(head_size=128, rotary_dim=128, max_position_embeddings=40960,
                         base=1000000, is_neox_style=True)
    with torch.device("cuda"):
        cache = RotaryEmbedding(**configuration, dtype=torch.bfloat16).cos_sin_cache
    torch.cuda.synchronize()
    if cache.dtype != torch.float32 or tuple(cache.shape) != (40960, 128):
        raise ValueError("Changed original-worker rotary cache format")
    data = cache.cpu().contiguous().numpy().tobytes()
    (output / "rotary.bin").write_bytes(data)
    result = dict(format="modelos-source-cuda-rotary-v1", pass_=True,
                  configuration=configuration, dtype="F32", shape=[40960,128],
                  source_file=str(source), source_sha256=digest(source),
                  sglang=importlib.metadata.version("sglang"), torch=torch.__version__, cuda=torch.version.cuda,
                  device_cores=torch.cuda.get_device_properties(0).multi_processor_count,
                  payload=dict(file="rotary.bin",bytes=len(data),sha256=digest(output / "rotary.bin")),
                  boundary="original engine source coefficient construction under CUDA; no launch or address capture")
    (output / "rotary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("MODEL_SOURCE_ROTARY_PASS bytes=" + str(len(data)), flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotary-output", type=Path, required=True)
    rotary(parser.parse_args().rotary_output)
