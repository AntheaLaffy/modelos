"""Untimed original-worker outputs for uncaptured native model shapes.

The existing stock guest and frozen SGLang command own execution. This module
only freezes public model/input bytes and validates complete batch responses.
"""

import json
import os
from pathlib import Path
import urllib.request

from eval.result import path_metadata




def validate(source):
    if source.get("format") != "modelos-native-uncaptured-inputs-v1":
        raise ValueError("Unsupported native model oracle input")
    cases = source.get("cases", [])
    if not cases:
        raise ValueError("Missing uncaptured model inputs")
    for case in cases:
        b, n, out = case["batch"], case["input_length"], case["outputs"]
        if (type(b) is not int or b < 1 or type(n) is not int or n < 1
            or type(out) is not int or out < 1 or len(case["text"]) != b
            or len(case["input_ids"]) != b or any(not isinstance(t, str) or not t for t in case["text"])
            or any(len(row) != n or any(type(t) is not int or t < 0 for t in row)
                   for row in case["input_ids"])):
            raise ValueError("Invalid native model oracle shape/input")
    return cases


def freeze(config, storage):
    path = Path(config["manifest"])
    source = path_metadata(json.loads(path.read_text()))
    numerical = source.get("numerical")
    if numerical is not None:
        from kernels.capture.image.native_numerics import validate as validate_numerics
        validate_numerics(numerical)
    validate(source)
    model = source["model"]
    directory = Path(model["directory"]).resolve()
    files = list(model["files"])
    source["model"]["files"] = files
    required = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
    if not required.issubset(files):
        raise ValueError("Incomplete original-worker model input")
    target = storage / "native-model-worker"
    target.mkdir()
    for name in files:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid original-worker file name")
        src = (directory / name).resolve()
        if not src.is_file():
            raise ValueError("Original-worker model input changed: " + name)
        # These are immutable input bytes, never runtime caches. No full model
        # copy is made; these named inputs remain immutable.
        os.link(src, target / name)
    frozen = storage / "native-model-oracle.json"
    frozen.write_text(json.dumps(source, indent=2) + "\n")
    result = dict(manifest=str(frozen), model=str(target), files=files)
    if numerical is not None:
        result["numerical"] = numerical
    return result


def verify(config):
    for name in config["files"]:
        if Path(name).name != name or not (Path(config["model"]) / name).is_file():
            raise ValueError("Missing original-worker model file")
    source = path_metadata(json.loads(Path(config["manifest"]).read_text()))
    if source.get("numerical") != config.get("numerical"):
        raise ValueError("Changed original-worker numerical configuration")
    if config.get("numerical") is not None:
        from kernels.capture.image.native_numerics import validate as validate_numerics
        validate_numerics(config["numerical"])
    return validate(source)


def parse_batch(case, raw):
    rows = raw if isinstance(raw, list) else [raw]
    if len(rows) != case["batch"]:
        raise ValueError("Original worker returned a partial batch")
    outputs, texts, prompt_counts, reasons = [], [], [], []
    for row in rows:
        meta = row["meta_info"]
        reason = meta.get("finish_reason")
        reason = reason.get("type") if isinstance(reason, dict) else reason
        ids, text = row.get("output_ids"), row.get("text")
        if (meta.get("completion_tokens") != case["outputs"] or not isinstance(text, str)
            or not isinstance(ids, list) or len(ids) != case["outputs"]
            or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError("Original worker returned incomplete token/text output")
        outputs.append(ids)
        texts.append(text)
        prompt_counts.append(meta.get("prompt_tokens"))
        reasons.append(reason)
    return dict(case, output_ids=outputs, output_text=texts,
                observed_prompt_tokens=prompt_counts, finish_reasons=reasons,
                prompt_count_matches=[count==case["input_length"] for count in prompt_counts],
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
    result = dict(format='modelos-native-original-worker-v1', pass_=True, cases=records, model_files=config['files'], numerical=config.get('numerical'), boundary='untimed SGLang original-worker outputs; no native execution or performance claim')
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
    result = dict(format='modelos-source-cuda-rotary-v1', pass_=True, configuration=configuration, dtype='F32', shape=[40960, 128], source_file=str(source), sglang=importlib.metadata.version('sglang'), torch=torch.__version__, cuda=torch.version.cuda, device_cores=torch.cuda.get_device_properties(0).multi_processor_count, payload=dict(file='rotary.bin', bytes=len(data)), boundary='original engine source coefficient construction under CUDA; no launch or address capture')
    (output / "rotary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("MODEL_SOURCE_ROTARY_PASS bytes=" + str(len(data)), flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotary-output", type=Path, required=True)
    args=parser.parse_args()
    rotary(args.rotary_output)


def reference(base, manifest, output):
    """Publish the text reference from actual original-worker responses.

    The selected corpus supplies prompts and generation lengths. Existing
    outputs are never supplied to the worker and no candidate output is used.
    """
    rows = json.loads(Path(manifest).read_text())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    observed = []
    for row in rows:
        texts = row['text'] if isinstance(row['text'], list) else [row['text']]
        inputs = row['input_ids']
        if inputs and not isinstance(inputs[0], list):
            inputs = [inputs]
        case = dict(text=texts, input_ids=inputs, batch=len(texts),
                    input_length=row['input_length'], outputs=row['outputs'])
        body = dict(text=texts, stream=False,
                    sampling_params=dict(temperature=0, max_new_tokens=case['outputs'], ignore_eos=True))
        request = urllib.request.Request(base.rstrip('/')+'/generate', json.dumps(body).encode(),
                                         {'Content-Type':'application/json'})
        with opener.open(request, timeout=120) as response:
            raw = json.load(response)
        actual = parse_batch(case, raw)
        result = dict(row, output_ids=actual['output_ids'], output_text=actual['output_text'])
        if not isinstance(row['text'], list):
            result['output_ids'] = result['output_ids'][0]
            result['output_text'] = result['output_text'][0]
        observed.append(result)
    with output.open('x') as stream:
        stream.write(json.dumps(observed, indent=2)+'\n')
    return dict(path=str(output), cases=len(observed),
                boundary='Actual original-worker text outputs; no ModelOS execution or performance')
