"""Compile the frozen output projection derivative on qualified native dlogits.

TorchInductor authors the programs; the owner must still compose their native
launches. No reference upstream gradient or captured CUDA addresses are inputs.
"""
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ROWS, VOCAB, WIDTH = 64, 151936, 1024
TOLERANCE = dict(absolute=1e-6, relative=0.02)


def validate_config(config):
    from serve.training.reference import verify

    verify(config)
    mode = config["head_backward"]
    paths = {key: Path(mode[key]) for key in ("gradient", "receipt", "qualification", "image")}
    if (any(not p.is_absolute() or not p.is_file() or p.is_symlink() for p in paths.values())
            or paths["gradient"].stat().st_size != ROWS * VOCAB * 2
            or any(not re.fullmatch(r"[0-9a-f]{40}", mode[key]) for key in ("producer_commit", "image_producer_commit"))):
        raise ValueError("Require fixed qualified native loss derivative and producing Git commits")
    receipt = json.loads(paths["receipt"].read_text())
    qualification = json.loads(paths["qualification"].read_text())
    image = json.loads(paths["image"].read_text())
    heads = [t for t in image["layout"]["tensors"] if t["name"] == "lm_head.weight"]
    embeddings = [t for t in image["layout"]["tensors"] if t["name"] == "model.embed_tokens.weight"]
    if len(heads) != 1 or len(embeddings) != 1:
        raise ValueError("Missing tied native head weights")
    head, embedding = heads[0], embeddings[0]
    if (head["shape"] != [VOCAB, WIDTH] or head["dtype"] != "BF16"
            or head["bytes"] != VOCAB * WIDTH * 2 or head["offset"] % 2
            or any(head[k] != embedding[k] for k in ("offset", "bytes", "shape", "dtype"))):
        raise ValueError("Different native head geometry or tied embedding")
    payload = paths["image"].parent / image["payload"]["file"]
    if (payload.parent != paths["image"].parent or payload.is_symlink()
            or payload.stat().st_size != image["payload"]["bytes"]
            or head["offset"] < image["layout"]["weights_offset"]
            or head["offset"] + head["bytes"] > image["layout"]["weights_offset"] + image["layout"]["weights_bytes"]):
        raise ValueError("Invalid native head payload extent")
    return dict(mode, payload=str(payload), head=head)


def freeze(config, storage):
    mode = validate_config(config)
    target = storage / "training-head"
    target.mkdir()
    for key, name in (("gradient", "gradient.bf16"), ("receipt", "receipt.json"),
                      ("qualification", "qualification.json"), ("image", "image.json"),
                      ("payload", Path(mode["payload"]).name)):
        os.link(mode[key], target / name)
    return dict(gradient=str(target / "gradient.bf16"), receipt=str(target / "receipt.json"),
                qualification=str(target / "qualification.json"), image=str(target / "image.json"),
                producer_commit=mode["producer_commit"], image_producer_commit=mode["image_producer_commit"])


def validate_programs(description):
    # A reduction-only export can pass eager numerics while omitting the
    # matrix multiply that produced its temporary. Require a closed flat
    # program over the two semantic inputs and the actual output.
    expected = {"loss_gradient": ROWS * VOCAB * 2,
                "head_weight": VOCAB * WIDTH * 2,
                "hidden_gradient": ROWS * WIDTH * 2}
    buffers = description["buffers"]
    calls = description["observed_calls"]
    operands = [p["buffer"] for call in calls for p in call["parameters"] if "buffer" in p]
    return dict(complete=set(buffers) == set(expected) and len(calls) == 1
        and sorted(operands) == sorted(expected)
        and all(buffers.get(name, {}).get("bytes") == size for name, size in expected.items()),
        buffers=list(buffers), calls=len(calls), operands=operands)


def head_gradient(loss_gradient, head_weight):
    import torch
    return torch.mm(loss_gradient, head_weight)


def run(config, output):
    from serve.eval.result import source_identity
    from serve.training.reference import recipe, versions, write
    from serve.training.loss_backward import export, save_tensor
    import torch
    from torch._inductor import codecache
    from torch._inductor import config as compiler_config

    mode = validate_config(config)
    output = Path(output)
    output.mkdir()
    result = dict(pass_=False, tolerance=TOLERANCE,
        boundary="Stock compiled head derivative on actual native loss gradients and immutable native head weights; no native head/backbone backward or optimizer")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        x = torch.from_file(mode["gradient"], shared=False, size=ROWS * VOCAB,
                            dtype=torch.bfloat16).reshape(ROWS, VOCAB).cuda()
        # mmap the immutable file, then transfer only the311MB head extent.
        head = mode["head"]
        mapped = torch.from_file(mode["payload"], shared=False,
                    size=(head["offset"] + head["bytes"]) // 2, dtype=torch.bfloat16)
        weight = mapped[head["offset"] // 2:].reshape(VOCAB, WIDTH).cuda()
        expected = head_gradient(x, weight)
        expected_finite = bool(torch.isfinite(expected).all())
        compiled = torch.compile(head_gradient, fullgraph=True, dynamic=False)
        with compiler_config.patch({"emulate_precision_casts": True, "compile_threads": 1,
                "use_static_cuda_launcher": False, "use_fast_triton_launcher": False,
                "max_autotune": True, "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": False, "triton.enable_host_side_tma": False,
                "triton.use_block_ptr": False, "triton.num_decompose_k_splits": 0}):
            previous = set(codecache.PyCodeCache.modules)
            actual = compiled(x, weight)
            torch.cuda.synchronize()
            save_tensor(output / "head-reference.bf16", expected)
            save_tensor(output / "head-cuda.bf16", actual)
            description, repeated = export(codecache, previous, compiled, (x, weight), output,
                input_names=("loss_gradient", "head_weight"), output_name="hidden_gradient")
            export_observation = validate_programs(description)
            error = (actual.float() - expected.float()).abs()
            valid = torch.isfinite(actual) & (error <= TOLERANCE["absolute"] + TOLERANCE["relative"] * expected.float().abs())
            comparison = dict(pass_=bool(valid.all()), failures=int((~valid).sum()),
                max_absolute=float(error.max()), exact=bool(torch.equal(actual, expected)),
                repeated_exact=bool(torch.equal(actual, repeated)), tolerance=TOLERANCE)
        manifest = dict(format="modelos-head-gradient-compiled-v1", producer_commit=source_identity()["commit"],
            native_gradient_producer_commit=mode["producer_commit"], image_producer_commit=mode["image_producer_commit"],
            export_observation=export_observation, head=head, input_shapes=[[ROWS,VOCAB],[VOCAB,WIDTH]], output_shape=[ROWS,WIDTH],
            input_dtype="BF16", output_dtype="BF16", comparison=comparison, **description)
        write(output / "head.json", manifest)
        result.update(pass_=True, comparison=comparison, expected_finite=expected_finite,
            programs=description["programs"], artifacts={p.name: None for p in output.iterdir() if p.is_file()})
        write(output / "done.json", result)
        return result
    except BaseException as error:
        result.update(pass_=False, error=repr(error), artifacts={p.name: None for p in output.iterdir() if p.is_file() and p.name != "done.json"})
        write(output / "done.json", result)
        raise


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))))


def collect_native(vm, probe, log):
    """Read the fenced native head derivative; numerical differences are data."""
    import array
    import filecmp
    import math
    import struct

    mode = probe["head_gradient"]
    root = Path(mode["compiled"])
    records = re.findall(r"M7_TRAINING_HEAD_GRADIENT physical=([0-9a-f]+) bytes=(\d+) rows=64 width=1024 dtype=BF16 retained_ram=1 compute_fenced=1", log)
    if not records:
        return dict(completed=False, boundary="No native head derivative receipt observed")
    address, size = int(records[0][0], 16), int(records[0][1])
    path = vm.run_dir / "training-head-gradient.bf16"
    vm.qmp("human-monitor-command", {"command-line":
        f"pmemsave 0x{address:x} {size} {json.dumps(str(path))}"})
    failures, maximum, compared, different = 0, 0.0, 0, 0
    with path.open("rb") as native, (root / "head-reference.bf16").open("rb") as reference:
        for _ in range(ROWS):
            rows = []
            for stream in (native, reference):
                raw = stream.read(WIDTH * 2)
                bits = array.array("I", (word << 16 for (word,) in struct.iter_unpack("<H", raw)))
                values = array.array("f")
                values.frombytes(bits.tobytes())
                rows.append(values)
            for actual, expected in zip(*rows):
                error = abs(actual - expected)
                maximum = max(maximum, error)
                failures += int(not math.isfinite(actual) or error > TOLERANCE["absolute"] + TOLERANCE["relative"] * abs(expected))
                different += int(actual != expected)
                compared += 1
    result = dict(pass_=True, completed=path.stat().st_size == ROWS * WIDTH * 2,
        file=path.name, bytes=size, programs=1, compared_elements=compared,
        eager_failures=failures, eager_mismatch_rate=different / compared if compared else None,
        max_absolute=maximum, tolerance=TOLERANCE,
        native_cuda_exact=filecmp.cmp(path, root / "head-cuda.bf16", shallow=False),
        loss_gradient_input_exact=filecmp.cmp(vm.run_dir / "training-loss-gradient.bf16", mode["gradient"], shallow=False),
        producer_commit=mode["producer_commit"], gradient_objects=1,
        compute_fenced=True, readback_fenced=True,
        mmu_retired="M7_TRAINING_HEAD_GRADIENT_RETIRED" in log,
        boundary="Actual native d_logits times current tied head, owner-composed after native loss derivative. Separate Gradient retained through compute/readback and retired. No full backbone backward, native optimizer transition or eight-step curve.")
    (vm.run_dir / "training-head-gradient.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
