"""Export TorchInductor LoRA scale/add using actual second-Step adapter tensors.

The canonical stock CUDA guest owns execution. No GPU source is handwritten.
This is a pointwise component, not the integrated training forward or loss.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ELEMENTS = 64 * 2048
TOLERANCE = dict(absolute=1e-6, relative=0.02)


def pointwise(packed):
    base, delta, _, _ = packed.unbind(0)
    return (base + delta * 2).unsqueeze(0)


def run(config, output):
    from serve.eval.result import source_identity
    from serve.training.reference import recipe, versions, write
    from serve.training.optimizer import extract, validate_config

    producer = source_identity()["commit"]
    mode = validate_config(dict(config, optimizer=config["lora_scale_add"]))
    import torch
    from safetensors import safe_open
    from torch._inductor import codecache, config as compiler_config

    if versions() != recipe()["packages"] or not torch.cuda.is_available():
        raise ValueError("Pinned training CUDA environment unavailable")
    if recipe()["alpha"] / recipe()["rank"] != 2:
        raise ValueError("Changed LoRA scale")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    output = Path(output)
    output.mkdir()
    model = Path(config["manifest"]).parent / "model" / "model.safetensors"
    compiled = torch.compile(pointwise, fullgraph=True, dynamic=False)
    artifact, cases = None, []
    with compiler_config.patch(
        emulate_precision_casts=True, compile_threads=1,
        use_static_cuda_launcher=False, use_fast_triton_launcher=False,
    ), safe_open(mode["snapshot"], framework="pt", device="cpu") as snapshot, safe_open(
        model, framework="pt", device="cpu"
    ) as weights, torch.no_grad():
        for layer in range(28):
            for target in ("q", "v"):
                adapter = f"model.layers.{layer}.self_attn.{target}_proj"
                x = snapshot.get_tensor(adapter + ".x").reshape(64, 1024).cuda()
                z = snapshot.get_tensor(adapter + ".z").reshape(64, 8).cuda()
                b = snapshot.get_tensor(adapter + ".b.before").cuda()
                w = weights.get_tensor(adapter + ".weight").cuda()
                width = 2048 if target == "q" else 1024
                if b.shape != (width, 8) or w.shape != (width, 1024):
                    raise ValueError("Changed projection shape")
                base = torch.nn.functional.linear(x, w).flatten()
                delta = torch.nn.functional.linear(z, b).flatten()
                valid = base.numel()
                def padded(tensor):
                    return torch.cat((tensor, tensor.new_zeros(ELEMENTS-valid)))
                packed = torch.stack((padded(base), padded(delta), base.new_zeros(ELEMENTS),
                                      base.new_zeros(ELEMENTS)))
                expected = padded((base + delta * 2)).unsqueeze(0)
                previous = set(codecache.PyCodeCache.modules)
                actual = compiled(packed)
                torch.cuda.synchronize()
                if artifact is None:
                    artifact = extract(codecache, compiled, packed, output, "lora", previous,
                                       elements=ELEMENTS)
                actual, expected = actual.cpu(), expected.cpu()
                difference = (actual.float()-expected.float()).abs()
                valid_values = torch.isfinite(actual) & torch.isfinite(expected)
                valid_values &= difference <= TOLERANCE["absolute"] + TOLERANCE["relative"]*expected.float().abs()
                valid_values[:,valid:] &= (actual[:,valid:] == 0) & (expected[:,valid:] == 0)
                index = len(cases)
                for name, tensor in (("input",packed.cpu()),("reference",expected),("cuda",actual)):
                    (output/f"lora-pointwise-{index}-{name}.bin").write_bytes(
                        tensor.contiguous().view(torch.uint16).numpy().tobytes())
                cases.append(dict(index=index,adapter=adapter,width=width,valid_elements=valid,
                                  prior_matrix_slot=509+index*3+2,
                                  pass_=bool(valid_values.all()),
                                  max_absolute=float(difference.max()),exact=bool(torch.equal(actual,expected))))
    manifest = dict(format="modelos-lora-pointwise-v1",producer_commit=producer,
                    reference_snapshot=mode["snapshot"],reference_producer_commit=mode["producer_commit"],
                    model=str(model),settings=recipe(),tolerance=TOLERANCE,kernel=artifact,cases=cases,
                    boundary="stock compiled LoRA scale/add on retained Step inputs; no native or full training")
    write(output/"lora-pointwise.json",manifest)
    done = dict(pass_=all(c["pass_"] for c in cases),cases=len(cases),kernel_count=1,
                max_absolute=max(c["max_absolute"] for c in cases),tolerance=TOLERANCE,
                artifacts={name:None for name in ("lora-pointwise.json","optimizer-lora.cubin",
                           "optimizer-lora-triton.py","optimizer-lora-abi.json")},boundary=manifest["boundary"])
    from serve.training.lora_strided import run as run_strided
    strided = run_strided(config,output/"strided",output)
    done["strided"] = strided
    done["pass_"] = done["pass_"] and strided["pass_"]
    done["kernel_count"] += strided["kernel_count"]
    done["artifacts"].update({"strided/"+name:None for name in ["done.json",*strided["artifacts"]]})
    write(output/"done.json",done)
    if not done["pass_"]:
        raise AssertionError("Compiled LoRA scale/add differs from eager PyTorch")
    return done


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))))
