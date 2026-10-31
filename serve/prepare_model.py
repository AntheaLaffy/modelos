#!/usr/bin/env python3
"""Pin Qwen3-0.6B, export lossless checkpoint BF16, and run HF FP32 greedy."""
import hashlib
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
import torch
import transformers
from huggingface_hub import model_info, snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/workspaces/models/qwen3-0.6b")
REPORT = Path("/workspaces/repository/docs/minimal-serve")
NAMES = ["input_layernorm.weight", "post_attention_layernorm.weight",
         "self_attn.q_norm.weight", "self_attn.k_norm.weight",
         "self_attn.q_proj.weight", "self_attn.k_proj.weight",
         "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
PROMPTS = [
    "Explain how rain forms in at least 200 words.",
    "Write a detailed travel guide to a fictional mountain village.",
    "List twenty practical tips for learning a new language, with explanations.",
    "Tell a long story about a robot tending a garden on Mars.",
    "Describe the process of making bread, step by step, in detail.",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export(checkpoint, config):
    output = ROOT / "qwen3-bf16.bin"
    layers = []
    with output.open("wb") as f, safe_open(str(checkpoint), framework="pt") as tensors:
        f.write(bytes(4096))

        def put(name):
            tensor = tensors.get_tensor(name)
            assert tensor.dtype == torch.bfloat16, (name, tensor.dtype)
            f.write(bytes((-f.tell()) % 64))
            offset = f.tell()
            f.write(tensor.contiguous().view(torch.uint16).numpy().tobytes())
            return offset

        embedding = put("model.embed_tokens.weight")
        norm = put("model.norm.weight")
        for layer in range(config["num_hidden_layers"]):
            layers.append([put(f"model.layers.{layer}.{name}") for name in NAMES])
        freq = 1.0 / (config["rope_theta"] **
                      (torch.arange(0, config["head_dim"], 2, dtype=torch.float32) / config["head_dim"]))
        angles = torch.arange(256, dtype=torch.float32)[:, None] * freq[None, :]
        f.write(bytes((-f.tell()) % 64))
        cos = f.tell()
        f.write(angles.cos().numpy().tobytes())
        sin = f.tell()
        f.write(angles.sin().numpy().tobytes())
        total = f.tell()
        header = struct.pack("<8s10I5Q", b"MOSQ3B1\0", 1, config["hidden_size"],
                             config["intermediate_size"], config["num_hidden_layers"],
                             config["num_attention_heads"], config["num_key_value_heads"],
                             config["head_dim"], config["vocab_size"], 256, 0,
                             total, embedding, norm, cos, sin)
        header += b"".join(struct.pack("<11Q", *layer) for layer in layers)
        assert len(header) <= 4096
        f.seek(0)
        f.write(header)
    return output


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    pin = ROOT / "revision.txt"
    revision = pin.read_text().strip() if pin.exists() else model_info("Qwen/Qwen3-0.6B").sha
    pin.write_text(revision + "\n")
    snapshot = ROOT / "hf"
    snapshot_download("Qwen/Qwen3-0.6B", revision=revision, local_dir=snapshot,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE"])
    config = json.loads((snapshot / "config.json").read_text())
    assert (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"],
            config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"],
            config["vocab_size"], config["tie_word_embeddings"]) == (1024, 3072, 28, 16, 8, 128, 151936, True)
    flat = export(snapshot / "model.safetensors", config)
    print("EXPORTED", flat, flat.stat().st_size, flush=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.float32,
                                                attn_implementation="eager").eval()
    assert next(model.parameters()).dtype == torch.float32
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    def greedy(ids, budget):
        generated = []
        past = None
        inputs = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            for _ in range(budget):
                out = model(input_ids=inputs, past_key_values=past, use_cache=True)
                token = int(out.logits[0, -1].argmax())
                generated.append(token)
                inputs = torch.tensor([[token]], dtype=torch.long)
                past = out.past_key_values
        return generated

    cases = []
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False)
        started = time.monotonic()
        output = greedy(ids, 64)
        case = dict(prompt=prompt, input_ids=ids, output_ids=output,
                    text=tokenizer.decode(output), reference_seconds=time.monotonic() - started)
        cases.append(case)
        print("REFERENCE", len(cases), len(ids), output[:8], case["reference_seconds"], flush=True)
    smoke = dict(input_ids=[config["bos_token_id"]], output_ids=greedy([config["bos_token_id"]], 1))
    report = dict(model="Qwen/Qwen3-0.6B", revision=revision, torch=torch.__version__,
                  transformers=transformers.__version__, dtype="FP32", attention="eager",
                  threads=4, stop="fixed budget, no EOS early stop", flat_bytes=flat.stat().st_size,
                  flat_sha256=sha256(flat), checkpoint_sha256=sha256(snapshot / "model.safetensors"),
                  config=config, cases=cases, smoke=smoke)
    (REPORT / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print("S1_REFERENCE_READY", revision, flush=True)


if __name__ == "__main__":
    main()
