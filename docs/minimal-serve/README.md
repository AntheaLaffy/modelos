# Minimal kernel-only Qwen3 serving

This lane owns `serve/`, `kernel/patches/serve-*`, `docs/minimal-serve/` and
the independent `/workspaces/src/linux-serve` tree. It does not modify the
trim lane's source, configs, patches or report. The serving target is a
four-vCPU, at-most-4-GiB KVM guest with no user space, init or initramfs.
GPU hardware and host/cluster configuration are outside this experiment.

## S1: model, binary layout and independent reference

The public model is [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).
Pinned revision: `c1899de289a04d12100db370d81485cdf75e47ca`. Flat file: **1,192,235,008 bytes**; SHA256 `15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb`.

`serve/prepare_model.py` downloads into `/workspaces/models/qwen3-0.6b`,
outside Git. Checkpoint BF16 values are stored without quantization or
rounding; inference expands them to FP32. No output sequences are embedded
in the model binary. The input architecture is validated as hidden 1024,
MLP 3072, 28 layers, 16 Q heads, 8 KV heads and head dimension 128. Q therefore
has 2048 output dimensions. The embedding and output head are tied.

The little-endian flat format starts with a 4096-byte header. Its prefix is
`<8s10I5Q`: magic `MOSQ3B1\0`, version, hidden/MLP/layer/head/KV/head-dim/vocab/
maximum-sequence dimensions, a reserved word, total bytes, embedding offset,
final RMSNorm offset, and RoPE cosine/sine offsets. Each of 28 layer records
contains 11 uint64 offsets in this order: input RMSNorm, post-attention
RMSNorm, Q norm, K norm, Q/K/V/O projections, and gate/up/down projections.
Every tensor starts on a 64-byte boundary. BF16 matrices are row-major;
RoPE tables are FP32 [256,64], derived with PyTorch from theta=1,000,000.
The checkpoint and flat file hashes, dimensions and exact input/output token
IDs are recorded in [reference.json](reference.json).

The independent reference uses Torch 2.8.0+cpu and Transformers 4.51.3,
FP32 weights/activations, eager attention and four CPU threads. Five distinct
chat prompts use the checkpoint tokenizer with thinking disabled. A greedy
argmax loop records exactly 64 new tokens for each, without EOS early stop.
A single-BOS-token case is also retained for fast allocation/stress checks.
This stage generated reference data; it is not a claim that kernel serving
or token equality already passed.

```sh
python3 -m venv /workspaces/venvs/serve
/workspaces/venvs/serve/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
/workspaces/venvs/serve/bin/pip install transformers==4.51.3 safetensors==0.5.3 numpy==2.2.6 huggingface-hub==0.30.2
/workspaces/venvs/serve/bin/python serve/prepare_model.py
```

S2--S5 implementation and kernel acceptance are pending.
