# LoRA training

Item 7 is under construction. The stock reference is implemented; ModelOS
backward, optimizer and the integrated loss-curve gate are pending. This uses
`trim`'s source-native forward once item 1 passes its full exact gate.

Bootstrap pins local Qwen3-0.6B model bytes, the public-domain Gettysburg
Address excerpt, actual next-token IDs and `recipe.json` before GPU use:

```
./modelos bootstrap --training /workspaces/train/reference-input-r1
```

Pass the printed manifest and SHA-256 as `training_reference` in the existing
GPU config and run `./modelos test gpu --config CONFIG`. The accepted stock
CUDA guest runs PyTorch 2.14.1, Transformers 5.19.0, BF16 eager attention,
seed 1337, batch 1, 64 tokens, 8 Steps. Every q_proj/v_proj in 28 layers has
rank-8 BF16 adapters, alpha 16, no dropout. AdamW uses the recipe's fixed
hyperparameters and unfused, non-foreach updates. Base weights are frozen.
Each loss is measured before that Step's update, on the same input/labels.

The second Step is profiled with CUDA launch geometry and operator input
shapes; its LoRA activations, gradients and AdamW before/after tensors are
retained in safetensors. Initial/final adapters and the actual trace are
hash-pinned outputs. Capture is learning evidence, not a runtime program.
The GPU job continues the normal CPU and retained serving gates; success
qualifies a PyTorch reference, not ModelOS training.

Before running either curve, the per-Step acceptance tolerance is fixed at
`abs(native_loss - torch_loss) <= 0.03 + 0.01 * abs(torch_loss)`, all 8 Steps.
No ModelOS curve or backward/optimizer kernel comparison exists yet.
