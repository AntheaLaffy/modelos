# Qualification harness

Run in the existing VFIO Workspace. These scripts use the pre-existing
stock-driver root and CUDA/Torch environments; they never bind a host driver.
The runner owns its initramfs, job and caches under `/workspaces/megakernel`.
A caller must hold `flock /workspaces/gpu.lock`; one invocation launches one
24-GiB stock Linux guest and checks VFIO ownership and PCI vendor on both
sides of teardown. It refuses the shared GPU stop marker.

- `source-audit.py`: inspect live Mirage branch tips and execute the actual
  frontend linear dispatch at 120/100; exhaustively test the argmax defect.
- `qualify-amk.py`: import the actual pinned Qwen3 config on meta tensors and
  inspect graph/node weight references. It demonstrates omitted Q/K norms.
- `qualify-qwen.py`: build or run pinned AlpinDale with checkpoint RoPE theta;
  compare all five full streams to CPU/FP32 and independently to HF/BF16;
  inspect forced-input hidden drift and true head argmax; measure 128/128 B1.
- `qualify-dps.py`: run the unmodified Qwen dynamic-persistent CUDA extension
  built with `DPS_ARCH=120a`, compare CPU/FP32 and HF/FP16, and measure B1.
- `qualify-mirage.py`: execute mocha's original Qwen demo, replacing only
  tokenizer output with pinned token IDs and choosing the exact output budget.
  Its retained adapter copy makes this substitution reviewable.

The AlpinDale and DPS ABIs support one sequence; B16 is reported unsupported.
The Mirage adapter can request B1 or B16, and must pass actual compilation,
execution and token checks before either is a performance result.

## AlpinDale patch under investigation

`qwen-padded-argmax.patch` applies to upstream
`5030e154d39ecd054df03eb4dd9c8aa8185414d1` with `git apply`.
It changes exactly the final cross-thread argmax in `ldg_lm_head_phase2` and
`ldg_lm_head_fused`: pad to the next power of two, initialize padding to
negative infinity, and reduce the padded width. This fixes the demonstrated
384-thread loss without changing arithmetic, RoPE, projections or attention.
It builds at the original default 384-thread configuration. GPU qualification
is pending; it is **not yet a fix for every observed token mismatch**.

The adapters also select C++20 for current Torch headers and use the
checkpoint's RoPE theta 1,000,000 instead of upstream's hardcoded 10,000.
These are explicit setup differences, separate from the CUDA patch.
Use separate `TORCH_EXTENSIONS_DIR` values for the original, 256-thread
control, and padded-384 variants; never load two registrations of the same
Torch namespace in one interpreter.

Raw build/guest artifacts stay outside Git; small public evidence and the
qualification report are in `docs/megakernel/`. A diagnostic timing is not
eligible when tokens fail, and a build/import is not a native replay.
