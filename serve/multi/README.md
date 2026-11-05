# Frozen stock-Linux lifecycle controls

This directory retains the original SGLang/vLLM/CRIU Linux baseline harnesses
and their shared HTTP/health helpers, with their setup and tuning unchanged.
They are baselines, not separate ModelOS images. The old ModelOS multi-image
builders, RM activation, parked-image and DMA-capture path are archived in
`experiments/pre-one-system/serve/multi` as historical evidence.

Multi-model ModelOS activation returns at M5 through the same owner, Step and
model-object memory API as serving/offload. There is no supported second image,
kernel profile or ModelOS launcher here. The one service build is
`./modelos build`; tests use `./modelos test` and the shared framework.
