# Recorded QKV helper-fusion study

`compare.py` contains the completed component investigation of norm rounding and rotary FMA order. It is outside the runtime and is not staged by the routine native GPU suite. Its `run` consumes the existing stock CUDA fixture interface; it owns no guest launcher or serving path. Production uses the retained `serve/gpu-native/qkv_fusion.cu` source and qualified compiled program through the ordinary native Step. Results and raw program provenance are in `docs/perf/daily/2026-11-08.md`.

The accepted expression rounds the sine product, then applies FMA to the cosine product. Compiler-order and other historical trial expressions remain diagnostic observations, never runtime choices. Current serving measurements use `./modelos perf --compare`.
