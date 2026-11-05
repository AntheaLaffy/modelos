# Superseded ModelOS paths

These are cited historical implementations from before the one-system merge.
They are evidence, not supported build/run commands. Reproduce their historical
boundary from the cited Git revision and original prepared inputs; moving them
here does not change old setup or qualify them on the new system.

- `kernel/`: separate trim/Rust/RM/KHO profiles, local patch stacks and bespoke
  builders/launchers. They are superseded by `./modelos build`,
  `kernel/modelos.config`, one `serve/sources.env` pin and the shared launcher.
- The stock-Linux baseline config is retained at its original
  `kernel/configs/baseline.config` path; stock serving baseline harnesses stay.
- The old CPU fixture Image parser/service in the Linux fork is archived at
  `tools/modelos/experiments/role-cpu`; the live image uses MOSGPU01 and the
  canonical owner for CPU-only and GPU boots.

Old reports and immutable receipts may still name the original paths; this
archive preserves their content rather than rewriting their measurement history.
Coordinator-owned design links require targeted reconciliation by the coordinator.

- `serve/gpu-l1/launch` and `throughput`: old DPS/AlpinDale/persistent and
  device-graph service launch/measurement variants. Their cited source and
  observations remain historical; no launcher here is a product entry point.
- `serve/gpu-l1/production/{build.sh,engine.h,batch-engine.h,shared-engine.h}`:
  superseded hand-written providers. The generic opaque-program Op and
  canonical role build replace them. Original stock-Linux SGLang, vLLM,
  TensorRT-LLM and Strata baseline harnesses were not moved or retuned.
