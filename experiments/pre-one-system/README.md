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

- `serve/` and `serve/core/` old minimal/threaded and same-Rust AlpinDale
  transport builders, and generic/production installers of RM/Linux-TCP
  services, are superseded by the canonical owner and one build.
- `serve/multi/` old ModelOS pair/park/disk/RM images are archived. Stock-Linux
  lifecycle controls stay at their old paths; their CUDA health helper was
  extracted byte-for-byte in behavior to `serve/multi/health.py`. Baseline
  imports changed only to that helper, not measurement setup or engine tuning.
- Target OS wins the conflict with handoffs proposing to keep old ModelOS
  native controls until M5 parity: they are historical evidence now, not
  supported parallel service images. M5 lands back on this one system.

- `serve/core/strata-native-*` service wrappers, old window executor, page
  allocator and Linux CPU kthread/FPU worker pools are superseded ModelOS
  runtime paths. Their standalone image/TCP/timer builders are not supported.
  Production CPU math, typed capture/compilers, `strata-dispatch-role` and the
  stock-Linux Strata baseline harness remain. Full-model offload is M5 work;
  there is no parallel old ModelOS offload image pending that work.

- `serve/gpu-l1/` old direct-RM build/launch profiles and hand-written persistent
  Qwen entry points are retired. Raw capture parsers and production-program
  compilers stay where the canonical asset compiler still uses them. The old
  `serve/sources.env` is historical; the live file has one ModelOS/Linux-derived
  source pin and no runtime NVIDIA/RM build selection.

- `serve/cpu-text/`: the two obsolete Linux kernel text bindings and standalone
  AOT linker. The canonical role binding is `serve/platform/text.c`; stock-Linux
  comparison helpers remain separate from ModelOS runtime paths.

- Remaining production/generic GPU controllers, native-image/fusion controllers,
  engine guest/measurement wrappers and perf guest/native wrappers are now
  historical sources here. The stock SGLang/vLLM/TensorRT-LLM/Strata workers,
  their settings and preparation inputs remain unchanged in the active tree;
  the shared perf adapter is their supported reservation/launcher/result path.
  The retired capture hook's Linux binary-gateway service mode is preserved
  verbatim here; the current hook records programs and original-worker gates
  without launching that second serving implementation.

The pinned /workspaces/hw/eval-image and every prepared input remain untouched.
Use its recorded original Git revision for an exact historical rebuild. This
archive preserves code and evidence, not supported alternate entry points.
