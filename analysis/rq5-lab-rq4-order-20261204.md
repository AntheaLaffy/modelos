# Restore lab RQ5-M1 execution and reserve RQ4 native points

The lab run 47298058399 at b76a97115 retained an empty RQ5-M1 job list,
`gpu_started=false`, and 3.473 seconds of suite time. Its complete run took
about 18 seconds. The receipt is
`results/bench/20261204T083011Z-b76a97115-modelos-lab.json`; the local log is
`/workspaces/modelos/evidence/ci-device/47298058399-1-modelos-lab/suite.log`.
Every RQ5-M1 control inherited the g485-only default runner, and this part
scheduled no native jobs. Thus lab had nothing to submit.

RQ5-M1 now schedules the existing native AgentX points and includes their
Image/counter receipts directly in its comparison sources. Lab executes the
27B native point, its same-Image Linux control (the documented 180-second cap),
and the remaining SGLang M1 point in that order. The existing lab filter keeps
Flash on g485. vLLM M1 and Flash controls retain g485's installed environments.
Three 27B RQ5/M1 scenes no longer require an unused Flash pack. Linux controls
precede M1 and the other vendor controls; the existing batch deadline bounds
all jobs, and receipts retain any budget termination.

The g485 RQ4 run 47293736991 at 728f9172d spent 865.400, 601.435, and
305.999 seconds on three controls before either native point ran. RQ4 now
preserves the full 540/900-second native caps within its 1,800-second batch,
then attempts at most two missing controls sequentially in the remaining time.
Other controls stay in deferred_jobs; existing once markers advance subsequent
batches. The already-run qwen38-27b-nvfp4-sglang-mtp floor leaves the RQ4 queue;
its scene and original receipts remain. No frozen plan or Rust source changed.

Validation evidence is retained under
`/workspaces/modelos/evidence/t-0838-lab-rq5-empty-and-rq4-order/`:

- `dry-rq5-lab-fixed/suite.json`: all three lab points resolve; no GPU started.
- `dry-rq4-g485/suite.json`: native 27B/Flash precede two controls, with 12
  controls deferred and the completed floor absent. This inventory was run on
  lab, which lacks g485's Flash/vLLM inputs; those missing paths remain recorded.
- Focused suite/stage/startup tests pass 33/33 (origin/main: 29/29), covering runner assignment, native counter
  sources, full native caps, two-control admission and device-free dry runs.
- The os/models default/kernel no-run checks and the actual kernel role build
  all pass using the task's canonical target and two build jobs. Logs retain each result.

The scheduled device runs will supply measurements; this change starts no GPU
or guest and adds no measurement claim. Rust production/test line delta: zero.
