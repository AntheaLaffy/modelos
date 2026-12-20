# tools

## What it is

Build, path and repository scripts. Nothing here runs inside the Image: each
tool reads the tree, the build directory or the retained evidence, and writes a
receipt, a report or an artifact.

## Public interface

| Tool | What it does |
|---|---|
| `build.py` | The one build: the kernel, the Image, and the `runtime-build.json` receipt |
| `test_runtime.py` | `./modelos test unit` — all discovered Rust targets and Python framework checks; failures are combined in `unit.json` |
| `native_input.rs` | Read the retained version-2 transport extents; published metadata is located by `image::Directory` from the final sector |
| `paths.py` | `paths`, the host roots from `paths.toml` |
| `runtime.py` | Partial-link a `staticlib` down to its own ABI roots |
| `audit.py` | Engineering candidates over the tree (no thresholds, no gate) |
| `repo_inventory.py` | The tree's shape, per top-level path |
| `catalog_results.py`, `index_result.py` | `results/index.jsonl` management |
| `capture_provenance.py`, `capture_timeline.py` | Trace a capture to its source |
| `export_release.py` | A tagged tree without history |
| `gguf_catalog.py` | `catalog.bin` and `catalog.json` for the GGUF files of an ext4 source pack |
| `pack_image.py` | One-command native Image assembly, read-only directory verification and GPU boot-tape CRC32 checks |
| `watchdog.py` | Bounded HTTP health probes, retained incident evidence and an explicit recovery command |
| `serve.py` | Boot a prepared Image with the existing VM launcher and expose its HTTP server on a local port |
| `smoke_serve.py` | Verify a running HTTP endpoint, generation and recovery after a streaming client disconnect |
| `qwen4_image.py` | Assemble the Qwen4-35B-A3B Flash parts disk and serve receipt |
| `qwen4_kernels.py` | Build the Qwen4-35B-A3B decode cubins that no retained module holds (see below) |
| `bench_identity.py` | Reject measurements taken against a carrier for another checkpoint |
| `dry_run_bench.py` | Resolve the real bench submission up to its subprocess boundary; starts no job, guest or GPU |
| `compile_target.py` | Compile a requested source's translation unit without writing objects |
| `host_client.py` | Copy the load generator into a frozen job directory under the name its call site expects |
| `index_results.py` | Index reported Markdown numbers, keeping missing provenance as null |
| `harness_inventory.py` | Audit tracked references and queued input paths before retiring test harnesses |
| `materialize_closed_reference.py` | Reuse completed production-worker observations for a native closed corpus; original job data is not modified |
| `retire_native_tail.py` | Retire the four unused custom suffix modules from a derived native input; run only under the build lock |

## Depends on

`paths.py` for the host roots; the toolchain under `paths['toolchain']`; the
canonical Cargo target directory in `.cargo/config.toml` (never override it).
The Image metadata publisher selects that same `<build>/cargo` directory
explicitly, so the host-test wrapper does not redirect its executable into
a rotating test slot. Its release optimization level is 2, matching the role.

## Test

`python3 -m unittest tests.test_framework tests.test_watchdog tests.test_serve tests.test_flash_qwen4`
checks packing path errors, interrupted recovery, incident retention and
readiness diagnostics using local subprocesses and HTTP servers without a
guest, plus smoke-client JSON/SSE parsing over real HTTP chunk decoding and
failure reporting. These protocol checks do not establish inference correctness.
The command that exercises the build path is `./modelos build`, and the
full test path is `./modelos test unit`.

`./modelos build --debug-info` keeps DWARF in the same canonical runtime and
kernel for debugger observations. It preserves the release optimization level,
creates no second image or symbol artifact, and records the flag in the build
receipt. Changing the flag replaces that same build rather than reusing an
artifact with different debug metadata.

## Model Image packing and verification

Run from the repository root with Python 3.11 or later. Packing delegates to
the existing offline `kernels.capture image` producer, including its build
leases and architecture-record publication. It consumes already prepared
weights, ELF Programs, numerical policy and catalogue inputs; it does not
capture a GPU, start a guest, or run inference. Use the Workspace's queued
`cargo` on PATH with `CARGO_BUILD_JOBS=4`; do not set `CARGO_TARGET_DIR`.

```bash
python3 tools/pack_image.py pack --weights WEIGHTS_DIR --programs PROGRAMS_DIR \
  --numerical NUMERICAL.json --catalog models/catalog/qwen3-0.6b.toml \
  --output IMAGE_DIR --receipt PACK_JOB/pack.json
python3 tools/pack_image.py verify IMAGE_DIR \
  --receipt PACK_JOB/verify.json
python3 tools/pack_image.py boot-tape-check BUILD_DIR/image.json \
  --receipt PACK_JOB/boot-tape.json
```

Create `PACK_JOB` first. `pack --dry-run` prints the producer argument vector
without building or writing an Image. `--rotary ROTARY_DIR` selects an existing
rotary input when required by the producer. The output directory must be new:
this is initial assembly, not a backup of a deployed model. Follow `AGENTS.md`:
keep one Image per model and one boot base; replace the existing model through
the existing in-place publisher when updating its records. Never delete job
outputs, measurements, captures or other raw evidence.

Flash-family models (`qwen4exp` GGUF) do not use `pack`: they are produced by
`modelos capture flash`. Its source catalogue comes from the GGUF files of the
ext4 source pack disk:

```bash
python3 tools/gguf_catalog.py --pack SOURCE_PACK.raw --output CATALOG_DIR \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Paths are inside the disk, in shard order, and `CATALOG_DIR` must be new. Each
file becomes one `source/PATH` blob and each tensor a typed `tensor/NAME`
slice, compiled by `kernels/capture/image/catalog.py`. On the real two-file
Qwen4-35B-A3B set (914 objects), `weights.prepare` (40 layers, 900 tensors),
`tier.native_catalogue` and `live.native` run from that catalogue; the host
test reads the files directly; `Ext4.layout` is checked on a `mke2fs -d` disk whose
file has a two-level extent tree. Only the main layers' expert types select the
prompt kernels, so the draft block's Q5_K experts add none. Without `--mtp` the
resulting weight record has no draft block and `flash-image-decoder` reads it
as a version 7 prompt record. The `mtp-*.gguf` `nextn.*` tensors are not
accepted as the draft input: MTP needs `dense.txt`/`dense.bin` views and the
CPU-planar `experts.bin` asset, which the GGUF layout does not provide, so
Qwen4-35B-A3B Images are packed without MTP until that asset exists.

Assembling a Qwen4-35B-A3B Flash Image is one command:

```bash
python3 tools/qwen4_image.py --pack SOURCE_PACK.raw --tokenizer TOKENIZER_DIR \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gguf gguf/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  [--boot-disk BOOT.raw] --output NEW_DIR
```

`NEW_DIR` must not exist; an existing directory fails before compilation.
`--batch` sets concurrent slots (default 4, range `1..=8`).
On success, the command prints the serve receipt as JSON. Assembly failures
print a JSON object with an `error` field to stderr and exit 1; invalid command
syntax prints a usage error to stderr and exits 2.

It builds the three cubins (`qwen4_kernels.py`), the catalogue
(`gguf_catalog.py`), a recipe (the retained Flash source recipe with this
catalogue, the shards, the tokenizer and the cubins as prompt kernel modules,
and no speculation arguments), runs `kernels.capture flash` and `parts`, and
writes `NEW_DIR/image.json` with `model_disks` = the source pack, then the new
`flash-parts.raw` (the boot builder's order). Serve it with `tools/serve.py --image NEW_DIR/image.json`
(needs `--boot-disk`, or pass the boot disk as `--image` with repeated
`--model-disk`); `smoke_serve.py` checks the running endpoint as for any model.
The pack stays readonly and is never copied. `--tokenizer` takes either a
prepared directory with `image.json` or a plain one holding both `tokenizer.json`
and `config.json`. The config must provide `vocab_size` (inside `text_config`
when present), with optional `bos_token_id` and `eos_token_id`.
The recipe's `programs.prepare` call is the one
`tests/test_flash_qwen4.py` exercises on the real shards.

Qwen4-35B-A3B decode kernel inventory (n=2048, hc=4, top_k=8, lr=256,
n_ff=512; main Experts: gate/up IQ4_XS type 23, down Q4_K type 12). The Flash
runtime accepts `(n, hc, top_k) = (2048, 4, 8)` and dispatches these kernels. Checked against the retained Strata
modules and `iq_kernels.cu`/`native_moe.cu`:

- Present and unchanged: `native_router` (`route_topk<256,8>`), the
  `native_mmvq`/`native_qsa`/`native_gdn` families (n-independent), and
  `native_gu_multi_kernel<23>` (sub16 0/1), roles `native_gu_multi_23_{0,1}`,
  dynamic tail roles that are not in `STABLE_KERNELS`. The fused `native_gu_swiglu_kernel<23>`
  stays listed but Strata's `launch_gu_swiglu` refuses n=2048 (it needs 80 dots
  a row, n=2048 has 64), so gate/up runs as the multi kernel followed by
  `native_shared_swiglu_q81`.
- Missing from every retained module, now built from the Strata sources by
  `python3 -m tools.qwen4_kernels OUT` (sm_120, sources untouched):
  `qwen4_decode.cubin` holds `native_down_multi_kernel<12, sub16>` (roles
  `native_down_multi_12_{0,1}`) and `combine_k8_vec4`, the top_k=8 form of
  `combine_k10_vec4` (role `native_combine_k8`); `qwen4_ple.cubin` holds
  `native_ple_postops.cu` rebuilt for n_embd=2048 (roles
  `native_ple_2048_{gate,broadcast,conv}`, plus the prompt batch forms
  `ple_2048_{rms,broadcast,conv_residual,history_rows}`) and `history_advance_kernel` from
  `ple.cu` (role `native_ple_2048_history`), because `constexpr int N` and
  `ngram.hpp` fix 2560. Every Qwen4-35B-A3B decode kernel therefore builds from
  source. All are dynamic tail roles, resolved only when
  an Image passes those modules. `native_gr_postops.cu`, `native_gr_norm.cu`
  (`native_gr_post`, `native_ple_norm`) and the router take n at run time and
  stay as retained.
- Prompt side: the `{12, 23}` main Experts need `mul_mat_q` for Q4_K
  (type 12). Strata keeps its K-quant MMQ instances in the separate library
  `mmq_kq_lib.cu`, so no retained module holds them. `qwen4_mmq.cubin` (same
  tool) instantiates `mul_mat_q_case<GGML_TYPE_Q4_K>` from the headers the MMQ
  configuration table reads, giving every `mmq_12_*` and `fixup_12_*` role.
  With it, `programs.prepare` packs the real two-shard model and the typed
  Image reader accepts the result: every Qwen4-35B-A3B prompt and decode
  kernel builds and packs end to end.
- PLE recipe: the Image recipe (`tools/arch/flash.py`) names the PLE kernels by
  the fixed ordinals of the n=2560 roles (`native_ple_{norm,gate,broadcast,conv,
  history}`); the n=2048 roles are dynamic tail roles with no fixed ordinal, so
  selecting them for `n == 2048` is part of the Rust gate work below. The
  n=2560 recipe is unchanged.
- Rust gate: `models/src/flash/mod.rs` accepts `(2048, 4, 8)` only without a
  draft and with `lr == 256`; `(2560, 4, 10)` keeps its fixed binaries.

Each parsed command prints JSON (`pass_`, command, result or error), returns 0
on success and 1 on a failed check, and optionally creates a new receipt without
overwriting one. Path resolution failures, including symlink loops on Python
3.11 and 3.12, also produce JSON errors and retain the requested failure receipt.
Invalid command syntax writes a usage error to stderr and
returns 2. `verify` uses the existing directory serializer to compare the
header, file size and published metadata with `image.json`. It does not compare
weight/ELF bodies or establish numerical correctness. `boot-tape-check` reads
the current version-5 MOSGPU01 descriptor, checks its stored header CRC32 and
streams each embedded kind-4 tape against its stored CRC32. It accepts the boot
producer's `image.json` or `build-done.json` (including its UEFI payload offset), or a disk path with
`--payload-offset BYTES`. A receipt with `pass_: false` is rejected as an
unfinished build, as `serve.py` does. It executes no operations and establishes no device
readiness. No SHA digest is computed.

## Serve a prepared Image

```bash
python3 tools/serve.py --image BUILD_DIR/build-done.json --port 8000 --dry-run
python3 tools/serve.py --image BUILD_DIR/build-done.json --port 8000 --watchdog
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/models/MODEL_NAME_FROM_V1_MODELS
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_NAME_FROM_V1_MODELS","messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"},{"role":"user","content":"And 3 + 3?"}],"max_tokens":16,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
```

Use the prepared boot receipt: its `disk`, ordered `model_disks` and requested
or required memory select the existing boot and model disks without copying or
building them. A raw UEFI boot disk also works with repeated `--model-disk`
arguments in the Image's device order and, when needed, `--memory-mib`.
Disk paths in a receipt are resolved relative to that receipt; every selected
disk must exist, including for `--dry-run`.
`--profile offload` selects the existing offload CPU profile. The launcher
requires the same KVM, VFIO GPU, TAP/vhost, firmware and CPU access as GPU jobs.

Before creating evidence or reserving anything, a non-`--dry-run` launch checks
that `qemu-system-x86_64` is on `PATH` and `/dev/kvm` is readable and writable;
otherwise it prints a JSON `error` on stderr and exits 1.
On SIGTERM or SIGINT it stops accepting connections, lets open ones finish for up
to `--shutdown-timeout` seconds (15 by default), cancels the rest, then stops the
VM and watchdog and exits 128 plus the signal number.

The command stays in the foreground. It binds the local port before acquiring
build leases or reserving the GPU, so an occupied port fails immediately with
an address-in-use error and no guest is launched. It reserves guest memory
through the existing launcher, waits up to `--startup-timeout` seconds (180 by
default) for `/readyz` to return 200 and for a complete HTTP 200 `/metrics`
response to report all expected Instances ready, with none `activating`,
`unloaded` or `restoring`. Failed or truncated metrics are retried until the
startup timeout (`/readyz` already turns 200 once any model is Ready). Once
all expected models are ready, it prints one ready JSON line with the base `url`,
evidence directory and full URLs for `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
`/healthz`, `/readyz` and `/metrics` in `endpoints`. `--host` defaults to
127.0.0.1; `--port` selects the listening port. A byte relay forwards both JSON
and SSE, including legacy `/generate` and `/modelos_stats`, to guest port 8000.
Upstream HTTP status, headers and response bytes pass through unchanged.
The relay forwards bytes unchanged, so the guest's own HTTP behavior is what
clients see: `OPTIONS /v1/*` is answered with 204 and `Access-Control-Allow-Origin: *`,
every `/v1/*` response carries that header, and `Expect: 100-continue` is answered
with `100 Continue`. The guest immediately rejects Transfer-Encoding and any other
Expect value with HTTP 400, so buffer chunked request bodies at the reverse proxy. An
unreachable guest produces a JSON 503 with `Retry-After: 1` for the client
before any upstream bytes are forwarded.

If the VM exits before readiness, serving fails with exit status 1 and reports
the VM return code, boot log path and last 4 KiB of boot output. An exit detected
after either the readiness or metrics probe takes precedence over its HTTP
status or the readiness timeout;
an unreadable boot log is reported without hiding the VM return code.
Ctrl-C closes the listener and guest and returns 130; SIGTERM does the same
and returns 143. The watchdog and its recovery processes are terminated too.
Launch settings and guest logs remain under a fresh `serve-TIMESTAMP` in
`--evidence-root` (default jobs).
`--dry-run` prints a plan labeled `dry_run: true` without launching, reserving
devices or writing files. Guest TCP connection attempts time out after five
seconds and receive the same JSON 503 as a refused connection. After a running
guest exits, a final `stopped` JSON line retains its return code and evidence
directory.

`--watchdog` runs the existing watchdog only after readiness, keeping its JSON
lines and incident evidence beside the guest logs. It observes by default;
`--restart-command 'COMMAND ARGUMENTS'` explicitly supplies its recovery action,
with the parsing and timeout behavior described below. No scheduled job is installed.

For the hardware contract, a systemd unit and Prometheus scrape config, see
[production serving](../docs/getting-started.md#production-serving).

## Serving smoke verification

Against an already running endpoint, with Python 3.11+ and no dependencies:

```sh
python3 tools/smoke_serve.py http://127.0.0.1:8000
python3 tools/smoke_serve.py http://127.0.0.1:8000 --model "$MODEL" --timeout 120 --concurrency 4
```

The command requires HTTP 200 and nonempty bodies from `/healthz`, `/readyz`
and `/metrics`, discovers an id through `/v1/models`, then sends greedy chat
requests to `/v1/chat/completions`. `--model` selects a registered id; otherwise
the first entry is used. The default prompt asks for two plus two as a digit;
JSON, streaming and concurrent answers must be nonempty and contain `4`.
`--prompt 'QUESTION' --expect 'ANSWER'` selects a different prompt and required
literal substring. This is a basic coherence check, not a general quality score.
`--max-tokens` defaults to 32. The stop check reuses a suffix of the baseline
answer and requires the exact preceding text with `finish_reason: stop`,
without leaking the suffix; this answer can legitimately be empty.

The SSE check requires UTF-8, blank-line event delimiters, valid JSON deltas
with a stable response id, a terminal finish reason and exactly one `[DONE]`.
It handles HTTP chunk boundaries independently of SSE boundaries. The default
concurrent cohort is two requests; admission errors fail the check. A separate
256-token counting request is closed after the first content delta, before its
terminal event. A fresh completion must then succeed. Health and readiness are
checked again even if an earlier check fails. This verifies continued service,
not internal resource accounting or cancellation timing.

Two opt-in modes extend the default run without changing it. `--production`
adds structured pass/skip/fail records (`production` in the JSON) for an `OPTIONS`
CORS preflight, an omitted `max_tokens`, `[{"type":"text",...}]` content parts,
`stream_options.include_usage`, `chat_template_kwargs.enable_thinking`, a
`tools` plus `role: "tool"` round trip and non-greedy `temperature`/`top_p`.
The preflight requires an allow-origin matching the sent origin (or `*`),
explicit permission for `Authorization`, and permission for `Content-Type`
(explicitly or through `*`). It covers requests without cookies; credentialed
browser requests are outside this check. After preflight succeeds, a completion
request sends the same `Origin` and requires an allow-origin matching it (or
`*`) on the response too; valid preflight headers alone do not let a browser
read the completion. An HTTP 4xx refusal is recorded as
`skip`; any other failure fails the run.
`--soak-seconds N` streams concurrently (`--concurrency`, default 4 for a soak)
over every id in `/v1/models`, aborting every fifth visit to each model mid-flight.
Other visits run to completion, independently of registry size. The `soak`
object holds per-model completed/failed/disconnected counts, TTFT and TPOT
p50/p95/p99 in ms, total tokens and tokens/s. Streamed `completion_tokens`
counts must be nonnegative integers (booleans are rejected) before they enter
the totals. After the drain it requires
`modelos_active_requests` to reach 0 on `/metrics`. Any failed request, timeout,
HTTP 5xx, model without a completion or leaked active request exits non-zero.

Each connection uses `--timeout` seconds per blocking socket operation (60 by
default); bodies and complete SSE streams are limited to 4 MiB. Responses must
satisfy their advertised `Content-Length`, even if JSON or SSE content is
already complete. The base URL
must be an HTTP(S) origin without credentials, a path prefix or query. The
command starts no guest, builds nothing and installs no scheduled checks.
It prints one JSON report containing `pass_` and per-check results/errors;
save stdout in the existing job directory to retain evidence. Exit status is
0 on success, 1 on a failed check, 2 for invalid arguments, or 130 on Ctrl-C.
Host protocol unit tests use socket pairs and local HTTP servers; full serving
verification requires the running deployment and is not a performance benchmark.

## VM health watchdog

The default routes are the server's `/healthz` and `/readyz`; a round succeeds
when both return HTTP 2xx. `/healthz` reports that the HTTP owner is responding.
`/readyz` returns 200 when at least one registered Instance is Ready, otherwise
503, including when all models are parked. Readiness does not establish
inference progress. `--health-path` and `--ready-path` select other probe routes; both must start with `/`.
The base URL must name an HTTP(S) host with a valid port and no query or
fragment, including empty `?` or `#` delimiters. These would absorb the appended
probe paths. Invalid URLs are rejected before probing or creating evidence.
`/modelos_stats` and `/server_info` remain diagnostic routes and do not establish
model readiness.

```bash
python3 tools/watchdog.py http://127.0.0.1:PORT \
  --flight-recorder /path/to/existing/flight-recorder.bin \
  --restart-command '/path/to/existing-vm-restart --vm VM_NAME'
```

By default, each probe has a 0.5-second socket timeout and rounds start at
least 0.5 seconds apart; `--timeout` and `--interval` select other values. Two
consecutive failed rounds trigger one incident. A subsequent healthy
round rearms recovery. On an incident, before recovery the tool creates
`<evidence-root>/watchdog-TIMESTAMP/` (`--evidence-root` defaults to the jobs directory configured in `paths.toml`) and saves `health.json`, the
`/modelos_stats` response/status in `modelos_stats.json`, the Prometheus
`/metrics` response/status in `metrics.json`, and the last 1 MiB of
the optional local flight recorder with its original size/offset. The final
`incident.json` records the recovery argument vector, outcome and evidence
collection errors. The source recorder is never modified. HTTP response bodies
are limited to 4 MiB. A response that closes before its declared Content-Length
is a probe failure, with a JSON error instead of a successful HTTP status.
Probe failures, including HTTP 404, count as failures;
there is no automatic route substitution.

Recovery is an explicitly supplied command, parsed as arguments without a
shell and bounded by `--restart-timeout` (default 5 seconds). Commands run in
the foreground in a separate process group; their descendants are stopped on
completion, timeout or interruption. It runs once per
incident; an unsuccessful command remains recorded until a healthy round
rearms the tool. Without a command the watchdog only records evidence.
`--dry-run` also records the intended command without executing it. Use a mock
HTTP server and `--dry-run --samples 2 --evidence-root JOB_DIR` to exercise the
failure path without launching or restarting a guest. Each round prints one
JSON line. A finite run returns 0 when its final round is healthy, 1 otherwise;
Ctrl-C returns 130 and SIGTERM returns 143. This is a foreground tool, not an
installed scheduled audit. Interrupting an active recovery still writes
`incident.json` with `recovery_error: "Recovery interrupted"` after stopping
the recovery processes. Retain CLI and mock-run receipts under the job directory.
