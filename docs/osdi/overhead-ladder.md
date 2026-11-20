# Overhead ladder: an end-to-end example for Antonio

Status: assigned to the omp lane on 2026-11-20 (operator quote 360). This is a separate example and experiment; the paper's story and headline results stay as frozen (quotes 190, 191).

## The request

- 2026-11-12: the operator introduced ModelOS in the WeChat group "Kevin、Rain Jiang、Antonio J. Dominguez、Adi" (restore 3x faster than CRIU, start 10 to 20x faster than vLLM and SGLang).
- 2026-11-14: Rain asked about small decision models, short requests and model cold start, many models with bursty traffic, and KV cache and Engram offload; Rain also mentioned GPU vfunc for small models. Antonio suggested exploring a better CRIU and real serverless first, the way SGLang inference was exported to C and torch compiled to torchscript. The operator agreed: "maybe we can say the modelos is similar to CRIU ... capture and compile slang kernel and driver behaviors to a os", "We can explore other directions to use the approaches as well rather than replace the whole os".
- 2026-11-14 17:04, Antonio: "Could you create and end2end example? As you said replacing the whole OS seems to much currently but gradually for a given model and workload we want to lower and lower any runtime overhead in any way possible".
- 2026-11-15, the operator: "ok, I will do it". On 11-17 the group discussed file systems and SSDs.
- 2026-11-20, the operator, forwarding the plan below from another session: "这个你去通知 model os, 不需要你做" (quote 360).

## The plan (written by the session that relayed it; forwarded by the operator)

Fix one model and one workload. On ordinary Linux, remove overhead one level at a time. Each level deploys on its own, uses the same measurement method, and lands in one table. The top level is ModelOS.

- **Model and workload:** four small decision models (Qwen3 0.6B or 1.7B class) time-share one GPU; Poisson bursts of short inputs and short outputs; switching models incurs a cold start.
- **Metrics:** model switch and cold-start latency; TTFT p50 and p99 under bursts; host CPU per request; GPU idle gaps.
- **Level 0, baseline and attribution:** SGLang in a container, with AgentSight's event timeline (app.agentsight.us, eunomia-bpf/agentsight#274) splitting the cold start and one request into process start, Python import, CUDA context, weight reads from the file system or SSD, CUDA graph capture, scheduling, HTTP and tokenization, and GPU kernels.
- **Level 1, cold start:** CRIU plus cuda-checkpoint as the baseline; then capture an initialized engine state and restore it; weight reads with page-cache warming, O_DIRECT, GDS and RWF_NOWAIT in turn (the DeepSeek Engram hot read was 8.3x faster).
- **Level 2, host software on the request path:** CUDA graphs throughout; Python scheduling replaced by an exported C++ runtime (AOTInductor or TensorRT-LLM), the export to C that Antonio named.
- **Level 3, OS noise:** CPU isolation of inference threads, sched_ext, interrupt affinity; measured with and without background load (from gthulhu: a gain appears only when host work is on the critical path and competes for CPU).
- **Level 4, I/O and memory:** KV cache and Engram offload to SSD with io_uring, O_DIRECT, NOWAIT and huge pages; the file-system and SSD questions of 11-17.
- **Level 5, driver and runtime:** ModelOS record and replay as a user-space library first (a thin launcher replaying captured ioctls, plus a resident megakernel), with Linux unchanged.
- **Level 6:** the ModelOS guest (kernel only).
- Negative results go into the table too, for example bpf-gpu-server: moving the request loop into the kernel saved no CPU, the cost sat in the TCP stack.

**Deliverables:** one script per level, one table, an AgentSight timeline screenshot before and after each level, reproducible on one GPU machine; numbers for levels 0 to 2 in the first week.

## How it runs here (coordinator, 2026-11-20)

- Machine: g485's RTX 5090, the ModelOS GPU host. Every level runs as a committed configuration under `eval/bench/experiments/overhead-ladder/` through `./modelos bench run`, under the shared build and GPU lock, with raw data kept. The Sparks stay on their inference work (deepseek41-flash).
- Models: Qwen3-0.6B (on disk) and one more small checkpoint of the same family, four Instances or processes.
- Table: this file gains a results section per level, each row naming its job.
- Order: after number 6's window-round number (omp's item 1), levels 0 to 2 interleave with G2 under the GPU lock.
