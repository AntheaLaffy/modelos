# Related work (seed list, 2026-10-31)

`V` = checked against the primary source (abstract or paper) on 2026-10-31;
`U` = unverified (from memory or a secondary source). The research lane
replaces `U` with sources and adds baselines, headline numbers and their
conditions, code availability and sm_120/sm_121 support.

| Class | Work | What it does | Threat to ModelOS | Status |
| --- | --- | --- | --- | --- |
| OS construction | Exokernel (SOSP '95), EbbRT (OSDI '16), Unikraft (EuroSys '21) | applications define or compose their own OS | "workload-specific OS" is old | U |
| Linux-derived unikernels | UKL (EuroSys '23), Lupine (EuroSys '20) | app linked into Linux, ring 0; Linux configured down | direct OS-architecture competitor; UKL base model gives only +1.6% Redis, +26% needs a TCP shortcut in the app; full patch 1,250 LOC (base ~550) | UKL V, Lupine U |
| Single address space / language safety | Theseus (OSDI '20), RedLeaf (OSDI '20), Singularity | one privilege level, isolation by language | removing the user/kernel split is not new | U |
| Request-centric dataplane OS | IX, Arrakis (OSDI '14), ZygOS (SOSP '17), Shinjuku, Shenango (NSDI '19), Caladan (OSDI '20), Demikernel (SOSP '21), Junction (NSDI '24) | per-request scheduling, kernel bypass, µs core reallocation | "request instead of process" is established for RPCs | U |
| OS-like LLM serving | vLLM, SGLang, Pie (SOSP '25), Symphony (HotOS '25), Llumnix (OSDI '24), vAttention (ASPLOS '25), Aegaeon (SOSP '25) | OS abstractions inside the serving runtime on Linux | "model execution as OS" argument | Pie V, others U |
| Megakernel / GPU-resident execution | Mirage MPK (OSDI '26), Hazy megakernels, GPUOS (arXiv 2604.17861, own group), Blink (arXiv 2604.07609) | persistent GPU execution; Blink removes the host CPU from the steady state (SmartNIC + persistent GPU scheduler; up to 8.47× lower P99 TTFT, 2.1× decode throughput vs TRT-LLM/vLLM/SGLang; existing systems degrade up to two orders of magnitude under CPU interference) | execution-engine and CPU-free claims | Blink V, GPUOS V, MPK U |
| GPU OS layers under/beside Linux | PTask (SOSP '11), LithOS (SOSP '25), AgileOS (arXiv 2606.06697), Paella (SOSP '23), GPUfs/GPUnet | GPU resource management, protected CUDA services, software-defined GPU scheduling | scheduling and isolation claims | AgileOS V, others U |
| ML-specialized OS / bare metal | MaLV-OS (arXiv 2508.03676), AEG (arXiv 2604.09565), IREE bare-metal | ML OS vision; bare-metal accelerator runtime (AEG: 9.2× per-tile efficiency but raw latency 1.18× of the Linux baseline with fewer tiles) | "ML OS" and "bare-metal ML" are taken | AEG V (abstract), others U |
| Single-controller ML runtimes | Pathways (MLSys '22); Groq/Tenstorrent/Cerebras static scheduling | whole-program compiled execution | "compile at load, no runtime scheduler" | U |
| Cold start / handoff | ServerlessLLM (OSDI '24), BlitzScale (OSDI '25), Linux KHO/LUO, cuda-checkpoint | fast model loading; kernel handoff | C2 | U |
| Unified memory characterization | arXiv 2610.20354 (GB200 with GH200 and GB10) | managed memory states take different hardware paths; one UM bandwidth number misleads | supports the unified-memory motivation | V |
| Own prior work | bpf-gpu-server (ex-BPFusion), GPUOS, gpu_ext | eBPF ingress → resident GPU executor; closed 2026-10-17 as an OSS prototype with a negative result | lessons and overlap must be stated | U (read its README) |
