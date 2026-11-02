#!/usr/bin/env python3
"""Emit preregistered, explicitly unrun research protocols. Never benchmark."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

suite = sys.argv[1]
assert suite in ('performance', 'isolation')
root = Path(__file__).resolve().parents[1]
common = dict(suite=suite, status='not_run', **{'pass': None},
    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
    reason='Protocol only; qualified same-backend service, controlled hardware and frozen workload/tuning manifests are prerequisites',
    design_sha256=hashlib.sha256((root/'docs/design.md').read_bytes()).hexdigest(),
    design_source='docs/design.md sections 0, 2 and 12; quotes 41/45 make performance and measured launch mechanisms primary, with C3 deferred. Sampling choices are test-lane proposals.')
common['operator_source'] = 'docs/user-instruction.md'
common['operator_source_sha256'] = hashlib.sha256((root/'docs/user-instruction.md').read_bytes()).hexdigest()
if suite == 'performance':
    common.update(claims=['C1', 'C2 comparison controls', 'C3 overhead control'], matrix=dict(
        platform_model_rows=[['RTX 5090', 'Qwen3-0.6B'], ['RTX 5090', 'Llama-3.2-1B'],
                             ['RTX 5090', 'Qwen3-8B'], ['GB10', 'Qwen3-30B-A3B']],
        systems=['Linux same Core/backend', 'tuned Linux same Core/backend', 'ModelOS same Core/backend',
                 'best-tuned vLLM', 'best-tuned SGLang', 'best-tuned TensorRT-LLM', 'Linux qualified mature megakernel or standard fast-kernel Graph set (quote 48)'],
        engine_contract=dict(source='Governing design section 0, quote 48',
            preference='Qualified mature megakernel framework for the target architecture; otherwise qualified standard fast-kernel set under CUDA Graph, including flash-attention-style attention and cuBLASLt/Triton GEMMs',
            equality='Use the same engine, compiled kernels, math/precision and resource contract on Linux and ModelOS; freeze exact framework/version/compiler/cubin/layout identities',
            admission='Independent model/shape numerics and actual kernel-only execution must qualify the selected engine before primary performance sampling; missing support remains blocked/not_run',
            handwritten='Functional validation and smallest-size experiment only; legacy handwritten controls are not eligible primary-performance wins',
            cardinality='An engine eligibility/selection rule, not an extra matrix axis; the seven system slots and logical counts are unchanged'),
        arrivals=['fixed five reference prompt texts, 64 new tokens, evenly spaced',
                  'first 10000 BurstGPT test-split arrivals, original relative timing rescaled to offered rate'],
        background=['none', 'one continuous LoRA job on the same model'],
        offered_rate_fraction_of_tuned_linux_isolated_capacity=[0.25, 0.5, 0.75, 0.9],
        independent_repetitions=5, logical_cells=2240,
        warmup='1000 arrivals excluded', measurement='10000 offered arrivals; drain and include failures/rejections',
        order='fixed RNG seed 0; shuffled system order within each platform/model/load/repetition block',
        linux_tuning=['isolcpus', 'nohz_full', 'SCHED_FIFO for serving workers', 'cgroups for background work'],
        calibration='Tuned Linux, no background, one request in flight: 1000 warmup then 10000 arrivals to freeze SLOs. Capacity search doubles from 1 request/s until failure, then 20 bisections; each point has 10000 arrivals.',
        frozen_inputs_required=['hardware/firmware/power state', 'model/tokenizer/adapter/checkpoint hashes',
            'same backend/cubin/compiler/math precision and Core commit', 'context/admission/capacity contract',
            'BurstGPT dataset revision/split/file SHA256', 'LoRA rank/optimizer/data/seed/step/token contract',
            'exact CPU affinity/IRQ/RT priorities/cgroup memory+CPU settings'],
        unresolved='No run until these inputs and a capable same-backend implementation exist. Do not fill with invented hashes.',
        additional_design_references='Record unavailable platform/model/backend cells as unsupported/not_run with evidence; never substitute eager Python or silently drop a stronger supported baseline'),
        launch_matrix=dict(
            systems=['Linux same Core/backend', 'tuned Linux same Core/backend', 'ModelOS same Core/backend'],
            mechanisms=['persistent kernel', 'host-created CUDA Graph replayed through RM',
                        'device-side graph launch', 'persistent kernel plus graph'],
            other_axes='Same four platform/model rows, two arrivals, two backgrounds, four loads and five repetitions as the primary matrix',
            logical_cells=3840,
            status='not_run',
            qualification='Each mechanism must execute in ModelOS and pass independent numerical checks before performance sampling; unimplemented is pending, not a silently dropped requirement',
            required_features=['flash-attention-style kernels', 'fused GEMMs', 'tensor cores', 'paged KV', 'multi-stream'],
            feature_evidence='For each feature preserve cubin/compiler/source/config hashes, fresh RM replay and GPU-written completion, reference outputs, queue/memory reclamation and trace coverage. Paged-KV selection additionally needs an independent logical-state oracle and an explicit wrong-mapping/table-bypass control that changes the required output and fails numerically; permutation-invariant output equality is insufficient (A18)',
            comparison='Hold model, math, useful work and resource contract fixed across paired mechanisms; attribute CPU enqueue, GPU execution and synchronization separately',
            overlap='Separate launch-mechanism experiment; primary-matrix cells may be shared only with identical frozen manifests. Do not sum as unique executed runs'),
        metrics=dict(
            clock='External gateway monotonic_ns; identical gateway/transport in each paired system',
            ttft_ms='(first received token - actual tokenized request send-begin)/1e6; includes service queue, prefill and transport; planned arrival is a separate clock event',
            scheduled_arrival_latency_ms='(first received token - planned arrival)/1e6',
            dispatch_delay_ms='(actual send-begin - planned arrival)/1e6; retain the distribution and generator backlog, never hide it inside actual-submission TTFT',
            arrival_window='Half-open [a0,a0+N/rate), N=10000 offered arrivals; T=N/rate. Uniform due[i]=a0+i/rate. BurstGPT relative times are scaled so first=a0 and last=a0+(N-1)/rate; reject a zero-span trace. Drain is recorded separately and never extends this denominator',
            itl_ms='(token[i] receipt - token[i-1] receipt)/1e6, i>=1; report pooled gaps and per-request maximum separately',
            e2e_ms='(last requested token receipt - submission)/1e6; report completion/DONE latency separately',
            quantiles='P50/P95/P99 by nearest rank ceil(p*N); report N and every rejected/failed/cancelled request',
            slo='Initial warm Qwen3-0.6B/5090 profile: P99 TTFT <=1s and P99 ITL <=50ms (design proposed target). Other profiles: freeze thresholds at 1.1 times tuned-Linux isolated calibration P99 before comparisons; also report per-request max-ITL',
            capacity='Highest offered rate with >=99% offered requests completing inside both frozen SLOs; use the fixed calibration/search rule and identical contract',
            goodput_rps='Noncancelled successful requests from the N scheduled arrivals meeting both frozen SLOs / (N/rate); report actual send and dispatch-delay coverage. Drain those requests to classify outcomes, but do not divide by drain-inclusive wall time; a generator failing to sustain offered rate cannot establish capacity',
            output_tps='Token IDs actually received within the half-open arrival window / (N/rate); separately successful-request tokens and cancelled prefixes. Cohort/drain-inclusive throughput is a separate metric with its own denominator',
            background_training_tps='LoRA tokens contributing to completed optimizer updates / measurement seconds; report steps/s and correctness',
            training_step_ms='Host-observed time from a defined training step admission through validated optimizer-update completion, including queued device work; same batch/accumulation contract',
            primary_advantage='Serving goodput_ModelOS/best_supported_baseline or training_step_time_best_baseline/ModelOS >=1.3, with P50/P99, uncertainty and timing attribution (design section 0). No measured value is supplied here.',
            c1_effect='Paired same-Core/backend goodput and background training progress at equal inference work/SLO; design section 2 proposes >=10% more completed background LoRA tokens/s versus the strongest tuned-Linux same-backend control, with comparable goodput and total costs reported. Report OS-only effect separately from the best-system 1.3x objective; negative/no gain is valid',
            machine_cost='Total host+gateway CPU seconds, peak/live physical bytes (shared GB10 pages counted once), GPU utilization, joules and thermal/power state',
            tokens_per_joule='Useful generated/training tokens actually completed/received within the energy window divided by total machine energy in that identical window; gateway energy separate and consistent. Cohort-after-drain tokens require a separate drain-inclusive energy interval',
            trace_interval_accounting='For [a,b), select every event with start<b and end>a, clip to [max(start,a),min(end,b)), then union per resource; report CPU/API and GPU intervals separately',
            uncertainty='All five paired repetitions and paired effect distribution/95% bootstrap CI, seed 0, 10000 resamples; no single-run speedup',
            timing_boundary='Steady state excludes model load/boot/tokenization; report load, recovery and kexec separately, never mix boundaries'))
else:
    common.update(claims=['C3'], reason='Deferred protocol only; fault-injection hooks are not a current performance prerequisite', priority='deferred by operator quote 41; not a current performance/CPU acceptance gate', cases=[
        'KV offset below/above request arena and malformed extent rejected',
        'request A cannot read or overwrite live request B KV/output',
        'cancel/free/reuse with stale generation/descriptor and delayed completion',
        'late DMA after cancellation is drained or quarantined before arena reassignment',
        'wrong device epoch after reset/recovery cannot publish old output',
        'failed prefill/admission and repeated cancel races preserve other requests and accounting'],
        pass_criterion='Every injected access is rejected or confined; independent victim golden outputs and canaries unchanged; no state disclosure; all ownership/quarantine accounted after drain',
        evidence_required=['compiler/verifier decisions', 'raw injection descriptors and seeds',
                           'victim before/after byte hashes and token outputs', 'DMA/completion/generation traces',
                           'allocation/ownership/quarantine counters'],
        overhead='100*(1-goodput_checks_on/goodput_checks_off), paired identical trusted workloads from performance matrix; also report TTFT/ITL and CPU/memory costs',
        limitation='Ordinary correct generation, Rust compilation, bounds-only checks and arena balance do not demonstrate C3')
if suite == 'performance':
    # Quote 46 extends the earlier decode matrix; these are protocol cells only.
    common['required_scene_extension'] = dict(
        status='not_run', source='docs/design.md section 0, quote 46; concrete shapes below are test-lane proposals',
        inherited_axes='Same seven systems, two arrival timing profiles, two backgrounds, four offered-load fractions, five independent repetitions; same calibration/SLO/metric rules',
        original_model_rows=common['matrix']['platform_model_rows'],
        shapes=[dict(scene='prefill-heavy', input_tokens=64, output_tokens=1),
                dict(scene='many small concurrent requests', input_tokens=16, output_tokens=8,
                     concurrency='Open-loop offered load; freeze eight admission slots for paired controls, report queue/rejection/backlog'),
                dict(scene='mixed prefill/decode', sequence='Alternate 64-input/1-output and 16-input/64-output requests 1:1 in scheduled arrival order')],
        offload_row=dict(platform='one RTX 5090, 32 GiB VRAM', model='70B-class checkpoint identity/precision unresolved; must exceed usable VRAM',
            input_tokens=64, output_tokens=1,
            placement='Freeze exact offloaded layer/expert/KV bytes and host/GPU compute split; count staging and resident physical copies',
            linux_tuning='Best supported pinned staging, asynchronous copies, prefetch and optional CPU compute; retain tuning candidates and selected configuration',
            blocker='Model/tokenizer/checkpoint, host capacity and qualified matched backend/placement manifests are not yet frozen'),
        scene_model_rows=13, primary_logical_cells=7280, launch_logical_cells=12480,
        count='(4 model rows * 3 additional shapes + 1 offload row) * 7 systems * 2 arrivals * 2 backgrounds * 4 loads * 5 repetitions; launch uses 3 systems * 4 mechanisms instead of 7 systems',
        scope='The earlier 2240 primary/3840 launch cells remain the decode subset, not complete quote-46 coverage. Extension cells are not executed; do not add overlapping cells as distinct runs.',
        prompt_manifest='Freeze exact token IDs for each shape and independent reference before execution; the earlier five prompt texts and BurstGPT timing alone do not define 64/16-token inputs. Missing input manifest is blocked/not_run, never fabricated.',
        attribution=['arithmetic/kernel work', 'weights/KV/staging/PCIe copies', 'launch/submission', 'scheduling/batching', 'TCP/protocol/request path with tokenization boundary', 'allocation/page faults'],
        os_win='Only a benefit that tuned Linux with the same kernels and engine cannot match counts as OS effect; transplantable kernel improvements are reported separately')
if suite == 'performance':
    common['matrix']['engine_contract']['source'] = 'Design section 0 and engine baseline; governing quotes 48/49'
    common['matrix']['engine_contract']['preference'] = 'Qualified Qwen DPS sm_120a is the selected reference; optimize pinned upstream/fork/patch candidates with exact-token gates, then compare identical engine binaries across Linux and ModelOS. Standard optimized Graph kernels remain the documented fallback for unsupported cells'
    common['operator_49_53_extension'] = dict(
        status='not_run', source='Governing quotes 49-53; shapes/row expansion are test-lane proposals',
        rows=[dict(platform=p, model=m, shape='512 input / 1 output', precision='Original frozen matrix precision') for p,m in common['matrix']['platform_model_rows']] + [
            dict(platform='RTX 5090', model='Qwen3.8 27B requested label; exact checkpoint unresolved', precision='NVFP4', shape='128/128'),
            dict(platform='RTX 5090', model='Qwen3-0.6B', precision='NVFP4 candidate', shape='128/128'),
            dict(platform='32 GB host RAM + 32 GB GPU', model='Qwen3.8-Flash-Next requested label; exact checkpoint unresolved', precision='Freeze supported low precision, including 2-3 bit if selected', shape='512/1', placement='Rare weights such as N-gram embeddings/cold vocabulary on disk; experts in RAM/VRAM, attention/KV placement declared and counted')],
        inherited_axes='Seven systems, two arrival timing profiles, two backgrounds, four offered rates, five paired repetitions; launch extension uses three same-engine systems and four mechanisms',
        primary_logical_cells=3920, launch_logical_cells=6720,
        count='7 rows * 7 systems * 2 arrivals * 2 backgrounds * 4 rates * 5 repetitions; launch replaces seven systems with 3 * 4',
        blockers='Freeze exact model/tokenizer/checkpoint, precision/quantizer/scales/reference, shaped token IDs, backend support and native context/resource bounds. CPU fixture max context 256 does not execute 512/1. Unsupported cells stay explicit not_run/unsupported',
        quantization_gate='Independent declared-precision reference plus frozen quality tolerance and task-quality report; do not demand quantized output equal FP32 by assumption. Same quantized weights/math/layout and numerically qualified binaries for paired OS controls',
        offload_gate='Prove resident experts plus all host/GPU buffers fit the separate 32 GB budgets; otherwise unsupported. Freeze disk/cache cold-warm state, NVMe throughput, moved/read bytes, staging/prefetch and allocations. No capacity/fit or speed is inferred from nominal bit width',
        scope='Additional protocol cells only, not executed; do not add overlapping cells as unique runs without identical manifest checks')
    common['metrics']['prefill_prompt_tps'] = 'Useful prompt tokens for completed requests / full matched admission-to-first-token seconds; also report event-window prompt processing throughput, TTFT and separately bracketed GPU prefill duration. Include copies/scheduling/TCP in whole-path comparisons'
    common['metrics']['single_output_ITL'] = 'For one generated token ITL has no sample: report null/not_applicable, never zero. Goodput/capacity require the frozen TTFT SLO and success; ITL applies only to multi-output profiles'
if suite == 'performance':
    common['matrix']['engine_contract']['production_kernel_reuse'] = dict(
        source='Corrected governing quote 54: operator asked about extracting the kernels SGLang actually executes; wider engine lists are coordinator-derived choices',
        preference='Extract the kernels SGLang actually executes and reuse them unmodified as far as possible, preserving license notices and attribution; qualify each actual ModelOS path before timing',
        provenance='Freeze upstream project/revision, source paths, license/attribution, exact port patch, compiler flags and cubin/layout hashes',
        eligibility='Independently qualify numerical outputs, shapes/resources, actual kernel-only replay and drain/free for each imported kernel; code copying or ordinary Linux success alone is not ModelOS acceptance',
        attribution='Use identical qualified compiled math/precision and resource contracts for paired Linux/ModelOS controls; report kernel/precision changes separately from OS effects',
        matrix='Backend selection/provenance requirement only; no extra model/load/mechanism axis and no executed cells')
date = dt.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d')
run = date+'-'+dt.datetime.now(dt.timezone.utc).strftime('%H%M%SZ')+'-'+suite
store = root/'docs/test-results'
folder = store/run
folder.mkdir(parents=True)
text = json.dumps(common, indent=2)+'\n'
(folder/'result.json').write_text(text)
(store/f'{date}-{suite}.json').write_text(text)
summary = f'# {suite}: NOT RUN\n\nProtocol only. No measured result or claim acceptance. See result.json and docs/test-plan.md.\n'
(folder/'summary.md').write_text(summary)
(store/f'{date}-{suite}.md').write_text(summary)
print(text)
raise SystemExit(2)
