#!/usr/bin/env python3
"""Emit preregistered, explicitly unrun research protocols. Never benchmark."""
import datetime as dt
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
    reason='Protocol only; qualified same-backend service, controlled hardware and fault-injection hooks are prerequisites',
    design_source='docs/design.md sections 3 and 5; protocol choices below are test-lane proposals, not edits to the design')
if suite == 'performance':
    common.update(claims=['C1', 'C2 comparison controls', 'C3 overhead control'], matrix=dict(
        platform_model_rows=[['RTX 5090', 'Qwen3-0.6B'], ['RTX 5090', 'Llama-3.2-1B'],
                             ['RTX 5090', 'Qwen3-8B'], ['GB10', 'Qwen3-30B-A3B']],
        systems=['Linux same Core/backend', 'tuned Linux same Core/backend', 'ModelOS same Core/backend'],
        arrivals=['fixed five reference prompt texts, 64 new tokens, evenly spaced',
                  'first 10000 BurstGPT test-split arrivals, original relative timing rescaled to offered rate'],
        background=['none', 'one continuous LoRA job on the same model'],
        offered_rate_fraction_of_tuned_linux_isolated_capacity=[0.25, 0.5, 0.75, 0.9],
        independent_repetitions=5, logical_cells=960,
        warmup='1000 arrivals excluded', measurement='10000 offered arrivals; drain and include failures/rejections',
        order='fixed RNG seed 0; shuffled system order within each platform/model/load/repetition block',
        linux_tuning=['isolcpus', 'nohz_full', 'SCHED_FIFO for serving workers', 'cgroups for background work'],
        calibration='Tuned Linux, no background, one request in flight: 1000 warmup then 10000 arrivals to freeze SLOs. Capacity search doubles from 1 request/s until failure, then 20 bisections; each point has 10000 arrivals.',
        frozen_inputs_required=['hardware/firmware/power state', 'model/tokenizer/adapter/checkpoint hashes',
            'same backend/cubin/compiler/math precision and Core commit', 'context/admission/capacity contract',
            'BurstGPT dataset revision/split/file SHA256', 'LoRA rank/optimizer/data/seed/step/token contract',
            'exact CPU affinity/IRQ/RT priorities/cgroup memory+CPU settings'],
        unresolved='No run until these inputs and a capable same-backend implementation exist. Do not fill with invented hashes.',
        additional_design_references='vLLM V1/SGLang/TRT-LLM and Linux+MPK are separate service references; never substitute them for the paired same-backend control'),
        metrics=dict(
            clock='External gateway monotonic_ns; identical gateway/transport in each paired system',
            ttft_ms='(first received token - tokenized request submission)/1e6; includes queue, prefill and transport',
            itl_ms='(token[i] receipt - token[i-1] receipt)/1e6, i>=1; report pooled gaps and per-request maximum separately',
            e2e_ms='(last requested token receipt - submission)/1e6; report completion/DONE latency separately',
            quantiles='P50/P95/P99 by nearest rank ceil(p*N); report N and every rejected/failed/cancelled request',
            slo='Per platform/model/arrival row, freeze TTFT and per-request maximum-ITL thresholds at 1.1 times the tuned-Linux isolated calibration P99 before comparisons',
            capacity='Highest offered rate with >=99% offered requests completing inside both frozen SLOs; use the fixed calibration/search rule and identical contract',
            goodput_rps='Number of noncancelled successful requests meeting both frozen SLOs / measurement arrival-window seconds',
            output_tps='All delivered token IDs / arrival-window seconds; separately report successful-completion tokens and cancelled prefixes',
            background_training_tps='LoRA tokens contributing to completed optimizer updates / measurement seconds; report steps/s and correctness',
            c1_effect='background tokens/s ratio ModelOS/tuned-Linux at equal offered serving work, same SLO and comparable goodput; negative/no gain is a valid result',
            machine_cost='Total host+gateway CPU seconds, peak/live physical bytes (shared GB10 pages counted once), GPU utilization, joules and thermal/power state',
            uncertainty='All five paired repetitions and paired effect distribution/95% bootstrap CI, seed 0, 10000 resamples; no single-run speedup',
            timing_boundary='Steady state excludes model load/boot/tokenization; report load, recovery and kexec separately, never mix boundaries'))
else:
    common.update(claims=['C3'], cases=[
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
