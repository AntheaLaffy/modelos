#!/usr/bin/env python3
"""Prepare RQ3's paired large-model scenes; never build or launch a guest."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'eval/bench'
ASSETS = Path('/workspaces/modelos/assets/rq3/sample20-r1')
SCENES = BENCH / 'experiments/rq3'
Q27 = 'Qwen3.8-27B-NVFP4'
FLASH = 'Qwen3.8-Flash-Next'
SMALL = 'Qwen3-0.6B'
LIMITS = ('Every run is capped by the coordinator at 1200 s including boot and teardown; '
          'per-request/readiness limits are not an end-to-end watchdog. Incomplete or refused '
          'requests stay in the receipt. Five conditional AgentX requests are independent, '
          'not full sessions or an estimate of the complete output distribution. '
          'No access-counter policy or 2 MiB page toggle exists, so neither has an off/on bar. '
          'The 27B fixed GDN prefix prevents a KvTail; Flash also uses a fixed bank layout '
          '(kv_stride=1, default state_layout_for_tokens), so no meaningful demand-faults pair '
          'exists for either current Image. See README.md for source evidence.')


def read(path):
    return json.loads(path.read_text())


def rows(name):
    return [json.loads(x) for x in (BENCH/'corpora'/name).read_text().splitlines()]


def corpus(name, requests, provenance):
    ASSETS.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'))+'\n'
                      for r in requests)
    meta = dict(corpus=name, requests=len(requests), builder='eval/traces/rq3_sample20.py',
                seed=473, **provenance)
    for suffix, text in [('.jsonl', payload),
                         ('.manifest.json', json.dumps(meta, indent=1)+'\n')]:
        target = ASSETS/(name+suffix)
        if target.exists():
            if target.read_text() != text:
                raise ValueError('Immutable existing corpus differs: '+str(target))
        else:
            with target.open('x') as f:
                f.write(text)
        link = BENCH/'corpora'/(name+suffix)
        if not link.is_symlink():
            if link.exists():
                raise ValueError('Existing non-link: '+str(link))
            link.symlink_to(target)
    return 'bench/corpora/'+name+'.jsonl'


def main():
    from tokenizers import Tokenizer
    SCENES.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for model in ('27b', 'flash'):
        base = read(BENCH/'experiments/single-model-floor'/
                    ('agentx-'+model+'-modelos-sample20.json'))
        base['build_options'] = []
        base['request_timeout_ms'] = 160000
        base['boundary'] += (' RQ3 copy-engine ablation uses the same five prompts and outputs '
            'on each side. Only the builder disable-copy-engines switch changes. Flash measures '
            'expert fills beside compute; the 27B companion exercises its existing data/KV moves, '
            'not MoE expert fills. The 160 s request cap is identical on both sides. '+LIMITS)
        for side in ('on', 'off'):
            d = copy.deepcopy(base)
            d['build_options'] = [] if side == 'on' else ['--disable-copy-engines']
            scenes['rq3-copy-'+model+'-'+side+'-sample20'] = d

    original_chat = [r for r in rows('rq3-xsched-chat-agent.jsonl')
                     if r['model_id'] == 'rq3-chat-06b']
    assert len(original_chat) == 5
    for agent in ('27b', 'flash'):
        # Native Images currently share a codec. Use supported existing input sets,
        # rather than silently bypassing their literal tokenizer compatibility check.
        chat_model = FLASH if agent == '27b' else SMALL
        input_set = ('kernels/capture/image/inputs-27b-and-flash.json' if agent == '27b'
                     else 'kernels/capture/image/inputs-qwen3-0.6b-and-flash.json')
        codec = ('/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json' if agent == '27b'
                 else '/local-nvme/models/qwen3-0.6b/hf/tokenizer.json')
        tokenizer = Tokenizer.from_file(codec)
        chat_id, agent_id = 'rq3-chat', 'rq3-agent'
        mixed = []
        for row in original_chat:
            r = copy.deepcopy(row)
            count = len(tokenizer.encode(r['text']).ids)
            r.update(model_id=chat_id, input_tokens=count,
                     shape=str(count)+'/'+str(r['output_tokens']), client='rq3-chat-'+r['case_id'],
                     after=[], tool_s=0, prefix_group='')
            r['rq3_original_input_tokens'] = row['input_tokens']
            mixed.append(r)
        for row in rows('agentx-eval-'+agent+'-sample20.jsonl'):
            r = copy.deepcopy(row)
            r.update(model_id=agent_id, client='rq3-agent')
            mixed.append(r)
        mixed.sort(key=lambda r: (r.get('arrival_ns', 0), r['model_id']))
        name = 'rq3-chat-agent-'+agent+'-sample20'
        path = corpus(name, mixed, dict(
            chat_source='rq3-xsched-chat-agent.jsonl, five ShareGPT chat requests',
            agent_source='agentx-eval-'+agent+'-sample20.jsonl',
            chat_model=chat_model, agent_model=Q27 if agent == '27b' else FLASH,
            native_boot_codec=codec,
            boundary='Chat text, outputs and arrivals unchanged; only logical IDs and native-boot '
                     'codec input counts change. AgentX prompts/output lengths unchanged, independent '
                     'per-client closed sequence. Not full sessions; not the 0.6B XSched numerical twin.'))
        scene = dict(engine='modelos', inputs=input_set, profile='offload', build_options=[],
            ready_timeout_s=300, request_timeout_ms=160000, corpus=path,
            data_disks=[dict(path='{data:strata_pack}')],
            scene=dict(model=Q27 if agent == '27b' else SMALL, closed_clients=True,
                think_s=0, replay_time_scale=1.0,
                model_names={chat_id:chat_model, agent_id:Q27 if agent == '27b' else FLASH},
                source_copies={chat_id:3, agent_id:1} if agent == '27b' else {agent_id:3},
                instance_classes={chat_id:'latency', agent_id:'batch'},
                slo=dict(scale=1.0, source='Existing chat TTFT 2 s / TPOT 100 ms and large-agent TTFT 6 s / TPOT 175 ms',
                         models={chat_id:dict(ttft_ms=2000,tpot_ms=100),
                                 agent_id:dict(ttft_ms=6000,tpot_ms=175)})),
            artifacts=[dict(path='{data:strata_pack}',immutable=True),
                       dict(path=path,immutable=True),
                       dict(path=path.replace('.jsonl','.manifest.json'),immutable=True)],
            measurement_policy='Per-model completion, TTFT/TPOT, empirical chat P99 TTFT and agent requests/hour. Five independent AgentX requests are not session jobs/hour. Five chat rows cannot establish a stable population P99. Text differences report-only.',
            boundary=('RQ3 single-switch priority/preemption ablation. One latency chat beside one batch agent. '
                'Each default/off side uses identical requests, models, Instance classes and placement policy. '
                'Classes are selected at source-copy creation; GET class/channel replies are retained. '
                'No after-the-fact class change is treated as channel migration. '
                + ('The 27B native codec is incompatible with the 0.6B native codec, so this uses the existing '
                   '27B+Flash set with Flash serving chat. A traffic-free boot 27B Instance is a bootstrap '
                   'and may park under pressure; both traffic Instances are new source copies. '
                   if agent == '27b' else 'The existing 0.6B boot Instance serves chat; Flash is a new batch source copy with experts offloaded. ')
                + 'This is not a numerical replica of the original XSched 0.6B/27B deployment. '
                'Native boot codec lengths and actual served Image identities must be read with the receipts; '
                'do not infer cross-engine text equivalence. Failure to get overlapping runnable work or '
                'resident models makes hardware scheduling effects inconclusive. '+LIMITS),
            oracle_provenance=dict(engine='modelos', diagnostic=True,
                boundary='Real ShareGPT chat texts beside conditional independent AgentX long-context sample; no full-session throughput or GPU mechanism engagement established by preparation.'))
        for variant, options in [('on', []), ('no-priority', ['--disable-runlist-priority']),
                                 ('no-preemption', ['--disable-compute-preemption'])]:
            d = copy.deepcopy(scene);d['build_options'] = options
            scenes['rq3-chat-'+agent+'-'+variant+'-sample20'] = d

    base = read(BENCH/'experiments/rq1/rq1-large-count-2-modelos-sample20.json')
    base['build_options'] = []
    base['boundary'] += (' RQ3 budget ablation: exactly the existing count-2 five-request corpus, '
        'inputs, clients, SLOs and timeouts on both sides. Off adds only the existing fixed operator '
        'share table: 33755758592/2 = 16877879296 bytes per logical Instance, matching the small-model '
        'fixed-twin protocol. Shares express placement intent for subsequent activation/growth, '
        'not retroactive migration or a Linux hard partition. A share below the 27B footprint may '
        'be infeasible; record actual refusal/incomplete placement instead of a system win. '+LIMITS)
    for side in ('on','off'):
        d = copy.deepcopy(base)
        if side == 'off':
            d['scene']['vram_shares'] = {key:16877879296 for key in d['scene']['model_names']}
        scenes['rq3-budget-large-'+side+'-sample20'] = d
    for name, scene in scenes.items():
        (SCENES/(name+'.json')).write_text(json.dumps(scene,indent=1)+'\n')
    manifest = BENCH/'manifest.toml';text = manifest.read_text()
    for name in scenes:
        marker = '[experiment.'+name+']'
        if marker in text:
            continue
        text += ('\n'+marker+'\nclaim = "RQ3: one mechanism off/on on the large models"\n'
                 'kind = "perf"\ncase = "'+name+'"\n'
                 'runtime = "up to 20 min including boot; coordinator must enforce the whole-run cap"\n'
                 'tolerance = "report raw completion and per-model timing; no new numerical gate"\n'
                 'backs = "docs/osdi/experiments.md RQ3; operator quotes 470 and 473"\n'
                 'note = "Matched ModelOS component ablation; see scene boundary and rq3/README.md. '
                 'The scene build_options select existing official builder switches; actual cargo_features '
                 'must be read from the runtime build receipt, not inferred from this label."\n')
    manifest.write_text(text)
    print('\n'.join(scenes))


if __name__ == '__main__':
    main()
