"""summarize.py strata JOB | modelos JOB: one line per timed sample.

Strata: each verify window emits its accepted drafts plus one token, so after
the first token windows = (generated - 1) - drafts_accepted; per-window time
is the engine's decode_ms over those windows.
ModelOS: the guest prints one ROLE_FLASH_SPECULATION/ROLE_FLASH_DECODE pair
per request; per-window time is the decode Step time over its windows.
"""
import json, re, sys
J = '/workspaces/modelos/jobs/'
kind, job = sys.argv[1], sys.argv[2]
rows = []
if kind == 'strata':
    for r in json.load(open(J + job + '/strata-baseline/http-matrix.json')):
        req = r['requests'][0]
        n = req['native']
        windows = (n['generated'] - 1) - n['drafts_accepted']
        rows.append(dict(sample=r['repeat'], tok_s=round(r['output_tok_s'], 1), first_token_ms=round(req['ttft_s'] * 1e3, 1),
                         prompt_tokens=n['prompt_tokens'], prompt_ms=n['prompt_ms'], decode_ms=n['decode_ms'],
                         windows=windows, tokens_per_window=round((n['generated'] - 1) / windows, 2),
                         window_ms=round(n['decode_ms'] / windows, 2),
                         drafts=f"{n['drafts_accepted']}/{n['drafts_offered']}", cpu_entries=n['lookups']-n['hits'],
                         pcie_entries=n.get('offloaded'), gpu_entries=n['hits']))
else:
    log = open(J + job + '/guest/eval-boot.log', errors='replace').read()
    spec = re.findall(r'ROLE_FLASH_SPECULATION windows=(\d+) emitted=(\d+) draft_rounds=(\d+)', log)
    dec = [dict(kv.split('=') for kv in m.split() if '=' in kv) for m in re.findall(r'ROLE_FLASH_DECODE (.*)', log)]
    reqs = [json.loads(l) for l in open(J + job + '/requests-observed.jsonl')]
    for i, r in enumerate(reqs):
        w, e, d = (int(x) for x in spec[i]) if i < len(spec) else (0, 0, 0)
        step = int(dec[i]['step_ns']) / 1e6 if i < len(dec) else None
        rows.append(dict(sample=i, tok_s=round(r['output_tokens'] / ((r['done_offset_ns'] - r['due_offset_ns']) / 1e9), 1),
                         first_token_ms=round(r['ttft_ms'], 1), output_tokens=r['output_tokens'], windows=w,
                         tokens_per_window=round(e / w, 2) if w else None, window_ms=round(step / w, 2) if w and step else None,
                         draft_rounds=d, cpu_expert_ms=round(int(dec[i]['cpu_expert_ns']) / 1e6, 1) if i < len(dec) else None,
                         cpu_entries=int(dec[i]['cpu_rows']) if i < len(dec) else None, cpu_experts=int(dec[i]['cpu_experts']) if i < len(dec) else None,
                         routed_entries=int(dec[i]['routed']) if i < len(dec) else None, policy_ms=round(int(dec[i]['policy_ns']) / 1e6, 1) if i < len(dec) else None,
                         device_ms=round(int(dec[i]['device_ns']) / 1e6, 1) if i < len(dec) else None))
for r in rows:
    print(json.dumps(r))
