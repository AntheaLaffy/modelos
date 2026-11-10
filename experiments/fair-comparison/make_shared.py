"""make_shared.py OUT_DIR: scenes for Flash 128/128 beside a resident Qwen3-0.6B.

idle: three Flash requests 10 s apart, Qwen resident and idle.
light: the same three Flash requests, each with two Qwen 128/128 requests
arriving 0.5 s after it (a light load beside Flash).
"""
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
flash = json.loads(open('/workspaces/core/flash-step-128-128.jsonl').readline())
qwen = json.loads(open('/workspaces/uefi/parked-cost-input-r2.jsonl').readline())
qwen.update(output_tokens=128, shape='%d/128' % qwen['input_tokens'], references={})
def write(name, rows):
    with open(out / name, 'w') as f:
        for r in sorted(rows, key=lambda r: r['arrival_ns']):
            f.write(json.dumps(r) + '\n')
idle, light = [], []
for n in range(3):
    t = n * 10_000_000_000
    r = dict(flash, case_id='flash-%d' % n, arrival_ns=t)
    idle.append(r); light.append(r)
    for k in range(2):
        light.append(dict(qwen, case_id='qwen-%d-%d' % (n, k), arrival_ns=t + 500_000_000))
write('flash-qwen-idle-3.jsonl', idle)
write('flash-qwen-light-3.jsonl', light)
base = json.load(open('/workspaces/core/native-flash-scene.json'))
base['scene'].pop('unload_models', None)
for name in ('idle', 'light'):
    c = json.loads(json.dumps(base))
    c['corpus'] = str(out / ('flash-qwen-%s-3.jsonl' % name))
    c['artifacts'] = [a for a in c['artifacts'] if 'flash-step' not in a['path']] + [{'path': c['corpus']}]
    json.dump(c, open(out / ('flash-qwen-%s-scene.json' % name), 'w'), indent=1)
print('ok', len(idle), len(light))
