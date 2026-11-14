#!/usr/bin/env python3
"""ModelOS omp lane: spot-check of four headline numbers.

Read-only. Recomputes, from committed JSON/Markdown receipts only, the
numbers the lane quotes, and prints PASS/FAIL per claim with the source path,
the recomputed value and the claimed value. A missing file or field is a FAIL
naming the path; nothing is guessed. Informational pointers are printed as
NOTE and never counted as a pass.

Usage: python3 tests/omp/verify.py     (exit 0 = every check passed)
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAILS = []
CHECKS = 0

L1 = 'docs/gpu-serve'
PREFILL = L1 + '/l1-throughput-prefill-stages.json'
PREFILL_DIR = 'docs/megakernel/optimization/parallel-prefill-v3'
SELECTED = 'tree64-bf16-pool'  # docs/gpu-serve/l1.md:1327, :1347
SGLANG = '20261101T194608Z-sglang'  # docs/perf/baselines.md:110
BASE_RATE = 511.2  # docs/design.md:942
# Receipts quoted as owning the decode counters, for the missing-field pointer.
DECODE_SIBLINGS = [L1 + '/l1-launch-graph-checked.json',
                   L1 + '/l1-graph-qwen-coverage.json']


def path(rel):
    return os.path.join(ROOT, rel.replace('/', os.sep))


def jload(rel):
    with open(path(rel), encoding='utf-8') as f:
        return json.load(f)


def load(rel):
    try:
        return jload(rel), None
    except FileNotFoundError:
        return None, 'file absent'
    except OSError as exc:
        return None, 'unreadable: %s' % exc
    except ValueError as exc:
        return None, 'unparseable JSON: %s' % exc


def med(vals):
    v = sorted(vals)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def fmt(x):
    if x is None:
        return 'null'
    if isinstance(x, float):
        return '%.6f' % x
    if isinstance(x, bool):
        return str(x).lower()
    return str(x)


def ok_tol(got, want, tol):
    return isinstance(got, (int, float)) and abs(got - want) <= tol


def report(ok, name, source, got, claimed, detail=''):
    global CHECKS
    CHECKS += 1
    print('%s  %s' % ('PASS' if ok else 'FAIL', name))
    print('      source=%s recomputed=%s claimed=%s' % (source, fmt(got), claimed))
    if detail:
        print('      %s' % detail)
    if not ok:
        FAILS.append(name)


def missing(name, source, why):
    global CHECKS
    CHECKS += 1
    print('FAIL  %s' % name)
    print('      source=%s recomputed=MISSING claimed=%s' % (source, why))
    FAILS.append(name)


def note(msg):
    print('      NOTE %s' % msg)


def find(obj, names, where='$'):
    """First dict value under any key in `names`; returns (json path, value)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names and isinstance(v, (int, float)) and not isinstance(v, bool):
                return '%s.%s' % (where, k), v
        for k, v in obj.items():
            hit = find(v, names, '%s.%s' % (where, k))
            if hit:
                return hit
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hit = find(v, names, '%s[%d]' % (where, i))
            if hit:
                return hit
    return None


print('# omp spot-check: recomputed headline numbers')
print('root=%s' % ROOT)

# --- 1. L1 Qwen decode: matched tokens 320, steps 441 -------------------------
TOK_KEYS = {'matched_tokens', 'total_matched_tokens', 'tokens', 'matched',
            'correct_tokens', 'output_tokens', 'token_count'}
STEP_KEYS = {'steps', 'graph_launches', 'launches', 'step_count'}
QWEN = L1 + '/l1-qwen-result.json'
d, err = load(QWEN)
if d is None:
    missing('L1 Qwen matched tokens == 320', QWEN, err)
    missing('L1 Qwen steps == 441', QWEN, err)
else:
    hit = find(d, TOK_KEYS)
    if hit:
        where, val = hit
        report(val == 320, 'L1 Qwen matched tokens == 320', QWEN, val, '320',
               'field=%s' % where)
    else:
        missing('L1 Qwen matched tokens == 320', QWEN,
                'no token-count field (top-level keys: %s)'
                % ', '.join(sorted(d)))
    hit = find(d, STEP_KEYS)
    if hit:
        where, val = hit
        report(val == 441, 'L1 Qwen steps == 441', QWEN, val, '441',
               'field=%s' % where)
    else:
        missing('L1 Qwen steps == 441', QWEN,
                'no step-count field (booleans only: probe_pass=%s qwen_pass=%s '
                'resources_pass=%s kernel_ready=%s pass=%s)'
                % (fmt(d.get('probe_pass')), fmt(d.get('qwen_pass')),
                   fmt(d.get('resources_pass')), fmt(d.get('kernel_ready')),
                   fmt(d.get('pass'))))
    if not (find(d, TOK_KEYS) and find(d, STEP_KEYS)):
        # Where the counters actually are, so the FAIL is actionable without
        # guessing: scan the receipts that publish decode counters.
        for sib in DECODE_SIBLINGS:
            s, serr = load(sib)
            if s is None:
                continue
            hits = []
            for keys in (TOK_KEYS, STEP_KEYS):
                h = find(s, keys)
                if h:
                    hits.append('%s=%s' % (h[0], fmt(h[1])))
            for extra in ('issued_launches', 'completed_launches',
                          'short_matching_positions'):
                h = find(s, {extra})
                if h:
                    hits.append('%s=%s' % (h[0], fmt(h[1])))
            if hits:
                note('counters exist in %s (%s)%s'
                     % (sib, ', '.join(hits),
                        '' if serr is None else ' [load note: %s]' % serr))

# --- 2. parallel-prefill-v3: three rates, median, ratio over 511.2 ------------
RES = PREFILL_DIR + '/result.json'
pr, err = load(RES)
if pr is None:
    # The task allows the file the receipt names; fall back to a sibling
    # JSON in the same directory that carries repeat timings.
    d_ = path(PREFILL_DIR)
    cands = sorted(x for x in os.listdir(d_) if x.endswith('.json')) if os.path.isdir(d_) else []
    for c in cands:
        cand, cerr = load(PREFILL_DIR + '/' + c)
        if isinstance(cand, dict) and isinstance(cand.get('timings'), list):
            RES, pr, err = PREFILL_DIR + '/' + c, cand, None
            note('%s absent; recomputed from %s instead' % (PREFILL_DIR + '/result.json', RES))
            break
if pr is None:
    missing('parallel-prefill-v3 three measured rates', RES, err or 'no timings JSON found')
    missing('parallel-prefill-v3 median rate', RES, err or 'no timings JSON found')
    missing('parallel-prefill-v3 median / 511.2 == 1.449', RES, err or 'no timings JSON found')
else:
    tim = pr.get('timings')
    tim = tim if isinstance(tim, list) else []
    # Recomputed from the raw arithmetic, not from the recorded rate fields:
    # rate = output tokens / elapsed_seconds.
    calc = [{'repeat': t.get('repeat'),
             'tokens': len(t['output_ids']) if isinstance(t.get('output_ids'), list) else None,
             'elapsed': t.get('elapsed_seconds'),
             'recorded': t.get('tokens_per_second')} for t in tim]
    rates = [c['tokens'] / c['elapsed'] for c in calc
             if isinstance(c['tokens'], int) and isinstance(c['elapsed'], (int, float))
             and c['elapsed'] > 0]
    if len(rates) != 3:
        missing('parallel-prefill-v3 three measured rates', RES,
                'expected 3 usable timings entries, found %d' % len(rates))
    else:
        # docs/megakernel/optimization/README.md:139-141 quotes these three.
        docs = [740.621, 741.550, 740.884]
        agree = all(abs(r - q) < 5e-4 for r, q in zip(rates, docs))
        fields = all(isinstance(c['recorded'], (int, float))
                     and abs(c['recorded'] - r) < 1e-6
                     for c, r in zip(calc, rates))
        report(agree and fields, 'parallel-prefill-v3 three measured rates', RES,
               ['%.6f' % r for r in rates], ', '.join('%.3f' % q for q in docs),
               'repeat/%s: %s' % (' tokens/elapsed_s -> rate', '; '.join(
                   '%s: %d/%.9f=%.6f (recorded %s)'
                   % (fmt(c['repeat']), c['tokens'], c['elapsed'], r, fmt(c['recorded']))
                   for c, r in zip(calc, rates))))
        m = med(rates)
        claimed_med = pr.get('median_output_tokens_per_second')
        report(m is not None and isinstance(claimed_med, (int, float))
               and abs(m - claimed_med) < 1e-9 and abs(m - 740.884) < 5e-4,
               'parallel-prefill-v3 median rate', RES, m, fmt(claimed_med),
               'median of the three recomputed rates; file field '
               'median_output_tokens_per_second=%s' % fmt(claimed_med))
        ratio = m / BASE_RATE if m is not None else None
        field = pr.get('speedup_over_511_2')
        report(isinstance(ratio, float) and abs(ratio - 1.449) <= 5e-4
               and isinstance(field, (int, float)) and abs(ratio - field) < 1e-9,
               'parallel-prefill-v3 median / 511.2 ~ 1.449', RES, ratio, '1.449 (tol 5e-4)',
               '%s / %s = %.9f; file field speedup_over_511_2=%s'
               % (fmt(m), BASE_RATE, ratio if ratio is not None else float('nan'), fmt(field)))

# --- 3. L1 prefill stages: 64/1 means, selected condition smallest ------------
st, err = load(PREFILL)
conds = None
if st is None:
    missing('L1 64/1 prefill means', PREFILL, err)
else:
    conds = st.get('stages')
    if not isinstance(conds, dict) or not conds:
        missing('L1 64/1 prefill means', PREFILL, 'no stages object')
        conds = None
recomputed = {}
if conds:
    print('\n## 64/1 prefill means (stages receipt vs per-repeat checked rows)')
    for cond in sorted(conds):
        cell = (conds[cond] or {}).get('64/1') or {}
        ck = L1 + '/l1-throughput-tcp-%s-checked.json' % cond
        d, err = load(ck)
        rows = [r for r in (d or {}).get('rows', []) if r.get('shape') == [64, 1]] \
            if d is not None else []
        gpu = [r['request_mean_ms']['gpu_prefill'] for r in rows
               if isinstance(r.get('request_mean_ms'), dict)
               and isinstance(r['request_mean_ms'].get('gpu_prefill'), (int, float))
               and r['request_mean_ms']['gpu_prefill'] > 0]
        want_gpu = cell.get('gpu_prefill_ms')
        want_cpu = cell.get('cpu_prefill_ms')
        if not rows:
            missing('64/1 prefill means: %s' % cond, PREFILL,
                    'stages cell present but recount source %s is %s' % (ck, err))
            continue
        if want_gpu is None:
            report(len(gpu) == 0, '64/1 prefill means: %s' % cond, PREFILL,
                   {'repeats': len(rows), 'cpu_prefill_ms': want_cpu,
                    'gpu_prefill_ms': None},
                   'cpu=%s gpu=null (unmeasured)' % fmt(want_cpu),
                   'receipt rows=%d expose no positive gpu_prefill field, matching '
                   'the null in %s' % (len(rows), PREFILL))
            continue
        if not gpu:
            missing('64/1 prefill means: %s' % cond, PREFILL,
                    'stages claims gpu_prefill_ms=%s but %s rows carry no '
                    'request_mean_ms.gpu_prefill' % (fmt(want_gpu), ck))
            continue
        mean = sum(gpu) / len(gpu)
        recomputed[cond] = mean
        report(ok_tol(mean, want_gpu, 1e-3), '64/1 prefill means: %s' % cond, PREFILL,
               mean, fmt(want_gpu),
               'mean(gpu_prefill over %d repeats) from %s; stages cpu_prefill_ms=%s'
               % (len(gpu), ck, fmt(want_cpu)))
    print('\n## selected condition is the smallest')
    if SELECTED not in (conds or {}):
        missing('64/1 selected %s is smallest' % SELECTED, PREFILL,
                'condition absent (present: %s)' % ', '.join(sorted(conds or {})))
    elif len(recomputed) < 2:
        missing('64/1 selected %s is smallest' % SELECTED, PREFILL,
                'only %d conditions have a recomputable GPU prefill mean'
                % len(recomputed))
    else:
        got = recomputed[SELECTED]
        low = min(recomputed.values())
        ranked = ', '.join('%s=%s' % (c, fmt(recomputed[c]))
                           for c in sorted(recomputed, key=recomputed.get))
        report(abs(got - low) < 1e-12, '64/1 selected %s is smallest' % SELECTED,
               PREFILL, got, 'smallest of %d' % len(recomputed), ranked)
        allcpu = {c: (conds[c].get('64/1') or {}).get('cpu_prefill_ms') for c in conds}
        allcpu = {c: v for c, v in allcpu.items() if isinstance(v, (int, float))}
        if allcpu:
            cmin = min(allcpu, key=allcpu.get)
            report(cmin == SELECTED, '64/1 selected %s has smallest CPU prefill' % SELECTED,
                   PREFILL, allcpu.get(SELECTED), 'smallest of %d' % len(allcpu),
                   ', '.join('%s=%s' % (c, fmt(allcpu[c]))
                             for c in sorted(allcpu, key=allcpu.get)))

# --- 4. perf matrix: SGLang B1 output token/s 757.31 --------------------------
MATRIX = 'results/perf/results/matrix.md'
MJ = 'results/perf/results/%s/metrics.json' % SGLANG
try:
    txt = open(path(MATRIX), encoding='utf-8').read()
except OSError as exc:
    txt = None
    missing('SGLang 128/128 B1 output token/s 757.31', MATRIX, 'unreadable: %s' % exc)
if txt is not None:
    sec, cell = None, None
    for line in txt.split('\n'):
        m = re.match(r'^## (\S+) / ', line)
        if m:
            sec = m.group(1)
        elif sec == SGLANG and line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if len(cells) > 2 and cells[0] == '128/128' and cells[1] == 'B1':
                cell = cells[2]
                break
    if cell is None:
        missing('SGLang 128/128 B1 output token/s 757.31', MATRIX,
                'no 128/128 B1 row in section %s' % SGLANG)
    else:
        md = float(cell.replace(',', ''))
        sg, err = load(MJ)
        if sg is None:
            missing('SGLang 128/128 B1 output token/s 757.31', MJ, err)
        else:
            rows = [e for e in sg if isinstance(e, dict)
                    and e.get('prompt_tokens') == 128
                    and e.get('requested_output_tokens') == 128
                    and e.get('batch') == 1]
            vals = [e['tokens_per_second'] for e in rows
                    if isinstance(e.get('tokens_per_second'), (int, float))]
            if not vals:
                missing('SGLang 128/128 B1 output token/s 757.31', MJ,
                        'no tokens_per_second for the 128/128 B1 cell')
            else:
                mval = med(vals)
                report(md == round(mval, 3) and round(mval, 2) == 757.31,
                       'SGLang 128/128 B1 output token/s 757.31', MATRIX, mval, '757.31',
                       'median of %d repeats (%s) from %s; matrix.md cell=%s '
                       '(757.31 is that median rounded to 2 dp)'
                       % (len(vals), ', '.join('%.3f' % v for v in vals), MJ, cell))

print('\n## summary')
print('checks=%d failures=%d' % (CHECKS, len(FAILS)))
for f in FAILS:
    print('FAILED %s' % f)
sys.exit(1 if FAILS else 0)
