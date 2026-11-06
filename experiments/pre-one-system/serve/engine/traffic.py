"""Poisson arrivals using the existing serving client and SLO metric contract."""
import argparse
import asyncio
import importlib.util
import json
import random
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import aiohttp

repo = Path('/workspaces/repository')
sys.path.insert(0, str(repo / 'serve/perf'))
spec = importlib.util.spec_from_file_location('perf_client', repo / 'serve/perf/bench.py')
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
from metrics import contract_metrics, percentile

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--rates', default='')
p.add_argument('--closed', action='store_true')
p.add_argument('--batches', default='32,64')
p.add_argument('--server-pid', type=int)
p.add_argument('--window', type=float, default=20)
p.add_argument('--warmup', type=float, default=5)
p.add_argument('--prompts', type=Path, default=Path('/workspaces/engine/data/ShareGPT-128.json'))
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
if not a.prompts.exists():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(client.MODEL)
    tok.truncation_side='right'
    source=json.loads(Path('/workspaces/engine/data/ShareGPT.json').read_text())
    prepared=[];seen=set()
    for item in source:
        conv=item.get('conversations')or[]
        if not conv:continue
        ids=tok.encode(conv[0].get('value',''),add_special_tokens=False,
                       truncation=True,max_length=128)
        if len(ids)!=128 or tuple(ids)in seen:continue
        seen.add(tuple(ids));prepared.append(ids)
        if len(prepared)==8192:break
    assert len(prepared)==8192
    a.prompts.write_text(json.dumps(prepared)+'\n')
pool = json.loads(a.prompts.read_text())
assert all(len(x) == 128 for x in pool)


class ModelSession:
    """Adapt perf's served-model alias without changing its token/HTTP observer."""
    def __init__(self, session):
        self.session = session

    def post(self, url, **kwargs):
        if 'data' in kwargs:
            kwargs['data'] = kwargs['data'].replace('"model": "perf"',
                '"model": '+json.dumps(client.MODEL), 1)
        return self.session.post(url, **kwargs)


async def closed(session):
    from sglang.benchmark import one_batch_server as native
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(client.MODEL)
    rows = []
    for batch in map(int, a.batches.split(',')):
        for repeat in range(4):
            rng = random.Random(20261103+repeat)
            inputs = rng.sample(pool, batch)
            native.get_dataset = lambda *args, **kwargs: [SimpleNamespace(prompt=x)for x in inputs]
            before = client.cpu_tree(a.server_pid) if a.server_pid else None
            cpu = time.process_time()
            result_file = a.out/f'native-b{batch}-rep{repeat}.jsonl'
            native.run_one_case(url='http://127.0.0.1:8000',batch_size=batch,input_len=128,
                output_len=128,temperature=0,ignore_eos=True,return_logprob=False,
                stream_interval=1,input_len_step_percentage=0,run_name='matched-ids',
                result_filename=str(result_file),tokenizer=tok,dataset_name='random')
            value=json.loads(result_file.read_text().splitlines()[-1])
            row={'protocol':'native-batch','batch':batch,'repeat':repeat,'metrics':value,
                 'http_output_throughput':value['overall_throughput']/2,
                 'upstream_decode_only_throughput':value['output_throughput'],
                 'client_cpu_seconds':time.process_time()-cpu,
                 'server_cpu_seconds':client.cpu_tree(a.server_pid)-before if before is not None else None}
            rows.append(row)
            async with session.post('http://127.0.0.1:8000/flush_cache') as response:
                assert response.status==200
            due=time.monotonic()+.1
            before = client.cpu_tree(a.server_pid) if a.server_pid else None
            cpu=time.process_time()
            results=await asyncio.gather(*(client.request(ModelSession(session),ids,128,'sglang',due)for ids in inputs))
            elapsed=max(r['done']for r in results)-min(r['sent']for r in results)
            assert all(not r['error'] and r['output_tokens']==128 for r in results),results[0]
            row={'protocol':'individual-oai-token-ids','batch':batch,'repeat':repeat,
                 'output_throughput':batch*128/elapsed,'client_cpu_seconds':time.process_time()-cpu,
                 'server_cpu_seconds':client.cpu_tree(a.server_pid)-before if before is not None else None}
            row.update(contract_metrics(results,elapsed,128))
            rows.append(row)
            (a.out/f'oai-b{batch}-rep{repeat}.json').write_text(json.dumps(results)+'\n')
            (a.out/'closed-summary.json').write_text(json.dumps(rows,indent=2)+'\n')
            print('ENGINE_CLOSED',json.dumps(row),flush=True)


async def main():
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),
                                    connector=aiohttp.TCPConnector(limit=0)) as session:
        if a.closed:
            await closed(session)
        for rate in map(float, filter(None, a.rates.split(','))):
            for repeat in range(3):
                async with session.post('http://127.0.0.1:8000/flush_cache') as response:
                    assert response.status == 200, await response.text()
                rng = random.Random(20261103 + repeat)
                order = list(range(len(pool)))
                rng.shuffle(order)
                offsets, t = [0.0], 0.0
                while True:
                    t += rng.expovariate(rate)
                    if t >= a.warmup + a.window:
                        break
                    offsets.append(t)
                assert len(order) >= len(offsets), 'need unique prompts within a cell'
                start = time.monotonic() + .25
                results = await asyncio.gather(*(
                    client.request(ModelSession(session), pool[order[i]], 128, 'sglang', start + offset)
                    for i, offset in enumerate(offsets)))
                begin, end = start + a.warmup, start + a.warmup + a.window
                cohort = [r for r in results if begin <= r['due'] < end]
                # Reuse the contract's request eligibility and N/window rates.
                row = contract_metrics(cohort, max(r['done'] for r in cohort)-begin,
                                       128, len(cohort)/a.window)
                row.update(nominal_requests_per_second=rate, repeat=repeat,
                           workload='unique ShareGPT first128 token IDs / 128 output',
                           arrivals='seeded Poisson, first warmup request at zero',
                           seed=20261103+repeat, warmup_seconds=a.warmup,
                           requests=len(cohort), errors=sum(bool(r['error'])for r in cohort),
                           realized_requests_per_second=len(cohort)/a.window,
                           arrival_window_begin=begin, arrival_window_end=end,
                           arrival_window_seconds=a.window,
                           goodput_boundary='fixed half-open Poisson cohort window, warmup excluded, responses drained; not a sustained-capacity proof',
                           response_drain_seconds=max(0,max(r['done']for r in cohort)-end),
                           exact_itl_requests=sum(r['exact_single_token_events']for r in cohort),
                           itl_p99_seconds=percentile([v for r in cohort for v in r['itl_seconds']],.99),
                           max_itl_seconds=max((v for r in cohort for v in r['itl_seconds']),default=None))
                raw=a.out/f'requests-r{rate:g}-rep{repeat}.json'
                raw.write_text(json.dumps({'warmup_seconds':a.warmup,
                    'measurement_begin':begin,'measurement_end':end,'requests':results})+'\n')
                rows.append(row)
                (a.out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
                print('ENGINE_ARRIVAL',json.dumps(row),flush=True)


asyncio.run(main())
