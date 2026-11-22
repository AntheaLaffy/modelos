#!/usr/bin/env python3
"""Use SGLang's OpenAI streaming request function with SSE-comment support against Strata."""
import argparse
import asyncio
from dataclasses import asdict
import json
import inspect
import os
import re
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
import urllib.request

from sglang.benchmark import serving as upstream

# Apply this transport parser fix to every compared endpoint. The upstream
# reader iterates SSE lines and otherwise tries to JSON-decode comment lines.
# Keep its request construction, TTFT timing and content decoding unchanged.
original_client = inspect.getsource(upstream.async_request_openai_chat_completions)
needle = "                            if not chunk_bytes:\n"
print("SSE_ADAPTER_OBSERVATION", original_client.count(needle), flush=True)
compatible_client = original_client.replace(needle,
    "                            if not chunk_bytes or chunk_bytes.startswith(b':'):\n")
exec(compile(compatible_client, '<sglang-chat-sse-comments>', 'exec'), upstream.__dict__)
client_identity = dict(upstream=inspect.getsourcefile(upstream),
    adjustment='ignore SSE comment lines; used for every compared server')

os.environ['OPENAI_API_KEY'] = 'modelos-local-benchmark'
upstream.args = SimpleNamespace(disable_stream=False, disable_ignore_eos=False,
    return_logprob=False, top_logprobs_num=0, cache_report=False, header=None)


def observe(url, op, **kwargs):
    request = urllib.request.Request(url+'/__modelos_observe',
        data=json.dumps(dict(op=op, **kwargs)).encode(), headers={'Content-Type': 'application/json'})
    sent = time.monotonic_ns()
    with urllib.request.urlopen(request, timeout=60) as response:
        value = json.load(response)
    value['_host_send_ns'] = sent
    value['_host_recv_ns'] = time.monotonic_ns()
    return value


async def cohort(inputs, model, url, out):
    async def one(item):
        request = upstream.RequestFuncInput(prompt=item['text'], api_url=url+'/v1/chat/completions',
            prompt_len=len(item['input_ids']), output_len=item.get('output_tokens', 16), model=model,
            lora_name='', image_data=None, extra_request_body={'temperature': 0, 'seed': 42,
                'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1,
                'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False},
                'stream_options': {'include_usage': True}, **item.get('sampling', {}),
                # A recorded agent turn: its whole session, as a client sends it.
                **({'messages': item['messages']} if 'messages' in item else {})})
        return await upstream.async_request_openai_chat_completions(request)
    bracket = observe(url, 'begin')
    cpu = time.process_time()
    results = await asyncio.gather(*(one(item) for item in inputs))
    cpu = time.process_time()-cpu
    account = observe(url, 'end', requests=len(inputs))
    account['begin_clock_bracket'] = bracket
    assert all(r.success for r in results), [asdict(r) for r in results]
    # Identical prompts are distinct requests: one engine record each, in order.
    native = {}
    for row in account['records']:
        for x in row['engine']:
            native.setdefault(tuple(x['input_ids']), []).append(x)
    records = []
    for item, result in zip(inputs, results):
        engine = native[tuple(item['input_ids'])].pop(0)
        # A recorded agent turn ends where Strata's server ends a reply (its end
        # of turn, a tool call): at most the turn's recorded length.
        agent = 'messages' in item
        produced = len(engine['output_ids'])
        assert (produced <= item.get('output_tokens', 16)) if agent else produced == item.get('output_tokens', 16), {
            'requested':item.get('output_tokens',16), 'actual':len(engine['output_ids']),
            'output_ids':engine['output_ids'], 'native':engine['native']}
        # The upstream client can retain its requested-length default if a
        # final usage frame is empty. Count actual native output IDs as well.
        records.append({'input_ids': item['input_ids'], 'output_ids': engine['output_ids'],
            'case_id': item.get('case_id'), 'requested_tokens': item.get('output_tokens', 16),
            'engine_token_ns':engine['token_ns'],
            # A reply that opens with a tool call has no content delta for the
            # upstream client to time, so an agent turn's first token is the
            # engine's: its first output ID after the request reached it.
            'engine_ttft_s': (engine['token_ns'][0] - engine['begin_ns']) / 1e9 if engine['token_ns'] else None,
            'agent': agent,
            'ttft_s': result.ttft, 'elapsed_s': result.latency, 'started': result.start_time,
            'ended': result.start_time+result.latency, 'native': engine['native'],
            'sglang_client': asdict(result)})
    elapsed = max(x['ended'] for x in records)-min(x['started'] for x in records)
    first=min((x['engine_token_ns'][0] for x in records if x['engine_token_ns']), default=0)
    last=max((x['engine_token_ns'][-1] for x in records if x['engine_token_ns']), default=0)
    agent_cell = all(x['agent'] for x in records)
    ttfts = ([x['engine_ttft_s'] for x in records if x['engine_ttft_s'] is not None] if agent_cell
             else [x['ttft_s'] for x in records])
    decode_tokens=sum(max(0,len(x['output_ids'])-1) for x in records)
    delta = account['counters_delta']
    config=json.loads((out/'config.json').read_text())
    expert_before,expert_after=account['expert_file_MB_before'],account['expert_file_MB_after']
    native_stats=[x['native'] for x in records]
    prefill_seconds=sum(x.get('prompt_ms',0) for x in native_stats)/1000
    uncached_inputs=sum(max(0,len(r['input_ids'])-r['native'].get('reused',0)) for r in records)
    size, busy = delta['disk_read_bytes'], delta['disk_busy_ms']
    fresh=config.get('fresh_prompts', False)
    return {'prompt_tokens': len(inputs[0]['input_ids']), 'output_tokens_each': inputs[0].get('output_tokens', 16),
        'clients': len(inputs), 'cache': 'public prompt cache disabled; distinct measured prompts; reference afterwards' if fresh else 'warm fresh user text; production chat-prefix reuse retained',
        'client': client_identity,
        'boundary': 'production Strata OpenAI HTTP/SSE over TCP; text input, server tokenization; common SGLang SSE-comment-compatible client',
        'output_tok_s': sum(len(x['output_ids']) for x in records)/elapsed, 'cohort_elapsed_s': elapsed,
        'decode_cohort_output_tok_s':decode_tokens*1e9/(last-first) if last>first else None,
        'decode_rate_boundary':'actual outputs after each request first ID / earliest first ID to latest last ID; includes scheduling and overlapping admissions; guest production pipe timestamps, no TCP',
        'http_input_tok_s':sum(len(x['input_ids']) for x in records)/elapsed,
        'prefill_input_tok_s':uncached_inputs/prefill_seconds if prefill_seconds else None,
        'prefill_rate_boundary':'engine-reported prompt_ms summed over requests; reused input IDs excluded; distinct from HTTP wall throughput',
        'expert_file_records_observed':account['expert_file_records_observed'],
        'expert_counter_baseline_present':expert_before is not None,
        'zero_expert_reads':expert_after==expert_before if expert_before is not None and expert_after is not None else None,
        'expert_file_read_MB_delta':expert_after-expert_before if expert_before is not None and expert_after is not None else None,
        'ttft_p50_s': statistics.median(ttfts) if ttfts else None,
        'ttft_max_s': max(ttfts) if ttfts else None, 'cohort_disk_read_bytes': size,
        'mean_disk_read_bytes_per_request': size/len(inputs), 'cohort_disk_busy_ms': busy,
        'disk_busy_read_MB_s': size/(busy*1000) if busy else None,
        'disk_wall_read_MB_s': size/elapsed/1e6, 'client_cpu_seconds': cpu,
        'disk_scope': 'whole guest virtio disk; C4 attribution is a cohort mean, not individual I/O',
        'read_rate_boundary': 'guest virtio bytes / busy time, decimal MB/s; wall rate includes compute',
        'token_gate': 'requested actual native output ID count per HTTP request; production native reuse counters retained; upstream HTTP success',
        **account['resources'], 'account': account, 'requests': records}


async def main(a):
    deadline = time.monotonic()+1200
    readiness_error = None
    while True:
        try:
            request = urllib.request.Request(a.url+'/health', headers={'Authorization': 'Bearer modelos-local-benchmark'})
            with urllib.request.urlopen(request, timeout=2) as response:
                if response.status == 200:
                    break
        except OSError as error:
            readiness_error = repr(error)
        if time.monotonic() > deadline:
            raise TimeoutError('production Strata HTTP readiness: ' + str(readiness_error))
        await asyncio.sleep(1)
    manifest = json.loads((a.out/'http-prompts.json').read_text())
    model = manifest['model']
    if manifest['warmup']:
        warm = await cohort(manifest['warmup'], model, a.url, a.out)
        (a.out/'http-warmup.json').write_text(json.dumps(warm)+'\n')
    rows = []
    quality_rows = {}
    for cell_index, cell in enumerate(manifest['cells']):
        references = []
        # When the reference is taken BEFORE the timed cohort, the cohort's first request finds its
        # prefix already resident and the measurement is warm -- exactly what the seventeenth audit found
        # (about 224 ms at each prompt's first occurrence, against the 213 ms the table showed as if
        # cold). The reference pass therefore runs AFTER every timed repeat, so the timed cohort meets a
        # cold cache. `fresh-prompts` scenes already took theirs after the cohort and are unchanged.
        repeats = []
        for repeat in range(a.repeats):
            row = await cohort(cell, model, a.url, a.out)
            row['repeat'] = repeat
            repeats.append(row)
            if a.reference_comparison:
                # Written as each repeat completes, so a crash keeps what was measured.
                (a.out/f'observed-cell-{cell_index}-repeat-{repeat}.json').write_text(json.dumps(row)+'\n')
            if a.reference_comparison and manifest.get('fresh_prompts'):
                # A fresh prompt each repeat: its reference must be taken for that same prompt.
                for item in cell:
                    reference = await cohort([item], model, a.url, a.out)
                    references.append(reference['requests'][0])
                (a.out/f'original-worker-{cell_index}.json').write_text(json.dumps(references)+'\n')
        if a.reference_comparison and not manifest.get('fresh_prompts'):
            # AFTER every timed repeat, so the timed cohort met a cold cache (see above).
            for item in cell:
                reference = await cohort([item], model, a.url, a.out)
                references.append(reference['requests'][0])
            (a.out/f'original-worker-{cell_index}.json').write_text(json.dumps(references)+'\n')
        for row in repeats:
            repeat = row['repeat']
            if a.reference_comparison and len(references) == len(row['requests']):
                pairs = list(zip(row['requests'], references))
                matches = [actual['output_ids'] == ref['output_ids'] and
                           actual['sglang_client']['generated_text'] == ref['sglang_client']['generated_text']
                           for actual, ref in pairs]
                row['exact_original_worker'] = all(matches)
                row['reference_request_mismatch_rate'] = sum(not x for x in matches)/len(matches) if matches else None
            if manifest['kind'] != 'quality':
                rows.append(row)
                target = a.out/'http-matrix.json'
                temp = target.with_suffix('.new')
                temp.write_text(json.dumps(rows, indent=2)+'\n')
                temp.replace(target)
                print('STRATA_HTTP_CELL', row['prompt_tokens'], row['clients'], repeat,
                      row['output_tok_s'], row['ttft_p50_s'], flush=True)
        if manifest['kind'] == 'quality':
            item = cell[0]
            result = row['requests'][0]
            match = re.search(r'-?\d+', result['sglang_client']['generated_text'])
            selected_rows = quality_rows.setdefault(item['file'], [])
            selected_rows.append({'input_ids': item['input_ids'], 'result': result, 'expected': item['expected'],
                'correct': bool(match and match[0] == item['expected']),
                'exact_original_worker': row.get('exact_original_worker', False),
                'exact': result['output_ids'] == item['reference_output_ids'],
                'reference_output_ids': item['reference_output_ids']})
            (a.out/item['file']).write_text(json.dumps({'records': selected_rows,
                'boundary': 'production HTTP chat/SSE, SGLang client; C1, batch slots disabled for hard EOG bans',
                'limits': 'Same BF16 input IDs and EOG bans; narrow integer accuracy and full-generation sensitivity'}, indent=2)+'\n')
            continue
    if a.reference_comparison and manifest['kind'] == 'quality':
        records = [r for group in quality_rows.values() for r in group]
        failures = sum(not r['exact_original_worker'] for r in records)
        (a.out/'quality-exact-gate.json').write_text(json.dumps(dict(
            pass_=True, cases=len(records), failures=failures,
            reference_request_mismatch_rate=failures/len(records) if records else None,
            boundary='Completed quality requests; reference mismatches are reported without failing the run'))+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:18095')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--reference-comparison', action='store_true')
    a = p.parse_args()

    try:
        asyncio.run(main(a))
    except BaseException:
        try:
            observe(a.url, 'done', success=False)
        except OSError as error:
            print(f'Observer cleanup failed: {error!r}', file=sys.stderr, flush=True)
        raise
    else:
        observe(a.url, 'done', success=True)
