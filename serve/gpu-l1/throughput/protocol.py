# SPDX-License-Identifier: MIT
# Frozen shared perf protocol; sources and transformations in protocol-source.json.
import asyncio,json,time,math
MODEL="perf"
BASE_URL="http://127.0.0.1:8000"

CONTRACT="submission-ttft-half-open-arrivals-v2"

def percentile(values, q):
    if not values:return None
    values=sorted(values)
    return values[max(0,math.ceil(q*len(values))-1)]

def request_metrics(record, output):
    r=dict(record)
    first=r['stream_event_times'][0] if r['stream_event_times'] else None
    r['ttft_seconds']=first-r['sent'] if first is not None else None
    r['scheduled_arrival_to_first_token_seconds']=first-r['due'] if first is not None else None
    r['client_dispatch_delay_seconds']=r['sent']-r['due']
    r['metric_contract']=CONTRACT
    eligible=not r['error'] and r['output_tokens']==output and r['ttft_seconds'] is not None and r['ttft_seconds']<=1
    r['slo_pass']=bool(eligible and r['exact_single_token_events'] and max(r['itl_seconds'],default=0)<=.05)
    r['slo_unobservable']=bool(eligible and not r['exact_single_token_events'])
    return r

def contract_metrics(records, elapsed, output, offered_rps=None):
    records=[request_metrics(r,output) for r in records]
    passed=[r for r in records if r['slo_pass']]
    unknown=[r for r in records if r['slo_unobservable']]
    window=len(records)/offered_rps if offered_rps is not None else elapsed
    assert window>0
    passing_tokens=sum(r['output_tokens'] for r in passed)
    unknown_tokens=sum(r['output_tokens'] for r in unknown)
    result={'metric_contract':CONTRACT,'goodput_window_seconds':window,
        'goodput_boundary':'half-open scheduled arrival window [first_due, first_due+N/rate); responses drained afterwards' if offered_rps is not None else 'closed-loop complete synchronized batch cycles, including final response drain',
        'measurement_elapsed_seconds':elapsed,
        'response_elapsed_seconds':max(r['done'] for r in records)-min(r['due'] for r in records),
        'slo_passing_requests':len(passed),'slo_unobservable_requests':len(unknown),
        'goodput_lower_bound_tokens_per_second':passing_tokens/window,
        'goodput_upper_bound_tokens_per_second':(passing_tokens+unknown_tokens)/window,
        'goodput_lower_bound_requests_per_second':len(passed)/window,
        'goodput_upper_bound_requests_per_second':(len(passed)+len(unknown))/window,
        'slo_goodput_tokens_per_second':passing_tokens/window if not unknown else None,
        'slo_goodput_requests_per_second':len(passed)/window if not unknown else None}
    for source,label in [('ttft_seconds','ttft'),('scheduled_arrival_to_first_token_seconds','scheduled_arrival_to_first_token'),('client_dispatch_delay_seconds','client_dispatch_delay')]:
        values=[r[source] for r in records if r[source] is not None]
        for q,suffix in [(.5,'p50'),(.99,'p99')]:result[f'{label}_{suffix}_seconds']=percentile(values,q)
    if offered_rps is not None:
        begin=min(r['due'] for r in records);end=begin+window
        result.update(arrival_window_begin=begin,arrival_window_end=end,arrival_window_seconds=window,
            first_to_last_arrival_seconds=max(r['due'] for r in records)-begin,
            response_drain_seconds=max(0,max(r['done'] for r in records)-end))
    return result

async def request(session, ids, output, backend, due):
    await asyncio.sleep(max(0, due - time.monotonic()))
    start = time.monotonic()
    body = {'model': MODEL if backend == 'trtllm' else 'perf', 'prompt': ids, 'max_tokens': output, 'temperature': 0,
            'stream': True, 'return_token_ids': True, 'stream_options': {'include_usage': True}}
    if backend == 'trtllm':
        body.pop('return_token_ids')
        body['detokenize'] = False
    body['ignore_eos'] = True
    times, token_ids, counts, usage = [], [], [], None
    error = None
    trace={};encode_start=time.thread_time_ns();payload=json.dumps(body)
    encode_cpu_ns=time.thread_time_ns()-encode_start;parse_cpu_ns=0
    try:
        async with session.post(BASE_URL+'/v1/completions', data=payload,
                headers={'Content-Type':'application/json'},trace_request_ctx=trace) as response:
            if response.status != 200: raise RuntimeError(f'HTTP {response.status}: ' + (await response.text())[:1000])
            # aiohttp iteration yields complete newline-delimited SSE lines.
            async for line in response.content:
                if not line.startswith(b'data: '): continue
                payload = line[6:].strip()
                if payload == b'[DONE]': break
                parse_start=time.thread_time_ns();d = json.loads(payload)
                parse_cpu_ns+=time.thread_time_ns()-parse_start
                if d.get('usage'): usage = d['usage']
                for c in d.get('choices', []):
                    lp = c.get('logprobs') or {}
                    tokens = c.get('token_ids') or lp.get('tokens') or []
                    if tokens:
                        times.append(time.monotonic()); counts.append(len(tokens)); token_ids.extend(tokens)
                    elif c.get('text'):
                        times.append(time.monotonic()); counts.append(None)
    except Exception as exc: error = repr(exc)
    done = time.monotonic()
    exact = bool(times) and all(c == 1 for c in counts)
    itls = [b - a for a, b in zip(times, times[1:])] if exact else []
    ntokens = (usage or {}).get('completion_tokens')
    if ntokens is None and counts and all(x is not None for x in counts): ntokens = sum(counts)
    if ntokens is None: error = error or 'No authoritative output token count'
    if ntokens != sum(x or 0 for x in counts): exact = False; itls = []
    return request_metrics({'due': due, 'sent': start, 'done': done,
            'client_dispatch_delay_seconds': start - due, 'itl_seconds': itls,
            'stream_event_times': times, 'stream_event_token_counts': counts,
            'exact_single_token_events': exact, 'output_tokens': ntokens, 'usage': usage,
            'error': error,'client_json_encode_cpu_ns':encode_cpu_ns,'client_sse_json_parse_cpu_ns':parse_cpu_ns,
            'client_trace':trace,'output_ids':token_ids},output)
