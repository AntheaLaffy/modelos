"""Open-loop text tails using SGLang's unmodified native streaming client.

Only JSON parsing is observed, using the already decoded SSE object. Raw rows
stay on the PVC. Arrival deadlines are independent of service completion.
"""
import asyncio,contextvars,json,math,random,time
from pathlib import Path
from types import SimpleNamespace
import aiohttp

_active=contextvars.ContextVar('tail_request',default=None)

def percentile(values,q):
    if not values:return None
    values=sorted(values);return values[max(0,math.ceil(len(values)*q)-1)]

def corpus(reference):
    source=json.loads(Path(reference).read_text())
    assert source['format']=='modelos-tail-worker-reference-v1'
    groups={s:[c for c in source['cases']if c['shape']==s]for s in('128/128','64/1','512/1','1024/1')}
    assert len(groups['128/128'])>=2 and all(groups.values()),'Need independent ShareGPT worker vectors for every shape'
    return groups

class Client:
    def __init__(self,timeout):
        from sglang.benchmark import serving
        self.upstream=serving;self.timeout=timeout
        self.old_print=getattr(serving,'print',None);self.old_args=getattr(serving,'args',None);self.old_json=serving.orjson;self.old_session=serving._create_bench_client_session
        serving.args=SimpleNamespace(temperature=0,disable_ignore_eos=False,top_p=1.,disable_stream=False,return_logprob=False,return_routed_experts=False,logprob_start_len=-1,top_logprobs_num=0,token_ids_logprob=None,header=None,cache_report=False)
        original=self.old_json
        class ObservedJson:
            def __getattr__(self,name):return getattr(original,name)
            def loads(self,payload):
                data=original.loads(payload);r=_active.get()
                if r is not None and isinstance(data,dict)and'output_ids'in data:
                    ids=data['output_ids'];added=len(ids)-len(r['output_ids'])
                    if added>0:
                        r['event_times'].append(time.perf_counter());r['event_counts'].append(added)
                    r['output_ids']=ids;r['text']=data.get('text','')
                    if(data.get('meta_info')or{}).get('finish_reason')is not None:r['terminal']=True
                return data
        serving.orjson=ObservedJson()
        # Keep the upstream error text in each record; defer filesystem output
        # until the arrival window has drained instead of logging on its path.
        serving.print=lambda *args,**kwargs:None
        serving._create_bench_client_session=lambda:aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout),read_bufsize=10*1024**2)
    def close(self):
        if self.old_print is None:delattr(self.upstream,'print')
        else:self.upstream.print=self.old_print
        self.upstream.orjson=self.old_json;self.upstream._create_bench_client_session=self.old_session
        if self.old_args is not None:self.upstream.args=self.old_args
    async def request(self,url,case,due):
        await asyncio.sleep(max(0,due-time.perf_counter()))
        r=dict(case=case.get('case',-1),due=due,dispatched=time.perf_counter(),event_times=[],event_counts=[],output_ids=[],text='',terminal=False,shape=case['shape'])
        token=_active.set(r)
        try:
            request=self.upstream.RequestFuncInput(prompt=case['text'],api_url=url+'/generate',prompt_len=len(case['input_ids']),output_len=len(case['output_ids']),model='perf',lora_name=None,image_data=None,extra_request_body={'stream_interval':1})
            output=await self.upstream.async_request_sglang_generate(request)
            r.update(done=time.perf_counter(),client_success=output.success,error=output.error)
        finally:_active.reset(token)
        expected=case['output_ids'];r['token_mismatch']=r['output_ids']!=expected[:len(r['output_ids'])]
        complete=output.success and r['terminal']and len(r['output_ids'])==len(expected)
        if complete and r['text']!=case['output_text']:r['token_mismatch']=True
        r['complete']=complete and not r['token_mismatch']
        exact=all(n==1 for n in r['event_counts']);r['exact_single_token_events']=exact
        r['ttft_seconds']=r['event_times'][0]-r['due']if r['event_times']else None
        r['submission_ttft_seconds']=r['event_times'][0]-r['dispatched']if r['event_times']else None
        r['dispatch_delay_seconds']=r['dispatched']-r['due']
        r['tbt_seconds']=[b-a for a,b in zip(r['event_times'],r['event_times'][1:])]if exact else[]
        return r

def summarize(records,window,config):
    passed=[r for r in records if r['complete']and r['exact_single_token_events']and r['ttft_seconds']<=config['ttft_slo_ms']/1000 and max(r['tbt_seconds'],default=0)<=config['tbt_slo_ms']/1000]
    row=dict(requests=len(records),completed=sum(r['complete']for r in records),errors=sum(not r['complete']for r in records),token_mismatches=sum(r['token_mismatch']for r in records),unobservable=sum(not r['exact_single_token_events']for r in records if r['complete']),gate_tokens=sum(len(r['output_ids'])for r in records if r['complete']),arrival_window_seconds=window,goodput_requests_per_second=len(passed)/window,goodput_output_tokens_per_second=sum(len(r['output_ids'])for r in passed)/window)
    series=dict(ttft=[r['ttft_seconds']for r in records if r['ttft_seconds']is not None],submission_ttft=[r['submission_ttft_seconds']for r in records if r['submission_ttft_seconds']is not None],tbt=[t for r in records for t in r['tbt_seconds']],dispatch_delay=[r['dispatch_delay_seconds']for r in records])
    for name,values in series.items():
        row[name+'_observations']=len(values)
        for q,suffix in[(.5,'p50'),(.99,'p99'),(.999,'p999')]:
            value=percentile(values,q);row[name+'_'+suffix+'_ms']=None if value is None else value*1000
            if name in('ttft','submission_ttft'):
                value=percentile(values+[math.inf]*(len(records)-len(values)),q)
                row[name+'_'+suffix+'_ms']=None if value is None or math.isinf(value)else value*1000
    return row

async def run(url,reference,config_path,destination,health,account=None):
    config=json.loads(Path(config_path).read_text());assert config['repeats']>=3
    groups=corpus(reference);client=Client(config['request_timeout_seconds']);destination=Path(destination)
    result=dict(config=config,rows=[],idle=[],boundary='SGLang native async client, HTTP/SSE TCP text; server tokenization/detokenization; warm engine, cold restore excluded',corpus='existing ShareGPT cross-bucket-stable subset',unique_texts={k:len(v)for k,v in groups.items()},batch='continuous adaptive B1/2/4/8/16/32/64',ttft='scheduled arrival to first observed token; submission TTFT and dispatch lag also retained',tbt='individual observed token SSE gaps; no division of coalesced chunks',slo='scheduled TTFT <= %.0f ms and every observed TBT <= %.0f ms'%(config['ttft_slo_ms'],config['tbt_slo_ms']),ttft_failures='requests without any first token carry infinite TTFT; JSON null quantile means censored/infinite',goodput_window='half-open scheduled Poisson arrival window; responses drained afterwards',gate_tokens=0)
    try:
        await health('warm token/text gate')
        for cases in groups.values():
            for case in cases:
                row=await client.request(url,case,time.perf_counter());assert row['complete']and row['exact_single_token_events'],('warm token/text gate',row)
                result['gate_tokens']+=len(row['output_ids'])
        for repeat in range(config['repeats']):
            await health('idle-to-busy repeat '+str(repeat));await asyncio.sleep(config['idle_seconds'])
            case=groups['128/128'][repeat%len(groups['128/128'])]
            idle=await client.request(url,case,time.perf_counter());assert idle['complete'],('idle token gate',idle)
            result['gate_tokens']+=len(idle['output_ids']);result['idle'].append(dict(repeat=repeat,idle_seconds=config['idle_seconds'],ttft_ms=idle['ttft_seconds']*1000,tbt_max_ms=max(idle['tbt_seconds'],default=0)*1000))
            shapes=['128/128','mixed']if repeat%2==0 else['mixed','128/128']
            rates=list(config['rates']);random.Random(config['seed']+repeat).shuffle(rates)
            for shape in shapes:
                for rate in rates:
                    await health(f'open-loop {shape} {rate} req/s repeat {repeat}');rng=random.Random(config['seed']+repeat*1000+rate+(100000 if shape=='mixed'else 0));window=config['expected_requests']/rate;offset=0;schedule=[]
                    while True:
                        offset+=rng.expovariate(rate)
                        if offset>=window:break
                        kind='128/128'if shape=='128/128'else rng.choices(list(config['mixed_weights']),weights=list(config['mixed_weights'].values()))[0]
                        schedule.append((offset,rng.choice(groups[kind])))
                    begin=time.perf_counter()+.1
                    pending=asyncio.gather(*(client.request(url,case,begin+offset)for offset,case in schedule))
                    try:
                        while True:
                            try:records=await asyncio.wait_for(asyncio.shield(pending),1);break
                            except asyncio.TimeoutError:await health()
                    finally:
                        if not pending.done():
                            pending.cancel();await asyncio.gather(pending,return_exceptions=True)
                    row=summarize(records,window,config);row.update(repeat=repeat,shape=shape,offered_rps=rate,response_drain_seconds=max(0,max(r['done']for r in records)-begin-window))
                    result['rows'].append(row);result['gate_tokens']+=row['gate_tokens']
                    with(destination/f'tail-{shape.replace("/","-")}-{rate}-{repeat}.jsonl').open('w')as f:
                        for record in records:f.write(json.dumps(record,separators=(',',':'))+'\n')
                    (destination/'tail-progress.json').write_text(json.dumps(result,indent=2)+'\n');print('TAIL_ROW',json.dumps(row),flush=True)
                    # Incorrect responses remain errors with zero goodput. A
                    # load experiment must finish and report their rate; it
                    # must never silently certify the service as token-exact.
                    assert not row['unobservable'],'Coalesced SSE tokens cannot supply individual TBT quantiles'
        for sample in range(config['repeats'],config.get('idle_samples',config['repeats'])):
            await health('idle-to-busy sample '+str(sample));await asyncio.sleep(config['idle_seconds'])
            case=groups['128/128'][sample%len(groups['128/128'])]
            idle=await client.request(url,case,time.perf_counter());assert idle['complete'],('idle token gate',idle)
            result['gate_tokens']+=len(idle['output_ids']);result['idle'].append(dict(repeat=sample,idle_seconds=config['idle_seconds'],ttft_ms=idle['ttft_seconds']*1000,tbt_max_ms=max(idle['tbt_seconds'],default=0)*1000))
        if config.get('idle_accounting_samples'):
            assert account is not None
            from tokenizers import Tokenizer
            tokenizer=Tokenizer.from_file('/workspaces/models/qwen3-0.6b/hf/tokenizer.json')
            result['idle_accounting']=[]
            for mode in ['idle','host-touch']:
                for sample in range(config['idle_accounting_samples']):
                    case=dict(groups['128/128'][sample%len(groups['128/128'])]);case['output_ids']=case['output_ids'][:1]
                    case['output_text']=tokenizer.decode(case['output_ids'],skip_special_tokens=True);case['shape']='128/1'
                    await health('idle accounting '+mode+' '+str(sample));await account('begin');await asyncio.sleep(config['idle_seconds'])
                    touch=await account('host-touch')if mode=='host-touch'else None
                    observed=await client.request(url,case,time.perf_counter());counters=await account('end')
                    assert observed['complete']and observed['exact_single_token_events'],('idle accounting token gate',observed)
                    assert counters['prefill_calls']==1 and counters['decode_calls']==0,counters
                    result['gate_tokens']+=1
                    row=dict(mode=mode,sample=sample,idle_seconds=config['idle_seconds'],shape='128/1',ttft_ms=observed['ttft_seconds']*1000,host_touch_ms=touch,counters=counters,token_gate='1/1')
                    await account('begin');warm=await client.request(url,case,time.perf_counter());warm_counters=await account('end')
                    assert warm['complete']and warm['exact_single_token_events'],('warm accounting token gate',warm)
                    result['gate_tokens']+=1;row.update(warm_ttft_ms=warm['ttft_seconds']*1000,warm_counters=warm_counters)
                    result['idle_accounting'].append(row)
                    (destination/'tail-progress.json').write_text(json.dumps(result,indent=2)+'\n')
        result['token_gate_pass']=not any(row['token_mismatches']for row in result['rows'])
        result['token_mismatches']=sum(row['token_mismatches']for row in result['rows'])
        result['measurement_complete']=True
        return result
    finally:client.close()
