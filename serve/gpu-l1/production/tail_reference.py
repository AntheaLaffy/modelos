"""Independent production-worker oracle for asynchronous ShareGPT arrivals.

Reference generation is untimed preparation. BF16 shape-dependent vectors are
excluded explicitly, rather than being silently accepted as tail responses.
"""
import asyncio,json,random,time
from pathlib import Path

def candidates(path):
    found={};variants={}
    for row in json.loads(Path(path).read_text()):
        batched=isinstance(row['input_ids'][0],list)
        for i,ids in enumerate(row['input_ids']if batched else[row['input_ids']]):
            output=row['output_ids'][i]if batched else row['output_ids'];key=tuple(ids)
            variants.setdefault(key,[]).append(output)
            if key not in found:
                found[key]=dict(case=len(found),shape=f'{len(ids)}/{len(output)}',input_ids=ids,text=row['text'][i]if batched else row['text'],output_ids=output,output_text=row['output_text'][i]if batched else row['output_text'])
    return list(found.values()),variants

async def qualify(source,destination,request,flush):
    cases,variants=candidates(source);decode=[c for c in cases if c['shape']=='128/128']
    keep={tuple(c['input_ids']):all(v==c['output_ids']for v in variants[tuple(c['input_ids'])])for c in decode}
    gates=0
    for batch in[1,2,4,8,16,32,64]:
        for start in range(0,len(decode),batch):
            group=decode[start:start+batch];await flush()
            outputs=await request(dict(input_ids=[c['input_ids']for c in group]),128)
            assert len(outputs)==len(group)
            for case,output in zip(group,outputs):
                assert len(output)==128
                keep[tuple(case['input_ids'])]&=output==case['output_ids'];gates+=len(output)
        print('TAIL_REFERENCE_BUCKET',batch,'candidate_texts',len(decode),'stable_so_far',sum(keep.values()),flush=True)
    # Equal fixed buckets do not cover uneven sequence lengths and changing
    # KV splits. Qualify staggered arrivals on the original worker too, before
    # selecting the measurement corpus. No Rust/native responses select it.
    dynamic_candidates=[c for c in decode if keep[tuple(c['input_ids'])]]
    assert len(dynamic_candidates)>=2,'Insufficient fixed-bucket ShareGPT vectors'
    dynamic_observations=[]
    for rate in(96,192):
        await flush();rng=random.Random(20261104+rate);start=time.monotonic()+.1;offset=0;semaphore=asyncio.Semaphore(64)
        async def observe(index,case,due):
            await asyncio.sleep(max(0,due-time.monotonic()))
            async with semaphore:
                output=await request(dict(input_ids=case['input_ids'],cache_salt=f'tail-oracle-{rate}-{index}'),128)
            return case,output
        requests=[]
        for index in range(512):
            offset+=rng.expovariate(rate)
            requests.append(observe(index,rng.choice(dynamic_candidates),start+offset))
        mismatches=0;changed=set()
        for case,output in await asyncio.gather(*requests):
            assert len(output)==128
            matched=output==case['output_ids'];keep[tuple(case['input_ids'])]&=matched
            mismatches+=not matched;gates+=len(output)
            if not matched:changed.add(case['case'])
        dynamic_observations.append(dict(offered_rps=rate,requests=len(requests),mismatched_streams=mismatches,changed_cases=sorted(changed)))
        print('TAIL_REFERENCE_DYNAMIC',rate,'mismatched_streams',mismatches,'stable_so_far',sum(keep.values()),flush=True)
    selected=[c for c in cases if c['shape']!='128/128'or keep[tuple(c['input_ids'])]]
    assert sum(c['shape']=='128/128'for c in selected)>=2,'No sufficient exact cross-bucket ShareGPT corpus'
    result=dict(format='modelos-tail-worker-reference-v1',cases=selected,reference_tokens=gates,candidate_decode_texts=len(decode),rejected_decode_texts=sum(not v for v in keep.values()),dynamic_observations=dynamic_observations,buckets=[1,2,4,8,16,32,64],boundary='untimed independent original SGLang worker; flushed fixed buckets and staggered full-prefill requests with unique production cache_salt')
    Path(destination).write_text(json.dumps(result)+'\n')
    return result
