#!/usr/bin/env python3
"""Milestone: independent HTTP arrivals join a live production GPU batch."""
import asyncio,json,time
import aiohttp
from aiohttp import web

def stable_cases(reference):
    """Independent worker vectors for scheduling/lifetime checks.

    Production BF16 prefill can round differently at different M buckets. The
    full-batch performance gates keep every original vector. The asynchronous
    ownership check uses two distinct B1 worker streams whose observed prefixes
    agree at every captured batch, rather than an unrelated fixed-B16 oracle.
    """
    import json
    from pathlib import Path
    observed={};canonical={}
    for row in json.loads(Path(reference).read_text()):
        if row.get('phase')=='warmup':continue
        inputs=row['input_ids'];outputs=row['output_ids'];batched=isinstance(inputs[0],list)
        inputs=inputs if batched else[inputs];outputs=outputs if batched else[outputs]
        for ids,tokens in zip(inputs,outputs):
            if len(ids)!=128:continue
            key=tuple(ids);observed.setdefault(key,[]).append((len(inputs),tokens))
            if len(inputs)==1 and len(tokens)==128:canonical[key]=tokens
    selected=[]
    for ids,tokens in canonical.items():
        rows=observed[ids]
        if all(values==tokens[:len(values)]for _,values in rows):
            selected.append(dict(input_ids=list(ids),output_ids=tokens,reference_buckets=sorted({batch for batch,_ in rows})))
    assert len(selected)>=2,'Need two independent cross-bucket worker vectors for asynchronous ownership qualification'
    return selected[:2]

async def check(application,host,port,cases,capacity,base_url=None):
    app=None
    if base_url is None:
        app=web.AppRunner(application(host,port,capacity,continuous=True))
        await app.setup();site=web.TCPSite(app,'127.0.0.1',0);await site.start()
        base_url='http://127.0.0.1:'+str(site._server.sockets[0].getsockname()[1])
    url=base_url+'/generate'
    arrived=asyncio.Event()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async def request(index,budget):
                if index:await arrived.wait()
                case=cases[index%len(cases)];tokens=[];first=None;start=time.monotonic()
                payload={'input_ids':case['input_ids'],'sampling_params':{'temperature':0,'max_new_tokens':budget,'ignore_eos':True},'stream':True}
                async with session.post(url,json=payload) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b'data: ')or line[6:].strip()==b'[DONE]':continue
                        data=json.loads(line[6:]);assert 'error'not in data,data
                        tokens=data['output_ids']
                        if first is None and tokens:first=time.monotonic()
                        if index==0 and len(tokens)>=6:arrived.set()
                assert tokens==case['output_ids'][:budget],('continuous HTTP tokens',index,tokens)
                return dict(request=index,tokens=len(tokens),start=start,first=first,done=time.monotonic())
            rows=await asyncio.gather(request(0,128),*(request(i,16)for i in range(1,6)))
        old=rows[0]
        assert all(old['first']<r['start']<r['first']<old['done']for r in rows[1:]),('new HTTP streams did not join live decode',rows)
        return dict(pass_=True,requests=len(rows),tokens=sum(r['tokens']for r in rows),rows=rows)
    finally:
        if app is not None:await app.cleanup()
