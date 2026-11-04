#!/usr/bin/env python3
"""One upstream SGLang HTTP/SSE client, with real server-side text processing.

The upstream one_batch_server builds an ID payload even for text datasets. Only
that envelope is changed here, after its request timer starts. The same adapter
is used for stock SGLang, the Linux Rust control and ModelOS. SSE bytes are
retained cheaply and checked after the upstream latency timer has stopped.
"""
import json
from types import SimpleNamespace

class Detokenizer:
    """Reuse SGLang's incremental batch decoder, including prompt context."""
    def __init__(self,tokenizer,accounting):
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager
        from sglang.srt.managers.schedule_batch import INIT_INCREMENTAL_DETOKENIZATION_OFFSET
        self.offset=INIT_INCREMENTAL_DETOKENIZATION_OFFSET
        self.manager=DetokenizerManager.__new__(DetokenizerManager)
        self.manager.tokenizer=tokenizer;self.manager.vocab_size=len(tokenizer)
        self.manager.decode_status={};self.manager.disable_tokenizer_batch_decode=False
        self.pending=[];self.accounting=accounting
    async def decode(self,rid,prompt,token,first,finished):
        import asyncio
        loop=asyncio.get_running_loop();future=loop.create_future()
        if not self.pending:loop.call_soon(self.flush)
        context=prompt[-self.offset:]if first else[]
        self.pending.append((rid,context+[token],len(context),finished,future))
        return await future
    def flush(self):
        import time
        pending,self.pending=self.pending,[];start=time.thread_time_ns()
        batch=SimpleNamespace(rids=[r[0]for r in pending],decode_ids=[r[1]for r in pending],read_offsets=[r[2]for r in pending],finished_reasons=[{'type':'length'}if r[3]else None for r in pending],decoded_texts=['']*len(pending),skip_special_tokens=[True]*len(pending),spaces_between_special_tokens=[True]*len(pending),no_stop_trim=[False]*len(pending))
        try:
            texts=self.manager._decode_batch_token_id_output(batch)
            for row,text in zip(pending,texts):
                if not row[4].done():row[4].set_result(text)
        except BaseException as error:
            for row in pending:
                if not row[4].done():row[4].set_exception(error)
        finally:self.accounting['detokenize_ns']+=time.thread_time_ns()-start

def measure(url,cases,input_len,output_len,result_filename,run_name,accounting=None):
    import requests
    from sglang.benchmark import one_batch_server as harness
    original_dataset=harness.get_dataset;original_post=requests.post;received=[]
    texts={tuple(c['input_ids']):c['text']for c in cases}
    harness.get_dataset=lambda *args,**kw:[SimpleNamespace(prompt=c['input_ids'])for c in cases]
    def post(endpoint,*args,**kwargs):
        payload=kwargs.get('json')
        if endpoint.endswith('/generate')and payload and 'input_ids'in payload:
            payload=dict(payload);payload['text']=[texts[tuple(ids)]for ids in payload.pop('input_ids')];kwargs['json']=payload
        if endpoint.endswith('/generate')and accounting is not None:accounting['before']=accounting['begin']()
        response=original_post(endpoint,*args,**kwargs)
        if endpoint.endswith('/generate'):
            original_lines=response.iter_lines
            def lines(*a,**kw):
                try:
                    for line in original_lines(*a,**kw):
                        received.append(line);yield line
                finally:
                    if accounting is not None:accounting['after']=accounting['end']()
            response.iter_lines=lines
        return response
    requests.post=post
    try:
        measured=harness.run_one_case(url=url,batch_size=len(cases),input_len=input_len,output_len=output_len,temperature=0,ignore_eos=True,return_logprob=False,stream_interval=1,input_len_step_percentage=0,run_name=run_name,result_filename=str(result_filename),tokenizer=None,dataset_name='random-ids')
    finally:
        harness.get_dataset=original_dataset;requests.post=original_post
    outputs=[[]for _ in cases];output_texts=['']*len(cases)
    for line in received:
        if isinstance(line,str):line=line.encode()
        if not line.startswith(b'data: ')or line[6:].strip()==b'[DONE]':continue
        data=json.loads(line[6:]);assert 'error'not in data,data
        index=data['index'];tokens=data.get('output_ids',[]);count=data['meta_info']['completion_tokens']
        if data.get('text')is not None:output_texts[index]=data['text']
        if len(tokens)==count:outputs[index]=tokens
        elif len(outputs[index])<count:outputs[index].extend(tokens)
    assert all(len(row)==output_len for row in outputs),list(map(len,outputs))
    for case,tokens in zip(cases,outputs):
        if 'output_ids'in case:assert tokens==case['output_ids'],('text HTTP token gate',case.get('case'),tokens)
    for case,text in zip(cases,output_texts):
        if 'output_text'in case:assert text==case['output_text'],('HTTP detokenization gate',case.get('case'),text,case['output_text'])
    row=vars(measured).copy();prompt_rate=output_len==1 and input_len>=512
    row.update(boundary='HTTP/SSE TCP, server tokenization and detokenization, warm engine; cold restore excluded',output_texts=output_texts,rate_unit='prompt tok/s'if prompt_rate else'output tok/s',full_tokens_per_second=len(cases)*(input_len if prompt_rate else output_len)/measured.latency,matched_tokens_per_second=measured.input_throughput if prompt_rate else measured.output_throughput if output_len>1 else len(cases)/measured.latency)
    return row,outputs
