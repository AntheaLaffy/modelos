"""Fixed public prompts; generated token equality is not a task-accuracy score."""
import asyncio
import os
import time
from transformers import AutoTokenizer
from bench import MODEL,request,save

PROMPTS=[
    'The capital of France is',
    'Explain why the sky looks blue in three sentences.',
    'Write a Python function that returns the larger of two integers.',
    'Calculate 17 + 28 and explain the calculation.',
    'Translate into English: 操作系统负责管理计算机资源。',
    'List ten prime numbers and then describe what prime means.',
    'Continue this story: The engineer opened the notebook and found',
    'A cache has 64 entries. Explain an LRU replacement policy.',
    'Write a short SQL query to count rows grouped by category.',
    'Explain the difference between latency and throughput.',
    'Describe a reproducible experiment for measuring disk reads.',
    'Complete the sequence and explain your answer: 2, 4, 8, 16,',
]

async def run(session,args):
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    records=[]
    for i,text in enumerate(PROMPTS):
        ids=tokenizer.encode(text,add_special_tokens=False)
        record=await request(session,ids,32,args.backend,time.monotonic())
        assert not record['error'] and record['output_tokens']==32,record
        assert len(record['output_ids'])==32 and all(isinstance(x,int) for x in record['output_ids'])
        records.append({'case':i,'prompt':text,'input_ids':ids,'result':record})
        save(args.out/'quality.json',{'model':MODEL,'precision':os.getenv('PERF_PRECISION','bf16'),
            'sampling':'greedy, ignore EOS, 32 output tokens, batch 1','records':records,
            'limits':'Free-generation token equality only; after a divergence later contexts differ. This is not a general quality benchmark.'})
