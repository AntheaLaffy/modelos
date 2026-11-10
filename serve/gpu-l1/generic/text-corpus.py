#!/usr/bin/env python3
"""Construct exact-length text prompts for the shared HTTP serving boundary."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paths import paths

import argparse,json,random
from pathlib import Path

def corpus(model,dataset):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    # Use the production benchmark's ShareGPT source, rather than synthesizing
    # unrelated vocabulary tokens. Round-trip after truncation so HTTP text and
    # the captured ID input describe exactly the same request.
    source=json.loads(dataset.read_text());random.Random(57).shuffle(source)
    pools={length:[]for length in [64,128,512,1024]};seen={n:set()for n in pools}
    for item in source:
        conversations=item.get('conversations')or[]
        if not conversations:continue
        original=tokenizer.encode(conversations[0].get('value',''),add_special_tokens=False)
        for length,pool in pools.items():
            if len(pool)>=128 or len(original)<length:continue
            ids=original[:length];text=tokenizer.decode(ids,skip_special_tokens=False)
            if tokenizer.encode(text,add_special_tokens=False)!=ids or tuple(ids)in seen[length]:continue
            seen[length].add(tuple(ids));pool.append((text,ids))
        if all(len(pool)==128 for pool in pools.values()):break
    assert all(len(pool)==128 for pool in pools.values())
    rows=[]
    for batch,input_len,output_len in [(b,128,128)for b in [1,4,16,32,64]]+[(1,n,1)for n in [64,512,1024]]:
        for repeat in range(2):
            selected=pools[input_len][repeat*64:repeat*64+batch]
            texts=[row[0]for row in selected];ids=[row[1]for row in selected]
            rows.append(dict(input_ids=ids if batch>1 else ids[0],text=texts if batch>1 else texts[0],outputs=output_len,batch=batch,input_length=input_len))
    return rows

def shared_prefix_cases(model,dataset):
    """Preselect a common 1024-token prefix plus distinct 64-token suffixes.

    Inputs come from the frozen text corpus, before any engine runs. Full
    round trips qualify text/ID equivalence; no generated response is inspected.
    """
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    source=json.loads(dataset.read_text());random.Random(57).shuffle(source)
    common=None;selected=[];seen=set()
    for item in source:
        conversations=item.get('conversations')or[]
        if not conversations:continue
        original=tokenizer.encode(conversations[0].get('value',''),add_special_tokens=False)
        if common is None:
            if len(original)<1088:continue
            common=original[:1024];suffix=original[1024:1088]
        else:
            if len(original)<64:continue
            suffix=original[:64]
        ids=common+suffix;text=tokenizer.decode(ids,skip_special_tokens=False)
        if tokenizer.encode(text,add_special_tokens=False)!=ids or tuple(ids)in seen:continue
        seen.add(tuple(ids));selected.append(dict(input_ids=ids,text=text,outputs=128,prefill_tokens=1024))
        if len(selected)==2:return selected
    raise ValueError('Need two text-round-trippable shared-prefix inputs')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,default=paths['models']/'qwen3-0.6b/hf');p.add_argument('--dataset',type=Path,default=paths['engine']/'data/ShareGPT.json');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(corpus(a.model,a.dataset))+'\n')
