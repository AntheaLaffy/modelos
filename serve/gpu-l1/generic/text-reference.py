#!/usr/bin/env python3
"""Retain original-worker vectors at the text boundary, without filtering outputs.

The small repeated corpus is for the input-selected M1 diagnostic, not the
final unique ShareGPT sweep. Only the pinned production tokenizer is called.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paths import paths

import argparse,json
from pathlib import Path

def prepare(image,tokenizer_file,references=None,require_corpus=True,destination=None):
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(tokenizer_file))
    manifest=json.loads((image/'family.json').read_text())
    original=references if references is not None else json.loads(Path(manifest['reference']).read_text());rows=[];corpus=[]
    for row in original:
        if row.get('phase')=='warmup':continue
        ids=row['input_ids'];outputs=row['output_ids'];batched=isinstance(ids[0],list)
        inputs=ids if batched else[ids];tokens=outputs if batched else[outputs]
        texts=(row['text']if batched else[row['text']])if 'text'in row else[tokenizer.decode(item,skip_special_tokens=False)for item in inputs]
        assert all(tokenizer.encode(text,add_special_tokens=True).ids==item for text,item in zip(texts,inputs)), 'Captured input does not round-trip at the production text boundary'
        decoded=[tokenizer.decode(item,skip_special_tokens=True)for item in tokens]
        if 'output_text'in row:assert row['output_text']==(decoded if batched else decoded[0]),'Original worker detokenization differs from the production text component'
        rows.append(dict(row,text=texts if batched else texts[0],output_text=decoded if batched else decoded[0]))
        for item,text,want,out in zip(inputs,texts,tokens,decoded):
            if len(inputs)==1 and len(item)==128 and len(want)==128:
                corpus.append(dict(case_id='source-worker-'+str(len(corpus)),shape='128/128',text=text,input_ids=item,
                                   references=dict(modelos=dict(output_ids=want,output_text=out,original_worker_batch=1,original_engine='captured SGLang production profile'))))
    assert rows and(corpus or not require_corpus)
    output=image if destination is None else destination
    (output/'text-reference.json').write_text(json.dumps(rows)+'\n')
    (output/'diagnostic-corpus.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in corpus))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path)
    p.add_argument('--tokenizer',type=Path,default=paths['models']/'qwen3-0.6b/hf/tokenizer.json');args=p.parse_args()
    prepare(args.image.resolve(),args.tokenizer.resolve())
