#!/usr/bin/env python3
"""Freeze unique 128-token inputs for CPU saturation, using upstream tokenizers.

These numbered ShareGPT-derived fixtures have no model-output meaning. The
fixed-token engine's independent native decoder supplies output references.
"""
import argparse,hashlib,json
from pathlib import Path
from tokenizers import Tokenizer
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=20000);a=p.parse_args()
t=Tokenizer.from_file(str(a.tokenizer));sources=[json.loads(l)['text']for l in a.source.read_text().splitlines()if json.loads(l)['shape']=='128/128'];seen=set();i=0
with a.output.open('x')as out:
 while len(seen)<a.count:
  # Prefix survives truncation; every accepted input round-trips to exactly
  # 128 tokens. Select only by input, never by a measured server response.
  candidate=f'Request {i}: '+sources[i%len(sources)];i+=1
  ids=t.encode(candidate).ids[:128];text=t.decode(ids,skip_special_tokens=False)
  if len(t.encode(text).ids)!=128 or text in seen:continue
  seen.add(text);out.write(json.dumps(dict(case_id=f'net-saturation-{i}',shape='128/128',text=text,references={}))+'\n')
print(json.dumps(dict(count=len(seen),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest())))
