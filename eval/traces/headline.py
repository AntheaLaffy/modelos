#!/usr/bin/env python3
"""Materialize a new heterogeneous trace point; never rewrite frozen corpora.

Functions supplies arrivals and function identities; Azure LLM supplies paired
input/output lengths. Their ordinal join is constructed, not a captured joint
workload. Real ShareGPT prefixes supply text under each Image's own tokenizer.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths

IMAGES=('Qwen3-0.6B','Qwen3-8B','Qwen3.8-Flash-Next')
STEMS=('qwen3-0.6b','qwen3-8b','flash')


def select(functions,lengths,copies):
    if copies<1:raise ValueError('at least one Instance per Image')
    identities=sorted({row['app']+':'+row['func']for row in functions})
    logical=[f'{stem}-copy{copy}'for copy in range(copies)for stem in STEMS]
    binding={identity:logical[index%len(logical)]for index,identity in enumerate(identities)}
    hours=collections.defaultdict(list)
    for row in functions:
        stamp=float(row['end_timestamp'])-float(row['duration'])
        if 0<=stamp<86400:hours[int(stamp//3600)].append((stamp,row))
    # Input-only selection, before text or any engine output is seen.
    hour=max(hours,key=lambda hour:(len(hours[hour]),-hour))
    arrivals=sorted(hours[hour],key=lambda item:(item[0],int(item[1]['source_row'])))
    eligible=[(index,int(row['ContextTokens']),int(row['GeneratedTokens']))
              for index,row in enumerate(lengths)
              if int(row['ContextTokens'])>0 and int(row['GeneratedTokens'])>0
              and int(row['ContextTokens'])+int(row['GeneratedTokens'])<=8192]
    if len(eligible)<len(arrivals):raise ValueError('not enough eligible original length pairs')
    origin=arrivals[0][0];rows=[]
    for (stamp,row),(length_index,n,o)in zip(arrivals,eligible):
        identity=row['app']+':'+row['func'];model=binding[identity]
        rows.append(dict(case_id='azure-functions-'+row['source_row'],model_id=model,
            image_name=IMAGES[STEMS.index(model.rsplit('-copy',1)[0])],
            arrival_ns=round((stamp-origin)*1e9),source_arrival_s=stamp,
            source_row=int(row['source_row']),source_function_id=identity,
            length_source='AzureLLMInferenceTrace_conv.csv',length_source_row=length_index,
            input_tokens=n,output_tokens=o,shape=f'{n}/{o}',references={}))
    return rows,dict(function_rows=len(functions),identities=len(identities),selected_hour=hour,
        selection='busiest UTC-relative hour of retained day-one pool; earliest hour breaks ties',
        selected_rows=len(rows),source_origin_s=origin,source_span_s=arrivals[-1][0]-origin,
        length_rows=len(lengths),eligible_length_rows=len(eligible),
        length_selection='first positive original input/output pairs with total <=8192, in CSV order; no truncation',
        join='independent datasets joined by selected-arrival ordinal; not an observed correlation',
        function_binding=binding,instances_per_image=copies,distinct_images=3,
        traffic_instances=dict(collections.Counter(row['model_id']for row in rows)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=paths['datasets']/'traces')
    parser.add_argument('--flash-parts',type=Path,default=paths['model_disks']/'flash-live8/flash-parts.raw')
    parser.add_argument('--instances-per-image',type=int,default=2)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--manifest',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists()or args.manifest.exists():raise FileExistsError('retain the existing corpus and manifest')
    from tokenizers import Tokenizer
    from eval.traces.build import Content,read_jsonl
    from kernels.capture.image.tokenizer_import import tokenizer_part
    functions=args.data/'functions2021-pool32.csv';lengths=args.data/'azure-conv.csv'
    with functions.open()as stream:faas=list(csv.DictReader(stream))
    with lengths.open()as stream:llm=list(csv.DictReader(stream))
    rows,metadata=select(faas,llm,args.instances_per_image)
    prompts=read_jsonl(args.data/'sharegpt-first6000.jsonl')
    native_path=paths['models']/'qwen3-0.6b/hf/tokenizer.json'
    native=Tokenizer.from_file(str(native_path))
    flash=Tokenizer.from_buffer(tokenizer_part(args.flash_parts))
    content={'Qwen3-0.6B':Content(prompts,native),'Qwen3.8-Flash-Next':Content(prompts,flash)}
    content['Qwen3-8B']=content['Qwen3-0.6B']
    for row in rows:
        selected=content[row['image_name']]
        row['text'],row['content_source']=selected.exact(row['input_tokens'])
    metadata.update(functions=str(functions),lengths=str(lengths),
        prompts=str(args.data/'sharegpt-first6000.jsonl'),native_tokenizer=str(native_path),
        flash_tokenizer='Part::Tokenizer from '+str(args.flash_parts),
        prompt_binding='contiguous real ShareGPT prefix; exact selected-Image tokenizer round trip; text HTTP, no input_ids',
        references='unavailable; mismatch rates unavailable until an independent worker supplies them',
        boundary='new count point, two private Instances per Image by default; not a largest-count/SLO conclusion; original source seconds retained, scene supplies uniform replay scale')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x')as out:
        for row in rows:out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    with args.manifest.open('x')as out:json.dump(metadata,out,indent=2);out.write('\n')
    print(json.dumps({key:metadata[key]for key in ['selected_hour','selected_rows','source_span_s','traffic_instances']}),flush=True)


if __name__=='__main__':main()
