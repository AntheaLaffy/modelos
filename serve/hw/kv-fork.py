#!/usr/bin/env python3
"""CPU-only prefix reuse estimates; not a serving/TTFT benchmark.

Pinned Mooncake full traces. Only complete 512-token hashes are usable; last
partial blocks/output tokens are not invented. LRU assumes instantaneous
completion and no active-request pinning. Cohorts of 64 arrivals are a
hypothetical simultaneous set, not measured concurrency.
"""
import argparse,collections,hashlib,json,statistics,urllib.request
from pathlib import Path
REV='395dc5c4585cc2ba1c02f8a9cb6a0e623500fd49'
URL=f'https://raw.githubusercontent.com/kvcache-ai/Mooncake/{REV}/FAST25-release/traces/'
MODELS={'Qwen3-0.6B BF16':28*2*8*128*2,'Qwen3-8B BF16':36*2*8*128*2,
        'Flash-Next INT8 KV only':12*(2*2*256+(2*2*256//64)*2),
        'Flash-Next INT8 KV + FP32 pooled indexer':12*(2*2*256+(2*2*256//64)*2+128*4//4)}

def pct(values,p):return sorted(values)[min(len(values)-1,int(p*len(values)))]
def simulate(rows,capacity):
 cache=collections.OrderedDict();hits=[]
 for r in rows:
  # Recompute the final input token when the complete prefix was cached.
  eligible=(r['input_length']-1)//512;hit=0
  for i,h in enumerate(r['hash_ids'][:eligible]):
   key=(i,h)
   if key not in cache:break
   hit+=512;cache.move_to_end(key)
  hits.append(hit)
  for i,h in enumerate(r['hash_ids'][:r['input_length']//512]):
   key=(i,h);cache[key]=None;cache.move_to_end(key)
   if len(cache)>capacity:cache.popitem(last=False)
 return dict(reused_input_fraction=sum(hits)/sum(r['input_length']for r in rows),
             reused_tokens_per_request_mean=statistics.mean(hits),reused_tokens_per_request_p50=pct(hits,.5),
             reused_tokens_per_request_p95=pct(hits,.95),capacity_blocks=capacity)

def estimate(path,rows=None):
 if rows is None:rows=[json.loads(line)for line in path.open()]
 assert rows
 stamps=[r['timestamp']for r in rows];assert stamps==sorted(stamps),'Arrival order changed'
 assert all(len(r['hash_ids'])*512>=r['input_length']for r in rows),'Incomplete hash record'
 cohorts=[]
 for start in range(0,len(rows)-63,64):
  group=rows[start:start+64];keys=[(i,h)for r in group for i,h in enumerate(r['hash_ids'][:r['input_length']//512])]
  cohorts.append((len(keys)-len(set(keys)))*512)
 total_blocks=sum(r['input_length']//512 for r in rows)
 result=dict(requests=len(rows),window_ms=max(stamps)-min(stamps),input_tokens=sum(r['input_length']for r in rows),
             input_mean=statistics.mean(r['input_length']for r in rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             ideal_unbounded=simulate(rows,total_blocks+1),models={})
 for name,bpt in MODELS.items():
  result['models'][name]=dict(bytes_per_token=bpt,lru8GiB=simulate(rows,(8<<30)//(512*bpt)),
    hypothetical_64_request_cohort_gross_shared_GiB=dict(median=pct(cohorts,.5)*bpt/(1<<30),p95=pct(cohorts,.95)*bpt/(1<<30)),
    extra_shared_bytes_over_existing_full_block_sharing=0,extra_prefill_tokens_avoided_over_same_prefix_policy=0)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();assert out.is_relative_to('/workspaces/hw');out.mkdir(exist_ok=True)
 result=dict(diagnostic=True,source_revision=REV,boundary=__doc__,traces={})
 for name in ['conversation_trace.jsonl','toolagent_trace.jsonl']:
  path=out/name
  if not path.exists():
   with urllib.request.urlopen(URL+name,timeout=30)as remote:path.write_bytes(remote.read(20<<20))
  result['traces'][name]=estimate(path)
  eligible=[json.loads(line)for line in path.open()if line.strip()]
  eligible=[r for r in eligible if r['input_length']+r['output_length']<=8192]
  result['traces'][name]['within_plan_context_8192']=estimate(path,eligible)
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
