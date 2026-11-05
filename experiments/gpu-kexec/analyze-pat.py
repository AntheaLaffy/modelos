#!/usr/bin/env python3
"""Summarize real copy intervals and boot-state observations; no synthetic data."""
import csv,json,re,statistics,sys
from pathlib import Path
base=Path(sys.argv[1] if len(sys.argv)>1 else '/workspaces/kexec/pat-transfer/matrix')
rows=[]
for variant in ('original','fixed'):
 for p in sorted((base/variant).glob('block-*/*/result.json')):
  d=json.loads(p.read_text());text=(p.parent/'boot.log').read_text(errors='replace')
  target=text.split('KEXEC_EXEC_BEGIN')[-1]
  def one(pattern):
   m=re.search(pattern,target);assert m,(p,pattern);return m
  copy=one(r'KEXEC_WEIGHT_COPY bytes=(\d+) elapsed_ns=(\d+)')
  def fields(name):
   return dict(x.split('=',1)for x in one(r'KEXEC_CACHE_MAPPING name='+name+r' ([^\n\r]+)')[1].split())
  src,dst=fields('source'),fields('weights')
  assert d['pass'] and d['payload_pass'] and d['actual_token']==d['reference_token']==59039,p
  assert d['qemu_exit']==0 and not d['needs_host_reboot'],p
  assert all(v['driver']=='vfio-pci'for v in d['after'].values()),p
  assert int(copy[1])==1192235008 and src['type']=='6',p
  assert dst['mtrr_ret']==src['mtrr_ret']=='0',p
  assert int(dst['level'])>0 and int(src['level'])>0 and dst['pat_ret']==src['pat_ret']=='0',p
  assert 'cpl=0 mm=none'in target and 'pid1_mm=none'in target,p
  mode=d['mode'];assert 'kho_boot='+('1'if mode=='k1'else '0') in target,p
  if mode=='k1':
   assert 'REFERENCE_COMPUTE_PASS words=32'in text and 'cuCtxDestroy_v2(ctx) status=0'in text,p
   assert 'KEXEC_NVIDIA_SHUTDOWN keep=0'in text and not d['producer_flr_observed'],p
  seconds=int(copy[2])*1e-9
  rows.append(dict(variant=variant,mode=mode,block=p.parent.parent.name,run=str(p.parent),copy_seconds=seconds,gib_per_second=int(copy[1])/2**30/seconds,host_first_token_seconds=d['first_token_seconds'],target_first_token_seconds=float(one(r'\[\s*([\d.]+)\]\s*KEXEC_FIRST_TOKEN')[1]),pat=dst['pat'],pat_enabled=dst['pat_enabled'],dst_index=dst['index'],dst_pat_type=dst['type'],wc_bits=dst['wc_bits'],token=d['actual_token']))
assert len(rows)==12,len(rows)
for v in ('original','fixed'):
 for m in ('cold','k1'):assert sum(r['variant']==v and r['mode']==m for r in rows)==3,(v,m)
writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
print('\nvariant mode n copy_median_s copy_min_s copy_max_s host_first_token_median_s',file=sys.stderr)
for v in ('original','fixed'):
 for m in ('cold','k1'):
  rs=[r for r in rows if r['variant']==v and r['mode']==m];xs=[r['copy_seconds']for r in rs]
  print(v,m,len(rs),f'{statistics.median(xs):.9f}',f'{min(xs):.9f}',f'{max(xs):.9f}',f'{statistics.median(r["host_first_token_seconds"]for r in rs):.6f}',file=sys.stderr)
