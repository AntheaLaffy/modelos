#!/usr/bin/env python3
"""Independent validation and boundary-explicit multi-CTA decode measurements."""
import argparse,json,re,hashlib,statistics,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'));a=p.parse_args();root=a.repo;docs=root/'docs/gpu-serve';log=(docs/'l1-parallel.log').read_text();result=json.loads((docs/'l1-parallel-result.json').read_text());assert result['pass'] and result['after']['0000:02:00.0']['vendor']=='0x10de' and '-initrd' not in result['command']
ref=json.loads((root/'docs/minimal-serve/reference.json').read_text());shape=json.loads((docs/'l1-parallel-128-reference.json').read_text());modes={};checks={}
for mode in ('graph','persistent'):
 tokens=re.findall(r'L1_PARALLEL_TOKEN mode='+mode+r' case=(\d+) index=(\d+) position=(\d+) got=(\d+) expected=(\d+) cpu_ns=(\d+) submit_ns=(\d+) gpu_ns=(\d+)',log)
 assert len(tokens)==320
 for c,i,pos,got,want,*timing in tokens:assert int(got)==int(want)==ref['cases'][int(c)]['output_ids'][int(i)]
 samples=[tuple(map(int,t[-3:])) for t in tokens if int(t[1])>0];assert len(samples)==315
 match=re.search(r'L1_PARALLEL_MODE_PASS mode='+mode+r' tokens=320 steps=441 decode_steps=315 decode_cpu_ns=(\d+) decode_gpu_ns=(\d+)',log);assert match
 cpu,gpu=map(int,match.groups());assert cpu==sum(x[0] for x in samples) and gpu==sum(x[2] for x in samples)
 other=re.findall(r'L1_PARALLEL_SHAPE_TOKEN mode='+mode+r' index=(\d+) got=(\d+) expected=(\d+) cpu_ns=(\d+) gpu_ns=(\d+)',log);assert len(other)==128
 for i,got,want,*timing in other:assert int(got)==int(want)==shape['cases'][0]['output_ids'][int(i)]
 m=re.search(r'L1_PARALLEL_SHAPE_PASS mode='+mode+r' input=128 output=128 steps=255 prefill_token_by_token=1 ttft_ns=(\d+) decode_steps=127 decode_cpu_ns=(\d+) decode_gpu_ns=(\d+) request_ns=(\d+)',log);assert m
 ttft,dc,dg,rq=map(int,m.groups());assert dc==sum(int(t[3]) for t in other[1:]) and dg==sum(int(t[4]) for t in other[1:])
 modes[mode]={'five_prompts':{'correct_tokens':320,'decode_steps_excluding_first_output':315,'mean_cpu_step_ms':cpu/315e6,'mean_gpu_step_ms':gpu/315e6,'decode_tokens_per_second':315e9/cpu,'median_submit_us':statistics.median(x[1] for x in samples)/1000},'shape_128_128':{'correct_tokens':128,'decode_tokens_per_second':127e9/dc,'drain_inclusive_output_tokens_per_second':128e9/rq,'ttft_ms':ttft/1e6,'request_ms':rq/1e6,'mean_decode_gpu_ms':dg/127e6,'mean_decode_cpu_ms':dc/127e6,'prefill':'token-by-token'}}
# Retain committed baseline text and exact Git provenance, never consume live perf dirt.
revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip();matrix=subprocess.check_output(['git','-C',str(root),'show','HEAD:docs/perf/results/matrix.md'],text=True)
rows=[];heading=''
for row in matrix.splitlines():
 if row.startswith('## '):heading=row
 if row.startswith('| 128/128 | B1 |') and any('/ '+engine+' ' in heading for engine in ('sglang','vllm','trtllm')):rows.append((float(row.split('|')[3].strip()),heading,row))
baseline,baseline_heading,line=max(rows)
winner=max(modes,key=lambda m:modes[m]['shape_128_128']['drain_inclusive_output_tokens_per_second']);rate=modes[winner]['shape_128_128']['drain_inclusive_output_tokens_per_second']
out={'pass':True,'conditions':{'gpu':'RTX 5090 sm_120','guest_mib':result['guest_mib'],'vcpus':result['vcpus'],'ctas':170,'threads_per_cta':256,'warps_per_cta':8,'precision':'checkpoint BF16 weights, CPU-order FP32 FMA/reduction and double-precision exp polynomial','clocks':'unlocked DVFS','batch':1,'logging':'samples buffered, UART output outside measured windows','timing':'in-kernel submission through checked completion; no TCP in this image; model upload excluded','order':'graph then persistent, one acceptance pass per mode; not randomized multi-round SLO qualification'},'modes':modes,'selected_for_this_workload':winner,'comparison':{'perf_matrix_git':revision,'baseline_run':baseline_heading,'baseline_row':line,'baseline_output_tokens_per_second':baseline,'modelos_output_tokens_per_second':rate,'baseline_divided_by_modelos':baseline/rate,'fraction_of_baseline':rate/baseline,'limits':['matching 128/128 request shape and GPU; prompt seeds differ','normal engine BF16/tensor-core arithmetic versus strict FP32-order GEMV here','normal engine batched prefill and HTTP/scheduler boundary versus kernel-internal token-by-token prefill here','one pass here versus three baseline repeats; no OS speedup claim','this optimized image does not yet replace the existing network serving consumer']},'image_sha256':result['image_sha256'],'log_sha256':hashlib.sha256(log.encode()).hexdigest()}
(docs/'l1-parallel-measurements.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('conditions','image_sha256','log_sha256')},indent=2))
