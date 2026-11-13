#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measurement regression: graph replay, callbacks and overlapping streams."""
import importlib.util
import json
from pathlib import Path
import tempfile
root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('capture_activity',root/'tools/offload/capture_activity.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[
 dict(event='callback_api',start_ns=1,end_ns=100),
 dict(event='memory_op',bytes=999999,direction='host_to_device'),
 dict(event='graph_node',name='captured_only'),
 dict(event='gpu_kernel',start_ns=10,end_ns=30,graph=2,name='cutlass_gemm'),
 dict(event='gpu_kernel',start_ns=20,end_ns=40,graph=2,name='mmq'),
 dict(event='gpu_kernel',start_ns=45,end_ns=50,graph=2,name='mmq'),
 dict(event='gpu_copy',start_ns=15,end_ns=25,copy_kind=1,bytes=100),
 dict(event='gpu_copy',start_ns=24,end_ns=46,copy_kind=1,bytes=220),
]
with tempfile.TemporaryDirectory(prefix='modelos-activity-') as directory:
 p=Path(directory)/'cupti.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows)+'{broken\n')
 full=m.summarise([p]);assert(full['kernel_activity_count']==3)
 assert(full['gpu_kernel_union_ns']==35 and full['gpu_copy_union_ns']==31)
 assert(full['gpu_copy_kernel_overlap_ns']==26 and full['gpu_activity_union_ns']==40)
 assert(full['complete_copy_bytes']==320 and len(full['malformed_lines'])==1)
 assert(full['graph_kernel_counts']=={'2':3} and 'NOT a prompt' in full['boundary'])
 cut=m.summarise([p],20,40)
 assert(cut['kernel_activity_count']==2 and cut['gpu_kernel_union_ns']==20)
 assert(cut['gpu_copy_kernel_overlap_ns']==20 and cut['clipped_copy_records']==2)
 assert(cut['complete_copy_bytes']==0) # no invented partial byte throughput
 # One file iterator, several windows: independent clipping/counts must match.
 many=m.summarise_many(iter([p]), {'all':(None,None,None),'cut':(20,40,None),'empty':(100,200,None)})
 assert(many['all']==full and many['cut']==cut and many['empty']['kernel_activity_count']==0)
 assert(len(many['empty']['malformed_lines'])==1)
print('PASS GPU activity accounting: no callback double count, graph replay included, overlap and clipping exact')
