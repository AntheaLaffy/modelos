#!/usr/bin/env python3
"""Independent acceptance of the captured and native CUDA graph token streams."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
repo=Path(__file__).resolve().parents[3]
report=repo/'docs/gpu-serve'
reference=json.loads((repo/'docs/minimal-serve/reference.json').read_text())
records={}
for label,stem,pattern in [('stock','l1-graph-qwen-reference',r'GRAPH_QWEN_TOKEN case=(\d+) index=(\d+) got=(\d+) expected=(\d+)'),('modelos','l1-graph-qwen',r'L1_GRAPH_QWEN_TOKEN case=(\d+) index=(\d+) got=(\d+) expected=(\d+)')]:
 manifest=json.loads((report/(stem+'-result.json')).read_text());text=(report/(stem+('-boot.log' if label=='stock' else '.log'))).read_text()
 assert manifest['reference_pass' if label=='stock' else 'pass'] and manifest['qemu_exit']==0
 assert manifest['after']['0000:02:00.0']['vendor']=='0x10de' and not manifest['needs_host_reboot']
 tokens=[tuple(map(int,x)) for x in re.findall(pattern,text)];assert len(tokens)==320
 for case,expected in enumerate(reference['cases']):
  observed=[x for x in tokens if x[0]==case]
  assert [x[1] for x in observed]==list(range(64))
  assert [x[2] for x in observed]==expected['output_ids'] and all(x[2]==x[3] for x in observed)
 if label=='modelos':
  assert '-initrd' not in manifest['command']
  assert 'L1_RM_CONTEXT cpl=0 mm=none' in text and 'pid1_mm=none' in text
  assert 'L1_RM_FREE status=0x00000000' in text and 'nodes=3' in text
 records[label]={'pass':True,'tokens':320,'steps':441,'image_sha256':manifest.get('image_sha256'),'raw':manifest.get('raw_directory',manifest.get('archive'))}
image=json.loads((repo/'serve/gpu-l1/launch/graph-qwen.json').read_text())
assert image['raw_graph_launches']==441
assert image['source_trace_sha256']==json.loads((report/'l1-graph-qwen-reference-result.json').read_text())['trace_sha256']
records['normalized_graph']={'source_trace_sha256':image['source_trace_sha256'],'cubin_sha256':image['cubin_sha256'],'nodes':3,'edges':image['edges'],'typed_fields':image['typed_fields'],'opaque_fields':image['opaque_fields']}
records['pass']=True
(report/'l1-launch-graph-checked.json').write_text(json.dumps(records,indent=2)+'\n')
print('L1_CUDA_GRAPH_INDEPENDENT_PASS stock=320/320 modelos=320/320 steps=441 nodes=3')
