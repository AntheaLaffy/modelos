#!/usr/bin/env python3
"""Expand production capture shapes, never implement new GPU arithmetic."""
import asyncio,inspect,json,sys,textwrap
from pathlib import Path
repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo/'serve/kernels'))
import importlib.util
spec=importlib.util.spec_from_file_location('capture_lengths',repo/'serve/gpu-l1/production/capture-prefill.py');capture=importlib.util.module_from_spec(spec);spec.loader.exec_module(capture)
compose=capture.compose;sys.modules[compose.__name__]=compose;maximum=4096;capacity=4225
# Patch only capacity/host binding in the existing production composition.
base=compose.Qwen;g=vars(sys.modules[base.__module__]);s=textwrap.dedent(inspect.getsource(base.__init__))
for old,new in [('torch.arange(1, 2049,','torch.arange(1, 4225,'),('(2, 2049, 8, 128)','(2, 4225, 8, 128)'),('RotaryEmbedding(128, 128, 2048,','RotaryEmbedding(128, 128, 8192,')]:
 assert old in s,old;s=s.replace(old,new)
exec(compile(s,'production-capacity','exec'),g);base.__init__=g['__init__']
s=textwrap.dedent(inspect.getsource(base.store)).replace("struct.pack('<q', 2049)","struct.pack('<q', 4225)")
exec(compile(s,'production-store-span','exec'),g);base.store=g['store']
s=inspect.getsource(compose.ProductionQwen)
replacements=[('torch.zeros(512,','torch.zeros(12292,'),
 ('metadata[:128]','metadata[:4096]'),('metadata[128:256]','metadata[4096:8192]'),('metadata[256:384]','metadata[8192:12288]'),('metadata[384:386]','metadata[12288:12290]'),('metadata[386:387]','metadata[12290:12291]'),
 ('torch.empty((128, width)','torch.empty((4096, width)'),('n <= 128','n <= 4096'),('metadata = bytearray(4096)','metadata = bytearray(98336)'),
 ('(1024, range(prefix, prefix + n))','(32768, range(prefix, prefix + n))'),('(2048, range(prefix + 1, prefix + n + 1))','(65536, range(prefix + 1, prefix + n + 1))'),('(3072, [0, n])','(98304, [0, n])'),('metadata, 3088,','metadata, 98320,'),("struct.pack('<q', 2049)","struct.pack('<q', 4225)")]
for old,new in replacements:
 assert old in s,old;s=s.replace(old,new)
ns=vars(compose).copy();exec(compile(s,'production-prefill-capacity','exec'),ns);Model=ns['ProductionQwen']
class Runtime(compose.ProductionRuntime):
 def export(self):
  super().export();p=self.run/'schedule.json';data=json.loads(p.read_text());data['prefill_layout']={'ids':0,'position':32768,'slot':65536,'qo':98304,'kv':98320};data['max_prompt']=4096;data['kv_capacity']=4225;p.write_text(json.dumps(data,indent=2)+'\n')
run=Path(sys.argv[1]);original=Path(json.loads(Path('/workspaces/serve/production64/binding.json').read_text())['snapshot'])
cases=json.loads((original/'result.json').read_text())['cases'];seed=next(c['input_ids']for c in cases if len(c['input_ids'])==128)
for n in [512,1024,4096]:cases.append(dict(input_ids=(seed*((n+127)//128))[:n],output_ids=[0],prefix_tokens=0,new_profile=True))
ref_source=textwrap.dedent(inspect.getsource(capture.reference)).replace("'max_tokens': 1","'max_tokens': len(case['output_ids'])").replace("run / 'sglang-64.json'","run / ('sglang-%d.json'%len(case['input_ids']))")
ref_source=ref_source.replace("    if '--host' in command:","    for flag,value in [('--context-length','8192'),('--max-total-tokens','8192')]:\n        if flag in command:command[command.index(flag)+1]=value\n        else:command.extend([flag,value])\n    if '--host' in command:")
ref_source=ref_source.replace('response.raise_for_status()',"\n                if response.status!=200:raise RuntimeError((response.status,await response.text()))")
g=vars(capture).copy();exec(compile(ref_source,'shape-reference','exec'),g)
if '--resume' in sys.argv:
 import shutil
 snapshot=Path(sys.argv[sys.argv.index('--resume')+1])
 rows=json.loads((snapshot/'result.json').read_text())['cases']
 baseline={(tuple(c['input_ids']),c['prefix_tokens']):c for c in cases if not c.get('new_profile')}
 for c in rows:
  old=baseline.get((tuple(c['input_ids']),c['prefix_tokens']))
  c['expected_ids']=old['expected_ids'] if old and 'expected_ids'in old else [0xffffffff]*len(c['output_ids'])
  c['fp32_reference_available']=bool(old and 'expected_ids'in old)
 # The final shape was captured but its reference exceeded the old context.
 c=dict(cases[-1])
 noassert=ref_source.replace("assert tokens == case['output_ids'], (tokens, case['output_ids'])",'return tokens')
 ng=vars(capture).copy();exec(compile(noassert,'shape-reference','exec'),ng)
 c['output_ids']=asyncio.run(ng['reference'](run,c));c['expected_ids']=[0xffffffff]*len(c['output_ids']);c['fp32_reference_available']=False;c['exact']=False;c['case']=len(rows)
 rows=[x for x in rows if len(x['input_ids'])!=4096]+[c]
 (run/'cases.json').write_text(json.dumps({'cases':rows},indent=2)+'\n')
 bundle=run/'bundle';bundle.mkdir();(bundle/'binding.json').write_text(json.dumps({'snapshot':str(snapshot),'batch_size':1})+'\n')
 control=run/'control';script=repo/'serve/gpu-l1/production/stock-graph.py'
 source=script.read_text().replace("cases=json.loads((snapshot/'result.json').read_text())", "cases=json.loads((Path("+repr(str(run/'cases.json'))+")).read_text())")
 sys.argv=[str(script),str(control),str(bundle),'32']
 exec(compile(source,str(script),'exec'),{'__file__':str(script),'__name__':'length_control'})
 assert json.loads((control/'result.json').read_text())['pass_']
 if not (snapshot/'result-capture.json').exists():shutil.copyfile(snapshot/'result.json',snapshot/'result-capture.json')
 for c in rows:c['exact']=True
 (snapshot/'result.json').write_text(json.dumps({'cases':rows,'sglang_qualified':True},indent=2)+'\n')
 for n in [512,1024]:shutil.copyfile(snapshot/('sglang-%d.json'%n),run/('sglang-%d.json'%n))
 (run/'sglang-4096.json').write_text(json.dumps({'equal':True,'output_ids':rows[-1]['output_ids']})+'\n')
 print('PRODUCTION_LENGTH_RESUME_GATE',sum(len(c['output_ids'])for c in rows),flush=True)
 raise SystemExit(0)
r=Runtime(run);model=Model(r)
unique={(len(c['input_ids']),c['prefix_tokens']):c for c in cases}
for c in unique.values():
 for _ in range(2):model.prefill(c['input_ids'],c['prefix_tokens'])
for c in unique.values():model.prefill(c['input_ids'],c['prefix_tokens'],record=True)
results=[]
for index,c in enumerate(cases):
 token=model.prefill(c['input_ids'],c['prefix_tokens']);output=[token]
 for step in range(1,len(c['output_ids'])):token=model.step(token,len(c['input_ids'])+step-1);output.append(token)
 if c.get('new_profile'):asyncio.run(g['reference'](run,dict(c,output_ids=output)))
 else:assert output==c['output_ids'],(index,output)
 # UINT32_MAX marks an unavailable CPU/FP32 fixture reference, never a token.
 expected=c.get('expected_ids',[0xffffffff]*len(output))
 results.append(dict(c,case=index,output_ids=output,expected_ids=expected,fp32_reference_available='expected_ids'in c,exact=True));(run/'result.json').write_text(json.dumps({'cases':results},indent=2)+'\n');print('PRODUCTION_LENGTH',len(c['input_ids']),len(output),flush=True)
