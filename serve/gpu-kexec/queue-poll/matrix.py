#!/usr/bin/env python3
"""Continue the single admitted matrix after the real preflight finishes."""
from pathlib import Path
import subprocess,sys,time,json,random
here=Path(__file__).resolve().parent;b=Path('/workspaces/kexec/queue-poll');first=b/'matrix/linux-original-3/result.json'
while not first.exists():time.sleep(1)
if not json.loads(first.read_text()).get('pass'):raise SystemExit('Real preflight failed; inspect preserved evidence before another guest')
cells=[(os,variant,n)for os in ['modelos','linux']for variant in ['original','leader']for n in [1,2,3]if(os,variant,n)!=('linux','original',3)]
random.Random(20261102).shuffle(cells)
(b/'run-order.json').write_text(json.dumps([('linux','original',3),*cells],indent=2)+'\n')
for os,variant,n in cells:
 out=b/'matrix'/f'{os}-{variant}-{n}'
 assert not out.exists(),out
 with (b/f'{os}-{variant}-{n}.log').open('w')as log:
  result=subprocess.run([sys.executable,str(here/'run.py'),os,'eager','--variant',variant,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
 print(os,variant,n,'exit',result.returncode,flush=True)
 if result.returncode:raise SystemExit(result.returncode)
with (b/'summary.json').open('w')as f:subprocess.run([sys.executable,str(here/'analyze.py'),str(b/'matrix')],stdout=f,check=True)
print('FULL MATRIX COMPLETE',flush=True)
