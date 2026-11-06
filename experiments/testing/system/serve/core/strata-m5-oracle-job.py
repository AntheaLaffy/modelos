#!/usr/bin/env python3
"""Get the original full-128 source token oracle; always emit an end marker."""
import argparse,json,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--end-marker',type=Path,required=True);a=p.parse_args()
state=Path('/workspaces/build/core-strata');code=Path(__file__).resolve().parent;ok=False;error=None;run=None
assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
try:
 before=set((state/'runs').iterdir())
 command=['python3',str(code/'strata-guest.py'),'--disk','/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw',
 '--model-config','/workspaces/models/strata-resident/iq3_s/model-config.json','--mode','matrix','--shape','128:128:1',
 '--memory-mib','32768','--resident-required','--headroom-gib','0.5','--prefill','512','--slots','4',
 '--slot-context','8192','--context','8192','--eval-launcher',str(code.parent/'eval/guest.py'),'--timeout','420']
 subprocess.run(command,check=True)
 added=set((state/'runs').iterdir())-before;assert len(added)==1;run=added.pop()
 oracle=json.loads((run/'oracle-128.json').read_text());assert len(oracle['input_ids'])==len(oracle['output_ids'])==128
 (state/'m5-source-oracle.json').write_text(json.dumps(dict(run=str(run),oracle=str(run/'oracle-128.json')))+'\n')
 ok=True
except BaseException as exc:error=repr(exc);raise
finally:
 a.end_marker.write_text(json.dumps(dict(returncode=0 if ok else 1,run=str(run) if run else None,error=error,finished=time.time()))+'\n')
