#!/usr/bin/env python3
"""Prepare and run one resident candidate; always notify the lane waker.

The end marker covers preparation, local-image activation and the HTTP/quality
suite. A failed preparation must wake the lane just like a failed guest.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--quant',choices=('UD-Q3_K_XL','IQ3_S','IQ3_XXS','IQ2_XS'),default='UD-Q3_K_XL')
p.add_argument('--end-marker',type=Path,required=True)
a=p.parse_args()
assert a.end_marker.resolve().is_relative_to('/workspaces/build/core-strata/jobs')
a.end_marker.parent.mkdir(parents=True,exist_ok=True)
assert not a.end_marker.exists(),'use a fresh end marker'
code=Path(__file__).resolve().parent
state=Path('/workspaces/build/core-strata')
active=None;stage='prepare';result=1;error=None

def interrupted(signum,frame):
    if active is not None and active.poll() is None:os.killpg(active.pid,signal.SIGTERM)
    raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
try:
    stages=[('prepare',[str(code/'strata-lowbit-prepare.py'),'--quant',a.quant]),
            ('resident-http-quality',[str(code/'strata-resident-next.py'),'--model-config',
             str(Path('/workspaces/models/strata-resident')/a.quant.lower()/'model-config.json')])]
    for stage,command in stages:
        active=subprocess.Popen(['python3',*command],start_new_session=True)
        result=active.wait()
        active=None
        if result:break
except BaseException as exc:
    error=repr(exc)
    result=result or 1
    raise
finally:
    try:
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM);active.wait(timeout=60)
    finally:
        marker=dict(quant=a.quant,stage=stage,returncode=result,error=error,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        tmp=a.end_marker.with_suffix('.new')
        tmp.write_text(json.dumps(marker)+'\n');os.replace(tmp,a.end_marker)
raise SystemExit(result)
