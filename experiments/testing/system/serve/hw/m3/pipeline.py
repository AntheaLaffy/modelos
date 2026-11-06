#!/usr/bin/env python3
"""One lane job: producer pair, then its no-RM candidate; separate GPU holds."""
import json,sys,time
from pathlib import Path
import capture,boot_run
def run(job):
 result=dict(pass_=False,start=time.time(),diagnostic=True,checkpoint_a=False)
 try:
  producer=job/'capture';producer.mkdir();capture.run(producer)
  row=json.loads((producer/'done.json').read_text());result['producer_pass']=row['pass_']
  if not row['pass_']:raise RuntimeError('Producer failed: '+str(row.get('error')))
  candidate=job/'candidate';candidate.mkdir();boot_run.save(candidate/'capture-input.json',dict(capture=str(producer)))
  boot_run.run(candidate);row=json.loads((candidate/'done.json').read_text())
  result.update(pass_=row['pass_'],checkpoint_a=row.get('checkpoint_a',False),candidate=row)
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();boot_run.save(job/'done.json',result)
if __name__=='__main__':run(Path(sys.argv[2]))
