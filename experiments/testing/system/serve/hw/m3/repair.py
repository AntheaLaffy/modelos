#!/usr/bin/env python3
"""Repair a partial producer pair without recopying its valid large tape."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import capture,boot_run
def run(job):
 result=dict(pass_=False,start=time.time(),diagnostic=True,checkpoint_a=False)
 try:
  previous=Path(json.loads((job/'capture-input.json').read_text())['capture'])
  producer=job/'capture';producer.mkdir()
  built=json.loads(capture.BUILD.read_text());old=json.loads((previous/'a/done.json').read_text())
  same=built.get('pass_')and old.get('pass_')and old.get('kernel_sha256')==built.get('kernel_sha256')
  same=same and hashlib.sha256(Path(built['kernel']).read_bytes()).hexdigest()==built['kernel_sha256']
  if same:
   assert(previous/'a/tape.bin').stat().st_size==int(old['capture']['bytes'])
   (producer/'a').symlink_to(previous/'a',target_is_directory=True)
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(capture.HERE/'capture.py'),'guest',str(producer/'b')],check=True)
   row=json.loads((producer/'b/done.json').read_text())
   if not row['pass_']:
    sys.path.insert(0,str(capture.REPO/'serve/hw'));import remap
    if row['vendor_after']!='0xffff':
     try:result['health']=remap.health(job)
     except BaseException:
      capture.STOP.write_text('hw M3 replacement capture stock CUDA health failed; last guest '+str(producer/'b')+'\n');raise
    raise RuntimeError('Replacement capture failed: '+str(row))
   subprocess.run([sys.executable,str(capture.HERE/'diff.py'),str(producer/'a/tape.bin'),str(producer/'b/tape.bin'),'--output',str(producer/'comparison.json')],check=True)
   result['reused_first_capture']=True
  else:
   capture.run(producer);assert json.loads((producer/'done.json').read_text())['pass_']
  candidate=job/'candidate';candidate.mkdir()
  boot_run.save(candidate/'capture-input.json',dict(capture=str(producer)))
  boot_run.run(candidate);row=json.loads((candidate/'done.json').read_text())
  result.update(pass_=row['pass_'],checkpoint_a=row.get('checkpoint_a',False),candidate=row)
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();boot_run.save(job/'done.json',result)
if __name__=='__main__':run(Path(sys.argv[2]))
