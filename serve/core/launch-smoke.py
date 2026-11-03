#!/usr/bin/env python3
"""Use serve's real HTTP/TCP gate/timing; change one private QMD field only."""
import argparse,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--skip-invalidate',type=int,choices=[0,472,473,474,475,477],default=0);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
repo=Path(__file__).resolve().parents[2]
# The producer owns all launch flags and GPU timing. Append one documented
# QMD bit to its constructed kernel command, without forking the launch path.
target=repo/'serve/gpu-l1/production/run.py';source=target.read_text()
needle="for d in DEVICES:cmd+=['-device','vfio-pci,host='+d]"
assert needle in source
source=source.replace(needle,"cmd[cmd.index('-append')+1]+=' modelos_core_skip_invalidate=%d'\n"%a.skip_invalidate+needle)
sys.argv=[str(target),'--root',a.root,'--launch','cached','--command-memory','vram','--metadata','copy','--repeats',str(a.repeats),'--gpu-timestamps']
exec(compile(source,str(target),'exec'),{'__file__':str(target),'__name__':'__main__'})
