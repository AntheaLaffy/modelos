"""Use the same burst-capable host TCP forwarding on both guest controls."""
import os,subprocess
from pathlib import Path

def qemu_environment(run):
    run=Path(run).resolve()
    assert run.is_relative_to('/workspaces'),'QEMU artifacts must stay on the PVC'
    library=run/'forward-backlog.so'
    subprocess.run(['cc','-O2','-shared','-fPIC',str(Path(__file__).with_name('forward-backlog.c')),'-ldl','-o',str(library)],check=True)
    env=dict(os.environ)
    env['LD_PRELOAD']=str(library)+(':'+env['LD_PRELOAD']if env.get('LD_PRELOAD')else'')
    return env
