"""Request the unchanged source engine under read-only layer observation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import threading


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec',type=Path)
    a=p.parse_args();c=json.loads(a.spec.read_text())
    sys.path[:0]=[c['source'],str(Path(c['source'])/'tools')]
    from serve.server import StrataEngine
    root=Path('/out')
    helper=Path(c['checkout'])/'kernels/capture/offload/cpu_layers_gdb.py'
    gdb_script=root/'cpu-layers.gdb'
    gdb_script.write_text('set pagination off\nset confirm off\nset logging file /out/cpu-gdb.log\n'
        'set logging overwrite on\nset logging redirect on\nset logging enabled on\n'
        'set print thread-events off\nset breakpoint pending on\nset disable-randomization off\n'
        # libcuda probes with SIGTRAP when a debugger is attached: one run
        # stopped 73124 times at two alternating addresses, wrote 8.9 MB of log
        # over 9p, and soft-locked the guest inside ptrace_check_attach three
        # times, so Strata never reached READY in 900 s. `pass` is wrong too:
        # the program installs no handler, so passing it terminates the
        # process at startup. Swallow the probe: no stop, no print, no delivery.
        'handle SIGSEGV nostop noprint pass\nhandle SIGBUS nostop noprint pass\n'
        'handle SIGTRAP nostop noprint nopass\nunset environment PYTHONHOME\n'
        'set environment LD_LIBRARY_PATH '+c['component']+':/usr/lib\n'
        'set environment LD_PRELOAD '+c['recorder']+'\n'
        'set environment MODELOS_STRATA_CAPTURE_WINDOW 1\n'
        'set environment MODELOS_STRATA_WINDOW_TARGET rows\n'
        'python\nexec(compile(open('+repr(str(helper))+').read(),'+repr(str(helper))+',"exec"))\nrun_original()\nend\n')
    debugger=Path('/tmp/cpu-tools')
    command=[str(debugger/'lib/x86_64-linux-gnu/ld-linux-x86-64.so.2'),
        '--library-path',str(debugger/'lib/x86_64-linux-gnu'),str(debugger/'bin/gdb'),
        '--data-directory='+str(debugger/'share/gdb'),'-q','-nx','-batch','-x',str(gdb_script),
        '--args',c['engine']]
    wrapper=root/'debug-engine'
    wrapper.write_text('#!/bin/sh\nexec '+shlex.join(command)+' "$@"\n')
    wrapper.chmod(0o755)
    configuration=json.loads((root/'source_configuration').read_text())
    args=list(configuration['args'])
    for i,arg in enumerate(args):
        if arg == '--expert-profile':args[i+1]=str(Path(c['source'])/'data/expert-profile.bin')
    env=dict(os.environ,PYTHONHOME=str(debugger),MODELOS_CPU_OBSERVER=c['recorder'],STRATA_OFFLINE='1',
        STRATA_MTP_PREFILL_SYNC='1',
        STRATA_SLOT_COPY_DIRECT='1',STRATA_SLOT_COPY_BATCHSYNC='1',STRATA_SLOT_CKPT_MOVE='1',
        STRATA_QSA_SLOTS='1',STRATA_ROUTE_TAIL_SKIP='0',STRATA_RESIDENT_HEADROOM_GIB='0.5')
    for key in ['LD_PRELOAD','MODELOS_IMAGE_CAPTURE','L1_TRACE_DEVICE']:env.pop(key,None)
    request=json.loads((root/'request_source').read_text())
    engine=StrataEngine(str(wrapper),args,cwd='/out',log='/out/engine.log',env=env)
    try:
        (root/'loaded.json').write_text(json.dumps(engine.info,indent=2)+'\n')
        outputs=[]
        for value in engine.generate(request['input_ids'],len(request['output_ids']),
                {'temperature':0,'seed':42},threading.Event()):
            if value is not None:
                if type(value) is not int or value<0:raise ValueError('Invalid original token event')
                outputs.append(value)
        if len(outputs) != len(request['output_ids']):raise ValueError('Source request did not finish')
        (root/'request.json').write_text(json.dumps(dict(input_ids=request['input_ids'],output_ids=outputs,
            retained_output_ids=request['output_ids'],token_agreement=outputs==request['output_ids'],
            boundary='Untimed diagnostic observation, not a benchmark result'),indent=2)+'\n')
    finally:engine.close()
    observed=json.loads((root/'cpu-layers/result.json').read_text())
    if len(observed['windows']) != 3 or not all(w['complete'] for w in observed['windows']):
        raise ValueError('Original per-layer observation did not finish all three windows')
    (root/'COMPLETE').write_text('original request and three layer windows closed\n')

if __name__=='__main__':main()
