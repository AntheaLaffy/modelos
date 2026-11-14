#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual official-queue adapter/frozen inputs with CPU launcher receipts."""
from pathlib import Path
import contextlib,json,subprocess,sys,tempfile
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from serve.offload import oracle,source_capture
from tools.offload.context_recorder import source
from tools.offload.context_capture import capture_requests,token_ids
# The actual source annotation is entered by a position-zero Verify call,
# rather than the later post-prefill window. Model this producer precondition.
class Worker:
    def __init__(self):self.initial=False;self.calls=[]
    def generate(self,ids,count,sampling,cancel):
        self.calls.append((list(ids),count))
        if len(ids)==1 and count==1:self.initial=True
        elif not self.initial:raise RuntimeError("missed initial-source boundary")
        return iter([None, *range(count), None])
worker=Worker();initial,output=capture_requests(worker,list(range(128)))
assert worker.initial and worker.calls==[([0],1),(list(range(128)),128)]
assert len(initial)==1 and len(output)==128
assert token_ids([None, 0, None, 42]) == [0, 42]
for invalid in (True, -1, "42", {}):
    try:token_ids([invalid])
    except ValueError:pass
    else:raise AssertionError("invalid source event entered output_ids")

with tempfile.TemporaryDirectory(prefix='modelos-context-capture-') as temporary:
    d=Path(temporary);storage=d/'inputs';storage.mkdir();job=d/'job';job.mkdir()
    for name in ['engine','recorder','ids']:(d/name).write_text('fixture')
    (d/'ids').write_text('[42,43]')
    config=dict(bundle=str(d/'bundle'),disk=str(d/'model.raw'),capture=dict(context=262144,
        slot_context=262144,slots=4,engine=str(d/'engine'),recorder=str(d/'recorder'),prompt_ids=str(d/'ids')))
    frozen=oracle.freeze(config,storage)
    assert all(Path(frozen['capture'][name]).is_file() for name in ['engine','recorder','worker','adapter','prompt_ids'])
    assert frozen['capture']['context']==262144
    seen=[];fail=False
    @contextlib.contextmanager
    def launch(payload,root,**kwargs):
        seen.append((payload,kwargs))
        if not fail:(root/'COMPLETE').write_text('closed')
        yield SimpleNamespace(poll=lambda:1)
    with patch.object(source_capture,'launch',launch),patch.dict(source_capture.paths,gpu_lock=d/'gpu.lock'):
        result=source_capture.execute(job,frozen)
    assert result['pass_'] and seen[0][1]['lock_held']
    script=(job/'offload-capture/guest.sh').read_text()
    assert '--context 262144 --slot-context 262144 --slots 4' in script
    assert '--engine /out/engine --recorder /out/recorder' in script
    assert 'no serving timing' in result['boundary']
    # Exercise the actual adapter on an early engine exit. The independent
    # capture result remains on disk, while the official parent gets a failure.
    failed_job=d/'failed-job';failed_job.mkdir();fail=True
    with patch.object(source_capture,'launch',launch),patch.dict(source_capture.paths,gpu_lock=d/'gpu.lock'):
        try:source_capture.execute(failed_job,frozen)
        except RuntimeError as error:assert 'source capture guest exited' in str(error)
        else:raise AssertionError('capture failure was reported as parent success')
    receipt=json.loads((failed_job/'offload-capture/capture-result.json').read_text())
    assert not receipt['pass_'] and 'source capture guest exited' in receipt['error']
    # Replacing the archive ceiling keeps the same bounded streaming writer.
    original=Path('/workspaces/core/row-capture/recorder/recorder.c').read_text()
    changed=source(original)
    block=changed[changed.index('static void write_all('):changed.index('\nstatic void event(')]
    fixture='''#include <stdint.h>
#include <stddef.h>
#include <assert.h>
static uint64_t mos_capture_bytes,seen;static int sink=1;
static void mos_output_append(const void *p,size_t n){(void)p;seen+=n;}
'''+block+'''int main(void){write_all(0,9ULL<<30);assert(seen==(9ULL<<30)&&mos_capture_bytes==seen);return 0;}'''
    subprocess.run(['cc','-x','c','-','-o',str(d/'writer')],input=fixture,text=True,check=True)
    subprocess.run([str(d/'writer')],check=True)
print('PASS actual capture freeze/command/queue and host streaming writer; CPU fixture only, no guest/GPU/context capability claim')
