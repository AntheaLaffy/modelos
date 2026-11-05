#!/usr/bin/env python3
"""Adapt segmented Strata references to the existing same-VA image compiler.

Indices name original recording payloads, zero pages, or immutable file
references. No model bytes are copied into a second memory image. This builds
metadata only; native alias restore and live CPU execution have separate gates.
"""
import argparse
import atexit
import importlib.util
import json
from pathlib import Path
import struct
import sys

FILE_REFERENCE = 1 << 63
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--end-marker', type=Path)
a = p.parse_args()
state = Path('/workspaces/build/core-strata')
assert a.run.resolve().is_relative_to(state/'runs')
ok = False
if a.end_marker:
    assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
    def finish():
        tmp = a.end_marker.with_suffix('.new')
        tmp.write_text(json.dumps(dict(returncode=0 if ok else 1, run=str(a.run)))+'\n')
        tmp.replace(a.end_marker)
    atexit.register(finish)
gate = json.loads((a.run/'capture-gate.json').read_text())
assert gate['records'].get('9', 0) == 0
capture = a.run/'capture'
assert not (capture/'image.json').exists(), 'keep the accepted metadata; do not overwrite it'
root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'serve/gpu-l1'))
spec = importlib.util.spec_from_file_location('image_state', root/'serve/kernels/image-state.py')
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)
original_records = compiler.records
files, roles, graphs, tiers, windows, plan_bindings = {}, [], [], [], [], []
contexts=[];commits=[];mtp=[]
model_memory={};model_memory_snapshots={}
checkpoint_number = 0
active_label = None

def adapted_records(path):
    global checkpoint_number, active_label
    assert path.stat().st_size == gate['bytes']
    for record in original_records(path):
        kind = record['kind']
        if kind == 46:
            assert record['a'] not in files
            files[record['a']] = dict(path=record['data'].decode(), bytes=record['b'])
        elif kind in (47, 48):
            assert record['result'] in files and not record['error'] and len(record['data']) == 16
            offset, page_hash = struct.unpack('<QQ', record['data'])
            assert offset <= files[record['result']]['bytes']-4096 and record['c'] % 4096 == 0
            # The original frame retains file ID, file offset and the hash
            # checked against the real CPU/GPU bytes. Its payload is the index
            # target, distinguished from a raw-byte payload by the top bit.
            record = dict(record, kind=8, payload=FILE_REFERENCE | record['payload'])
        elif kind == 49:
            assert record['c'] in (1, 2, 3)
            roles.append(dict(seq=record['seq'], cpu=record['a'], bytes=record['b'],
                              role=record['c'], name=record['data'].decode()))
        elif kind == 50:
            assert record['a']<48 and record['b']==512 and record['c']==20
            assert len(record['data'])==(20+512*3)*8 and not record['result'] and not record['error']
            words=struct.unpack('<'+str(20+512*3)+'Q',record['data'])
            tiers.append(dict(seq=record['seq'],layer=record['a'],shape=list(words[:20]),
                experts=[dict(ram=words[20+3*i],gpu=words[21+3*i],slot=struct.unpack('<q',struct.pack('<Q',words[22+3*i]))[0]) for i in range(512)]))
        elif kind == 54:
            assert len(record['data'])==28*8 and record['c'] in (0,1) and not record['result'] and not record['error']
            windows.append(dict(seq=record['seq'],owner=record['a'],graph=record['b'],phase=record['c'],
                                info=list(struct.unpack('<28Q',record['data']))))
        elif kind == 55:
            assert len(record['data'])==20*8 and not record['error']
            plan_bindings.append(dict(seq=record['seq'],layer=record['a'],tokens=record['b'],top=record['c'],
                                      step=record['result'],info=list(struct.unpack('<20Q',record['data']))))
        elif kind == 56:
            assert record['b']==16 and len(record['data'])==128 and not record['result'] and not record['error']
            contexts.append(dict(seq=record['seq'],owner=record['a'],info=list(struct.unpack('<16Q',record['data']))))
        elif kind == 59:
            assert len(record['data'])==64 and record['c'] in (0,1) and not record['result'] and not record['error']
            commits.append(dict(seq=record['seq'],owner=record['a'],graph=record['b'],phase=record['c'],info=list(struct.unpack('<8Q',record['data']))))
        elif kind == 60:
            assert len(record['data'])==320 and record['c'] in (0,1) and not record['result'] and not record['error']
            mtp.append(dict(seq=record['seq'],owner=record['a'],graph=record['b'],phase=record['c'],info=list(struct.unpack('<40Q',record['data']))))
        elif kind == 57:
            assert record['a'] and record['c'] in (0,1) and record['result'] in (0,1) and not record['error'] and not record['data']
            key=(record['c'],record['a'])
            if record['result']:
                assert record['b']>0
                model_memory[key]=dict(seq=record['seq'],host=record['c'],address=record['a'],bytes=record['b'])
            else:model_memory.pop(key,None)
        elif kind in (43, 44):
            graphs.append(dict(kind=kind, seq=record['seq'], graph=record['a'],
                               key_a=record['b'], key_b=record['c'], payload=record['payload'],
                               bytes=len(record['data'])))
        elif kind == 42 and len(record['data']) != 8:
            # The base recorder uses 42 for USERD binding; the Strata adapter
            # also records graph-launch boundaries with an empty payload.
            continue
        if kind == 7:
            checkpoint_number += 1
            active_label = record['data'].decode() + '-' + str(checkpoint_number)
            record = dict(record, data=active_label.encode())
        elif kind == 27:
            assert active_label and active_label.rsplit('-', 1)[0] == record['data'].decode()
            record = dict(record, data=active_label.encode())
            model_memory_snapshots[active_label]=list(model_memory.values())
        yield record

compiler.records = adapted_records
image = compiler.compile_state(capture)
expected=10+gate['mtp_transactions'] if gate.get('window_target')=='mtp' else 8 if gate.get('window_target')=='prefill-decode' else 6 if gate.get('model_initial_checkpoint') else 5 if gate.get('window') else 3
assert len(image['checkpoints']) == expected and not image['gaps']
if windows:
    assert len(windows) in (2,4,6) and [w['phase'] for w in windows]==[0,1]*(len(windows)//2)
    snapshots=[s for s in image['checkpoints'] if s['label'].startswith('strata-window-')]
    assert len(snapshots)==len(windows)
    for w,s in zip(windows,snapshots):
        assert w['seq']<s['seq']
        w['checkpoint']=s['label']
    assert len(plan_bindings)==gate['window_steps']
if mtp:
    snapshots=[s for s in image['checkpoints'] if s['label'].startswith('strata-mtp-')]
    assert len(snapshots)==len(mtp) and len(mtp)>=4 and len(mtp)%2==0
    for transaction,snapshot in zip(mtp,snapshots):
        assert transaction['seq']<snapshot['seq']
        transaction['checkpoint']=snapshot['label']
image.update(format='modelos-strata-state-v1', file_reference_tag=FILE_REFERENCE,
             files=files, host_roles=roles, production_graphs=graphs, tier_maps=tiers,
             windows=windows, plan_bindings=plan_bindings,window_contexts=contexts,window_commits=commits,mtp_transactions=mtp,model_memory=model_memory_snapshots,
             boundary=gate['boundary']+'; same-VA metadata only, no native replay claim')
(capture/'image.json').write_text(json.dumps(image, indent=2)+'\n')
print('STRATA_STATE', len(files), 'file identities,', len(roles), 'host roles;',
      len(image['checkpoints']), 'checkpoints; original payloads retained', flush=True)
ok = True
