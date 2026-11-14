#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read original retained Programs; prove descriptor provenance, no GPU work."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.offload.prefill_state import q8_cache
original=json.loads(Path('/workspaces/core/mtp-family/family/prefill-state.json').read_text())
with tempfile.TemporaryDirectory(prefix='modelos-checkpoint-descriptor-') as temporary:
    out=Path(temporary)/'state.json'
    command=[sys.executable,str(ROOT/'tools/offload/prefill_state.py')]
    for name in ('executable','qmds','banks','controls'):
        command+=['--'+name,original['source'][name]]
    command+=['--program',original['source']['program'],'--draft-program','mtp-prefill-8','--output',str(out)]
    subprocess.run(command,stdout=subprocess.PIPE,text=True,check=True)
    described=json.loads(out.read_text())
    # All preexisting captured addresses and fields remain byte-for-byte equal.
    for name,value in original.items():
        if name=='qsa':
            assert len(value)==len(described[name])==12
            for before,after in zip(value,described[name]):
                assert all(after[k]==v for k,v in before.items())
                assert (after['kv_heads'],after['head_dim'],after['page_size'])==(2,256,4)
        else:assert described[name]==value,(name,described[name],value)
    draft=described['draft_qsa']
    assert [draft[k] for k in ('k','v','k_scale','v_scale','page_table')]==[
        0x7efe2e400000,0x7efe2e800000,0x7efe2ec00000,0x7efe2ec20000,0x7efe2ec40000]
    assert (draft['kv_heads'],draft['head_dim'],draft['page_size'])==(2,256,4)
    assert draft['format']=='int8-group64-fp16-scale'
    assert draft['source_program']=='mtp-prefill-8' and 'max_cells' not in draft
    transforms=draft['key_transforms'];assert len(transforms)==1
    assert '14fwht256_kernel' in transforms[0]['kernel']
    assert transforms[0]['parameters']==[0x7efe2f0d4c00,0x7efe2f0d4c00,16,0x3d800000]
    # Allocation/rotary extents, position and page-map identity are NOT guessed.
    assert 'consumed position' in draft['boundary']
# Malformed or ambiguous append metadata cannot turn into an invented layout.
for launches in ([],[('19kv_append_q8_kernel',[1]*11)]*2,
                 [('19kv_append_q8_kernel',[1]*9+[65,4])]):
    try:q8_cache(launches)
    except ValueError:pass
    else:raise AssertionError('accepted missing/ambiguous/malformed original append')
print('PASS original retained main/draft descriptor extraction: unchanged main fields, actual paged Q8/FWHT provenance; no capacity/cache/GPU claim')
