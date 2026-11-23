#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original annotated Strata: source Image capture, never a serving timing."""
import argparse,json,os,sys,threading
from pathlib import Path

def token_ids(events):
    # StrataEngine yields None while its control loop remains live. A heartbeat
    # is not a generated token and must not enter an output_ids reference.
    output = []
    for event in events:
        if event is None:
            continue
        if type(event) is not int or event < 0:
            raise ValueError("Unexpected source engine token event")
        output.append(event)
    return output

def capture_requests(engine, ids, output_tokens=128, on_bootstrap=None):
    # The initial-source annotation is in Verify at position zero. A normal
    # batched prompt first enters Verify after prefill and misses that boundary.
    # One untimed input/output row captures initialized state before advancing
    # it; the following request supplies the prompt and row Programs.
    bootstrap=token_ids(engine.generate(ids[:1],1,{'temperature':0,'seed':42},threading.Event()))
    if on_bootstrap is not None:
        on_bootstrap(dict(input_ids=ids[:1],output_ids=bootstrap))
    output=token_ids(engine.generate(ids,output_tokens,{'temperature':0,'seed':42},threading.Event()))
    return bootstrap,output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','engine','recorder','model-config','prompt-ids','out','component'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--context',type=int,required=True)
    p.add_argument('--slots',type=int,default=1)
    p.add_argument('--prefill',default='auto')
    p.add_argument('--output-tokens',type=int,default=128)
    p.add_argument('--slot-context',type=int,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(a.source),str(a.source/'tools')]
    from serve.server import StrataEngine
    model=json.loads(a.model_config.read_text())
    paths={k:Path('/model')/v for k,v in model['paths'].items()}
    args=['--pack',str(paths['pack']),'--native',str(paths['native']),
          '--expert-profile',str(a.source/'data/expert-profile.bin'),'--expert-cache','auto',
          '--prefill',a.prefill,'--spec','6','--spec-min-p','0.7','--mtp',str(paths['mtp']),
          '--max-context',str(a.context),'--kv','int8','--no-low-ram',
          '--resident-experts','--eos-ids','2147483647']
    if a.slots > 1:
        args+=['--batch',str(a.slots),'--batch-max-context',str(a.slot_context),'--batch-mtp']
    if 'ple' in paths:args+=['--ple-gguf',str(paths['ple'])]
    capture=a.out/'capture';capture.mkdir()
    env=dict(os.environ,LD_LIBRARY_PATH=str(a.component)+':/usr/lib',STRATA_OFFLINE='1',
             LD_PRELOAD=str(a.recorder),MODELOS_IMAGE_CAPTURE=str(capture),L1_TRACE_DELTA='1',
             MODELOS_STRATA_CAPTURE_WINDOW='1',MODELOS_STRATA_WINDOW_TARGET='rows',
             MODELOS_STRATA_CAPTURE_PREFILL='1',
             MODELOS_STRATA_CAPTURE_MODEL_INITIAL='1',STRATA_MTP_PREFILL_SYNC='1',
             STRATA_SLOT_COPY_DIRECT='1',STRATA_SLOT_COPY_BATCHSYNC='1',STRATA_SLOT_CKPT_MOVE='1',
             STRATA_QSA_SLOTS='1',STRATA_ROUTE_TAIL_SKIP='0',STRATA_RESIDENT_HEADROOM_GIB='3')
    (a.out/'capture-config.json').write_text(json.dumps(dict(engine=str(a.engine),observer=str(a.recorder),
        capture_prefill=True,args=args,
        context=a.context,slot_context=a.slot_context,slots=a.slots,prefill=a.prefill,
        output_tokens=a.output_tokens,
        boundary='original source Image capture only; no native execution, context capability or performance claim'),indent=2)+'\n')
    engine=StrataEngine(str(a.engine),args,cwd=str(a.out),log=str(a.out/'engine.log'),env=env)
    try:
        (a.out/'loaded.json').write_text(json.dumps(engine.info,indent=2)+'\n')
        ids=json.loads(a.prompt_ids.read_text())
        def bootstrap_record(row):
            (a.out/'bootstrap.json').write_text(json.dumps(row,indent=2)+'\n')
        _,output=capture_requests(engine,ids,a.output_tokens,bootstrap_record)
        (a.out/'request.json').write_text(json.dumps(dict(input_ids=ids,output_ids=output),indent=2)+'\n')
    finally:engine.close()
    (a.out/'COMPLETE').write_text('closed\n')
if __name__=='__main__':main()
