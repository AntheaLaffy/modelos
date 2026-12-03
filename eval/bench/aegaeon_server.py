"""Start one parked native model process per declared model, then serve HTTP.

This is the single-device Aegaeon policy adaptation. Inline model arguments,
deadlines, RPC timeouts and supplied fits or native profile inputs are explicit.
Worker configs and observations live in the job. --dry constructs no model/GPU.
"""
import argparse
import json
from pathlib import Path
import signal
import time
from eval.bench.aegaeon_controller import SingleGPUController
from eval.bench.aegaeon_costs import SuppliedCosts
from eval.bench.aegaeon_frontend import RequestService,http_server
from eval.bench.aegaeon_process import ModelProcess
from eval.bench.aegaeon_worker import engine_options


def specification(path):
    path=Path(path).resolve();config=json.loads(path.read_text())
    def local(name):
        return (path.parent/name).resolve()
    models=[];seen=set()
    for entry in config['models']:
        model_path=local(entry['config'])
        model=entry['model']
        model_path.write_text(json.dumps(model)+'\n')
        model_id=model['model_id']
        if model_id in seen:
            raise ValueError('Duplicate logical model ID')
        seen.add(model_id)
        models.append({'model_id':model_id,'config':model_path,
                       'log':local(entry['log']),'engine_args':engine_options(model)})
    if not models:
        raise ValueError('At least one model required')
    costs=SuppliedCosts.load(local(config['costs'])) if config.get('costs') else None
    # Resolve required fit rows before loading weights. No profile is generated.
    if costs is not None:
        for model in seen:
            costs.prefills[model];costs.decodes[model]
    return config,models,costs


def observe_costs(clients, profile):
    """One native function per model before replay; retain raw RPC observations.

    Singleton decode and switch observations are constant estimates, not a
    fitted batch/context scaling model. Prefill scales from its observed prompt.
    Live KV crosses both a KV-only park and a weights park before completion.
    """
    rows={}
    for line in Path(profile['corpus']).read_text().split('\n'):
        if line.strip():
            row=json.loads(line);rows.setdefault(row['model_id'],row)
    output=Path(profile['output']);payload=dict(prefill=[],decode=[],transition=[])
    measurements={}
    with output.with_suffix('.jsonl').open('a') as raw:
        def call(model,op,**args):
            began=time.monotonic();result=clients[model].call(op,**args)
            elapsed=time.monotonic()-began
            raw.write(json.dumps(dict(model=model,op=op,args=args,result=result,seconds=elapsed))+'\n');raw.flush()
            return result,elapsed
        def advance(model,rid):
            began=time.monotonic()
            while True:
                frames,_=call(model,'step',request_ids=[rid])
                if any(c['token_ids'] for f in frames for c in f['outputs']):
                    return frames,time.monotonic()-began
                if any(f['finished'] for f in frames):
                    raise RuntimeError('Native function finished without its next token: '+model)
        for model in clients:
            row=rows[model];rid='profile-'+model
            _,activate=call(model,'wake')
            prepared,_=call(model,'prepare',prompt=row['text'])
            call(model,'add',request_id=rid,prompt=prepared['prompt'],
                 params=dict(max_tokens=4,temperature=0,ignore_eos=True))
            _,prefill=advance(model,rid)
            _,decode=advance(model,rid)
            began=time.monotonic()
            call(model,'park',sleep_weights=False);call(model,'wake')
            advance(model,rid)
            kv=time.monotonic()-began
            _,park=call(model,'park',sleep_weights=True)
            measurements[model]=dict(activate=activate,prefill=prefill,decode=decode,
                                     kv=kv,park=park,tokens=prepared['prompt_tokens'],rid=rid)
        for model,observed in measurements.items():
            began=time.monotonic();call(model,'wake')
            frames,_=advance(model,observed['rid'])
            observed['restore']=time.monotonic()-began
            if not any(f['finished'] and any(c['token_ids'] for c in f['outputs']) for f in frames):
                raise RuntimeError('Native KV/weights function did not complete: '+model)
            call(model,'abort',request_ids=[observed['rid']]);call(model,'park',sleep_weights=True)
    source=str(output.with_suffix('.jsonl'))
    for model,m in measurements.items():
        payload['prefill'].append(dict(model=model,source=source,coefficients=dict(constant=0,prompt_tokens=m['prefill']/m['tokens'])))
        payload['decode'].append(dict(model=model,source=source,coefficients=dict(constant=m['decode'],requests=0,context_tokens=0)))
        for kind,previous,cost in [('activate',None,m['activate']),('kv',model,m['kv'])]+[
                ('weights',other,p['park']+m['restore']) for other,p in measurements.items() if other!=model]:
            payload['transition'].append(dict(kind=kind,from_model=previous,to_model=model,source=source,
                coefficients=dict(constant=cost,source_tokens=0,target_tokens=0)))
    output.write_text(json.dumps(payload,indent=1)+'\n')
    return SuppliedCosts(payload)


def start_service(config, models, costs, factory=ModelProcess):
    clients={}
    try:
        # ModelProcess waits for ready, whose native builder parks its weights
        # and KV before the next model is constructed on the same device.
        for model in models:
            client=factory(model['config'],model['log'],config['rpc_timeout_seconds'])
            clients[model['model_id']]=client
            state=client.initial_state
            if (state['model_id']!=model['model_id'] or not state['parked'] or
                    not state['weights_parked']):
                raise RuntimeError('Model worker did not acknowledge parked startup')
        if costs is None:
            costs=observe_costs(clients,config['profile'])
        controller=SingleGPUController(clients,costs.callbacks(),config['deadline_seconds'],
                                       config.get('max_quota_seconds',4.0))
        return RequestService(controller)
    except BaseException:
        # A failed later load must not leave earlier independent sessions alive.
        for client in clients.values():
            try:client.close()
            except Exception:pass
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--dry',action='store_true')
    args=parser.parse_args()
    config,models,costs=specification(args.config)
    if args.dry:
        print(json.dumps({'models':[{'model_id':m['model_id'],'engine_args':m['engine_args']}
                                    for m in models],'cost_sources':costs.sources if costs else [],
                          'profile':config.get('profile'),
                          'engine_constructed':False,'gpu_started':False,
                          'adaptation':'Single GPU serial logical prefill/decode phases'}))
        return
    service=start_service(config,models,costs);server=None
    def terminate(signum,frame):
        raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,terminate)
    try:
        server=http_server((config['listen']['host'],config['listen']['port']),service)
        server.serve_forever()
    finally:
        try:service.close()
        finally:
            if server is not None:server.server_close()
            signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
