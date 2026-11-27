"""Start one parked native model process per declared model, then serve HTTP.

This is the single-device Aegaeon policy adaptation. Configurations, deadlines,
model arguments, RPC timeouts and cost-fit files are explicit caller inputs.
--dry reads these inputs without constructing a model or accessing a GPU.
"""
import argparse
import json
from pathlib import Path
import signal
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
        model=json.loads(model_path.read_text())
        model_id=model['model_id']
        if model_id in seen:
            raise ValueError('Duplicate logical model ID')
        seen.add(model_id)
        models.append({'model_id':model_id,'config':model_path,
                       'log':local(entry['log']),'engine_args':engine_options(model)})
    if not models:
        raise ValueError('At least one model required')
    costs=SuppliedCosts.load(local(config['costs']))
    # Resolve required fit rows before loading weights. No profile is generated.
    for model in seen:
        costs.prefills[model];costs.decodes[model]
    return config,models,costs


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
                                    for m in models],'cost_sources':costs.sources,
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
