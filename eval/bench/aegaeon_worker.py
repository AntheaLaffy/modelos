"""One model's native vLLM engine behind framed, selected-step commands.

Only build() constructs an engine. --dry materializes mechanism options without
loading a model. Normal outputs pass through LLMEngine's own output processor,
stop handling and detokenizer, not a second text decoder in the policy layer.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from eval.bench.aegaeon_stepper import InprocBatchStepper
from eval.bench.aegaeon_residency import TurnResidency


def engine_options(config):
    options = dict(config['engine_args'])
    options['model']  # Require the declared checkpoint, not EngineArgs' default.
    options.update(enable_sleep_mode=True, async_scheduling=False,
                   kv_transfer_config={'kv_connector':'AegaeonKVConnector',
                                       'kv_role':'kv_both',
                                       'kv_connector_module_path':'eval.bench.aegaeon_connector'})
    return options


class ModelWorker:
    def __init__(self, model_id, engine, pools):
        self.model_id, self.engine = model_id, engine
        self.logical_to_native, self.native_to_logical = {}, {}
        self.closed = False
        # Select core work first, then invoke the whole native text pipeline.
        facade = SimpleNamespace(engine_core=engine.engine_core.engine_core,
                                 get_output=engine.step,
                                 abort_requests=lambda ids:engine.abort_request(ids,internal=True))
        self.stepper = InprocBatchStepper(facade)
        self.residency = TurnResidency(self.stepper, pools)

    @classmethod
    def build(cls, config):
        from vllm.engine.arg_utils import EngineArgs
        from vllm.config.kv_transfer import KVTransferConfig
        from vllm.v1.engine.llm_engine import LLMEngine
        from kvcached.pool_registry import get_registered_kv_cache_pools
        options = engine_options(config)
        options['kv_transfer_config'] = KVTransferConfig(**options['kv_transfer_config'])
        engine = LLMEngine.from_engine_args(EngineArgs(**options),enable_multiprocessing=False)
        worker = cls(config['model_id'],engine,
                     [pool for pool,integration in get_registered_kv_cache_pools()])
        worker.park()  # Load each model in turn; don't keep earlier weights resident.
        return worker

    def prepare(self, prompt):
        """Use the model renderer once, preserving its exact token IDs/text."""
        raw = {'prompt':prompt} if isinstance(prompt,str) else {'prompt_token_ids':prompt}
        rendered = self.engine.renderer.render_cmpl([raw])[0]
        return {'prompt':rendered,'prompt_tokens':len(rendered['prompt_token_ids'])}

    def add(self, request_id, prompt, params):
        from vllm.sampling_params import SamplingParams, RequestOutputKind
        values = dict(params)
        if values.get('n',1) != 1:
            raise NotImplementedError('Initial turn worker serves one completion per request')
        values['output_kind'] = RequestOutputKind.DELTA
        with self.stepper._lock:
            if request_id in self.logical_to_native:
                raise ValueError('Request ID already active')
            native = self.engine.add_request(request_id,prompt,SamplingParams(**values))
            self.logical_to_native[request_id] = native
            self.native_to_logical[native] = request_id
        return native

    def _native_ids(self, request_ids):
        return [self.logical_to_native[r] for r in request_ids if r in self.logical_to_native]

    def _outputs(self, outputs):
        frames = []
        for output in outputs or ():
            raw = output.request_id
            logical = self.native_to_logical.get(raw,raw)
            native = self.logical_to_native.get(logical,raw)
            frames.append({'request_id':logical,'backend_request_id':native,
                           'finished':bool(output.finished),
                           'outputs':[{'index':c.index,'text':c.text,
                                       'token_ids':list(c.token_ids),
                                       'finish_reason':c.finish_reason,
                                       'stop_reason':c.stop_reason} for c in output.outputs]})
            if output.finished:
                self.logical_to_native.pop(logical,None)
                self.native_to_logical.pop(native,None)
        return frames

    def step(self, request_ids):
        return self._outputs(self.stepper.step(self._native_ids(request_ids)))

    def turn(self, request_ids, quota_seconds):
        for outputs in self.stepper.iter_turn(self._native_ids(request_ids),quota_seconds):
            frames = self._outputs(outputs)
            if frames:
                yield frames

    def batch_fits(self, request_ids):
        """Estimate a candidate batch from the native pool after self-KV reclaim.

        This only groups requests. Native allocation still decides execution;
        a singleton is never discarded based on this estimate.
        """
        native = self._native_ids(request_ids)
        if len(native) != len(request_ids):
            return False
        scheduler = self.stepper.scheduler
        if len(native) > scheduler.max_num_running_reqs:
            return False
        manager = scheduler.kv_cache_manager
        block_size = scheduler.connector.block_size
        resident = set()
        for request_id in scheduler.requests:
            groups = manager.get_blocks(request_id).get_block_ids()
            if len(groups) != 1:
                raise ValueError('Unexpected KV group count')
            resident.update(groups[0])
        available = manager.block_pool.get_num_free_blocks() + len(resident)
        required = sum((scheduler.requests[r].num_tokens + block_size - 1) // block_size
                       for r in native)
        return bool(required <= available)

    def abort(self, request_ids):
        with self.stepper._lock:
            native = self._native_ids(request_ids)
            self.engine.abort_request(native,internal=True)
            if native:
                from eval.bench.aegaeon_connector import discard_worker
                self.stepper.core.model_executor.collective_rpc(discard_worker,args=(native,))
            for logical in request_ids:
                actual = self.logical_to_native.pop(logical,None)
                if actual is not None:
                    self.native_to_logical.pop(actual,None)

    def park(self, sleep_weights=True):
        self.residency.park(sleep_weights=sleep_weights)

    def wake(self):
        self.residency.wake()

    def state(self):
        requests = self.stepper.scheduler.requests
        return {'model_id':self.model_id,'parked':self.residency.parked,'weights_parked':self.residency.weights_parked,
                'requests':{logical:({'backend_request_id':native,
                                     'computed_tokens':requests[native].num_computed_tokens,
                                     'num_tokens':requests[native].num_tokens}
                                    if native in requests else {'backend_request_id':native,'queued':True})
                            for logical,native in self.logical_to_native.items()}}

    def close(self):
        if not self.closed:
            self.abort(list(self.logical_to_native))
            self.engine.engine_core.shutdown()
            self.closed = True


def send(connection, frame):
    connection.send_bytes(json.dumps(frame,ensure_ascii=False).encode())


def serve_connection(worker, connection):
    try:
        send(connection,{'event':'ready','state':worker.state()})
        while True:
            message = json.loads(connection.recv_bytes())
            command = message['op']
            try:
                if command == 'turn':
                    for frames in worker.turn(message['request_ids'],message['quota_seconds']):
                        send(connection,{'event':'output','outputs':frames})
                    send(connection,{'event':'done'})
                    continue
                if command == 'prepare':result = worker.prepare(message['prompt'])
                elif command == 'add':
                    result = worker.add(message['request_id'],message['prompt'],message['params'])
                elif command == 'step':result = worker.step(message['request_ids'])
                elif command == 'batch_fits':result = worker.batch_fits(message['request_ids'])
                elif command == 'abort':result = worker.abort(message['request_ids'])
                elif command == 'park':result = worker.park(sleep_weights=message.get('sleep_weights',True))
                elif command == 'wake':result = worker.wake()
                elif command == 'state':result = worker.state()
                elif command == 'close':
                    worker.close();send(connection,{'event':'result','result':None});return
                else:raise ValueError('Unknown worker command')
                send(connection,{'event':'result','result':result})
            except Exception as error:
                import traceback
                traceback.print_exc()
                send(connection,{'event':'error','error':repr(error)})
    except EOFError:
        return
    finally:
        try:
            worker.close()
        finally:
            connection.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--fd',type=int)
    parser.add_argument('--dry',action='store_true')
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.dry:
        print(json.dumps({'model_id':config['model_id'],'engine_args':engine_options(config),
                          'engine_constructed':False,'gpu_started':False}))
        return
    if args.fd is None:parser.error('--fd is required for the model worker')
    from multiprocessing.connection import Connection
    import os
    os.set_inheritable(args.fd,False)
    connection=Connection(args.fd)
    try:
        worker=ModelWorker.build(config)
    except Exception:
        connection.close()
        raise
    serve_connection(worker,connection)


if __name__ == '__main__':main()
