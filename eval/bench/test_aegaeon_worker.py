"""Native API/pipe integration with CPU execution callbacks, no model."""
import json
from collections import deque
from multiprocessing import Pipe
from threading import Thread, Lock
from types import SimpleNamespace as NS
import unittest
import torch
from vllm.sampling_params import RequestOutputKind
from vllm.engine.arg_utils import EngineArgs
from vllm.config.kv_transfer import KVTransferConfig
from eval.bench.aegaeon_worker import ModelWorker, engine_options, send, serve_connection
from eval.bench.aegaeon_process import ModelProcess, worker_environment


class Queue(deque):
    def remove_requests(self,requests):
        for request in requests:self.remove(request)
    def add_request(self,request):self.append(request)


class CPUEngine:
    def __init__(self,finish=False):
        self.calls=[];self.finish=finish;self.discarded=[]
        scheduler=NS(running=[],waiting=Queue(),skipped_waiting=Queue(),requests={})
        core=NS(batch_queue=None,scheduler=scheduler,vllm_config=NS(model_config=NS(enable_sleep_mode=True)))
        core.model_executor=NS(collective_rpc=lambda method,args:self.discarded.append(args[0]))
        self.engine_core=NS(engine_core=core,shutdown=lambda:self.calls.append('shutdown'))
    def add_request(self,request_id,prompt,params):
        native='internal-'+request_id
        self.calls.append(('add',request_id,prompt,params))
        r=NS(request_id=native,num_computed_tokens=2,num_tokens=3)
        s=self.engine_core.engine_core.scheduler;s.requests[native]=r;s.running.append(r)
        return native
    def step(self):
        s=self.engine_core.engine_core.scheduler
        self.calls.append(('step',[r.request_id for r in s.running]))
        outputs=[]
        for request in list(s.running):
            outputs.append(NS(request_id=request.request_id,finished=self.finish,
                              outputs=[NS(index=0,text='native text',token_ids=[7],finish_reason='stop' if self.finish else None,stop_reason=None)]))
            if self.finish:
                s.running.remove(request);s.requests.pop(request.request_id)
        return outputs
    def abort_request(self,ids,internal=False):
        self.calls.append(('abort',list(ids),internal))
        s=self.engine_core.engine_core.scheduler
        for rid in ids:
            request=s.requests.pop(rid,None)
            if request in s.running:s.running.remove(request)


class WorkerTests(unittest.TestCase):
    def test_prepare_uses_original_renderer_without_reframing_or_retokenizing(self):
        engine=CPUEngine();calls=[]
        def render(prompts):
            calls.append(prompts)
            return [{'type':'token','prompt':'native text','prompt_token_ids':[10,11,12]}]
        engine.renderer=NS(render_cmpl=render)
        worker=ModelWorker('m',engine,[])
        raw='<|im_start|>user\nraw\u2028text'
        prepared=worker.prepare(raw)
        self.assertEqual(calls,[[{'prompt':raw}]])
        self.assertEqual(prepared['prompt_tokens'],3)
        worker.add('r',prepared['prompt'],{'max_tokens':2})
        self.assertIs(engine.calls[-1][2],prepared['prompt'])
        worker.prepare([77,78])
        self.assertEqual(calls[-1],[{'prompt_token_ids':[77,78]}])

    def test_native_engine_args_keep_declared_model_settings(self):
        cfg={'engine_args':{'model':'/local-nvme/models/qwen3-0.6b/hf','dtype':'bfloat16',
                            'max_model_len':8192,'max_num_seqs':128}}
        opts=engine_options(cfg)
        self.assertEqual({k:opts[k] for k in cfg['engine_args']},cfg['engine_args'])
        self.assertNotIn('enable_sleep_mode',cfg['engine_args'])
        self.assertTrue(opts['enable_sleep_mode']);self.assertFalse(opts['async_scheduling'])
        opts['kv_transfer_config']=KVTransferConfig(**opts['kv_transfer_config'])
        args=EngineArgs(**opts)
        self.assertEqual(args.model,cfg['engine_args']['model'])
        self.assertEqual(args.kv_transfer_config.kv_connector,'AegaeonKVConnector')

    def test_prompt_params_native_ids_and_delta_outputs_are_preserved(self):
        engine=CPUEngine();worker=ModelWorker('m',engine,[])
        prompt='already framed\n\u2028<|im_end|>'
        params={'temperature':0,'max_tokens':7}
        self.assertEqual(worker.add('r',prompt,params),'internal-r')
        worker.add('held','other',params)
        added=engine.calls[0]
        self.assertIs(added[2],prompt);self.assertEqual(added[3].max_tokens,7)
        self.assertEqual(added[3].output_kind,RequestOutputKind.DELTA)
        self.assertNotIn('output_kind',params)
        output=worker.step(['r'])
        self.assertEqual(engine.calls[-1],('step',['internal-r']))
        self.assertEqual(output[0]['request_id'],'r')
        self.assertEqual(output[0]['outputs'][0]['text'],'native text')
        self.assertEqual(output[0]['outputs'][0]['token_ids'],[7])
        self.assertEqual(len(engine.engine_core.engine_core.scheduler.running),2)

    def test_finish_and_cancel_do_not_remove_another_request(self):
        engine=CPUEngine(True);worker=ModelWorker('m',engine,[])
        worker.add('done','p',{'max_tokens':1});worker.add('held','p',{'max_tokens':2})
        self.assertTrue(worker.step(['done'])[0]['finished'])
        self.assertEqual(worker.logical_to_native,{'held':'internal-held'})
        worker.abort(['held'])
        self.assertEqual(engine.calls[-1],('abort',['internal-held'],True))
        self.assertFalse(worker.logical_to_native)
        self.assertEqual(engine.discarded,[['internal-held']])
        worker.close();worker.close();self.assertEqual(engine.calls.count('shutdown'),1)

    def test_native_llm_step_output_processor_and_stop_abort_are_reached(self):
        from vllm.v1.engine.llm_engine import LLMEngine
        from vllm.v1.engine import EngineCoreOutputs
        engine=LLMEngine.__new__(LLMEngine);events=[]
        r=NS(request_id='internal-r',num_computed_tokens=2,num_tokens=3)
        held=NS(request_id='held',num_computed_tokens=2,num_tokens=3)
        scheduler=NS(running=[r,held],waiting=Queue(),skipped_waiting=Queue(),requests={'internal-r':r,'held':held})
        core=NS(batch_queue=None,scheduler=scheduler,vllm_config=NS(model_config=NS(enable_sleep_mode=True)))
        def output():
            events.append(('native-get',[r.request_id for r in scheduler.running]));return EngineCoreOutputs()
        engine.engine_core=NS(engine_core=core,get_output=output,abort_requests=lambda ids:events.append(('native-abort',ids)))
        native_output=NS(request_id='r',finished=False,outputs=[NS(index=0,text='detokenized',token_ids=[9],finish_reason=None,stop_reason=None)])
        def process(outputs,**kwargs):
            events.append('native-output-processor');return NS(request_outputs=[native_output],reqs_to_abort=['stop-id'])
        engine.output_processor=NS(process_outputs=process,update_scheduler_stats=lambda stats:events.append('native-stats'))
        engine.should_execute_dummy_batch=False;engine.log_stats=False;engine.logger_manager=None
        worker=ModelWorker('m',engine,[]);worker.logical_to_native={'r':'internal-r'};worker.native_to_logical={'internal-r':'r'}
        self.assertEqual(worker.step(['r'])[0]['outputs'][0]['text'],'detokenized')
        self.assertEqual(events,[('native-get',['internal-r']),'native-output-processor','native-stats',('native-abort',['stop-id'])])
        self.assertEqual(scheduler.running,[r,held])

    def test_batch_fit_counts_reclaimable_native_blocks_without_mutating_requests(self):
        engine=CPUEngine();worker=ModelWorker('m',engine,[])
        worker.add('a','p',{'max_tokens':8});worker.add('b','p',{'max_tokens':8})
        scheduler=worker.stepper.scheduler
        for request in scheduler.requests.values():request.num_tokens=6
        mapping={'internal-a':[0,1],'internal-b':[1,2]};free=[1]
        scheduler.max_num_running_reqs=2;scheduler.connector=NS(block_size=4)
        scheduler.kv_cache_manager=NS(get_blocks=lambda rid:NS(get_block_ids=lambda:(mapping[rid],)),
                                     block_pool=NS(get_num_free_blocks=lambda:free[0]))
        self.assertTrue(worker.batch_fits(['a','b']))
        free[0]=0;self.assertFalse(worker.batch_fits(['a','b']))
        self.assertTrue(worker.batch_fits(['a']));self.assertFalse(worker.batch_fits(['missing']))
        scheduler.max_num_running_reqs=1;self.assertFalse(worker.batch_fits(['a','b']))
        self.assertEqual(mapping,{'internal-a':[0,1],'internal-b':[1,2]})

    def test_process_environment_keeps_visible_device_and_unique_ipc(self):
        a=worker_environment({'CUDA_VISIBLE_DEVICES':'','PATH':'original','LD_LIBRARY_PATH':'existing'})
        b=worker_environment({'CUDA_VISIBLE_DEVICES':''})
        self.assertEqual(a['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(a['VLLM_ENABLE_V1_MULTIPROCESSING'],'0')
        self.assertTrue(a['LD_LIBRARY_PATH'].endswith(':existing'))
        self.assertNotEqual(a['KVCACHED_IPC_NAME'],b['KVCACHED_IPC_NAME'])

    def test_real_pipe_preserves_unicode_and_recovers_after_command_error(self):
        engine=CPUEngine(True);worker=ModelWorker('m',engine,[])
        parent,child=Pipe();thread=Thread(target=serve_connection,args=(worker,child),daemon=True);thread.start()
        try:
            self.assertEqual(json.loads(parent.recv_bytes())['event'],'ready')
            prompt='first\u2028second\n"quoted"'
            send(parent,{'op':'add','request_id':'r','prompt':prompt,'params':{'max_tokens':1}})
            self.assertEqual(json.loads(parent.recv_bytes())['result'],'internal-r')
            self.assertEqual(engine.calls[0][2],prompt)
            send(parent,{'op':'bad'});self.assertEqual(json.loads(parent.recv_bytes())['event'],'error')
            send(parent,{'op':'step','request_ids':['r']})
            self.assertTrue(json.loads(parent.recv_bytes())['result'][0]['finished'])
            send(parent,{'op':'close'});self.assertEqual(json.loads(parent.recv_bytes())['event'],'result')
        finally:
            parent.close();thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_pipe_forwards_kv_only_park_without_sleeping_weights(self):
        engine=CPUEngine();worker=ModelWorker('m',engine,[]);modes=[]
        worker.residency.park=lambda **kw:modes.append(kw)
        parent,child=Pipe();thread=Thread(target=serve_connection,args=(worker,child),daemon=True);thread.start()
        try:
            parent.recv_bytes();send(parent,{'op':'park','sleep_weights':False})
            self.assertEqual(json.loads(parent.recv_bytes())['event'],'result')
            self.assertEqual(modes,[{'sleep_weights':False}])
            send(parent,{'op':'close'});parent.recv_bytes()
        finally:parent.close();thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_early_turn_close_drains_frames_before_next_command(self):
        class ProtocolWorker:
            def state(self):return {'ok':True}
            def turn(self,*args):yield ['first'];yield ['second']
            def close(self):pass
        parent,child=Pipe();thread=Thread(target=serve_connection,args=(ProtocolWorker(),child),daemon=True);thread.start()
        self.assertEqual(json.loads(parent.recv_bytes())['event'],'ready')
        rpc=ModelProcess.__new__(ModelProcess);rpc.connection=parent;rpc.timeout=2;rpc.lock=Lock()
        try:
            stream=rpc.turn(['r'],1);self.assertEqual(next(stream),['first']);stream.close()
            self.assertEqual(rpc.call('state'),{'ok':True})
            rpc.call('close')
        finally:parent.close();thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_terminal_turn_error_does_not_wait_for_a_nonexistent_done(self):
        class ProtocolWorker:
            def state(self):return {'ok':True}
            def turn(self,*args):
                yield ['first']
                raise RuntimeError('native step failed')
            def close(self):pass
        parent,child=Pipe();thread=Thread(target=serve_connection,args=(ProtocolWorker(),child),daemon=True);thread.start()
        parent.recv_bytes();rpc=ModelProcess.__new__(ModelProcess);rpc.connection=parent;rpc.timeout=2;rpc.lock=Lock()
        try:
            stream=rpc.turn(['r'],1);self.assertEqual(next(stream),['first'])
            with self.assertRaisesRegex(RuntimeError,'native step failed'):next(stream)
            self.assertEqual(rpc.call('state'),{'ok':True});rpc.call('close')
        finally:parent.close();thread.join(2)
        self.assertFalse(thread.is_alive())


if __name__ == '__main__':unittest.main()
