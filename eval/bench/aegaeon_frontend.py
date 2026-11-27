"""Raw completion HTTP transport over the turn controller.

One scheduler thread owns model commands. HTTP threads only enqueue requests
and forward native output frames; stream backpressure cannot pause the engine.
No model startup, calibration or benchmark defaults are provided here.
"""
import json
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Queue
from threading import Condition, Event, Thread
from uuid import uuid4


@dataclass
class Exchange:
    request_id: str
    body: dict
    events: Queue = field(default_factory=Queue)
    cancelled: Event = field(default_factory=Event)
    prompt_tokens: int = 0


class RequestService:
    def __init__(self, controller):
        self.controller = controller
        self.condition = Condition()
        self.pending, self.exchanges = [], {}
        self.stopping, self.failure = False, None
        self.thread = Thread(target=self._run, name='completion-scheduler')
        self.thread.start()

    def submit(self, body):
        model, prompt = body['model'], body['prompt']
        if model not in self.controller.clients:
            raise ValueError('Unknown model')
        if not isinstance(prompt,str) and not (isinstance(prompt,list) and prompt and
                all(type(token) is int and token >= 0 for token in prompt)):
            raise ValueError('One text prompt or token-ID sequence required')
        if body.get('n',1) != 1:
            raise ValueError('One completion per request required')
        if 'max_tokens' not in body:
            raise ValueError('Explicit max_tokens required')
        if any(key in body for key in ('echo','suffix','logprobs','best_of')):
            raise ValueError('Unsupported completion option')
        request = Exchange('cmpl-'+uuid4().hex,dict(body))
        with self.condition:
            if self.stopping or self.failure:
                raise RuntimeError(self.failure or 'Service closed')
            self.exchanges[request.request_id] = request
            self.pending.append(request)
            self.condition.notify()
        return request

    def cancel(self, request):
        request.cancelled.set()
        with self.condition:
            self.controller.cancel(request.request_id)
            self.exchanges.pop(request.request_id,None)
            self.condition.notify()

    def _emit(self, request, frame):
        if request.cancelled.is_set():
            return
        request.events.put(('output',frame))
        if frame['finished']:
            with self.condition:
                self.exchanges.pop(request.request_id,None)

    def _admit(self, request):
        if request.cancelled.is_set():
            return
        body=request.body
        # Only transport fields are removed. SamplingParams validates the rest;
        # invalid options are errors, never silently replaced by defaults.
        params={k:v for k,v in body.items() if k not in
                ('model','prompt','stream','stream_options','user')}
        client=self.controller.clients[body['model']]
        prepared=client.call('prepare',prompt=body['prompt'])
        request.prompt_tokens=prepared['prompt_tokens']
        with self.condition:
            if request.cancelled.is_set():
                return
            self.controller.submit(request.request_id,body['model'],prepared['prompt'],
                                   params,request.prompt_tokens,
                                   lambda frame:self._emit(request,frame))

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda:self.stopping or self.pending or
                                            self.controller.has_work())
                    if self.stopping:
                        break
                    pending,self.pending=self.pending,[]
                for request in pending:
                    try:
                        self._admit(request)
                    except Exception as error:
                        request.events.put(('error',repr(error)))
                        with self.condition:
                            self.exchanges.pop(request.request_id,None)
                self.controller.tick()
        except Exception as error:
            with self.condition:
                self.failure=repr(error)
        finally:
            with self.condition:
                self.stopping=True
                for request in self.exchanges.values():
                    request.events.put(('error',self.failure or 'Service closed'))
                self.exchanges.clear();self.pending.clear()
            try:
                self.controller.close()
            except Exception as error:
                with self.condition:
                    self.failure=self.failure or repr(error)

    def close(self):
        with self.condition:
            self.stopping=True
            self.condition.notify()
        self.thread.join()


def http_server(address, service):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, status, payload):
            encoded=json.dumps(payload,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(encoded)))
            self.end_headers();self.wfile.write(encoded)

        def do_GET(self):
            if self.path=='/v1/models':
                self._json(200,{'object':'list','data':[{'id':name,'object':'model'}
                                                    for name in service.controller.clients]})
            elif self.path=='/health':
                ready=not service.stopping and service.failure is None
                self._json(200 if ready else 503,{'ready':ready})
            else:
                self._json(404,{'error':'Unknown route'})

        def do_POST(self):
            if self.path!='/v1/completions':
                self._json(404,{'error':'Unknown route'});return
            try:
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                request=service.submit(body)
            except (ValueError,KeyError,TypeError) as error:
                self._json(400,{'error':str(error)});return
            except RuntimeError as error:
                self._json(503,{'error':str(error)});return
            stream=body.get('stream',False)
            if stream:
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Connection','close');self.end_headers()
            text, tokens = '', 0
            try:
                while True:
                    kind,value=request.events.get()
                    if kind=='error':
                        if stream:self._sse({'error':value})
                        else:self._json(500,{'error':value})
                        return
                    choices=value['outputs']
                    tokens+=sum(len(choice['token_ids']) for choice in choices)
                    text+=''.join(choice['text'] for choice in choices)
                    usage={'prompt_tokens':request.prompt_tokens,'completion_tokens':tokens,
                           'total_tokens':request.prompt_tokens+tokens}
                    if stream:
                        payload={'id':request.request_id,'object':'text_completion',
                                 'model':body['model'],
                                 'choices':[{'index':choice['index'],'text':choice['text'],
                                             'finish_reason':choice.get('finish_reason')}
                                            for choice in choices]}
                        if value['finished'] and body.get('stream_options',{}).get('include_usage'):
                            payload['usage']=usage
                        self._sse(payload)
                    if value['finished']:
                        if stream:
                            self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
                        else:
                            self._json(200,{'id':request.request_id,'object':'text_completion',
                                      'model':body['model'],'choices':[{'index':0,'text':text,
                                      'finish_reason':choices[-1].get('finish_reason') if choices else None}],
                                      'usage':usage})
                        return
            except (BrokenPipeError,ConnectionResetError):
                service.cancel(request)
            finally:
                self.close_connection=True

        def _sse(self, payload):
            self.wfile.write(('data: '+json.dumps(payload,ensure_ascii=False)+'\n\n').encode())
            self.wfile.flush()
    server=ThreadingHTTPServer(address,Handler)
    # Owned worker cleanup must not wait for a stalled HTTP consumer.
    server.daemon_threads=True
    return server
