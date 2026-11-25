#!/usr/bin/env python3
"""Expose ServerlessLLM's real store/Transformers backend to recorded replay.

The shared lifecycle harness supplies admission and process park/restart. This
component control does not claim ServerlessLLM's Ray autoscaler or migration.
Text is streamed from the backend's actual generation callbacks, never replayed
from a completed response. Store conversion happens before initial readiness.
"""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def ensure_store(storage):
    """One native store per disposable guest, retained across backend restarts."""
    storage.mkdir(parents=True, exist_ok=True)
    with (storage / 'startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pidfile = storage / 'server.pid'
        if pidfile.exists():
            # Only the exact daemon this runner started is reused.
            os.kill(int(pidfile.read_text()), 0)
            return
        with (storage / 'server.log').open('ab') as log:
            child = subprocess.Popen(
                ['/workspaces/venvs/sllm312/bin/sllm-store', 'start',
                 '--storage-path', str(storage), '--port', '8073',
                 '--mem-pool-size', '2GB'], stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        pidfile.write_text(str(child.pid))
        deadline = time.monotonic() + 180
        while True:
            try:
                with socket.create_connection(('127.0.0.1', 8073), timeout=1):
                    return
            except OSError:
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('ServerlessLLM store failed; see ' + str(storage / 'server.log'))
                time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    storage = Path(cfg['storage'])
    os.environ['STORAGE_PATH'] = str(storage)
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    from sllm_store.transformers import save_model
    from sllm.backends.transformers_backend import TransformersBackend, InferenceStatus
    ensure_store(storage)
    model_dir = storage / 'transformers' / cfg['model_name']
    if not (model_dir / 'tensor_index.json').exists():
        # Same save_model path as sllm-load.py; convert the checkpoint once.
        model = AutoModelForCausalLM.from_pretrained(cfg['model_path'], torch_dtype='bfloat16')
        save_model(model, str(model_dir))
        AutoTokenizer.from_pretrained(cfg['model_path']).save_pretrained(model_dir / 'tokenizer')
        del model
        gc.collect()
    backend = TransformersBackend(cfg['model_name'], {
        'pretrained_model_name_or_path': cfg['model_path'],
        'device_map': {'': 0}, 'torch_dtype': 'bfloat16',
        'hf_model_class': 'AutoModelForCausalLM'})
    backend.init_backend()
    serving = threading.Lock()  # The upstream backend does not support in-flight batching.

    class Status(InferenceStatus):
        def __init__(self, text):
            super().__init__(backend.status)
            self.text = text

        def put(self, value):
            super().put(value)
            self.text.put(value)

        def end(self):
            super().end()
            self.text.end()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({'data': [{'id': cfg['model_name']}]}).encode()
            self.send_response(200 if self.path == '/v1/models' else 404)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path != '/v1/chat/completions':
                self.send_error(404)
                return
            with serving:
                if not body.get('stream', False):
                    backend.inf_status = InferenceStatus(backend.status)
                    try:
                        reply = backend.generate(body)
                        code = 200 if 'error' not in reply else 500
                    except Exception as error:
                        reply, code = {'error': repr(error)}, 500
                    payload = json.dumps(reply).encode()
                    self.send_response(code)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                text = TextIteratorStreamer(backend.tokenizer, skip_prompt=True,
                                            skip_special_tokens=True, timeout=900)
                backend.inf_status = Status(text)
                result = {}

                def generate():
                    try:
                        result['reply'] = backend.generate(body)
                    except BaseException as error:
                        result['error'] = repr(error)
                        text.end()

                worker = threading.Thread(target=generate)
                worker.start()
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()

                def emit(value):
                    self.wfile.write(('data: ' + json.dumps(value) + '\n\n').encode())
                    self.wfile.flush()

                try:
                    for chunk in text:
                        if chunk:
                            emit({'choices': [{'index': 0, 'delta': {'content': chunk}}]})
                    worker.join()
                    if 'error' in result:
                        emit({'error': result['error']})
                    else:
                        reply = result['reply']
                        if 'error' in reply:
                            emit(reply)
                        else:
                            emit({'choices': [{'index': 0, 'delta': {},
                                  'finish_reason': reply['choices'][0]['finish_reason']}],
                                  'usage': reply['usage']})
                            self.wfile.write(b'data: [DONE]\n\n')
                except (BrokenPipeError, ConnectionResetError, queue.Empty):
                    # Finish the exact in-flight call before admitting another.
                    worker.join()
                finally:
                    self.close_connection = True

    try:
        ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()
    finally:
        backend.shutdown()


if __name__ == '__main__':
    main()
