#!/usr/bin/env python3
"""Native ServerlessLLM controller/router/scheduler with a live text observer.

One frontend owns the documented local Ray head/worker deployment; other model
frontends forward to that same native service. No lifecycle admission is used.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from sllm_runtime import transformers_imports, convert_model, ensure_local_hosts, ray_tmpdir

VENV = Path('/workspaces/venvs/perf-sllm')
API = 'http://127.0.0.1:8343'


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=900) as reply:
        return json.load(reply)


class Cluster:
    def __init__(self, cfg):
        self.cfg = cfg
        self.children = []

    def spawn(self, name, args):
        log = Path(self.cfg['job_root']) / ('sllm-native-' + name + '.log')
        with log.open('ab') as output:
            child = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.children.append(child)
        return child

    def wait_port(self, port):
        deadline = time.monotonic() + 180
        while True:
            if any(child.poll() is not None for child in self.children):
                raise RuntimeError('Native ServerlessLLM child exited; see sllm-native-*.log')
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=1):
                    return
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Native ServerlessLLM port not ready: ' + str(port))
                time.sleep(.1)

    def prepare_store(self):
        storage = Path(self.cfg['storage'])
        os.environ['STORAGE_PATH'] = str(storage)
        for model in self.cfg['cluster_models']:
            convert_model(storage, model['name'], model['path'])

    def start_store(self):
        storage = Path(self.cfg['storage'])
        spec = importlib.util.spec_from_file_location('sllm_component',
                  Path(__file__).with_name('sllm-transformers-server.py'))
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.ensure_store(storage, Path(self.cfg['job_root']) / 'sllm-native-store-runtime',
                            self.cfg.get('mem_pool_size', '20GB'))

    def start(self):
        ensure_local_hosts(Path(self.cfg['job_root']))
        os.environ['RAY_USAGE_STATS_ENABLED'] = '0'
        os.environ['RAY_TMPDIR'] = ray_tmpdir(Path(self.cfg['job_root']))
        self.prepare_store()
        self.start_store()
        os.environ['RAY_ADDRESS'] = '127.0.0.1:6379'
        self.spawn('head', [str(VENV / 'bin/python'), '-m', 'ray.scripts.scripts', 'start', '--head', '--port=6379',
                   '--num-cpus=' + str(self.cfg.get('ray_head_cpus', 8)),
                   '--num-gpus=0', '--object-store-memory=268435456',
                   '--resources=' + json.dumps({'control_node': self.cfg.get('ray_control_slots', 1)}),
                   '--block'])
        self.wait_port(6379)
        import ray
        ray.init(address='127.0.0.1:6379', runtime_env={
            'worker_process_setup_hook': self.cfg.get(
                'worker_process_setup_hook', 'sllm_native_observer.install')})
        # GCS listens before the head raylet has bound its local sockets.
        # Starting another local node then can choose the same Unix socket.
        deadline = time.monotonic() + 180
        while not any(node.get('Alive') and node.get('Resources', {}).get('control_node')
                      for node in ray.nodes()):
            if any(child.poll() is not None for child in self.children):
                raise RuntimeError('Native Ray head exited; see sllm-native-head.log')
            if time.monotonic() >= deadline:
                raise RuntimeError('Native Ray control node did not register')
            time.sleep(.1)
        self.spawn('worker', [str(VENV / 'bin/python'), '-m', 'ray.scripts.scripts', 'start', '--address=127.0.0.1:6379',
                   '--num-cpus=12', '--num-gpus=1', '--object-store-memory=268435456',
                   '--resources={"worker_node":1,"worker_id_0":1}', '--block'])
        deadline = time.monotonic() + 180
        while not any(node.get('Resources', {}).get('worker_id_0') for node in ray.nodes()):
            if time.monotonic() >= deadline:
                raise RuntimeError('Native Ray worker did not register')
            time.sleep(.1)
        # Use upstream controller, storage-aware scheduler, routers and scaler.
        from sllm.controller import SllmController
        from sllm.app_lib import create_app
        import uvicorn
        controller = ray.remote(SllmController).options(
            name='controller', num_cpus=1, resources={'control_node': .1}).remote(
            {'enable_storage_aware': True, 'enable_migration': False})
        # Named Ray actors still need an owning handle after start returns.
        self.controller = controller
        ray.get(controller.start.remote())
        # Every native instance owns one GPU. Use its explicit local device
        # map instead of the store's obsolete Transformers auto-map API.
        for model in self.cfg['cluster_models']:
            ray.get(controller.register.remote({
                'model': model['name'], 'backend': 'transformers', 'num_gpus': 1,
                'backend_config': {'pretrained_model_name_or_path': model['path'],
                                   'device_map': {'': 0}, 'torch_dtype': 'bfloat16',
                                   'hf_model_class': 'AutoModelForCausalLM'},
                'auto_scaling_config': {'metric': 'concurrency', 'target': 1,
                                       'min_instances': 0, 'max_instances': 1, 'keep_alive': 0}}))
        self.api = uvicorn.Server(uvicorn.Config(create_app(), host='127.0.0.1', port=8343))
        threading.Thread(target=self.api.run, daemon=True).start()
        self.wait_port(8343)

    def stop(self):
        if hasattr(self, 'api'):
            self.api.should_exit = True
        # Kill only the exact child process groups started here. Guest teardown
        # also releases the native store and any Ray-owned detached actors.
        for child in reversed(self.children):
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except ProcessLookupError:
                child.wait()
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--start-cluster', action='store_true')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Convert the canonical store on CPU; do not start the store daemon, Ray or HTTP')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    transformers_imports()
    if args.prepare_only:
        Cluster(cfg).prepare_store()
        return
    cluster = Cluster(cfg) if args.start_cluster else None
    if cluster:
        cluster.start()
    streams = Path(cfg['job_root']) / 'sllm-native-streams'
    streams.mkdir(exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request('/health')
            payload = json.dumps({'data': [{'id': cfg['model_name']}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            body['model'] = cfg['model_name']
            if not body.get('stream', False):
                result = request('/v1/chat/completions', body)
                payload = json.dumps(result).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            path = streams / (uuid.uuid4().hex + '.jsonl')
            path.touch()
            body['_bench_stream_file'] = str(path)
            result, done = {}, threading.Event()

            def generate():
                try:
                    result['reply'] = request('/v1/chat/completions', body)
                except Exception as error:
                    result['error'] = repr(error)
                finally:
                    done.set()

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
                with path.open() as observed:
                    while True:
                        offset = observed.tell()
                        line = observed.readline()
                        if line and line.endswith('\n'):
                            emit({'choices': [{'index': 0, 'delta': {'content': json.loads(line)['text']}}]})
                        else:
                            observed.seek(offset)
                            if done.is_set():
                                if line:
                                    raise ValueError('Incomplete native text observation')
                                break
                            done.wait(.01)
                if 'error' in result:
                    emit({'error': result['error']})
                else:
                    reply = result['reply']
                    if 'error' in reply:
                        emit(reply)
                    else:
                        emit({'choices': [{'index': 0, 'delta': {}, 'finish_reason': reply['choices'][0]['finish_reason']}],
                              'usage': reply['usage']})
                        self.wfile.write(b'data: [DONE]\n\n')
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                worker.join()
                self.close_connection = True

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()
    finally:
        if cluster:
            cluster.stop()


if __name__ == '__main__':
    main()
