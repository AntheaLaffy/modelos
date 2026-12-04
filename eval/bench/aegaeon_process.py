"""Local JSON pipe transport for one native model process, no device scheduler."""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import uuid
from multiprocessing import Pipe
from eval.bench.aegaeon_worker import send


def worker_environment(original):
    env=dict(original)
    cuda='/workspaces/build/perf/cuda/nvidia/cu13'
    env.update(ENABLE_KVCACHED='true',KVCACHED_AUTOPATCH='1',
               VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_NO_USAGE_STATS='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               CUDA_HOME=cuda,KVCACHED_IPC_NAME='aegaeon_'+uuid.uuid4().hex)
    env['PATH']='/workspaces/venvs/perf-kvcached-vllm030/bin:/workspaces/venvs/perf-vllm/bin:'+cuda+'/bin:'+env.get('PATH','')
    env['LD_LIBRARY_PATH']='/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:'+env.get('LD_LIBRARY_PATH','')
    return env


class ModelProcess:
    def __init__(self, config_path, log_path, timeout):
        self.timeout=timeout
        self.lock=threading.Lock()
        self.connection,child=Pipe(duplex=True)
        try:
            with Path(log_path).open('ab') as log:
                self.process=subprocess.Popen(
                    ['/workspaces/venvs/perf-kvcached-vllm030/bin/python','-m',
                     'eval.bench.aegaeon_worker','--config',str(Path(config_path).resolve()),'--fd',str(child.fileno())],
                    cwd=Path(__file__).resolve().parents[2],env=worker_environment(os.environ),
                    pass_fds=(child.fileno(),),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except Exception:
            self.connection.close()
            raise
        finally:
            child.close()
        try:
            # Initial loading includes native JIT and graph capture; the RPC
            # deadline applies to calls after this worker has become ready.
            frame=self._receive(timeout=1200)
            if frame['event']!='ready':raise RuntimeError(str(frame))
            self.initial_state=frame['state']
        except Exception:
            self._terminate();raise

    def _receive(self, timeout=None):
        if not self.connection.poll(self.timeout if timeout is None else timeout):
            raise TimeoutError('Model worker response did not arrive')
        frame=json.loads(self.connection.recv_bytes())
        if frame['event']=='error':raise RuntimeError(frame['error'])
        return frame

    def call(self, op, **values):
        with self.lock:
            send(self.connection,dict(op=op,**values))
            frame=self._receive()
            if frame['event']!='result':raise RuntimeError(str(frame))
            return frame['result']

    def turn(self, request_ids, quota_seconds):
        with self.lock:
            send(self.connection,dict(op='turn',request_ids=list(request_ids),quota_seconds=quota_seconds))
            done=False
            try:
                while not done:
                    try:
                        frame=self._receive()
                    except BaseException:
                        done=True
                        raise
                    done=frame['event']=='done'
                    if not done:
                        if frame['event']!='output':raise RuntimeError(str(frame))
                        yield frame['outputs']
            finally:
                # A caller stopping consumption must not leave response frames
                # to be mistaken for the next command's result.
                while not done:
                    frame=self._receive();done=frame['event']=='done'

    def _terminate(self):
        self.connection.close()
        if self.process.poll() is None:
            try:os.killpg(self.process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:self.process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:os.killpg(self.process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                self.process.wait()

    def close(self):
        try:
            if self.process.poll() is None:
                self.call('close')
                self.process.wait(timeout=self.timeout)
        finally:
            self._terminate()
