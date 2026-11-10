#!/usr/bin/env python3
"""Running-system vLLM disk activation, using production sleep/reload APIs.

Diagnostic only until the shared hw launcher and final sample count are used.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import time


ROOT = paths['multi']
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'vllm-activate'
DISK = Path('/var/tmp/modelos-disk-tier/multi-linux-qwen.raw')


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, REPO / 'serve/multi' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


http = module('activation_http', 'activation-http.py')


def launch(name, model, port, hooks):
    stage = RUN / name
    stage.mkdir(exist_ok=True)
    command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
               '--model', str(model), '--served-model-name', 'perf',
               '--host', '127.0.0.1', '--port', str(port), '--dtype', 'bfloat16',
               '--max-model-len', '8192', '--gpu-memory-utilization', '.85',
               '--max-num-seqs', '128', '--max-num-batched-tokens', '8192',
               '--enable-sleep-mode', '--no-enable-prefix-caching',
               '--compilation-config', json.dumps(dict(cudagraph_capture_sizes=[1],
                                                       cudagraph_mode='FULL_DECODE_ONLY'))]
    environment = dict(os.environ, PYTHONPATH=str(hooks),
                       VLLM_SERVER_DEV_MODE='1', VLLM_CACHE_ROOT=str(ROOT / 'vllm-cache'),
                       XDG_CACHE_HOME=str(ROOT / 'cache'))
    begin = time.perf_counter_ns()
    with (stage / 'server.log').open('wb') as log:
        process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 480
        while True:
            if process.poll() is not None:
                raise RuntimeError(f'{name} exited: inspect {stage}/server.log')
            try:
                http.request(port, '/health')
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise
                time.sleep(.02)
        return process, begin, time.perf_counter_ns(), stage
    except BaseException:
        http.stop(process)
        raise


def cold_pages(model):
    for path in model.glob('*.safetensors'):
        with path.open('rb') as source:
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def phases(stage):
    return [json.loads(m) for m in re.findall(r'MULTI_VLLM_PHASE (\{[^\r\n]+\})',
                                             (stage / 'server.log').read_text(errors='replace'))]


def control():
    from transformers import AutoTokenizer
    RUN.mkdir(exist_ok=True)
    hooks = RUN / 'hooks'
    hooks.mkdir(exist_ok=True)
    (hooks / 'sitecustomize.py').write_text('''import json,time
from vllm.v1.worker.gpu_worker import Worker
def timed(original,name):
 def call(self,*args,**kwargs):
  begin=time.perf_counter_ns()
  try:return original(self,*args,**kwargs)
  finally:
   runner=getattr(self,'model_runner',None)
   model=getattr(runner,'model',None)
   weights=sum(p.numel()*p.element_size() for p in model.parameters()) if name in ('load_model','reload_weights') and model is not None else None
   print('MULTI_VLLM_PHASE '+json.dumps(dict(name=name,ns=time.perf_counter_ns()-begin,weight_bytes=weights)),flush=True)
 return call
for name in ('init_device','load_model','compile_or_warm_up_model','reload_weights','sleep','wake_up'):
 if hasattr(Worker,name):setattr(Worker,name,timed(getattr(Worker,name),name))
''')
    a_model = ROOT / 'models/smollm2-135m'
    b_model = ROOT / 'linux-disk-model/hf'
    def prompt(model, i):
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        ids = tokenizer.encode((f'Example {i}: ' + 'Explain a practical scientific observation in plain language. ' * 100),
                               add_special_tokens=False)[:128]
        text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        assert len(tokenizer.encode(text, add_special_tokens=False)) == 128
        return text
    a_text = prompt(a_model, 0)
    prompts = [prompt(b_model, i + 1) for i in range(3)]
    rows = []
    a = b = None
    try:
        a, _, _, _ = launch('active-a', a_model, 8301, hooks)
        expected_a = http.token(8301, a_text, time.perf_counter_ns())
        http.request(8301, '/sleep?level=1', {})
        b, _, _, b_stage = launch('retained-b', b_model, 8300, hooks)
        references = [http.token(8300, text, time.perf_counter_ns()) for text in prompts]
        http.request(8300, '/sleep?level=2', {})
        for repeat, (text, reference) in enumerate(zip(prompts, references)):
            http.request(8301, '/wake_up', {})
            active_a = http.token(8301, a_text, time.perf_counter_ns())
            assert (active_a['ids'], active_a['text']) == (expected_a['ids'], expected_a['text'])
            cold_pages(b_model)
            before = http.disk_bytes()
            begin = time.perf_counter_ns()
            http.request(8301, '/sleep?level=1', {})
            parked = time.perf_counter_ns()
            http.request(8300, '/wake_up?tags=weights', {})
            weights_awake = time.perf_counter_ns()
            http.request(8300, '/collective_rpc', dict(method='reload_weights', kwargs=dict(weights_path=str(b_model))))
            reloaded = time.perf_counter_ns()
            http.request(8300, '/wake_up?tags=kv_cache', {})
            awake = time.perf_counter_ns()
            output = http.token(8300, text, begin)
            exact = (output['ids'], output['text']) == (reference['ids'], reference['text'])
            row = dict(tier='disk-level2', repeat=repeat, total_ns=output['ttft_ns'],
                       park_a_ns=parked-begin, wake_weights_ns=weights_awake-parked,
                       reload_ns=reloaded-weights_awake, wake_kv_ns=awake-reloaded,
                       request_to_first_ns=output['ttft_ns']-(awake-begin),
                       disk_bytes=http.disk_bytes()-before, exact=exact,
                       prompt_tokens=128, output_tokens=1)
            rows.append(row)
            print('MULTI_VLLM_ACTIVATE', json.dumps(row), flush=True)
            assert exact, row
            http.request(8300, '/sleep?level=2', {})
        retained_phases = phases(b_stage)
        http.stop(b)
        b = None
        for repeat, (text, reference) in enumerate(zip(prompts, references)):
            http.request(8301, '/wake_up', {})
            active_a = http.token(8301, a_text, time.perf_counter_ns())
            assert (active_a['ids'], active_a['text']) == (expected_a['ids'], expected_a['text'])
            cold_pages(b_model)
            before = http.disk_bytes()
            begin = time.perf_counter_ns()
            http.request(8301, '/sleep?level=1', {})
            parked = time.perf_counter_ns()
            b, spawn, ready, stage = launch(f'fresh-b-{repeat}', b_model, 8300, hooks)
            output = http.token(8300, text, begin)
            exact = (output['ids'], output['text']) == (reference['ids'], reference['text'])
            row = dict(tier='disk-fresh', repeat=repeat, total_ns=output['ttft_ns'],
                       park_a_ns=parked-begin, spawn_to_ready_ns=ready-spawn,
                       request_to_first_ns=output['ttft_ns']-(ready-begin),
                       disk_bytes=http.disk_bytes()-before, exact=exact,
                       prompt_tokens=128, output_tokens=1)
            http.stop(b)
            b = None
            row['phases'] = phases(stage)
            rows.append(row)
            print('MULTI_VLLM_ACTIVATE', json.dumps(row), flush=True)
            assert exact, row
        http.request(8301, '/wake_up', {})
        final_a = http.token(8301, a_text, time.perf_counter_ns())
        assert (final_a['ids'], final_a['text']) == (expected_a['ids'], expected_a['text'])
    finally:
        http.stop(b)
        http.stop(a)
        result = dict(passed=len(rows)==6 and all(row['exact'] for row in rows), diagnostic=True,
                      boundary='Already booted guest, A serves before activation. Timer includes A level-1 parking, B level-2 wake plus original reload_weights from local ext4/virtio disk or fresh process/context/engine, 128/1 text HTTP/SSE loopback TCP including server tokenizer/detokenizer and prefill. Context8192, memory fraction .85, max requests128. Shared hw launcher/tap/pinning/quiet-host and final20 samples pending. Disk bytes are virtio sectors; logical weight bytes are production model parameter sizes, not PCIe traffic. No ratio to unequal native decode diagnostic.',
                      rows=rows, retained_phases=locals().get('retained_phases', []))
        (RUN / 'result.json').write_text(json.dumps(result, indent=2))
    assert result['passed'], 'vLLM activation failed; inspect own stage logs'


def main():
    disk = module('linux_disk', 'linux-disk.py')
    disk.RUN = RUN
    try:
        disk.prepare()
        pair = disk.load()
        source = inspect.getsource(pair.guest)
        source = source.replace(str(paths['venvs'] / 'perf-sglang'), str(paths['venvs'] / 'perf-vllm'))
        source = source.replace("'-smp', '4', '-m', '24576'", "'-smp', '8', '-m', '32768'")
        source = source.replace("str(ROOT / 'init.cpio.gz')", "str(RUN / 'init.cpio.gz')")
        anchor = "    for device in ('0000:02:00.0'"
        assert source.count(anchor) == 1
        source = source.replace(anchor, "    command += ['-drive', f'if=none,id=model,format=raw,cache=none,aio=threads,readonly=on,file={DISK}', '-device', 'virtio-blk-pci,drive=model']\n" + anchor)
        exec(source, globals())
        guest()
    finally:
        DISK.unlink(missing_ok=True)
        vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor != '0x10de':
            raise RuntimeError('STOP GPU vendor ' + vendor)
        boot = RUN / 'boot.log'
        if boot.exists():
            text = boot.read_text(errors='replace')
            if 'Xid (' in text or 'Graphics Exception:' in text:
                module('disk_activate', 'health.py').health()


if __name__ == '__main__':
    control() if '--guest' in sys.argv else main()
