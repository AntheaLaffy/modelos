#!/usr/bin/env python3
"""Build a GPU-state image by running an ordinary engine under the RM recorder.

Reference-guest capture only. Images contain local proprietary driver/library
bytes and belong under /workspaces/kernels, never in Git.
"""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
BASE = Path('/workspaces/kernels')


def prepare(output=None):
    nv = Path('/workspaces/modelos/sources/nvidia-stock')
    out = Path(output) if output is not None else BASE / 'image-build'
    assert out.resolve().is_relative_to('/workspaces'), 'Recorder output must stay on the PVC'
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('recorder_patch', Path(__file__).with_name('image-recorder.patch.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.source(REPO, out / 'recorder.c')
    subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra', '-pthread', str(out / 'recorder.c'), '-ldl',
                    '-I' + str(BASE), '-I' + str(nv / 'src/common/sdk/nvidia/inc'),
                    '-I' + str(nv / 'kernel-open/common/inc'), '-I' + str(nv / 'kernel-open/nvidia-uvm'),
                    '-I' + str(nv / 'src/nvidia/arch/nvalloc/unix/include'), '-o', str(out / 'recorder.so.new')], check=True)
    (out / 'recorder.so.new').replace(out / 'recorder.so')
    return out


async def capture(run, config):
    import aiohttp
    command = json.loads((config / 'command.json').read_text())
    requests = json.loads((config / 'requests.json').read_text())
    (run/'engine.json').write_text(json.dumps(dict(python=command[0]))+'\n')
    hooks = run / 'hooks'
    hooks.mkdir()
    shutil.copyfile(BASE / 'image-build/recorder.so', run / 'recorder.so')
    shutil.copyfile(Path(__file__).with_name('image-hook.py'), hooks / 'image-hook.py')
    (hooks / 'sitecustomize.py').write_text('import importlib.machinery, importlib.util, sys\n' +
        's=importlib.machinery.PathFinder.find_spec("sitecustomize",[p for p in sys.path if p!=%r])\n' % str(hooks) +
        'if s is not None:\n m=importlib.util.module_from_spec(s)\n s.loader.exec_module(m)\n' +
        's=importlib.util.spec_from_file_location("image_hook",%r)\nm=importlib.util.module_from_spec(s)\ns.loader.exec_module(m)\nm.install()\n' % str(hooks / 'image-hook.py'))
    (run / 'phase').write_text('warmup')
    key = secrets.token_hex(32)
    environment = dict(os.environ, **requests.get('environment', {}))
    pythonpath = environment.get('PYTHONPATH', '')
    environment.update(MODELOS_IMAGE_CAPTURE=str(run), L1_TRACE_DELTA='1',
                       LD_PRELOAD=str(run / 'recorder.so'),
                       PYTHONPATH=str(hooks) + (os.pathsep + pythonpath if pythonpath else ''))
    environment['MODELOS_IMAGE_OUTPUT_METHOD'] = requests.get('output_method',
        'sglang.srt.layers.sampler.Sampler.forward' if 'sglang.launch_server' in command else '')
    environment['MODELOS_IMAGE_INPUT_METHOD'] = requests.get('input_method', '')
    environment['MODELOS_IMAGE_INPUT_MODE'] = requests.get('input_mode', '')
    environment['MODELOS_IMAGE_COMPILE_INPUT'] = str(int(requests.get('compile_input', False)))
    environment['MODELOS_IMAGE_RECORD_INPUTS'] = str(int(requests.get('record_inputs', False)))
    environment['MODELOS_IMAGE_INPUT_SLOTS'] = json.dumps(requests.get('input_slots', {}))
    environment['MODELOS_IMAGE_RETURN_TENSOR'] = requests.get('return_tensor', '')
    command += ['--api-key', key]
    server = await asyncio.create_subprocess_exec(*command, env=environment, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.STDOUT, start_new_session=True)

    async def logging():
        with (run / 'server.log').open('w') as log:
            async for line in server.stdout:
                log.write(line.decode(errors='replace').replace(key, '[temporary credential]'))
                log.flush()

    logger = asyncio.create_task(logging())
    try:
        async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + key},
                                        timeout=aiohttp.ClientTimeout(total=1800)) as client:
            deadline = time.monotonic() + 1200
            unreachable = None
            while True:
                if server.returncode is not None:
                    raise RuntimeError('Engine exited %d before readiness: %s; inspect local server.log'
                                       % (server.returncode, unreachable))
                if time.monotonic() > deadline:
                    raise TimeoutError('Engine not ready after 1200 s: %s' % unreachable)
                try:
                    path = requests.get('readiness_path', '/model_info' if 'sglang.launch_server' in command else '/health')
                    async with client.get('http://127.0.0.1:8000' + path, timeout=aiohttp.ClientTimeout(total=2)) as response:
                        if response.status == 200:
                            break
                        unreachable = '%s returned HTTP %d' % (path, response.status)
                except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                    unreachable = repr(error)
                await asyncio.sleep(1)

            async def request(case):
                body = dict(model='perf', prompt=case['input_ids'], max_tokens=case['outputs'], temperature=0,
                            stream=True, return_token_ids=True, ignore_eos=True)
                batched=bool(case['input_ids']) and isinstance(case['input_ids'][0],list)
                sequences=[[] for _ in range(len(case['input_ids']) if batched else 1)]
                async with client.post('http://127.0.0.1:8000/v1/completions', json=body) as response:
                    assert response.status == 200, response.status
                    async for line in response.content:
                        if not line.startswith(b'data: '):
                            continue
                        payload = line[6:].strip()
                        if payload == b'[DONE]':
                            break
                        for choice in json.loads(payload).get('choices', []):
                            index=choice['index'];assert 0<=index<len(sequences)
                            sequences[index].extend(choice.get('token_ids') or [])
                assert all(len(t)==case['outputs'] for t in sequences), [len(t) for t in sequences]
                return sequences if batched else sequences[0]

            warmups=[]
            for _ in range(2):
                warmups.append(await request(requests['warmup']))
            rows = []
            for phase, case in zip(('prompt-a', 'prompt-b'), requests['capture']):
                if requests.get('flush_before_capture'):
                    async with client.post('http://127.0.0.1:8000/flush_cache?timeout=30') as response:
                        assert response.status == 200, (response.status, await response.text())
                (run / 'phase').write_text(phase)
                tokens = await request(case)
                rows.append(dict(phase=phase, input_ids=case['input_ids'], output_ids=tokens))
                (run / 'phase').write_text('idle')
                print('IMAGE_CAPTURE_REQUEST', phase, len(tokens), flush=True)
            (run / 'reference.json').write_text(json.dumps(rows, indent=2) + '\n')
            if requests.get('compile_input'):
                assert requests['warmup']==requests['capture'][0], 'Need an unmodified engine reference for this compiled shape'
                (run/'unmodified-reference.json').write_text(json.dumps(warmups[0])+'\n')
                assert rows[0]['output_ids']==warmups[0], 'Compiled engine call differs from its unmodified cold reference'
    finally:
        if server.returncode is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(server.wait(), 30)
            except asyncio.TimeoutError:
                os.killpg(server.pid, signal.SIGKILL)
                await server.wait()
        await logger
    slots = list(run.glob('slots-*-prompt-a-*.json'))
    assert slots, 'No stock engine program was observed'
    print('IMAGE_CAPTURE_COMPLETE', run, slots[0].name, flush=True)
    sys.path.insert(0, str(REPO / 'serve/gpu-l1'))
    spec = importlib.util.spec_from_file_location('image_state', Path(__file__).with_name('image-state.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.compile_state(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    build = commands.add_parser('build')
    build.add_argument('config', type=Path, help='command.json and requests.json; stock OpenAI-compatible engine')
    record = commands.add_parser('capture')
    record.add_argument('run', type=Path)
    record.add_argument('config', type=Path)
    commands.add_parser('prepare')
    inspect = commands.add_parser('inspect')
    inspect.add_argument('run', type=Path)
    streams = commands.add_parser('streams', help='compile exact recorded GPFIFO entries, pushbuffers and host writes')
    streams.add_argument('run', type=Path)
    restore = commands.add_parser('restore', help='restore the captured GPU state and run its recorded program natively')
    restore.add_argument('run', type=Path)
    native = commands.add_parser('native')
    native.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action in ('restore','native'):
        spec = importlib.util.spec_from_file_location('image_native', Path(__file__).with_name('image-native.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if args.action=='restore':module.restore(args.run)
        else:module.run_native(args.root)
    elif args.action == 'streams':
        spec = importlib.util.spec_from_file_location('image_stream', Path(__file__).with_name('image-stream.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.compile_streams(args.run)
    elif args.action == 'inspect':
        sys.path.insert(0, str(REPO / 'serve/gpu-l1'))
        spec = importlib.util.spec_from_file_location('image_state', Path(__file__).with_name('image-state.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.compile_state(args.run)
    elif args.action == 'prepare':
        prepare()
    elif args.action == 'build':
        prepare()
        subprocess.run(['flock', '/workspaces/gpu.lock', 'python3', str(Path(__file__).with_name('guest.py')),
                        'image', '1', str(args.config.resolve())], check=True)
    else:
        asyncio.run(capture(args.run, args.config))


if __name__ == '__main__':
    main()
