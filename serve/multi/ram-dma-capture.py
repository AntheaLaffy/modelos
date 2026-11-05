#!/usr/bin/env python3
"""Capture bulk pinned-H2D production copy programs using modelos image build.

Private compiler and shared launcher only. Produces activation artifacts;
no RAM latency is claimed by this capture/build milestone.
"""
import importlib.util
import json
import lzma
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import traceback

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
RUN = ROOT / 'ram-dma-capture'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare():
    capture = module('multi_capture_dma', REPO / 'serve/multi/capture.py')
    tool, second = capture.prepare()
    kernels = tool.parent
    # Preserve the existing Image compiler; only its private boot adapter is
    # redirected to the common CPU/RAM/tap/disk policy.
    for name in ('modelos', 'image.py', 'image-native.py'):
        path = kernels / name
        text = path.read_text()
        text = re.sub(r"\['flock',\s*(?:'-n',\s*)?'/workspaces/gpu.lock',", '[', text)
        path.write_text(text)
    path = kernels / 'guest.py'
    text = path.read_text().replace("Path('/workspaces/serve/last-guest.json')", "Path('/workspaces/multi/last-guest.json')")
    old = """        with (run/'console.log').open('wb') as f:
            guest=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            try:
                manifest['qemu_exit']=guest.wait(timeout=3600)
            except BaseException:
                guest.kill();guest.wait();raise"""
    new = f"""        import importlib.util
        spec=importlib.util.spec_from_file_location('multi_image_shared_launcher', {str(REPO / 'serve/eval/guest.py')!r})
        shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
        with shared.launch(cmd,run/'guest',profile='small',lock_held=True) as guest:
            console=run/'console.log';console.unlink(missing_ok=True);console.symlink_to(guest.run_dir/'eval-boot.log')
            deadline=time.monotonic()+120
            while 'PERF_DRIVER_READY' not in console.read_text(errors='replace'):
                assert guest.poll() is None,'Image capture guest exited'
                assert time.monotonic()<deadline,'Image capture driver readiness timeout'
                time.sleep(.1)
            guest.verify()
            manifest['launcher']=str(guest.run_dir/'launcher.json')
            manifest['qemu_exit']=guest.wait(timeout=1000)"""
    assert text.count(old) == 1
    text = text.replace(old, new).replace("4 vCPU, 24 GiB; not ModelOS", "shared launcher small guest, 8 pinned vCPUs, 32 GiB, tap/vhost; untimed Image capture")
    path.write_text(text)
    init = ROOT / 'init-root'
    for name in ('failover', 'net_failover', 'virtio_net'):
        original = next(Path('/workspaces/build/perf/root/usr/lib/modules').rglob(name + '.ko.xz'))
        (init / (name + '.ko')).write_bytes(lzma.decompress(original.read_bytes()))
    script = (init / 'init').read_text()
    script = script.replace('ip link set lo up', 'ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2')
    (init / 'init').write_text(script)
    with (ROOT / 'init.cpio.gz').open('wb') as output:
        subprocess.run(['bash', '-o', 'pipefail', '-c', 'find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1'], cwd=init, stdout=output, check=True)
    return tool, second


def main():
    RUN.mkdir(exist_ok=True)
    rows = []
    result = dict(passed=False, preparation_only=True, rows=rows,
                  boundary='Untimed production CUDA pinned-H2D graph capture before original SGLang decode graph. Existing modelos image build with private boot adapter through shared small launcher. Context8192 .85 max128, native captured-prefix 128/8 fixture; no HTTP activation latency or OS ratio.')
    try:
        tool, second = prepare()
        hooks = RUN / 'hooks'
        hooks.mkdir(exist_ok=True)
        (hooks / 'sitecustomize.py').write_text('import runpy\nrunpy.run_path(%r)["install"]()\n' % str(REPO / 'serve/multi/ram-dma-hook.py'))
        for name, model in (('qwen', Path('/workspaces/models/qwen3-0.6b/hf')), ('smollm', second)):
            out = ROOT / ('image-dma-' + name)
            if out.exists():
                assert all((out / f).exists() for f in ('state.json', 'memory.bin', 'bzImage')), 'Inspect existing partial capture before retry: ' + str(out)
            else:
                config = RUN / ('config-' + name)
                config.mkdir(exist_ok=True)
                command = ['/workspaces/venvs/perf-sglang/bin/python', '-m', 'sglang.launch_server',
                           '--model-path', str(model), '--served-model-name', 'perf', '--host', '127.0.0.1', '--port', '8000',
                           '--dtype', 'bfloat16', '--context-length', '8192', '--mem-fraction-static', '.85',
                           '--max-running-requests', '128', '--max-total-tokens', '65536', '--chunked-prefill-size', '8192',
                           '--attention-backend', 'triton', '--cuda-graph-bs-decode', '1',
                           '--cuda-graph-backend-prefill', 'disabled', '--skip-server-warmup']
                vocab = json.loads((model / 'config.json').read_text())['vocab_size']
                def case(seed):
                    rng = random.Random(seed)
                    return dict(input_ids=[rng.randrange(100, min(vocab, 12000)) for _ in range(128)], outputs=8)
                fixture = dict(record_inputs=True, flush_before_capture=True, warmup=case(63),
                               capture=[case(61), case(62)], environment=dict(PYTHONPATH=str(hooks)))
                (config / 'command.json').write_text(json.dumps(command))
                (config / 'requests.json').write_text(json.dumps(fixture))
                with (RUN / (name + '-build.log')).open('wb') as log:
                    subprocess.run([sys.executable, str(tool), 'image', 'build', '--engine', 'sglang', '--model', str(model),
                                    '--config', str(config), '--output', str(out)], cwd=tool.parents[2],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
            state = json.loads((out / 'state.json').read_text())
            source = Path(state['source'])
            records = list(source.glob('weights-h2d-*.json'))
            assert len(records) == 1, 'No unique captured production H2D owner'
            weights = json.loads(records[0].read_text())
            row = dict(model=name, image=str(out), source=str(source), weight_bytes=weights['weight_bytes'],
                       weight_tensors=len(weights['weights']), image_bytes=state['payload_bytes'])
            rows.append(row)
            (out / 'weights-h2d.json').write_text(json.dumps(weights, indent=2))
            print('MULTI_DMA_IMAGE_BUILT', json.dumps(row), flush=True)
        result['passed'] = len(rows) == 2
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        (RUN / 'result.json').write_text(json.dumps(result, indent=2))
        vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
        if vendor != '0x10de':
            raise RuntimeError('STOP GPU vendor ' + vendor)
        faults=[]
        for log in RUN.glob('*-build.log'):
            for recorded in re.findall(r'^KERNEL_GUEST_START (.+)$',log.read_text(errors='replace'),re.M):
                source=Path(recorded.strip()).resolve()
                assert source.is_relative_to(ROOT), 'Capture source escaped this lane'
                console=source/'console.log'
                if console.exists():
                    text=console.read_text(errors='replace')
                    if 'Xid (' in text or 'Graphics Exception:' in text:faults.append(str(source))
        if faults:
            module('multi_dma_health',REPO/'serve/multi/disk-activate.py').health()
    assert result['passed'], 'Pinned-H2D Image build milestone failed; inspect own build/capture logs'


if __name__ == '__main__':
    main()
