"""Produce original vLLM BF16 coefficients through the existing job launcher."""
import argparse
import fcntl
import importlib
import json
from pathlib import Path
import shlex
import shutil
import tempfile
import time

from serve.eval import stock
from serve.eval.guest import launch
from serve.eval.result import save
from serve.image.vllm_image import admit_rotary
from serve.image.vllm_programs import validate_configuration
from tools.paths import paths

FORMAT = 'modelos-vllm8b-rotary-producer-v1'
BOUNDARY = 'original vLLM0.32 BF16 coefficient artifact; no inference or performance measurement'


def freeze(config, storage):
    if config.get('format') != FORMAT:
        raise ValueError('Unsupported coefficient producer')
    configuration = Path(config['configuration']).resolve(strict=True)
    validate_configuration(json.loads(configuration.read_text()))
    from serve.eval.artifacts import snapshot_file
    frozen = snapshot_file(configuration, Path(storage)/'qwen8b-configuration.json')
    return dict(format=FORMAT, configuration=frozen, boundary=BOUNDARY)


def plan(config, root):
    """Resolve the actual worker command without constructing a guest."""
    validate_configuration(json.loads(Path(config['configuration']).read_text()))
    root = Path(root).resolve()
    source = Path(__file__).resolve().parents[2]
    python = paths['venvs']/'perf-vllm/bin/python'
    if not python.is_file():
        raise ValueError('Missing original vLLM worker environment')
    cache = root/'worker-cache'
    environment = dict(HOME=str(cache/'home'), TMPDIR=str(cache/'tmp'),
        XDG_CACHE_HOME=str(cache/'home/.cache'), TRITON_CACHE_DIR=str(cache/'triton'),
        TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'), PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1',
        TOKENIZERS_PARALLELISM='false', LD_LIBRARY_PATH='/usr/lib', PYTHONPATH=str(source))
    argv = [str(python), str(source/'serve/gpu-native/model_oracle.py'),
        '--rotary-engine','vllm8b','--model-configuration',str(config['configuration']),
        '--rotary-output',str(root/'data/rotary')]
    return dict(argv=argv, environment=environment, cache=str(cache),
        read_roots=[str(python.parent.parent),str(config['configuration'])], boundary=BOUNDARY)


def execute(job, config):
    root = Path(job)/'native-rotary'
    root.mkdir()
    (root/'data').mkdir()
    worker = plan(config, root)
    for name in ('home','tmp','triton','inductor'):
        (Path(worker['cache'])/name).mkdir(parents=True)
    script = 'set -eu\nexport '+shlex.join([k+'='+v for k,v in worker['environment'].items()])+'\nexec '+shlex.join(worker['argv'])+'\n'
    (root/'guest.sh').write_text(script)
    save(root/'worker-command.json', worker)
    result = dict(pass_=False, diagnostic=True, consumer_pass=False, full_native_step=False,
        boundary=BOUNDARY, output=str(root/'data/rotary'))
    try:
        stock.prepare(root, read_roots=worker['read_roots'])
        with paths['gpu_lock'].open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with launch(stock.payload(root),root,profile='small',lock_held=True) as vm:
                deadline=time.monotonic()+180
                while True:
                    log=(root/'eval-boot.log').read_text(errors='replace')
                    if 'PERF_JOB_EXIT=0' in log:
                        break
                    if 'PERF_JOB_EXIT=' in log or vm.poll() is not None or time.monotonic()>=deadline:
                        raise RuntimeError('Original coefficient producer failed: '+log[-3000:])
                    time.sleep(.05)
        output, meta, receipt = admit_rotary(root/'data/rotary',
            json.loads(Path(config['configuration']).read_text()))
        result.update(pass_=True, payload=str(output), bytes=output.stat().st_size,
            receipt=receipt, producer=meta['producer'])
        return result
    except BaseException as error:
        result['error']=repr(error)
        raise
    finally:
        save(root/'done.json',result)
        # Reproducible stock boot inputs are caches. Keep console, commands,
        # actual coefficient bytes and all receipts on both success and failure.
        (root/'init.cpio.gz').unlink(missing_ok=True)
        shutil.rmtree(root/'init-root',ignore_errors=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',type=Path,required=True,metavar='MANIFEST')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='modelos-rotary-dry-run-') as directory:
        config=freeze(json.loads(args.dry_run.read_text()),Path(directory))
        print(json.dumps(dict(dry_run=True,**plan(config,Path(directory)/'worker')),indent=2))
