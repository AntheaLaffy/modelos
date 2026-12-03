"""Original CUDA component and Image controls in the existing GPU job/stock guest."""
import importlib
import json
from pathlib import Path
import shlex

from eval import stock
from eval.guest import launch
from tools.paths import paths


def freeze(config, storage):
    module = importlib.import_module(config['module'])
    return dict(module=config['module'], inputs=module.freeze(config['inputs'], storage),
                bench=config.get('bench'))


def execute(job, config):
    module = importlib.import_module(config['module'])
    root = job/'source-control'
    root.mkdir()
    manifest = root/'inputs.json'
    manifest.write_text(json.dumps(config['inputs'], indent=2)+'\n')
    argv = [str(paths['venvs']/'perf-sglang/bin/python'), str(Path(module.__file__).resolve()),
            'worker', str(manifest), str(root/'data')]
    # The original read-only model Image is attached as a raw data disk. No
    # model export/copy, new kernel or filesystem is prepared for this control.
    (root/'guest.sh').write_text('set -eu\nexport PATH=/usr/sbin:/usr/bin:/sbin:/bin\n'
        'modprobe virtio_blk\nexec env LD_LIBRARY_PATH=/usr/lib PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='+
        shlex.quote(str(Path(__file__).resolve().parents[1]))+' '+shlex.join(argv)+'\n')
    stock.prepare(root, external_roots=[config['inputs']['library']] if config['inputs'].get('library') else [])
    with launch(stock.payload(root), root, profile=config['inputs'].get('profile', 'small'), no_disk=True,
                data_disks=[row['path'] for row in config['inputs'].get('data_disks', [])]) as vm:
        vm.wait(timeout=600)
    log = (root/'eval-boot.log').read_text(errors='replace')
    if 'PERF_JOB_EXIT=0' not in log:
        raise RuntimeError('Original component did not complete: '+log[-4000:])
    result = json.loads((root/'data/done.json').read_text())
    if not result.get('complete'):
        raise RuntimeError('Original component left no completed receipt')
    return result
