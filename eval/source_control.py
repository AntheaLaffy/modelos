"""Original CUDA component and Image controls in the existing GPU job/stock guest."""
import importlib
import json
from pathlib import Path
import shlex

from eval import stock
from eval.guest import launch
from tools.paths import paths

TOKENIZERS = paths['venvs']/'perf-sglang/lib/python3.12/site-packages/tokenizers'
INPUTS = (paths['stock_init'], paths['stock_root'], paths['stock_kernel'], TOKENIZERS)


def freeze(config, storage):
    module = importlib.import_module(config['module'])
    return dict(module=config['module'], inputs=module.freeze(config['inputs'], storage),
                bench=config.get('bench'))


def execute(job, config):
    root = job/'source-control'
    root.mkdir()
    manifest = root/'inputs.json'
    manifest.write_text(json.dumps(config['inputs'], indent=2)+'\n')
    argv = ['/usr/bin/python3', '-m', config['module'],
            'worker', str(manifest), str(root/'data')]
    # The original read-only model Image is attached as a raw data disk. No
    # model export/copy, new kernel or filesystem is prepared for this control.
    (root/'guest.sh').write_text('set -eu\nexport PATH=/usr/sbin:/usr/bin:/sbin:/bin\n'
        'modprobe virtio_blk\nexec env LD_LIBRARY_PATH=/usr/lib PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='+
        shlex.quote(str(Path(__file__).resolve().parents[1])+':'+str(TOKENIZERS.parent))+' '+shlex.join(argv)+'\n')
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


if __name__ == '__main__':
    # Export link metadata beside the existing read-only input server. The
    # original root stays in place; directory aliases must not be traversed.
    import sys
    server = Path(sys.argv[1])
    links = {}
    for name in ('baselines/stock-init', 'baselines/stock-root',
                 'venvs/perf-sglang/lib/python3.12/site-packages/tokenizers'):
        for path in (server/name).rglob('*'):
            if path.is_symlink():
                links[str(path.relative_to(server))] = str(path.readlink())
    print(json.dumps(links, indent=1))
