#!/usr/bin/env python3
"""Capture the multi-model pair with the existing Image builder in a private tree."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path('/workspaces/multi')
REPO = Path(__file__).resolve().parents[2]
SECOND = 'HuggingFaceTB/SmolLM2-135M'
REVISION = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
FILES = ('config.json', 'generation_config.json', 'merges.txt', 'model.safetensors',
         'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json')


def prepare():
    ROOT.mkdir(exist_ok=True)
    model = ROOT / 'models/smollm2-135m'
    model.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = model / name
        if target.exists():
            continue
        temporary = model / (name + '.part')
        with urllib.request.urlopen(f'https://huggingface.co/{SECOND}/resolve/{REVISION}/{name}', timeout=120) as source, temporary.open('wb') as output:
            shutil.copyfileobj(source, output)
        temporary.replace(target)
    config = json.loads((model / 'config.json').read_text())
    assert config['architectures'] == ['LlamaForCausalLM'], config['architectures']
    (model / 'source.json').write_text(json.dumps(dict(model=SECOND, revision=REVISION)) + '\n')
    compiler = ROOT / 'compiler'
    kernels = compiler / 'serve/kernels'
    shutil.copytree(REPO / 'serve/kernels', kernels, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    # Read-only source dependencies. No evidence or other lane's generated output is copied.
    for target, source in ((compiler / 'serve/gpu-l1', REPO / 'serve/gpu-l1'), (compiler / 'kernel', REPO / 'kernel')):
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
    for name in ('modelos', 'image.py', 'guest.py', 'image-native.py'):
        path = kernels / name
        text = path.read_text()
        text = text.replace("BASE=Path('/workspaces/kernels')", "BASE=Path('/workspaces/multi')")
        text = text.replace("BASE = Path('/workspaces/kernels')", "BASE = Path('/workspaces/multi')")
        text = text.replace("ROOT = Path('/workspaces/kernels/state-image')", "ROOT = Path('/workspaces/multi/state-image')")
        text = text.replace("['flock','/workspaces/gpu.lock'", "['flock','-n','/workspaces/gpu.lock'")
        text = text.replace("['flock', '/workspaces/gpu.lock'", "['flock', '-n', '/workspaces/gpu.lock'")
        text = text.replace('/usr/share/OVMF/', '/workspaces/serve/toolchain/usr/share/OVMF/')
        text = text.replace("'/boot/vmlinuz-6.12.113+deb13-amd64'", "'/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64'")
        text = text.replace('export HOME=/workspaces/build/perf/home-sglang', 'export HOME=/workspaces/multi/home TMPDIR=/workspaces/multi/tmp TORCHINDUCTOR_CACHE_DIR=/workspaces/multi/inductor TRITON_CACHE_DIR=/workspaces/multi/triton')
        if name == 'guest.py':
            text = text.replace("subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()", "(REPO/'source-revision').read_text().strip()")
            text = text.replace("Path('/workspaces/models/qwen3-0.6b/hf')", "Path(json.loads((a.source_run/'command.json').read_text())[json.loads((a.source_run/'command.json').read_text()).index('--model-path')+1])")
        path.write_text(text)
    (compiler / 'source-revision').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True))
    for name in ('home', 'tmp', 'image-build'):
        (ROOT / name).mkdir(exist_ok=True)
    for name in ('uvm-sizes.h', 'alloc-sizes.h'):
        shutil.copyfile(Path('/workspaces/kernels') / name, ROOT / name)
    init = ROOT / 'init-root'
    if not init.exists():
        shutil.copytree('/workspaces/build/perf/init-root', init, symlinks=True)
    (init / 'init').write_text((REPO / 'serve/perf/init.sh').read_text().replace('/workspaces/build/perf/job.sh', '/workspaces/multi/job.sh'))
    (init / 'init').chmod(0o755)
    with (ROOT / 'init.cpio.gz').open('wb') as output:
        subprocess.run(['bash', '-o', 'pipefail', '-c', 'find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1'], cwd=init, stdout=output, check=True)
    print('MULTI_PREPARED', model, config['architectures'], flush=True)
    return kernels / 'modelos', model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'qwen', 'smollm'))
    args = parser.parse_args()
    tool, second = prepare()
    if args.action == 'prepare':
        return
    vendor = Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
    if vendor != '0x10de':
        raise SystemExit(f'STOP: GPU vendor {vendor}')
    # Refuse a busy slot instead of adding a second waiter. The Image CLI also uses -n.
    with Path('/workspaces/gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('BLOCKED: gpu.lock busy; no GPU job queued')
        fcntl.flock(lock, fcntl.LOCK_UN)
    model = Path('/workspaces/models/qwen3-0.6b/hf') if args.action == 'qwen' else second
    environment = dict(os.environ, PATH='/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/serve/toolchain/usr/bin:/usr/local/cargo/bin:' + os.environ['PATH'], LD_LIBRARY_PATH='/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu', MODELOS_SERVE_TMP=str(ROOT / 'tmp'), TMPDIR=str(ROOT / 'tmp'), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, str(tool), 'image', 'build', '--engine', 'sglang', '--model', str(model), '--batch', '1', '--input-length', '64', '--output-length', '8', '--output', str(ROOT / ('image-' + args.action))], cwd=tool.parents[2], env=environment, check=True)


if __name__ == '__main__':
    main()
