#!/usr/bin/env python3
"""Download the public pinned pack directly into its single PVC model image.

Requires e2fsprogs under core-strata/tools, mount/loop privileges, and the
cached public Hugging Face model API response at core-strata/model-api.json.
All large writes, including partial downloads, remain in /workspaces.
"""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

STATE = Path('/workspaces/build/core-strata')
MODELS = Path('/workspaces/models/strata-nvfp4')
ROOT = MODELS/'local-9b70ad3f'
DISK = MODELS/'pack-9b70ad3f.raw'
URL = ('https://huggingface.co/Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata/'
       'resolve/9b70ad3f640b2546449bd05387407a64113acf8b/')


def fetch(entry):
    path = ROOT/entry['rfilename']
    assert path.resolve().is_relative_to(ROOT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == entry['size']:
        return
    partial = path.with_name(path.name+'.partial')
    aria = STATE/'tools/usr/bin/aria2c'
    if aria.exists():
        env = dict(os.environ, HOME=str(STATE/'home'),
            LD_LIBRARY_PATH=f'{STATE}/tools/usr/lib/x86_64-linux-gnu:/workspaces/build/perf/root/usr/lib/x86_64-linux-gnu')
        args = [str(aria), '--no-conf', '--continue=true', '--auto-file-renaming=false',
                '--file-allocation=none', '--disk-cache=64M', '--max-connection-per-server=8',
                '--split=8', '--min-split-size=16M', '--max-overall-download-limit=64M',
                '--max-tries=30', '--retry-wait=5', '--summary-interval=60',
                '--console-log-level=warn', '--show-console-readout=false',
                '--dir='+str(path.parent), '--out='+partial.name]
        if entry.get('lfs') and os.environ.get('STRATA_VERIFY_DOWNLOAD_SHA') == '1':
            args += ['--check-integrity=true', '--checksum=sha-256='+entry['lfs']['sha256']]
        subprocess.run(args+[URL+entry['rfilename']+'?download=true'], env=env, check=True)
        assert partial.stat().st_size == entry['size']
        partial.rename(path)
        print('PACK_FILE_READY', entry['rfilename'], flush=True)
        return
    for attempt in range(30):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > entry['size']:
                raise ValueError('partial exceeds published size')
            if offset < entry['size']:
                req = urllib.request.Request(URL+entry['rfilename']+'?download=true',
                    headers={'Range': f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(req, timeout=120) as response:
                    if offset:
                        assert response.status == 206
                        assert response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')
                    with partial.open('ab' if offset else 'wb') as stream:
                        while block := response.read(8*1024*1024):
                            stream.write(block)
            assert partial.stat().st_size == entry['size']
            if entry.get('lfs'):
                digest = hashlib.sha256()
                with partial.open('rb') as stream:
                    for block in iter(lambda: stream.read(16*1024*1024), b''):
                        digest.update(block)
                assert digest.hexdigest() == entry['lfs']['sha256'], 'published SHA256 mismatch'
            partial.rename(path)
            print('PACK_FILE_READY', entry['rfilename'], flush=True)
            return
        except Exception as exc:
            print('PACK_RETRY', entry['rfilename'], attempt, str(exc), flush=True)
            time.sleep(5)
    raise RuntimeError(entry['rfilename'])


def main():
    for path in (STATE, MODELS, DISK):
        assert path.resolve().is_relative_to('/workspaces'), f'PVC path required: {path}'
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE/'DISK_READY').exists() and DISK.exists():
            return
        entries = json.loads((STATE/'model-api.json').read_text())['siblings']
        MODELS.mkdir(parents=True, exist_ok=True)
        if not DISK.exists():
            free = os.statvfs(MODELS)
            assert free.f_bavail*free.f_frsize > sum(x['size'] for x in entries)+(4<<30)
            with DISK.open('xb') as stream:
                stream.truncate(132<<30)
            env = dict(os.environ,
                LD_LIBRARY_PATH=f'{STATE}/tools/usr/lib/x86_64-linux-gnu:/workspaces/build/perf/root/usr/lib/x86_64-linux-gnu',
                MKE2FS_CONFIG=str(STATE/'tools/etc/mke2fs.conf'))
            subprocess.run([str(STATE/'tools/usr/sbin/mkfs.ext4'), '-q', '-m', '0', str(DISK)], env=env, check=True)
        ROOT.mkdir(exist_ok=True)
        if not os.path.ismount(ROOT):
            assert not list(ROOT.iterdir()), 'refuse to hide existing files with a mount'
            subprocess.run(['mount', '-t', 'ext4', '-o', 'loop', str(DISK), str(ROOT)], check=True)
        device = subprocess.check_output(['findmnt', '-n', '-o', 'SOURCE', '--target', str(ROOT)], text=True).strip()
        assert device.startswith('/dev/loop'), f'expected our loop-backed image: {device}'
        assert device+':' in subprocess.check_output(['losetup', '-j', str(DISK)], text=True)
        # Avoid caching the same download in both the inner ext4 and backing file.
        subprocess.run(['losetup', '--direct-io=on', device], check=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, entries))
        subprocess.run(['sync', '-f', str(ROOT)], check=True)
        subprocess.run(['umount', str(ROOT)], check=True)
        (STATE/'PACK_READY').write_text('Pinned revision; complete file sizes; HTTPS download.\n')
        (STATE/'DISK_READY').write_text('Single PVC-backed ext4 image, ready for read-only QEMU.\n')


if __name__ == '__main__':
    main()
