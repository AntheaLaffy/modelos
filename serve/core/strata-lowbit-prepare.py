#!/usr/bin/env python3
"""Prepare public 3-bit candidates using the pinned engine's production tools.

One GGUF copy, inside a PVC ext4 image. This does not replace the active local
NVFP4 image or acquire gpu.lock. Activation is a separate step after that
resident control is finished. No expert re-quantization is performed here.
"""
import argparse
import concurrent.futures
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

STATE = Path('/workspaces/build/core-strata')
CANDIDATES = {
    'UD-Q3_K_XL': ('unsloth/Qwen3.8-Flash-Next-GGUF',
        '38bb39ee97821de2c9009abb7e93950eec396e66', 3, 'Qwen3.8-Flash-Next-UD-Q3_K_XL', 104),
    'IQ3_S': ('ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF',
        'ed59f92082b1e93c0e96d60a8b11aab089b52f09', 2, 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S', 100),
    'IQ3_XXS': ('ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF',
        'ed59f92082b1e93c0e96d60a8b11aab089b52f09', 2, 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS', 92),
    'IQ2_XS': ('ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF',
        'ed59f92082b1e93c0e96d60a8b11aab089b52f09', 2, 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS', 84),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quant', choices=CANDIDATES, default='UD-Q3_K_XL')
    a = p.parse_args()
    repo, revision, count, stem, image_gib = CANDIDATES[a.quant]
    directory = Path('/workspaces/models/strata-resident')/a.quant.lower()
    directory.mkdir(parents=True, exist_ok=True)
    disk = directory/f'pack-{a.quant.lower()}-{revision[:8]}.raw'
    root = directory/'prepare-mount'
    config = directory/'model-config.json'
    assert directory.resolve().is_relative_to('/workspaces')
    with (directory/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.exists() and disk.exists():
            print('LOWBIT_READY', config, flush=True)
            return
        url = f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
        with urllib.request.urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        assert metadata['sha'] == revision
        names = [f'{a.quant}/{stem}-{i:05}-of-{count:05}.gguf' for i in range(1,count+1)]
        entries = [next(e for e in metadata['siblings'] if e['rfilename']==name) for name in names]
        assert all(e['size'] > 0 for e in entries)
        env = dict(os.environ, HOME=str(STATE/'home'), TMPDIR=str(STATE/'tmp'),
            PYTHONDONTWRITEBYTECODE='1',
            STRATA_GGUF_PY=str(STATE/'dependencies/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d/gguf-py'),
            LD_LIBRARY_PATH=f'{STATE}/tools/usr/lib/x86_64-linux-gnu:/workspaces/modelos/baselines/stock-root/usr/lib/x86_64-linux-gnu',
            MKE2FS_CONFIG=str(STATE/'tools/etc/mke2fs.conf'))
        if not disk.exists():
            space = os.statvfs(directory)
            assert space.f_bavail*space.f_frsize > sum(e['size'] for e in entries)+(12<<30)
            with disk.open('xb') as stream:
                stream.truncate(image_gib<<30)
            subprocess.run([str(STATE/'tools/usr/sbin/mkfs.ext4'),'-q','-m','0',str(disk)],env=env,check=True)
        root.mkdir(exist_ok=True)
        if not os.path.ismount(root):
            assert not list(root.iterdir()), 'refuse to hide preexisting files'
            subprocess.run(['mount','-t','ext4','-o','loop',str(disk),str(root)],check=True)
        device = subprocess.check_output(['findmnt','-n','-o','SOURCE','--target',str(root)],text=True).strip()
        assert device.startswith('/dev/loop')
        assert device+':' in subprocess.check_output(['losetup','-j',str(disk)],text=True)
        subprocess.run(['losetup','--direct-io=on',device],check=True)
        try:
            spec = importlib.util.spec_from_file_location('pack_fetch',Path(__file__).with_name('strata-prepare.py'))
            fetch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fetch)
            fetch.ROOT = root/'gguf'
            fetch.URL = f'https://huggingface.co/{repo}/resolve/{revision}/'
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(fetch.fetch,entries))
            # CPU/RAM-heavy conversions must not overlap a measurement guest.
            with (STATE/'cpu-build.lock').open('a') as cpu_lock:
                fcntl.flock(cpu_lock,fcntl.LOCK_EX)
                python = STATE/'image/opt/strata/terminal/python/bin/python3'
                source = Path('/workspaces/modelos/baselines/strata')
                def tool(name,*args):
                    subprocess.run([str(python),str(source/'tools'/name),*map(str,args)],env=env,check=True,cwd=source)
                shard = root/'gguf'/names[0]
                pack = root/'pack'
                if not (pack/'PREPARED').exists():
                    tool('iq_pack.py','--gguf',shard,'--out',pack,'--compat-bf16')
                    assert (pack/'native_experts.txt').exists() and (pack/'tokenizer/vocab.json').exists()
                    (pack/'PREPARED').write_text('production iq_pack completed\n')
                mtp = root/'mtp'
                if not (mtp/'rt/PREPARED').exists():
                    tool('mtp_fetch.py','fetch','--out',mtp)
                    tool('mtp_pack.py','--src',mtp,'--experts','q2_0','--out',mtp/'mtp-q2_0.gguf')
                    tool('mtp_rt.py','--gguf',mtp/'mtp-q2_0.gguf','--out',mtp/'rt')
                    assert (mtp/'rt/experts.bin').exists()
                    (mtp/'rt/PREPARED').write_text('production MTP fetch/pack/runtime conversion completed\n')
                paths = dict(pack='pack',native='gguf/'+names[0],mtp='mtp/rt')
                if count == 2:
                    paths['ple']='gguf/'+names[1]
                sys.path.insert(0,str(source/'tools'))
                from gguf_reader import GGUFFile
                ple_types=[tensor.type_name for name in names for tensor in GGUFFile(root/'gguf'/name).tensors
                           if tensor.name=='per_layer_token_embd.weight']
                assert len(ple_types)==1, 'one authoritative PLE tensor is required'
                model = dict(kind='native-gguf',repo=repo,revision=revision,quant=a.quant,
                    disk=str(disk),paths=paths,
                    precision=f'{a.quant} mixed experts/dense, {ple_types[0]} PLE, production Q2_0 MTP; INT8 KV; top-10 retained',
                    files=entries)
                (root/'model-config.json').write_text(json.dumps(model,indent=2)+'\n')
            subprocess.run(['sync','-f',str(root)],check=True)
        finally:
            subprocess.run(['umount',str(root)],check=True)
        config.write_text(json.dumps(model,indent=2)+'\n')
        print('LOWBIT_READY',config,flush=True)

if __name__=='__main__':
    main()
