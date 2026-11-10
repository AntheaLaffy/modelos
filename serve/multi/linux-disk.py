#!/usr/bin/env python3
"""A remains active while fresh Linux B starts from one local disk image; pinned RAM follows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
import importlib.util
import inspect
import json
import lzma
import os
import shlex
import shutil
import subprocess


ROOT=paths['multi']
REPO=Path(__file__).resolve().parents[2]
RUN=ROOT/'linux-disk'
DISK=Path('/var/tmp/modelos-disk-tier/multi-linux-qwen.raw')


def load():
    spec=importlib.util.spec_from_file_location('linux_pair',REPO/'serve/multi/linux-pair.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def prepare(reserve_bytes=512<<20, writable=False, checkpoint=None):
    RUN.mkdir(exist_ok=True)
    # Reuse the installed filesystem tools read-only; all output stays in this lane.
    tools=ROOT/'toolchain'
    os.environ['LD_LIBRARY_PATH']=str(tools/'usr/lib/x86_64-linux-gnu')+':'+str(tools/'lib/x86_64-linux-gnu')+':'+os.environ.get('LD_LIBRARY_PATH','')
    mke2fs=tools/'usr/sbin/mke2fs';debugfs=tools/'usr/sbin/debugfs'
    assert mke2fs.is_file() and debugfs.is_file(), 'Installed ext4 tools unavailable'
    if (tools/'etc/mke2fs.conf').is_file():os.environ['MKE2FS_CONFIG']=str(tools/'etc/mke2fs.conf')
    (ROOT/'linux-disk-model').mkdir(exist_ok=True)
    model=paths['models']/'qwen3-0.6b/hf'
    files=[p for p in model.iterdir()if p.is_file()and p.suffix in ('.json','.txt','.safetensors','.model')]
    extra=[] if checkpoint is None else sorted(checkpoint.iterdir())
    assert all(p.is_file() and not p.is_symlink() for p in extra), 'Checkpoint directory must contain only regular files'
    size=(sum(p.stat().st_size for p in files+extra)+reserve_bytes+4095)&~4095
    # Exactly one bounded, dedicated local-tier file, owned and removed by this job.
    with DISK.open('xb')as image:image.truncate(size)
    subprocess.run([str(mke2fs),'-t','ext4','-q','-F','-m','0','-b','4096',str(DISK)],check=True)
    commands=RUN/'debugfs.commands'
    commands.write_text('mkdir /hf\n'+''.join('write %s /hf/%s\n'%(shlex.quote(str(p)),p.name)for p in files)+('mkdir /checkpoint\n'+''.join('write %s /checkpoint/%s\n'%(shlex.quote(str(p)),p.name)for p in extra) if extra else ''))
    with(RUN/'disk-stage.log').open('w')as log:
        subprocess.run([str(debugfs),'-w','-f',str(commands),str(DISK)],stdout=log,stderr=subprocess.STDOUT,check=True)
    detail=(RUN/'disk-stage.log').read_text(errors='replace')
    assert not any(message in detail for message in ('Could not', 'No space left', 'File not found', 'while writing')), 'debugfs staging error; inspect disk-stage.log'
    with DISK.open('rb')as image:
        os.fsync(image.fileno());os.posix_fadvise(image.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    init=RUN/'init-root'
    if not init.exists():shutil.copytree(ROOT/'init-root',init,symlinks=True,copy_function=os.link)
    modules=[]
    base=paths['stock_root']/'usr/lib/modules'
    for name in ('virtio_blk','mbcache','jbd2','crc16','crc32c_generic','crc32c_intel','ext4'):
        matches=list(base.rglob(name+'.ko.xz'))
        if matches:
            (init/(name+'.ko')).write_bytes(lzma.decompress(matches[0].read_bytes()))
            modules.append(name)
    script=(ROOT/'init-root/init').read_text()
    anchor='echo PERF_DRIVER_READY'
    assert script.count(anchor)==1
    setup='\n'.join('insmod /%s.ko || { echo MULTI_DISK_MODULE_FAIL; poweroff -f; }'%n for n in modules)
    setup+='\nmount -t ext4 -o '+('rw' if writable else 'ro,noload')+' /dev/vda /sysroot/workspaces/multi/linux-disk-model || { echo MULTI_DISK_MOUNT_FAIL; poweroff -f; }\n'
    script=script.replace(anchor,setup+anchor)
    path=init/'init';path.unlink();path.write_text(script);path.chmod(0o755)
    with(RUN/'init.cpio.gz').open('wb')as output:
        subprocess.run(['bash','-o','pipefail','-c','find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1'],cwd=init,stdout=output,check=True)
    (RUN/'disk.json').write_text(json.dumps(dict(image_bytes=size,files={p.name:p.stat().st_size for p in files})))


def main():
    created=False
    try:
        prepare();created=True
        pair=load()
        source=inspect.getsource(pair.guest)
        source=source.replace("'-smp', '4', '-m', '24576'", "'-smp', '8', '-m', '32768'")
        source=source.replace("str(ROOT / 'init.cpio.gz')", "str(RUN / 'init.cpio.gz')")
        source=source.replace('export HF_HUB_OFFLINE=1', 'export MODELOS_MULTI_RUN='+str(ROOT/'linux-disk')+' MODELOS_MULTI_DISK_BASELINE=1 MODELOS_MULTI_RAM_RELOAD=0\nexport HF_HUB_OFFLINE=1')
        anchor="    for device in ('0000:02:00.0'"
        assert source.count(anchor)==1
        source=source.replace(anchor,"    command += ['-drive', f'if=none,id=model,format=raw,cache=none,aio=threads,readonly=on,file={DISK}', '-device', 'virtio-blk-pci,drive=model']\n"+anchor)
        exec(source,globals());guest()
    finally:
        if created:DISK.unlink(missing_ok=True)


if __name__=='__main__':
    if '--guest'in sys.argv:
        os.environ.update(MODELOS_MULTI_RUN=str(RUN),MODELOS_MULTI_DISK_BASELINE='1',MODELOS_MULTI_RAM_RELOAD='0')
        spec=importlib.util.spec_from_file_location('activation_http',REPO/'serve/multi/activation-http.py')
        control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control);control.main()
    else:main()
