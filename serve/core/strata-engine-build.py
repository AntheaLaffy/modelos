#!/usr/bin/env python3
"""Build a host-annotated Strata for segmented capture. Compute sources stay intact."""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

repo=Path(__file__).resolve().parents[2]
state=Path('/workspaces/build/core-strata')
source=state/'source'
overlay=state/'annotated-source'
build=state/'annotated-build'
cmake_root=state/'cmake'
cmake=cmake_root/'cmake/data/bin/cmake'
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
env=dict(os.environ,HOME=str(state/'home'),TMPDIR=str(state/'tmp'),
    CUDA_CACHE_PATH=str(state/'cuda-cache'),CUDACXX=str(cuda/'bin/nvcc'),
    LD_LIBRARY_PATH=str(cuda/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
with (state/'cpu-build.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not cmake.exists():
        with urllib.request.urlopen('https://pypi.org/pypi/cmake/3.31.6/json',timeout=60) as response:
            release=json.load(response)
        wheel=next(x for x in release['urls'] if 'manylinux' in x['filename'] and 'x86_64' in x['filename'])
        with urllib.request.urlopen(wheel['url'],timeout=120) as response:
            data=response.read()
        assert hashlib.sha256(data).hexdigest()==wheel['digests']['sha256']
        cmake_root.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(cmake_root)
        cmake.chmod(0o755)
        for name in ('ctest','cpack'):
            (cmake.parent/name).chmod(0o755)
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==\
        '586dc5e4611bee21b695098921807b71bb4785b3'
    if not overlay.exists():
        overlay.mkdir()
        for name in ('src','include','cmake','third_party','data','tests'):
            subprocess.run(['cp','-al',str(source/name),str(overlay/name)],check=True)
        for name in ('CMakeLists.txt','LICENSE'):
            if (source/name).exists():shutil.copyfile(source/name,overlay/name)
    # This revision declares two test targets even with BUILD_TESTS=OFF.
    # Supply their source tree, but only compile the production strata target.
    if not (overlay/'tests').exists():
        subprocess.run(['cp','-al',str(source/'tests'),str(overlay/'tests')],check=True)
    subprocess.run(['python3',str(repo/'serve/core/strata-instrument.py'),str(overlay)],check=True)
    subprocess.run([str(cmake),'-S',str(overlay),'-B',str(build),
        '-DCMAKE_BUILD_TYPE=Release','-DSTRATA_ENABLE_CUDA=ON','-DSTRATA_PORTABLE=ON',
        '-DSTRATA_BUILD_TESTS=OFF','-DSTRATA_MMQ_KQUANTS=OFF',
        '-DCMAKE_CUDA_ARCHITECTURES=120','-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared',
        '-DCUDAToolkit_ROOT='+str(cuda),'-DCMAKE_CUDA_COMPILER='+str(cuda/'bin/nvcc'),
        '-DSTRATA_GGML_DIR='+str(state/'dependencies/llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d')],
        env=env,check=True)
    subprocess.run([str(cmake),'--build',str(build),'--target','strata','-j2'],env=env,check=True)
    print('STRATA_ANNOTATED_ENGINE',build/'strata',flush=True)
