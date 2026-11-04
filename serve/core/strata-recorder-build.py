#!/usr/bin/env python3
"""Specialize the existing recorder; generated binaries and traces stay on PVC."""
import argparse
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', type=Path, default=Path('/workspaces/build/core-strata/segmented-recorder'))
a = p.parse_args()
assert a.out.resolve().is_relative_to('/workspaces')
a.out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('image_recorder', ROOT/'serve/kernels/image-recorder.patch.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = a.out/'recorder.c'
module.source(ROOT, out)
text = out.read_text()


def replace(old, new, count=1):
    global text
    assert text.count(old) == count, (old[:100], text.count(old), count)
    text = text.replace(old, new)


declarations = '''
static int mos_segment_attach(uint64_t,uintptr_t,size_t);
static void mos_segment_retire(uint64_t);
static int mos_segment_flush(uint64_t,uint64_t,int);
'''
replace('static void image_before_doorbell(void);', 'static void image_before_doorbell(void);'+declarations)
replace('image_host_maps[id]=1;image_host_previous[id]=calloc(bytes,1);',
        'image_host_maps[id]=1;if(!mos_segment_attach(id,address,bytes))image_host_previous[id]=calloc(bytes,1);')
replace('image_host_maps[id]=1;image_host_previous[id]=calloc(size,1);',
        'image_host_maps[id]=1;if(!mos_segment_attach(id,(uintptr_t)cpu,size))image_host_previous[id]=calloc(size,1);')
replace('        if(!(m->prot&PROT_READ))continue;\n        for(size_t offset=0;offset<m->size;offset+=4096){',
        '        if(!(m->prot&PROT_READ))continue;\n        if(mos_segment_flush(m->id,seq,0))continue;\n        for(size_t offset=0;offset<m->size;offset+=4096){')
replace('        unsigned changed=0;\n        for(size_t offset=',
        '        if(mos_segment_flush(m->id,seq,1))continue;\n        unsigned changed=0;\n        for(size_t offset=')
replace('event(6,next_seq(),(uintptr_t)p,n,maps[i].id,0,0,NULL,0);',
        'mos_segment_retire(maps[i].id);event(6,next_seq(),(uintptr_t)p,n,maps[i].id,0,0,NULL,0);')
replace('image_host_maps[id]=0;free(image_host_previous[id]);',
        'mos_segment_retire(id);image_host_maps[id]=0;free(image_host_previous[id]);')
text += '\n'+(ROOT/'serve/core/strata-segments.c').read_text()
out.write_text(text)
nv = Path('/workspaces/src/nvidia-stock')
subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra', '-pthread', str(out), '-ldl',
    '-I/workspaces/kernels', '-I'+str(nv/'src/common/sdk/nvidia/inc'),
    '-I'+str(nv/'kernel-open/common/inc'), '-I'+str(nv/'kernel-open/nvidia-uvm'),
    '-I'+str(nv/'src/nvidia/arch/nvalloc/unix/include'), '-o', str(a.out/'recorder.so')], check=True)
print('STRATA_SEGMENTED_RECORDER', a.out/'recorder.so')
