"""Build the capture recorder with a selector for every window and draft row count.

Input is the segmented recorder source of the 2026-11-05 MTP capture. The
`rows` target records the first solo window of each row count and the first
draft-head prompt pass and draft round of each row count.
"""
import argparse
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, default=Path('/workspaces/build/core-strata/segmented-recorder/recorder.c'))
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
text = a.source.read_text()


def replace(old, new):
    global text
    assert text.count(old) == 1, old[:80]
    text = text.replace(old, new)


replace('static int mos_window_pair(void){const char *p=getenv("MODELOS_STRATA_WINDOW_TARGET");'
        'return p&&(!strcmp(p,"prefill-decode") || !strcmp(p,"mtp"));}',
        'static int mos_window_pair(void){const char *p=getenv("MODELOS_STRATA_WINDOW_TARGET");'
        'return p&&(!strcmp(p,"prefill-decode") || !strcmp(p,"mtp") || !strcmp(p,"rows"));}\n'
        'static unsigned mos_window_rows;')
replace('    if(selected){mos_window_owner=(uintptr_t)owner;mos_window_selected++;}\n',
        '    if(target && !strcmp(target,"rows"))\n'
        '        selected=tokens>=1 && tokens<=8 && !(mos_window_rows&(1U<<tokens)) && (tokens!=1 || position>0) &&\n'
        '            (!mos_window_owner || mos_window_owner==(uintptr_t)owner);\n'
        '    if(selected && target && !strcmp(target,"rows"))mos_window_rows|=1U<<tokens;\n'
        '    if(selected){mos_window_owner=(uintptr_t)owner;mos_window_selected++;}\n')
replace(' if(!target || strcmp(target,"mtp") || kind>1 || rows<1 || rows>8)return 0;',
        ' if(!target || (strcmp(target,"mtp") && strcmp(target,"rows")) || kind>1 || rows<1 || rows>8)return 0;')
a.out.mkdir(parents=True, exist_ok=True)
source = a.out / 'recorder.c'
source.write_text(text)
nv = Path('/workspaces/modelos/sources/nvidia-stock')
subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-Wall', '-Wextra', '-pthread', str(source), '-ldl',
                '-I/workspaces/kernels', '-I' + str(nv / 'src/common/sdk/nvidia/inc'),
                '-I' + str(nv / 'kernel-open/common/inc'), '-I' + str(nv / 'kernel-open/nvidia-uvm'),
                '-I' + str(nv / 'src/nvidia/arch/nvalloc/unix/include'), '-o', str(a.out / 'recorder.so')], check=True)
print('RECORDER', a.out / 'recorder.so')
