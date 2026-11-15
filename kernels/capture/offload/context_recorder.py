#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the ONE existing host row recorder without its old8GiB archive cap.

No kernel/engine/source tree is built or copied. Compile the same original
host source from stdin into its existing recorder.so, under the lane's normal
build/GPU locks. Streaming output and actual I/O errors remain authoritative.
"""
from pathlib import Path
import argparse,subprocess,os,sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.source_layout import recorder_source

def function_span(text, signature):
    start = text.index(signature)
    body = text.index('{', start)
    depth, end = 1, body + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return start, end


def source(text):
    # The retained recorder skeleton is a build input. Bind its executable
    # ownership port to the ONE canonical source, rather than an older copy.
    signature = 'static int mos_model_caller(void *address)'
    canonical = (Path(__file__).resolve().parents[3] / 'serve/core/strata-model-memory.c').read_text()
    begin, end = function_span(canonical, signature)
    old_begin, old_end = function_span(text, signature)
    text = text[:old_begin] + canonical[begin:end] + text[old_end:]
    start=text.index('static void write_all(const void *p, size_t n)\n{')
    end=text.index('\nstatic void event(',start)
    text = text[:start]+'''static void write_all(const void *p, size_t n)
{
    __atomic_fetch_add(&mos_capture_bytes,n,__ATOMIC_RELAXED);
    if(sink>=0 && n)mos_output_append(p,n);
}
'''+text[end:]
    observation = recorder_source()
    if "void modelos_strata_q8_layout(" in text:
        if not text.endswith(observation):
            raise ValueError("Source Q8 observer differs from its canonical ABI")
        return text
    return text + observation

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recorder',type=Path,default=Path('/workspaces/core/row-capture/recorder/recorder.so'))
    p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    text=source(a.recorder.with_suffix('.c').read_text())
    nv=Path('/workspaces/modelos/sources/nvidia-stock')
    # Replace the live build name atomically; immutable job inputs may be
    # hardlinks to its old inode. Never truncate old captured evidence.
    target=a.recorder.with_name(a.recorder.name+'.context-compile')
    command=['gcc','-shared','-fPIC','-O2','-Wall','-Wextra','-pthread','-x','c','-','-ldl',
        '-I/workspaces/kernels','-I'+str(nv/'src/common/sdk/nvidia/inc'),
        '-I'+str(nv/'kernel-open/common/inc'),'-I'+str(nv/'kernel-open/nvidia-uvm'),
        '-I'+str(nv/'src/nvidia/arch/nvalloc/unix/include'),'-o',str(target)]
    print(command,flush=True)
    if not a.dry_run:
        subprocess.run(command,input=text,text=True,check=True)
        os.replace(target,a.recorder)
if __name__=='__main__':main()
