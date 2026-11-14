#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual reference-recorder ownership port, including renamed executables."""
from pathlib import Path
import os,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.offload.context_recorder import function_span,source
retained=Path("/workspaces/core/row-capture/recorder/recorder.c").read_text()
prepared=source(retained)
begin,end=function_span(prepared,"static int mos_model_caller(void *address)")
code="""#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <sys/stat.h>
static __thread int inside;
"""+prepared[begin:end]+"""
int main(void) {
 assert(mos_model_caller((void *)&main));
 void *foreign=dlsym(RTLD_NEXT,"malloc");assert(foreign&&!mos_model_caller(foreign));
 assert(!mos_model_caller(0));
 inside=7;assert(mos_model_caller((void *)&main)&&inside==7);
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="modelos-recorder-owner-") as directory:
    d=Path(directory);c=d/"test.c";c.write_text(code)
    exe=d/"strata"
    subprocess.run(["cc","-std=gnu11","-O1","-g","-Wall","-Wextra","-Werror",
                    str(c),"-ldl","-o",str(exe)],check=True)
    alias=d/"engine";os.link(exe,alias)
    link=d/"source-link";link.symlink_to(exe)
    for path in (exe,alias,link):subprocess.run([str(path)],check=True)
print("PASS actual recorder ownership: main ELF through original/hardlink/symlink names, foreign module excluded; canonical builder binding; CPU only")
