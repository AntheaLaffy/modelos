#!/usr/bin/env python3
"""Build the host-only CUPTI observer against its installed CUDA 13 SDK."""
from pathlib import Path
import subprocess
state=Path('/workspaces/build/core-strata')
sdk=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13')
assert (sdk/'include/cupti.h').is_file() and (sdk/'lib/libcupti.so.13').is_file()
subprocess.run(['gcc','-shared','-fPIC','-O2','-Wall','-Wextra','-pthread',
 '-I'+str(sdk/'include'),str(Path(__file__).with_name('strata-activity.c')),
 '-L'+str(sdk/'lib'),'-Wl,-rpath,'+str(sdk/'lib'),'-l:libcupti.so.13',
 '-o',str(state/'strata-activity.new.so')],check=True)
(state/'strata-activity.new.so').replace(state/'strata-activity.so')
