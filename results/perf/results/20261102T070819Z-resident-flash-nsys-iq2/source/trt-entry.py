#!/usr/bin/env python3
"""Unchanged installed TRT CLI with bounded-run startup diagnostics."""
import faulthandler
from pathlib import Path
import runpy
import sys

faulthandler.enable()
faulthandler.dump_traceback_later(60,repeat=True)
print('PERF_TRT_ENTRY',sys.executable,flush=True)
# The evidence capsule contains our trace.py CLI; TRT must import stdlib trace.
sys.path=[p for p in sys.path if Path(p).resolve()!=Path(__file__).parent.resolve()]
sys.path.insert(0,str(Path(sys.executable).parent))
runpy.run_path(str(Path(sys.executable).parent/'trtllm-serve'),run_name='__main__')
