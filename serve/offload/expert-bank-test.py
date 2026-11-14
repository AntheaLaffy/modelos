#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual C Expert packer with the canonical Rust bank-capacity function."""
from pathlib import Path
import subprocess,tempfile,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.offload.context_recorder import function_span
from serve.offload.checkpoint_test_support import placement_object
source=(ROOT/'serve/offload/expert-set.c').read_text()
a,b=function_span(source,'EXPERT_SET_API mos_u64 mos_expert_set_pack(')
with tempfile.TemporaryDirectory(prefix='modelos-expert-bank-') as temporary:
    d=Path(temporary);(d/'expert-pack-body.inc').write_text(source[a:b])
    subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror',
                    '-fsanitize=address,undefined','-Wl,--gc-sections','-I',str(ROOT),'-I',str(d),
                    str(ROOT/'serve/offload/expert-bank-test.c'),placement_object(d),'-o',str(d/'check')],check=True)
    subprocess.run([str(d/'check')],check=True)
