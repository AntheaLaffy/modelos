#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Existing linear-copy and CE-lease contracts linked to production Rust."""
from pathlib import Path
import subprocess,tempfile
from transfer_test_support import library
ROOT=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='modelos-transfer-') as tmp:
    archive=library(tmp)
    for name in ['linear','transfer']:
        binary=str(Path(tmp)/name)
        subprocess.run(['cc','-std=gnu11','-O1','-g','-Werror',
            '-fsanitize=address,undefined','-Wl,--gc-sections',
            str(ROOT/'serve/hw'/('copy-engine-'+name+'-test.c')),archive,
            '-ldl','-lpthread','-lm','-o',binary],check=True)
        subprocess.run([binary],check=True)
print('PASS actual Rust linear/CE lease ABI, chunk fences, cancellation and uncertain ownership')
