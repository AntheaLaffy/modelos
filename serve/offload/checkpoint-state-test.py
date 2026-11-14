#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Complete checkpoint layout; real C planners, opaque CPU bytes, no GPU code."""
from pathlib import Path
import subprocess,tempfile
from checkpoint_test_support import library
ROOT=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix="modelos-checkpoint-state-") as temporary:
    exe=Path(temporary)/"check"
    subprocess.run(["cc","-std=gnu11","-O1","-g","-Wall","-Wextra","-Werror",
                    "-Wno-misleading-indentation","-fsanitize=address,undefined",
                    "-fno-pie","-no-pie",str(ROOT/"serve/offload/checkpoint-state-test.c"),
                    library(temporary),"-ldl","-lpthread","-lm","-o",str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
