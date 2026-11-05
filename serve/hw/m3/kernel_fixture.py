#!/usr/bin/env python3
"""Build the no_std owner-memory fixture as a native kernel object."""
import os,subprocess
from pathlib import Path
def build(here,out):
 target=Path('/workspaces/hw/runtime-kernel-build');tool='/workspaces/serve/toolchain/usr/lib/llvm-19/bin/'
 env=dict(os.environ,RUSTC_BOOTSTRAP='1',CARGO_TARGET_DIR=str(target),RUSTFLAGS='-Zunstable-options -Cpanic=immediate-abort -Cjump-tables=no -Cno-redzone=yes -Ccode-model=kernel -Crelocation-model=static -Ctarget-feature=-sse,-sse2')
 subprocess.run(['cargo','build','--release','-j4','--target=x86_64-unknown-linux-gnu','-Zbuild-std=core','--manifest-path',str(here.parent/'runtime/fixture/Cargo.toml')],env=env,check=True)
 obj=out/'init/modelos_m3_boot/runtime-rust.o';obj.parent.mkdir(parents=True,exist_ok=True)
 subprocess.run([tool+'ld.lld','-r','--gc-sections','-u','m3_runtime_objects','--whole-archive',str(target/'x86_64-unknown-linux-gnu/release/libmodelos_gpu_memory_fixture.a'),'--no-whole-archive','-o',str(obj)],check=True)
 return obj
