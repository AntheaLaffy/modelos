# SPDX-License-Identifier: MIT
"""Link the actual Rust transfer module, with native ports supplied by C fixtures."""
from pathlib import Path
from tests.rust_runtime import native_library, os_library
import subprocess
ROOT=Path(__file__).resolve().parents[2]
def library(directory):
    d=Path(directory);native=d/'libnative.rlib';source=d/'transfer-host.rs';archive=d/'transfer-host.o'
    native_library(str(native), crate_name='modelos_gpu_native')
    source.write_text('pub use modelos_gpu_native::{channel,dma};\npub mod gpu {pub use modelos_gpu_native::*;}\n#[path="'+str(ROOT/'os/dev/gpu/transfer.rs')+'"] mod transfer;\n')
    subprocess.run(['rustc','--edition=2021','--crate-type=lib','--emit=obj','-Cpanic=abort','-Copt-level=1','--extern','modelos_gpu_native='+str(native),str(source),'-o',str(archive), '-Ldependency='+str(Path(str(native)).parent)],check=True)
    return str(archive)
