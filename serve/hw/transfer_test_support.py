# SPDX-License-Identifier: MIT
"""Link the actual Rust transfer module, with native ports supplied by C fixtures."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
def library(directory):
    d=Path(directory);native=d/'libnative.rlib';source=d/'transfer-host.rs';archive=d/'transfer-host.o'
    subprocess.run(['rustc','--edition=2021','--crate-name','modelos_gpu_native','--crate-type','rlib',str(ROOT/'serve/gpu-native/src/lib.rs'),'-O','-o',str(native)],check=True)
    source.write_text('pub use modelos_gpu_native::{channel,dma};\n#[path="'+str(ROOT/'serve/gpu-native/src/transfer.rs')+'"] mod transfer;\n')
    subprocess.run(['rustc','--edition=2021','--crate-type=lib','--emit=obj','-Cpanic=abort','-Copt-level=1','--extern','modelos_gpu_native='+str(native),str(source),'-o',str(archive)],check=True)
    return str(archive)
