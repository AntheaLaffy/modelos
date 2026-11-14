# SPDX-License-Identifier: MIT
"""Host fixtures link one OS library and import-only compatibility facades."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]

def os_library(output, *, kernel=False):
    output=Path(output)
    if kernel:
        shared=os_library(output.parent/'libmodelos_core.rlib')
        source=output.parent/'os-host.rs'
        source.write_text('#![no_std]\nextern crate modelos_core;\npub use modelos_core::*;\n#[panic_handler] fn panic(_: &core::panic::PanicInfo)->!{extern "C"{fn mos_panic()->!;}unsafe{mos_panic()}}\n')
        subprocess.run(['rustc','--edition=2021','--crate-type=staticlib','-Cpanic=abort','-Copt-level=1',
                        '--extern','modelos_core='+str(shared),str(source),'-o',str(output)],check=True)
    else:
        subprocess.run(['rustc','--edition=2021','--crate-name=modelos_core','--crate-type=rlib',
                        '-Cpanic=abort','-Copt-level=1',str(ROOT/'os/lib.rs'),'-o',str(output)],check=True)
    return output

def native_library(output, *, crate_name='modelos_gpu_native'):
    output=Path(output);shared=output.parent/'libmodelos_core.rlib'
    os_library(shared)
    subprocess.run(['rustc','--edition=2021','--crate-type=rlib','--crate-name='+crate_name,
                    '-Cpanic=abort','-Copt-level=1','--extern','modelos_core='+str(shared),
                    str(ROOT/'serve/gpu-native/src/lib.rs'),'-o',str(output)],check=True)
    return output
