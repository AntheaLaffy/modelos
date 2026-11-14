# SPDX-License-Identifier: MIT
"""Link production Rust window/Graph services into adjacent C ABI fixtures."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
def library(directory, graph=False):
    directory=Path(directory)
    source=directory/"window-host.rs";archive=directory/"window-host.a"
    modules=['window']+(['graph'] if graph else [])
    source.write_text(''.join('#[path="'+str(ROOT/'serve/offload'/str(name+'.rs'))+'"] mod '+name+';\n' for name in modules))
    subprocess.run(["rustc","--edition=2021","--crate-type=staticlib","-C","opt-level=1",
                    str(source),"-o",str(archive)],check=True)
    return str(archive)
