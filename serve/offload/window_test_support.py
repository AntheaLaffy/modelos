# SPDX-License-Identifier: MIT
"""Link the production Rust window service into adjacent C ABI fixtures."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
def library(directory):
    directory=Path(directory)
    source=directory/"window-host.rs";archive=directory/"window-host.a"
    source.write_text('#[path="'+str(ROOT/"serve/offload/window.rs")+'"] mod window;\n')
    subprocess.run(["rustc","--edition=2021","--crate-type=staticlib","-C","opt-level=1",
                    str(source),"-o",str(archive)],check=True)
    return str(archive)
