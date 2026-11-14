# SPDX-License-Identifier: MIT
"""Build the production Rust checkpoint module for its adjacent C ABI fixtures."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
def library(directory):
    directory=Path(directory)
    source=directory/"checkpoint-host.rs";archive=directory/"checkpoint-host.a"
    source.write_text('#[path="'+str(ROOT/"serve/gpu-native/src/checkpoint.rs")+'"] mod checkpoint;\n'
                      '#[path="'+str(ROOT/"serve/gpu-native/src/commit.rs")+'"] mod commit;\n')
    subprocess.run(["rustc","--edition=2021","--crate-type=staticlib","-C","opt-level=1",
                    str(source),"-o",str(archive)],check=True)
    return str(archive)

def placement_object(directory):
    """Compile the actual no-std residency/Move ABI without a second runtime."""
    target=Path(directory)/"placement.o"
    subprocess.run(["rustc","--edition=2021","--crate-type=lib","--emit=obj",
                    "-C","opt-level=1","-C","panic=abort",
                    str(ROOT/"os/mem/placement/tests/host.rs"),"-o",str(target)],check=True)
    return str(target)
