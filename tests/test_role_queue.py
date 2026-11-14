# SPDX-License-Identifier: MIT
"""Run the actual role C queue and Rust adapter against an emulated device."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

def block(source, signature):
    start = source.index(signature)
    at = source.index("{", start)
    depth, end = 1, at + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]

class RoleQueue(unittest.TestCase):
    def test_actual_role_write_flush_and_restore(self):
        source = (ROOT / "serve/core/strata-storage.c").read_text()
        globals_ = source[source.index("#define ROLE_VQ_MAX"):source.index("static inline u16 blk_inw")]
        functions = [
            "static int blk_reset(", "static int blk_open_boot(",
            "int mos_strata_disk_open(", "u64 mos_strata_disk_bytes(",
            "u32 mos_strata_disk_read_limit(", "u32 mos_strata_object_read_limit(",
            "static int role_disk_post_command(", "int mos_strata_disk_post(",
            "int mos_strata_object_write_validate(", "u32 mos_strata_object_write_limit(",
            "int mos_strata_object_write_post(", "int mos_strata_object_flush_post(",
            "int mos_strata_disk_poll(", "int mos_strata_object_read_post(",
            "int mos_strata_object_read_poll(", "void mos_strata_disk_close(",
            "void mos_strata_disk_stats(",
        ]
        c = (ROOT / "os/dev/disk/tests/role_queue.c").read_text()
        c = c.replace("/* PRODUCTION_GLOBALS */", globals_)
        c = c.replace("/* PRODUCTION_FUNCTIONS */",
                      '\n#include "serve/core/block-ring.h"\n' +
                      "\n".join(block(source, signature) for signature in functions))
        disk = (ROOT / "os/dev/disk/mod.rs").read_text()
        # Compile the real adapter and queue interface. The small host types
        # have no device implementation; all behavior remains production code.
        rust = """#![allow(dead_code)]
#[derive(Debug, PartialEq, Eq)] pub enum Error { Invalid, Capacity, Engine, Quarantined }
type Result<T> = core::result::Result<T, Error>;
#[derive(Debug, PartialEq, Eq)] pub enum Posted { Accepted, Busy }
""" + block(disk, "pub trait BlockQueue") + "\n" + block(disk, "mod role {")
        rust += "\n" + (ROOT / "os/dev/disk/tests/role_queue.rs").read_text()
        rust += "\n" + (ROOT / "os/dev/disk/tests/cache_move.rs").read_text().replace(
            "CACHE_SOURCE", str(ROOT / "serve/offload/cache-moves.rs"))
        with tempfile.TemporaryDirectory(prefix="modelos-role-cache-") as temporary:
            d = Path(temporary)
            (d / "role.rs").write_text(rust)
            (d / "role.c").write_text(c)
            subprocess.run(["rustc", "--edition=2021", "--crate-name=modelos_core", "--crate-type=rlib",
                            "--cfg", 'feature="role-block"', "-C", "opt-level=1", "-C", "panic=abort",
                            str(ROOT / "os/lib.rs"), "-o", str(d / "libmodelos_core.rlib")], check=True)
            subprocess.run(["rustc", "--edition=2021", "--crate-type=staticlib",
                            "-C", "opt-level=1", "-C", "panic=abort",
                            "--extern", "modelos_core="+str(d / "libmodelos_core.rlib"),
                            str(d / "role.rs"), "-o", str(d / "role.a")], check=True)
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT), str(d / "role.c"), str(d / "role.a"),
                            "-Wl,--gc-sections", "-ldl", "-lpthread", "-lm", "-o", str(d / "fixture")], check=True)
            subprocess.run([str(d / "fixture")], check=True)

if __name__ == "__main__":
    unittest.main()
