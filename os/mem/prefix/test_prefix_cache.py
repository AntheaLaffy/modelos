"""Owner-side prefix metadata only; no device code or GPU computation."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

class PrefixCache(unittest.TestCase):
    def run_check(self, name, sources):
        with tempfile.TemporaryDirectory(prefix=f"prefix-{name}-") as directory:
            exe = Path(directory) / "check"
            wrapper=Path(directory)/"prefix-host.rs";archive=Path(directory)/"prefix-host.a"
            wrapper.write_text('#[allow(dead_code)]\n#[path="'+str(ROOT/"os/mem/mod.rs")+'"] mod memory;\n')
            subprocess.run(["rustc","--edition=2021","--crate-type=staticlib","-C","opt-level=1",
                            str(wrapper),"-o",str(archive)],check=True)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                            "-fno-pie", "-no-pie", *[str(ROOT / source) for source in sources], str(archive), "-ldl", "-lpthread", "-lm", "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_radix_index(self):
        self.run_check("index", ["os/mem/prefix/prefix-index-test.c"])

    def test_tiered_cache(self):
        self.run_check("cache", ["os/mem/prefix/prefix-cache-test.c"])

if __name__ == "__main__":
    unittest.main()
