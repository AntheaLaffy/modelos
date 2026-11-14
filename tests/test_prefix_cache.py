"""Owner-side prefix metadata only; no device code or GPU computation."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class PrefixCache(unittest.TestCase):
    def run_check(self, name, sources):
        with tempfile.TemporaryDirectory(prefix=f"prefix-{name}-") as directory:
            exe = Path(directory) / "check"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                            "-fno-pie", "-no-pie", *[str(ROOT / source) for source in sources], "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_radix_index(self):
        self.run_check("index", ["tests/prefix-index.c", "serve/cache/prefix-index.c"])

    def test_tiered_cache(self):
        self.run_check("cache", ["tests/prefix-cache.c", "serve/cache/prefix-index.c",
                                 "serve/cache/prefix-cache.c", "serve/cache/prefix-policy.c"])

if __name__ == "__main__":
    unittest.main()
