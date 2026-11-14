"""Owner-side prefix metadata only; no device code or GPU computation."""
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class PrefixCache(unittest.TestCase):
    def test_radix_index(self):
        with tempfile.TemporaryDirectory(prefix="prefix-index-") as directory:
            exe = Path(directory) / "check"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                            "-fno-pie", "-no-pie", str(ROOT / "tests/prefix-index.c"),
                            str(ROOT / "serve/cache/prefix-index.c"), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

if __name__ == "__main__":
    unittest.main()
