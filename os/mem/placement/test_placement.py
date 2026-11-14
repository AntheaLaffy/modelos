"""Actual Rust group/Move ABI with the existing placement policy."""
from pathlib import Path
import subprocess,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from serve.offload.checkpoint_test_support import placement_object
class Placement(unittest.TestCase):
    def test_group_selection_leases_and_batched_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"contract"
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror",
                "-fsanitize=address,undefined","-fno-omit-frame-pointer",
                "-I",str(ROOT),str(ROOT/"os/mem/placement/tests/contract.c"),
                str(ROOT/"serve/memory/policy.c"),placement_object(directory),
                "-o",str(output)],check=True)
            subprocess.run([str(output)],check=True)
if __name__=="__main__":unittest.main()
