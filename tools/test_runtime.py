"""Run the runtime test suites: the OS library tests, then the integration tests."""
import subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main(argv):
    target=([a for a in argv if not a.startswith("-")] or ["lib"])[0]
    if target in ("unit","lib"):
        return subprocess.run(["cargo","test","--lib","--manifest-path",str(ROOT/"os/Cargo.toml")],cwd=ROOT).returncode
    if target=="all":
        return subprocess.run(["cargo","test","--manifest-path",str(ROOT/"os/Cargo.toml")],cwd=ROOT).returncode
    print("usage: ./modelos test [unit|lib|all]",file=sys.stderr)
    return 2
if __name__=="__main__":
    sys.exit(main(sys.argv[1:]))
