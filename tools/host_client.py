"""Place the load generator where a job expects it (no CUDA, no compiler).

The generator is `eval/loadgen/client.py`; a job runs `<job>/loadgen CONFIG`.
A job directory is frozen before it runs, so the generator is copied in under
the name the frozen call site uses rather than read from the checkout.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "loadgen"
    shutil.copyfile(ROOT / "eval/loadgen/client.py", target)
    target.chmod(0o755)
    return target
