#!/usr/bin/env python3
"""Use the existing L1 recorder, retaining this lane's outputs in its own paths."""
import hashlib
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
source = (repo / 'serve/gpu-l1/record.py').read_text()
source = source.replace("REPORT=Path('/workspaces/repository/docs/gpu-serve')",
                        "REPORT=Path('/workspaces/repository/docs/megakernel')")
source = source.replace("RAW=Path('/workspaces/traces/l1')", "RAW=Path('/workspaces/megakernel/traces')")
assert "REPORT=Path('/workspaces/repository/docs/megakernel')" in source
print('L1_RECORDER_SOURCE_SHA256', hashlib.sha256(source.encode()).hexdigest(), flush=True)
exec(compile(source, str(repo / 'serve/gpu-l1/record.py'), 'exec'))
