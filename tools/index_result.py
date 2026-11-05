#!/usr/bin/env python3
"""Print one measurement metadata line for results/index.jsonl; never publish raw data."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.eval.result import index_row

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("result", type=Path)
parser.add_argument("--table", default="conformance")
args = parser.parse_args()
print(json.dumps(index_row(args.result, args.table), separators=(",", ":")))
