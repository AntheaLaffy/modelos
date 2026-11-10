#!/usr/bin/env python3
"""Freeze unique ShareGPT text inputs; never select cases from model outputs.

Input IDs are only untimed round-trip checks. All measured requests send text.
Engine-specific original-worker vectors are attached separately, not invented.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import paths



import argparse

import json
import os

sys.path.insert(0, str(paths["tools"]/"host-client/usr/lib/python3/dist-packages"))
os.environ.setdefault("IJSON_BACKEND", "python")
import ijson
from tokenizers import Tokenizer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dataset", type=Path, default=Path(paths["engine"]/"data/ShareGPT.json"))
p.add_argument(
    "--tokenizer", type=Path, default=Path(paths["models"]/"qwen3-0.6b/hf/tokenizer.json")
)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--decode-cases", type=int, default=5000)
p.add_argument("--prefill-cases", type=int, default=1000)
p.add_argument("--long-only", action="store_true")
p.add_argument("--long-cases", type=int, default=64)
a = p.parse_args()
a.output.parent.mkdir(parents=True, exist_ok=True)
assert not a.output.exists()
tokenizer = Tokenizer.from_file(str(a.tokenizer))
wanted = {128: a.decode_cases, 64: a.prefill_cases, 512: a.prefill_cases, 1024: a.prefill_cases}
wanted = {2048: a.long_cases} if a.long_only else wanted
counts = {n: 0 for n in wanted}
seen = {n: set() for n in wanted}
with a.dataset.open("rb") as source, a.output.open("x") as output:
    for index, item in enumerate(ijson.items(source, "item")):
        turns = item.get("conversations") or []
        if not turns or not isinstance(turns[0].get("value"), str):
            continue
        original = tokenizer.encode(turns[0]["value"], add_special_tokens=True).ids
        for n in wanted:
            if counts[n] >= wanted[n] or len(original) < n:
                continue
            ids = original[:n]
            text = tokenizer.decode(ids, skip_special_tokens=False)
            if tokenizer.encode(text, add_special_tokens=True).ids != ids:
                continue
            key = text
            if key in seen[n]:
                continue
            seen[n].add(key)
            counts[n] += 1
            output.write(
                json.dumps(
                    dict(
                        case_id=f"sharegpt-{index}-{n}-{key[:12]}",
                        shape=f"{n}/{128 if n in (128, 2048) else 1}",
                        text=text,
                        input_ids=ids,
                        references={},
                    ),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
        if counts == wanted:
            break
assert counts == wanted, ("Insufficient unique round-trip-valid ShareGPT inputs", counts, wanted)
print(
    json.dumps(
        dict(
            cases=counts,
            output=str(a.output),
            selection="unique source text and tokenizer round trip only; no model output filter",
        )
    )
)
