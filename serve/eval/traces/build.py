#!/usr/bin/env python3
"""Freeze bounded public-trace replays; CPU preprocessing only, never dispatch.

Run with the same tokenizers package as corpus.py. Input download pins live in
sources.json; SHA checks happen before any data is selected. References stay
empty until the shared runner queries each engine's original worker.
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex

HERE = Path(__file__).resolve().parent


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def moe_tokenizer(root):
    """Use the already extracted production GGUF vocabulary, not Qwen3 IDs."""
    t = Tokenizer(models.BPE.from_file(str(root / "vocab.json"), str(root / "merges.txt")))
    pattern = (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    t.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    t.decoder = decoders.ByteLevel()
    return t


class Content:
    def __init__(self, rows, tokenizer):
        self.t = tokenizer
        self.rows = rows
        self.encoded = [tokenizer.encode(x["text"], add_special_tokens=False).ids for x in rows]
        self.by_length = collections.defaultdict(int)

    def exact(self, n):
        # A real contiguous prompt prefix; no repeat/pad/concatenation to invent text.
        start = self.by_length[n]
        for j in range(len(self.rows)):
            i = (start + j) % len(self.rows)
            ids = self.encoded[i][:n]
            if len(ids) != n:
                continue
            text = self.t.decode(ids, skip_special_tokens=False)
            if self.t.encode(text, add_special_tokens=False).ids != ids:
                continue
            self.by_length[n] = i + 1
            return text, f"sharegpt-{self.rows[i]['source_index']}-first-{n}"
        raise ValueError(f"No round-trip-valid real prompt of {n} tokens")

    def block(self, key, n):
        # Structural prefix fixture: newline-separated real text with an explicit
        # node marker prevents unrelated hash nodes acquiring the same contents.
        # This is NOT used for MoE routing claims.
        for j in range(len(self.rows)):
            i = (int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) + j) % len(self.rows)
            head = f"[block {key}]\n"
            h = len(self.t.encode(head, add_special_tokens=False).ids)
            for cut in range(max(0, n - h - 4), n - h + 5):
                if len(self.encoded[i]) < cut:
                    continue
                text = head + self.t.decode(self.encoded[i][:cut], skip_special_tokens=False) + "\n"
                if len(self.t.encode(text, add_special_tokens=False).ids) == n:
                    return text
        raise ValueError(("Cannot materialize prefix block", key, n))


def load_sources(root):
    groups = {}
    for name in ("azure-code", "azure-conv"):
        rows = []
        with (root / (name + ".csv")).open() as f:
            for i, x in enumerate(csv.DictReader(f)):
                stamp = dt.datetime.fromisoformat(x["TIMESTAMP"]).replace(tzinfo=dt.timezone.utc)
                rows.append(
                    dict(
                        source_row=i,
                        source_arrival_s=stamp.timestamp(),
                        input_tokens=int(x["ContextTokens"]),
                        output_tokens=int(x["GeneratedTokens"]),
                    )
                )
        groups[name] = rows
    with (root / "burst-first20000.csv").open() as f:
        groups["burst"] = [
            dict(
                source_row=i,
                source_arrival_s=float(x["Timestamp"]),
                input_tokens=int(x["Request tokens"]),
                output_tokens=int(x["Response tokens"]),
                original_model=x["Model"],
                log_type=x["Log Type"],
            )
            for i, x in enumerate(csv.DictReader(f))
        ]
    for kind in ("conversation", "toolagent"):
        groups["mooncake-" + kind] = [
            dict(
                source_row=i,
                source_arrival_s=x["timestamp"] / 1000,
                input_tokens=x["input_length"],
                output_tokens=x["output_length"],
                prefix_hash_ids=x["hash_ids"],
                prefix_block_tokens=512,
            )
            for i, x in enumerate(read_jsonl(root / f"mooncake-{kind}.jsonl"))
        ]
    with (root / "functions2021-pool32.csv").open() as f:
        # These traces have no LLM lengths. 128/128 is the frozen plan shape.
        groups["many-model"] = [
            dict(
                source_row=int(x["source_row"]),
                source_arrival_s=float(x["end_timestamp"]) - float(x["duration"]),
                input_tokens=128,
                output_tokens=128,
                model_id="smollm2-"
                + hashlib.sha256((x["app"] + ":" + x["func"]).encode()).hexdigest()[:12],
            )
            for x in csv.DictReader(f)
        ]
    return groups


def freeze(name, original, content, count, rate):
    ordered = sorted(original, key=lambda x: (x["source_arrival_s"], x["source_row"]))
    eligible = [
        x
        for x in ordered
        if x["input_tokens"] > 0
        and x["output_tokens"] > 0
        and x["input_tokens"] + x["output_tokens"] <= 8192
    ]
    selected = eligible if count is None else eligible[:count]
    assert len(selected) > 1, name
    origin = selected[0]["source_arrival_s"]
    source_span = selected[-1]["source_arrival_s"] - origin
    # N-1 intervals / span; preserves simultaneous arrivals and dimensionless
    # gap ratios. This is uniform time dilation, NOT TraceUpscaler's algorithm.
    scale = (len(selected) - 1) / rate / source_span
    rows = []
    trie = {}
    for x in selected:
        n, o = x["input_tokens"], x["output_tokens"]
        row = dict(
            x,
            case_id=f"{name}-{x['source_row']}",
            source=name,
            arrival_ns=round((x["source_arrival_s"] - origin) * scale * 1e9),
            shape=f"{n}/{o}",
            model_id=x.get("model_id", "qwen3-0.6b"),
            references={},
        )
        if name.startswith("mooncake"):
            pieces = []
            path = []
            # Last hash may describe a partial block. Never cache its unused tail.
            for k, h in enumerate(x["prefix_hash_ids"]):
                if k * 512 >= n:
                    break
                path.append(h)
                tokens = min(512, n - k * 512)
                key = tuple(path)
                if key not in trie:
                    node = hashlib.sha256(json.dumps(path).encode()).hexdigest()[:16]
                    trie[key] = content.block(node, 512)
                block_ids = content.t.encode(trie[key], add_special_tokens=False).ids
                pieces.append(content.t.decode(block_ids[:tokens], skip_special_tokens=False))
            row["text"] = "".join(pieces)
            row["prefix_group"] = str(x["prefix_hash_ids"][0]) if x["prefix_hash_ids"] else ""
            row["content_source"] = (
                "ShareGPT block trie with synthetic node labels; structural only"
            )
            assert len(content.t.encode(row["text"], add_special_tokens=False).ids) == n, row[
                "case_id"
            ]
        else:
            row["text"], row["content_source"] = content.exact(n)
        if name == "moe":
            row["model_id"] = "qwen3.8-flash-next-iq3_s"
        rows.append(row)
    metadata = dict(
        source_rows=len(original),
        eligible_rows=len(eligible),
        invalid_or_over_context=len(original) - len(eligible),
        selected_rows=len(rows),
        selection="all selected day-1 pool arrivals"
        if count is None
        else f"first {count} eligible arrivals; no response selection",
        source_span_s=source_span,
        time_multiplier=scale,
        target_interval_rate_rps=rate,
        replay_span_s=rows[-1]["arrival_ns"] / 1e9,
        scaling="uniform time dilation; provisional rate, NOT measured RTX 5090 capacity",
    )
    return rows, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/workspaces/datasets/traces"))
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/workspaces/models/qwen3-0.6b/hf/tokenizer.json"),
    )
    p.add_argument(
        "--smollm-tokenizer",
        type=Path,
        default=Path("/workspaces/multi/models/smollm2-135m/tokenizer.json"),
    )
    p.add_argument(
        "--moe-tokenizer",
        type=Path,
        default=Path("/workspaces/build/core-strata/gateway-tokenizer"),
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pins = json.loads((HERE / "sources.json").read_text())
    for filename, pin in pins["local_inputs"].items():
        assert digest(a.data / filename) == pin["sha256"], ("changed input", filename)
    assert digest(a.tokenizer) == pins["tokenizers"]["qwen3"]["sha256"]
    for filename, pin in pins["tokenizers"]["moe"].items():
        assert digest(a.moe_tokenizer / filename) == pin
    assert digest(a.smollm_tokenizer) == pins["tokenizers"]["smollm2"]["sha256"]
    sources = load_sources(a.data)
    prompts = read_jsonl(a.data / "sharegpt-first6000.jsonl")
    content = Content(prompts, Tokenizer.from_file(str(a.tokenizer)))
    metadata = {}
    for name, rate in [
        ("azure-code", 4),
        ("azure-conv", 4),
        ("burst", 4),
        ("mooncake-conversation", 1),
        ("mooncake-toolagent", 1),
        ("many-model", 0.25),
    ]:
        active_content = (
            Content(prompts, Tokenizer.from_file(str(a.smollm_tokenizer)))
            if name == "many-model"
            else content
        )
        rows, meta = freeze(
            name,
            sources[name],
            active_content,
            None if name == "many-model" else 256,
            rate,
        )
        write_jsonl(a.out / (name + ".jsonl"), rows)
        meta["sha256"] = digest(a.out / (name + ".jsonl"))
        metadata[name] = meta
        print(name, len(rows), round(meta["replay_span_s"], 3), flush=True)
    # MoE uses the same Azure conversation arrival/length pairs with a different
    # tokenizer and real contiguous ShareGPT prefixes. No structural block text.
    moe = Content(prompts, moe_tokenizer(a.moe_tokenizer))
    rows, meta = freeze("moe", sources["azure-conv"], moe, 128, 0.25)
    write_jsonl(a.out / "moe.jsonl", rows)
    meta["sha256"] = digest(a.out / "moe.jsonl")
    metadata["moe"] = meta
    # A small path witness; original budgets/arrival gaps, rate unchanged.
    rows = read_jsonl(a.out / "azure-code.jsonl")[:4]
    write_jsonl(a.out / "smoke.jsonl", rows)
    (a.out / "manifest.json").write_text(
        json.dumps(
            dict(
                version=1,
                traces=metadata,
                smoke=dict(
                    file="smoke.jsonl",
                    sha256=digest(a.out / "smoke.jsonl"),
                    requests=len(rows),
                ),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
