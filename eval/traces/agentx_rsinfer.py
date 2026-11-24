# SPDX-License-Identifier: Apache-2.0
"""AgentX preparation, taken unchanged from RSInfer (Apache-2.0).

Source: https://github.com/open-agent-infra/RSInfer at bd26c7e15542 (2026-11-21),
`tests/gpu/ds1017_bench/agentx_driver.py` (`_build_code_corpus`, `_slice_trajectory`,
`_stratified_pick`) and `agentx_prepare_bank.py` (`iter_turns`,
`materialize_session_bank`). Copyright the RSInfer authors (HKUST and Alibaba Group),
licensed under the Apache License 2.0; the functions are copied as they are, so the
sessions and token banks match what RSInfer's AgentX benchmark replays.
"""
from __future__ import annotations

import hashlib
import json
import random
import sysconfig
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


def _build_code_corpus(repo_root: Path, min_chars: int = 24_000_000) -> str:
    roots = [Path(sysconfig.get_paths()["stdlib"]), repo_root / "engine", repo_root / "tests"]
    chunks: list[str] = []
    size = 0
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts or ".venv" in path.parts:
                continue
            try:
                txt = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if len(txt) < 1500:
                continue
            chunks.append(f"# ==== {path.name} ====\n{txt}\n")
            size += len(txt)
            if size >= min_chars:
                break
        if size >= min_chars:
            break
    body = "".join(chunks)
    if len(body) < min_chars:
        body = body * ((min_chars // max(len(body), 1)) + 1)
    return body


def _slice_trajectory(
    trace: dict[str, Any],
    rng: random.Random,
    *,
    max_context: int,
    max_main_turns: int,
    max_subagent_turns: int,
    idle_cap_s: float,
    corpus_len: int,
    req_counter: list[int],
) -> dict[str, Any] | None:
    raw_reqs = trace.get("requests", [])
    main_indices = [idx for idx, r in enumerate(raw_reqs) if r.get("type") != "subagent"]
    if not main_indices:
        return None

    if len(main_indices) > max_main_turns:
        max_start = len(main_indices) - max_main_turns
        start_ord = int(rng.uniform(0.25, 0.75) * max_start)
        chosen_ord = main_indices[start_ord:start_ord + max_main_turns]
        lo, hi = chosen_ord[0], chosen_ord[-1]
        window = raw_reqs[lo:hi + 1]
    else:
        window = list(raw_reqs)

    def make_turn(r: dict[str, Any], first_in_chain: bool, is_sub: bool) -> dict[str, Any] | None:
        in_tok = max(16, int(r["in"]))
        out_tok = max(1, int(r["out"]))
        if in_tok + out_tok > max_context:
            return None
        rid = req_counter[0]
        req_counter[0] += 1
        raw_think = 0.0 if first_in_chain else max(0.0, float(r.get("think_time") or 0.0))
        think_s = min(raw_think, idle_cap_s)
        span = max(1, corpus_len - in_tok - 16)
        offset = (rid * 104_729 + in_tok * 7_919) % span
        return {
            "req_id": rid,
            "in": in_tok,
            "out": out_tok,
            "think_s": round(think_s, 4),
            "offset": offset,
            "hash_ids": r["hash_ids"],
            "is_subagent": is_sub,
        }

    steps: list[dict[str, Any]] = []
    pending_subs: list[list[dict[str, Any]]] = []
    first_main = True
    total_in = 0
    total_out = 0
    total_reqs = 0

    for item in window:
        if item.get("type") == "subagent":
            chain: list[dict[str, Any]] = []
            for j, ir in enumerate(item.get("requests", [])[:max_subagent_turns]):
                t = make_turn(ir, first_in_chain=(j == 0), is_sub=True)
                if t is not None:
                    chain.append(t)
                    total_in += t["in"]
                    total_out += t["out"]
                    total_reqs += 1
            if chain:
                pending_subs.append(chain)
        else:
            if pending_subs:
                steps.append({"kind": "subagents", "chains": pending_subs})
                pending_subs = []
            t = make_turn(item, first_in_chain=first_main, is_sub=False)
            if t is not None:
                steps.append({"kind": "turn", "turn": t})
                first_main = False
                total_in += t["in"]
                total_out += t["out"]
                total_reqs += 1

    if pending_subs:
        steps.append({"kind": "subagents", "chains": pending_subs})

    if not steps or total_reqs == 0:
        return None
    return {
        "trace_id": trace["id"],
        "total_in": total_in,
        "total_out": total_out,
        "total_reqs": total_reqs,
        "has_subagents": any(s["kind"] == "subagents" for s in steps),
        "steps": steps,
    }


def _stratified_pick(sessions: list[dict[str, Any]], k: int, seed: int) -> list[dict[str, Any]]:
    ordered = sorted(sessions, key=lambda s: (s["total_in"] + s["total_out"], s["trace_id"]))
    if len(ordered) <= k:
        picked = list(ordered)
    else:
        picked = [ordered[int(round(i * (len(ordered) - 1) / (k - 1)))] for i in range(k)]
    # Snake-order shuffle with fixed seed so early & late sessions have balanced work
    rng = random.Random(seed)
    # Group into quartiles and interleave so concurrency lanes see uniform mix throughout the run
    q_size = max(1, len(picked) // 4)
    buckets = [picked[i:i + q_size] for i in range(0, len(picked), q_size)]
    for b in buckets:
        rng.shuffle(b)
    interleaved: list[dict[str, Any]] = []
    max_len = max(len(b) for b in buckets)
    for idx in range(max_len):
        for b in buckets:
            if idx < len(b):
                interleaved.append(b[idx])
    return interleaved[:k]


def iter_turns(session: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for step in session["steps"]:
        if step["kind"] == "turn":
            yield step["turn"]
        else:
            for chain in step["chains"]:
                yield from chain


def materialize_session_bank(
    suite: dict[str, Any],
    corpus: Any,
    out_prefix: Path,
    hashes_manifest: list[dict[str, Any]] | None = None,
) -> int:
    """Write ``<out_prefix>.i32`` and ``<out_prefix>.json`` with exact shared 64-token blocks."""
    offset = 0
    corpus_arr = np.asarray(corpus, dtype="<i4")
    span = np.uint64(len(corpus_arr) - 63)
    with out_prefix.with_suffix(".i32").open("wb") as f:
        for s_idx, session in enumerate(suite["sessions"]):
            salt = np.uint64(
                int.from_bytes(hashlib.blake2b(session["trace_id"].encode(), digest_size=8).digest(), "little")
            )
            if hashes_manifest is not None:
                expected = hashes_manifest[s_idx]
                assert session["trace_id"] == expected["trace_id"]
                pairs = zip(iter_turns(session), expected["requests"], strict=True)
            else:
                pairs = ((turn, None) for turn in iter_turns(session))
            for turn, source in pairs:
                if source is not None:
                    assert [turn[k] for k in ("req_id", "in", "out", "is_subagent")] == source[:4]
                    raw_hashes = source[4]
                else:
                    raw_hashes = turn["hash_ids"]
                in_len = int(turn["in"])
                need_blocks = (in_len + 63) // 64
                if len(raw_hashes) < need_blocks:
                    pad_base = int(turn["req_id"]) * 1_000_003
                    raw_hashes = list(raw_hashes) + [pad_base + i for i in range(len(raw_hashes), need_blocks)]
                keys = np.asarray(raw_hashes[:need_blocks], dtype=np.uint64) ^ salt
                keys = (keys ^ (keys >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                keys = (keys ^ (keys >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                starts = ((keys ^ (keys >> np.uint64(31))) % span).astype(np.int64)
                ids = corpus_arr[starts[:, None] + np.arange(64)].reshape(-1)[:in_len].copy()
                assert len(ids) == in_len
                ids[0] = 0
                ids.tofile(f)
                turn["offset"] = offset
                turn.pop("hash_ids", None)
                offset += len(ids)
    out_prefix.with_suffix(".json").write_text(json.dumps(suite, separators=(",", ":")), encoding="utf-8")
    return offset
