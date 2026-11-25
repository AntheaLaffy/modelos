"""AgentX sessions as the agent replay corpus (W1 of docs/osdi/experiments.md, quote 431).

Source: SemiAnalysis's Claude Code traces `semianalysisai/cc-traces-weka-062126-256k`
(Apache-2.0; 393 traces, 68,266 requests of up to 256K tokens, main agents and
subagents), downloaded to /workspaces/modelos/assets/agentx/traces.jsonl. Sessions and
prompts are prepared with RSInfer's own AgentX functions (`agentx_rsinfer.py`, copied
unchanged): a real-code token corpus in the model's tokenizer, mid-trajectory slices,
a stratified dev (16) and eval (48) split, and each request's prompt rebuilt from its
64-token block hashes, so requests that shared a prefix in the trace share it here.

Each row is one request. A main turn follows the previous main turn; a subagent step
fans out its chains after the main turn before it, and the next main turn joins them
(`after`, read by `eval/loadgen/client.py`). The wait before a request is the gap the
trace recorded (`think_time`, as `tool_s`). In the traces that gap is 2.2 s at the
median and 139 s at p90, but reaches 94,377 s where a person left the session; gaps
above `--idle-cap-s` (120 s) are cut to it, which keeps about nine in ten as recorded
(RSInfer cuts all at 1.5 s for a throughput benchmark). Sessions are spread over
`--clients` lanes, each lane running its sessions one after another; a session is one
job (`prefix_group`).

    /workspaces/venvs/perf-sglang/bin/python eval/traces/agentx.py --model 27b --clients 8

A session's requests and prompts do not depend on `--clients`, only its lane does, so
`--from-corpus` lays a prepared corpus out again without preparing it anew: the
concurrency sweep (`--clients N`), one copy of each request a model (`--models`), and
an activation's proof (`--wake`: the shortest request that opens a session, with
16 output tokens).

    python3 eval/traces/agentx.py --model 27b --from-corpus eval/bench/corpora/agentx-eval-27b.jsonl \
        --clients 4 --output /workspaces/modelos/assets/agentx/corpora/agentx-eval-c4-27b.jsonl
"""
import argparse
import collections
import copy
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentx_rsinfer as rx  # noqa: E402

SOURCE = ("semianalysisai/cc-traces-weka-062126-256k (Apache-2.0), prepared with RSInfer's "
          "AgentX functions (Apache-2.0, bd26c7e15542)")
# Flash's vocabulary (248,320) holds every one of the 27B's 248,044 tokens at the same
# id, so one tokenizer builds both models' corpora.
TOKENIZER = {
    "27b": "/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json",
    "flash": "/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json",
}
MODEL_ID = {"flash": "qwen3.8-flash-next-iq3_s", "27b": "qwen3.8-27b-nvfp4"}


def peak(trace):
    """The largest single request of a trace, input plus output (RSInfer's filter)."""
    top = 0
    for r in trace.get("requests", []):
        inner = r.get("requests", []) if r.get("type") == "subagent" else [r]
        for x in inner:
            top = max(top, int(x["in"]) + int(x["out"]))
    return top


def sessions_of(traces_path, corpus_len, a):
    traces = []
    with open(traces_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                trace = json.loads(line)
                if 0 < peak(trace) <= a.max_context:
                    traces.append(trace)
    rng, counter, out = random.Random(a.seed), [1], []
    for trace in traces:
        s = rx._slice_trajectory(trace, rng, max_context=a.max_context, max_main_turns=a.max_main_turns,
                                 max_subagent_turns=a.max_subagent_turns, idle_cap_s=a.idle_cap_s,
                                 corpus_len=corpus_len, req_counter=counter)
        if s is not None:
            out.append(s)
    count = a.dev_sessions if a.split == "dev" else a.eval_sessions
    picked = copy.deepcopy(rx._stratified_pick(out, count, seed=a.seed + len(a.split)))
    for sid, s in enumerate(picked):
        s["session_id"] = sid
    return len(traces), picked


def rows_of(picked, bank, decode, model_id, a, rng):
    clients = max(1, a.clients)
    tails = [[] for _ in range(clients)]
    starts = [(i + rng.random()) * a.ramp_s / clients if a.ramp_s else 0.0 for i in range(clients)]
    rows = []

    def row(sid, lane, turn, after):
        n_in, n_out = int(turn["in"]), int(turn["out"])
        ids = bank[turn["offset"]:turn["offset"] + n_in]
        first = not after
        rows.append(dict(
            case_id=f"ax-{sid}-{turn['req_id']}", model_id=model_id, input_tokens=n_in,
            output_tokens=n_out, shape=f"{n_in}/{n_out}", text=decode(ids.tolist()),
            arrival_ns=int(starts[lane] * 1e9) if first else 0, references={}, source=SOURCE,
            prefix_group=f"ax-{sid}", client=f"c{lane}", tool_s=0.0 if first else float(turn["think_s"]),
            after=list(after), subagent=bool(turn["is_subagent"])))
        return rows[-1]["case_id"]

    for s in picked:
        sid = s["session_id"]
        lane = sid % clients
        tail = tails[lane]
        for step in s["steps"]:
            if step["kind"] == "turn":
                tail = [row(sid, lane, step["turn"], tail)]
            else:
                joined = []
                for chain in step["chains"]:
                    last = tail
                    for turn in chain:
                        last = [row(sid, lane, turn, last)]
                    joined += last
                tail = joined
        tails[lane] = tail
    return rows


def sessions_in(path):
    """A prepared corpus one session at a time: rows_of writes a session's requests together."""
    group, rows = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if rows and row["prefix_group"] != group:
                yield rows
                rows = []
            group = row["prefix_group"]
            rows.append(row)
    if rows:
        yield rows


def relane(source, prepared, clients, models, out):
    """The prepared corpus on `clients` lanes, as rows_of lays sessions out. More lanes than
    it was prepared on spread the same sessions. Fewer lanes keep as many sessions a lane as
    a prepared lane holds, taken as one run of sessions after the first `prepared`: the
    stratified pick interleaves the four size quartiles, so a run holds them evenly, and the
    sessions skipped are those that open a prepared lane, whose opening gap the prepared
    corpus does not keep. A session that follows another on its lane waits its first
    request's recorded gap; a layout that would need a missing gap is refused. Each request
    goes to every model in `models`, as its own copy (ids, sessions and lanes suffixed by
    the model)."""
    total = sum(1 for _ in sessions_in(source))
    lo, hi = (0, total) if clients >= prepared else (prepared, prepared + total // prepared * clients)
    if hi > total:
        raise SystemExit(f"{total} sessions hold no run of {hi - lo} after the first {prepared}")
    tails, count, lengths = {}, collections.Counter(), []
    with open(out, "w", encoding="utf-8") as f:
        for sid, rows in enumerate(sessions_in(source)):
            if not lo <= sid < hi:
                continue
            lane = count["sessions"] % clients
            count["sessions"] += 1
            ids = {r["case_id"] for r in rows}
            joined = {x for r in rows for x in r["after"]}
            for r in rows:
                if r["after"] and set(r["after"]) <= ids:
                    continue
                if lane not in tails:
                    r.update(after=[], tool_s=0.0)
                elif not r["after"]:
                    raise SystemExit(f"{r['case_id']} opened a prepared lane: the gap before it is not recorded")
                else:
                    r["after"] = list(tails[lane])
            tails[lane] = [r["case_id"] for r in rows if r["case_id"] not in joined]
            for m in models:
                tag = f"-{m}" if len(models) > 1 else ""
                for r in rows:
                    f.write(json.dumps(dict(r, model_id=MODEL_ID[m], case_id=r["case_id"] + tag,
                                            arrival_ns=0, prefix_group=r["prefix_group"] + tag,
                                            client=f"c{lane}{tag}", after=[x + tag for x in r["after"]]),
                                       ensure_ascii=False) + "\n")
                    count["requests"] += 1
                    count["subagent_requests"] += bool(r["subagent"])
                    lengths.append(r["input_tokens"])
    lengths.sort()
    return dict(count, input_tokens_median=lengths[len(lengths) // 2], input_tokens_max=lengths[-1])


def derive(a):
    models = a.models.split(",") if a.models else [a.model]
    if a.output is None:
        raise SystemExit("--from-corpus needs --output")
    if a.wake:
        first = min((rows[0] for rows in sessions_in(a.from_corpus)), key=lambda r: r["input_tokens"])
        rows = [dict(first, case_id=f"wake-{m}", model_id=MODEL_ID[m], output_tokens=16,
                     shape=f"{first['input_tokens']}/16", arrival_ns=0, tool_s=0.0, after=[], client="c0")
                for m in models]
        a.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        stats = dict(requests=len(rows), source_case=first["case_id"], input_tokens=first["input_tokens"])
    else:
        stats = relane(a.from_corpus, a.prepared_clients, a.clients, models, a.output)
    print(json.dumps(dict(output=str(a.output), source=str(a.from_corpus), models=models,
                          clients=a.clients, **stats)))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", type=Path, default=Path("/workspaces/modelos/assets/agentx/traces.jsonl"))
    p.add_argument("--model", choices=("flash", "27b"), required=True)
    p.add_argument("--split", choices=("dev", "eval"), default="eval")
    p.add_argument("--max-context", type=int, default=262144, help="both models' trained context")
    p.add_argument("--max-main-turns", type=int, default=6)
    p.add_argument("--max-subagent-turns", type=int, default=4)
    p.add_argument("--idle-cap-s", type=float, default=120.0)
    p.add_argument("--dev-sessions", type=int, default=16)
    p.add_argument("--eval-sessions", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clients", type=int, default=8, help="concurrent agent lanes")
    p.add_argument("--ramp-s", type=float, default=0.0)
    p.add_argument("--output", type=Path)
    p.add_argument("--from-corpus", type=Path, help="a corpus this script prepared, laid out again")
    p.add_argument("--prepared-clients", type=int, default=8, help="the lanes --from-corpus was prepared on")
    p.add_argument("--models", help="with --from-corpus: every request to each of these models (comma-separated)")
    p.add_argument("--wake", action="store_true", help="with --from-corpus: the shortest session opening, 16 output tokens")
    a = p.parse_args()
    if a.from_corpus:
        return derive(a)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER[a.model])
    text = rx._build_code_corpus(Path(__file__).resolve().parents[2])
    corpus = []
    for start in range(0, len(text), 200_000):
        corpus.extend(tok.encode(text[start:start + 200_000], add_special_tokens=False).ids)
    if len(corpus) < a.max_context + 1024:
        raise SystemExit(f"corpus of {len(corpus)} tokens is shorter than the context {a.max_context}")
    kept, picked = sessions_of(a.traces, len(corpus), a)
    payload = dict(source=SOURCE, preset=a.split, seed=a.seed, max_context=a.max_context,
                   max_main_turns=a.max_main_turns, max_subagent_turns=a.max_subagent_turns,
                   idle_cap_s=a.idle_cap_s, sessions=picked)
    with tempfile.TemporaryDirectory() as t:
        banked = rx.materialize_session_bank(payload, corpus, Path(t) / "bank")
        bank = np.fromfile(Path(t) / "bank.i32", dtype="<i4")
    rows = rows_of(picked, bank, lambda ids: tok.decode(ids, skip_special_tokens=False),
                   MODEL_ID[a.model], a, random.Random(a.seed))
    out = a.output or Path(__file__).resolve().parents[1] / "bench/corpora" / f"agentx-{a.split}-{a.model}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    lengths = sorted(r["input_tokens"] for r in rows)
    print(json.dumps(dict(output=str(out), traces_within_context=kept, sessions=len(picked),
                          with_subagents=sum(s["has_subagents"] for s in picked), requests=len(rows),
                          subagent_requests=sum(r["subagent"] for r in rows), banked_tokens=banked,
                          input_tokens_median=lengths[len(lengths) // 2], input_tokens_max=lengths[-1],
                          clients=a.clients, idle_cap_s=a.idle_cap_s)))


if __name__ == "__main__":
    main()
