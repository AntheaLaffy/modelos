"""Recorded agent sessions as a replay corpus (operator quote 383: real agent traffic).

Source: SWE-bench/SWE-smith-trajectories, `data/tool-00004-of-00008.parquet` (MIT;
SWE-agent sessions of claude-3-7-sonnet on real GitHub repositories: a system prompt,
the task, then assistant tool calls and the tools' real outputs). Each session's
turn t asks for the t-th assistant message: its prompt is the whole session before it,
rendered exactly as Strata's server renders that chat request (its frontend's
`openai_to_messages` and the production pack's chat template, thinking off), and its
output count is that recorded message's length (capped). The recorded answers, not the
model's own, continue the session, so every engine reads the same text; Strata itself
can be sent the same messages through its chat API and renders the same tokens.

The replay follows the agentic-serving method of TensorRT-LLM's trace replay and
TraceLab: whole sessions up to the model's trained context, each turn's recorded
output length, the wait before a turn as the run time of the tool call before it
(TraceLab's measured shell-call times, `tracelab.py`), clients started on a jittered
ramp, and job-level metrics in the client (`eval/loadgen/client.py` `jobs_row`). The
text stays real: a MoE's expert routing, MTP acceptance and n-gram drafts read the
tokens, so random token IDs would change what is measured.

Run with the same tokenizers environment as build.py:

    /workspaces/venvs/perf-sglang/bin/python eval/traces/agent_swesmith.py --model flash \
        --tool-delays eval/traces/tool-delays-tracelab.json --ramp-s 60
    /workspaces/venvs/perf-sglang/bin/python eval/traces/agent_swesmith.py --model 27b --clients 4 \
        --tool-delays eval/traces/tool-delays-tracelab.json --ramp-s 60
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from tools.paths import paths  # noqa: E402

STRATA = Path("/workspaces/modelos/baselines/strata")
SOURCE = "SWE-bench/SWE-smith-trajectories data/tool-00004-of-00008.parquet (MIT)"
REQUEST = {"temperature": 0, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


def strata_frontend(template_path=None):
    """Strata's own chat rendering and tokenizer, from the production pack's files; a
    model with another template (the 27B's) renders with its own, the same Jinja way."""
    sys.path[:0] = [str(STRATA), str(STRATA / "tools")]
    import strata_tokenizer as st
    from serve.frontend import ChatTemplate, openai_to_messages
    root = Path(paths["offload_legacy_state"]) / "gateway-tokenizer"
    vocab = json.loads((root / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for word, index in vocab.items():
        tokens[index] = word
    tok = st.Tokenizer(tokens, (root / "merges.txt").read_text().split("\n"),
                       json.loads((root / "token_type.json").read_text()))
    template = ChatTemplate(template_path or root / "chat_template.jinja")

    def render(messages):
        msgs, tools, kwargs = openai_to_messages(dict(REQUEST, messages=messages))
        return template.render(msgs, tools=tools, **kwargs)
    return render, (lambda s: len(tok.encode(s, parse_special=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parquet", type=Path,
                   default=Path("/workspaces/modelos/assets/swe-smith-trajectories/tool-00004-of-00008.parquet"))
    p.add_argument("--model", choices=("flash", "27b"), required=True)
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--min-turns", type=int, default=4)
    # Both models' trained context: the 27B's `max_position_embeddings`, and Flash's
    # (Strata's `--yarn-orig-ctx` default). Real coding-agent turns sit on 32K to 256K
    # prefixes (TraceLab), so a session is cut only where the model itself ends.
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--max-output", type=int, default=2048, help="cap on a turn's recorded output length")
    p.add_argument("--clients", type=int, default=1, help="sessions in flight at once")
    p.add_argument("--gap-s", type=float, default=30.0,
                   help="without --tool-delays: a session's next turn after its previous one")
    p.add_argument("--tool-delays", type=Path,
                   help="tool run times (tracelab.py's output): each turn after the first waits one, drawn with --seed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ramp-s", type=float, default=0.0,
                   help="first turns of the clients spread over this many seconds, jittered, so copies do not run in phase")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    import random
    rng = random.Random(a.seed)
    delays = json.loads(a.tool_delays.read_text())["seconds"] if a.tool_delays else None
    import pyarrow.parquet as pq
    render, count = strata_frontend(
        Path("/local-nvme/models/qwen3.8-27b-nvfp4/chat_template.jinja") if a.model == "27b" else None)
    if a.model == "27b":
        from tokenizers import Tokenizer
        hf = Tokenizer.from_file("/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json")
        count = lambda s: len(hf.encode(s, add_special_tokens=False).ids)  # noqa: E731
    model_id = {"flash": "qwen3.8-flash-next-iq3_s", "27b": "qwen3.8-27b-nvfp4"}[a.model]
    table = pq.read_table(a.parquet, columns=["messages", "traj_id", "instance_id"])
    sessions, prefix_kept, prefix_total = [], 0, 0
    columns = (table.column(c).to_pylist() for c in ("messages", "traj_id", "instance_id"))
    for row, (messages, traj, instance) in enumerate(zip(*columns)):
        messages = json.loads(messages)
        turns, previous = [], None
        for k, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            prompt = render(messages[:k])
            answer = render(messages[:k + 1])[len(prompt):] if render(messages[:k + 1]).startswith(prompt) else ""
            n_in = count(prompt)
            n_out = min(a.max_output, max(16, count(answer) if answer else a.max_output))
            if n_in + n_out > a.context - 64:
                break
            if previous is not None:
                prefix_total += 1
                prefix_kept += prompt.startswith(previous)
            turns.append((prompt, n_in, n_out, messages[:k]))
            previous = prompt
        if len(turns) >= a.min_turns:
            sessions.append((row, traj, instance, turns))
        if len(sessions) == a.sessions:
            break
    clients = max(1, a.clients)
    # Staggered, jittered starts (TensorRT-LLM's agentic replay): client i starts near
    # i/clients of the ramp, so identical work does not stay phase-aligned.
    clocks = [(i + rng.random()) * a.ramp_s / clients if a.ramp_s else 0.0 for i in range(clients)]
    rows = []
    for s, (row, traj, instance, turns) in enumerate(sessions):
        lane = min(range(len(clocks)), key=lambda i: clocks[i])
        at = clocks[lane]
        for t, (prompt, n_in, n_out, history) in enumerate(turns):
            # The wait before this turn: the tool call the previous turn issued. A
            # session's first turn follows no tool call of its own session.
            tool = None if delays is None else (0.0 if t == 0 else rng.choice(delays))
            record = dict(case_id=f"swe-{s}-{t}", model_id=model_id, input_tokens=n_in, output_tokens=n_out,
                          shape=f"{n_in}/{n_out}", text=prompt, messages=history, arrival_ns=int(at * 1e9),
                          references={}, source=SOURCE, source_row=row, source_id=traj, instance_id=instance,
                          prefix_group=f"swe-{s}", client=f"c{lane}")
            if tool is not None:
                record["tool_s"] = tool
            rows.append(record)
            at += a.gap_s if tool is None else tool
        clocks[lane] = at
    rows.sort(key=lambda r: (r["arrival_ns"], r["case_id"]))
    out = a.output or Path(__file__).resolve().parents[1] / "bench/corpora" / f"agent-swesmith-{a.model}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    lengths = sorted(r["input_tokens"] for r in rows)
    print(json.dumps(dict(output=str(out), sessions=len(sessions), requests=len(rows),
                          turns_whose_prompt_extends_the_last=f"{prefix_kept}/{prefix_total}",
                          input_tokens_median=lengths[len(lengths) // 2], input_tokens_max=lengths[-1],
                          tool_delays=str(a.tool_delays) if a.tool_delays else None, seed=a.seed,
                          span_s=max(r["arrival_ns"] for r in rows) / 1e9)))


if __name__ == "__main__":
    main()
