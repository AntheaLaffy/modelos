"""Recorded agent sessions as a replay corpus (operator quote 383: real agent traffic).

Source: SWE-bench/SWE-smith-trajectories, `data/tool-00004-of-00008.parquet` (MIT;
SWE-agent sessions of claude-3-7-sonnet on real GitHub repositories: a system prompt,
the task, then assistant tool calls and the tools' real outputs). Each session's
turn t asks for the t-th assistant message: its prompt is the whole session before it
in ChatML, ending in the generation prompt, and its output count is that recorded
message's length (capped). A later turn's prompt starts with every earlier turn's
prompt, because a past assistant message is rendered exactly as the generation prompt
began it, so a conversation cache sees the session it would see from a real client.
The recorded answers, not the model's own, continue the session: every engine reads
the same text.

Run with the same tokenizers package as build.py:

    /workspaces/venvs/perf-sglang/bin/python eval/traces/agent_swesmith.py --model flash
    /workspaces/venvs/perf-sglang/bin/python eval/traces/agent_swesmith.py --model 27b
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from tools.paths import paths  # noqa: E402
from eval.traces.build import moe_tokenizer  # noqa: E402

SOURCE = "SWE-bench/SWE-smith-trajectories data/tool-00004-of-00008.parquet (MIT)"
SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>"]
GENERATION = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def calls_of(message):
    out = ""
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        out += "\n<tool_call>\n" + json.dumps({"name": function.get("name", ""), "arguments": arguments},
                                               ensure_ascii=False) + "\n</tool_call>"
    return out


def render(message):
    role = message.get("role")
    if role == "assistant":
        return GENERATION + text_of(message.get("content")) + calls_of(message) + "<|im_end|>\n"
    if role == "tool":
        return ("<|im_start|>user\n<tool_response>\n" + text_of(message.get("content"))
                + "\n</tool_response><|im_end|>\n")
    return "<|im_start|>" + str(role) + "\n" + text_of(message.get("content")) + "<|im_end|>\n"


def tokenizer_for(model):
    if model == "flash":
        t = moe_tokenizer(Path(paths["offload_legacy_state"]) / "gateway-tokenizer")
        t.add_special_tokens(SPECIALS)
        return t, "qwen3.8-flash-next-iq3_s"
    from tokenizers import Tokenizer
    return Tokenizer.from_file("/local-nvme/models/qwen3.8-27b-nvfp4/tokenizer.json"), "qwen3.8-27b-nvfp4"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parquet", type=Path,
                   default=Path("/workspaces/modelos/assets/swe-smith-trajectories/tool-00004-of-00008.parquet"))
    p.add_argument("--model", choices=("flash", "27b"), required=True)
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--min-turns", type=int, default=4)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--max-output", type=int, default=256)
    p.add_argument("--clients", type=int, default=1, help="sessions in flight at once")
    p.add_argument("--gap-s", type=float, default=30.0, help="a session's next turn after its previous one")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    import pyarrow.parquet as pq
    tokenizer, model_id = tokenizer_for(a.model)
    count = lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids)  # noqa: E731
    table = pq.read_table(a.parquet, columns=["messages", "traj_id", "instance_id"])
    sessions = []
    for row, (messages, traj, instance) in enumerate(zip(*(table.column(c).to_pylist()
                                                           for c in ("messages", "traj_id", "instance_id")))):
        messages = json.loads(messages)
        history, turns = "", []
        for message in messages:
            if message.get("role") == "assistant":
                answer = text_of(message.get("content")) + calls_of(message) + "<|im_end|>"
                prompt = history + GENERATION
                n_in, n_out = count(prompt), min(a.max_output, max(16, count(answer)))
                if n_in + n_out > a.context - 64:
                    break
                turns.append((prompt, n_in, n_out))
            history += render(message)
        if len(turns) >= a.min_turns:
            sessions.append((row, traj, instance, turns))
        if len(sessions) == a.sessions:
            break
    rows, clocks = [], [0.0] * max(1, a.clients)
    for s, (row, traj, instance, turns) in enumerate(sessions):
        lane = min(range(len(clocks)), key=lambda i: clocks[i])
        at = clocks[lane]
        for t, (prompt, n_in, n_out) in enumerate(turns):
            rows.append(dict(case_id=f"swe-{s}-{t}", model_id=model_id, input_tokens=n_in, output_tokens=n_out,
                             shape=f"{n_in}/{n_out}", text=prompt, arrival_ns=int(at * 1e9), references={},
                             source=SOURCE, source_row=row, source_id=traj, instance_id=instance,
                             prefix_group=f"swe-{s}"))
            at += a.gap_s
        clocks[lane] = at
    rows.sort(key=lambda r: (r["arrival_ns"], r["case_id"]))
    out = a.output or Path(__file__).resolve().parents[1] / "bench/corpora" / f"agent-swesmith-{a.model}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps(dict(output=str(out), sessions=len(sessions), requests=len(rows),
                          input_tokens=[r["input_tokens"] for r in rows][:12],
                          span_s=max(r["arrival_ns"] for r in rows) / 1e9)))


if __name__ == "__main__":
    main()
