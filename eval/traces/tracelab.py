"""Tool-call run times of real coding agents, for replaying agent sessions.

Source: TraceLab, the SyFI coding-agent trace (Zhu et al., arXiv 2606.30560), release
v0.0.1, `syfi_coding_trace.jsonl.gz` (dataset CC BY 4.0; 357K LLM rounds of 43
developers' Claude Code and Codex sessions). Each round row lists the tool calls its
model requested in `tools[]`; a call's run time is `tool_internal_latency_ms` when the
runner reported one, else `tool_wall_latency_ms`, as TraceLab's own analyses take it.

A recorded agent session (`agent_swesmith.py`) has the text of every turn but no
clock. Its next turn waits for the tool call the previous turn issued, so each turn
after the first takes one run time drawn from this list, with a fixed seed. Only
shell and command calls are kept: SWE-agent's tool calls are shell commands, and they
are 76% of TraceLab's calls.

    /workspaces/venvs/perf-sglang/bin/python eval/traces/tracelab.py \
        /workspaces/modelos/assets/tracelab/syfi_coding_trace.jsonl.gz
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

SOURCE = ("TraceLab SyFI coding trace v0.0.1, syfi_coding_trace.jsonl.gz "
          "(CC BY 4.0, Zhu et al. 2026, arXiv 2606.30560)")
SHA256 = "9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b"
SHELL = {"bash", "shell", "exec_command", "write_stdin", "local_shell", "container.exec"}


def run_time_ms(tool):
    for field in ("tool_internal_latency_ms", "tool_wall_latency_ms"):
        value = tool.get(field)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("trace", type=Path)
    p.add_argument("--output", type=Path,
                   default=Path(__file__).resolve().parent / "tool-delays-tracelab.json")
    a = p.parse_args()
    digest = hashlib.sha256(a.trace.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{a.trace}: sha256 {digest}, release v0.0.1 is {SHA256}")
    seconds, names, rows = [], {}, 0
    with gzip.open(a.trace, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows += 1
            for tool in json.loads(line).get("tools") or []:
                name = str(tool.get("tool_name", "")).lower()
                if name not in SHELL:
                    continue
                ms = run_time_ms(tool)
                if ms is None:
                    continue
                names[name] = names.get(name, 0) + 1
                seconds.append(round(ms / 1000, 3))
    if not seconds:
        raise SystemExit("no shell tool calls with a run time")
    seconds.sort()
    n = len(seconds)
    # 1,000 equal-probability quantiles: drawing one uniformly is drawing from the
    # measured distribution, and the file stays small enough to keep in the tree.
    quantiles = [seconds[min(n - 1, int((i + 0.5) * n / 1000))] for i in range(1000)]
    a.output.write_text(json.dumps(dict(
        source=SOURCE, sha256=digest, rounds=rows, tools=names, count=n,
        p50_s=seconds[n // 2], p99_s=seconds[min(n - 1, int(0.99 * n))],
        mean_s=round(sum(seconds) / n, 3), quantiles=1000, seconds=quantiles)) + "\n")
    print(json.dumps(dict(output=str(a.output), count=len(seconds), tools=names,
                          p50_s=seconds[len(seconds) // 2], mean_s=round(sum(seconds) / len(seconds), 3))))


if __name__ == "__main__":
    main()
