"""ShareGPT chat requests with Poisson arrivals, and their 2x-length variants (W2 of docs/osdi/experiments.md).

W2 is ShareGPT and its 2x-length variants under Poisson arrivals, as the baseline papers
use (Aegaeon: ShareGPT and two 2x-length variants, Poisson per model). A request is a
ShareGPT conversation's first user turn, rendered as the chat request Flash's and the
27B's servers receive (the form of bench/corpora/flash-sharegpt-5.jsonl, thinking off),
and its output length is the recorded answer's length; conversations are taken in source
order with the usual ShareGPT filter of the serving benchmarks (both at least 4 tokens,
the prompt at most 1,024 and prompt plus answer at most 2,048). The two variants keep
each request and its arrival and double one length:

- `in2x`: the prompt grows to twice its tokens with the text that follows it in the
  source (its own conversation's turns, then the next conversations'), so the text stays
  real and each prompt still starts with its own first turn;
- `out2x`: the recorded answer length doubles.

Arrivals are a Poisson process at one request a second (seeded). The rate sweep replays
the same file at rate r with `replay_time_scale` 1/r (eval/loadgen/client.py scales every
arrival, which turns a Poisson process of rate 1 into one of rate r exactly), or freezes
a copy with eval/traces/rescale.py once a capacity is measured.

    /workspaces/venvs/perf-sglang/bin/python eval/traces/sharegpt.py --model 27b --variant in2x
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from tools.paths import paths  # noqa: E402
from agentx import MODEL_ID, TOKENIZER  # noqa: E402  (one tokenizer serves both models)

SOURCE = ("ShareGPT_V3_unfiltered_cleaned_split.json (huggingface anon8231489123/ShareGPT_Vicuna_unfiltered, "
          "eval/traces/sources.json sharegpt_parent)")
HEAD, TAIL = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def conversations(path):
    """ShareGPT.json streamed item by item (the way eval/loadgen/corpus.py and fetch.py read it)."""
    try:
        import ijson
    except ImportError:
        os.environ.setdefault("IJSON_BACKEND", "python")
        sys.path.insert(0, str(paths["tools"] / "host-client/usr/lib/python3/dist-packages"))
        sys.path.insert(0, "/workspaces/serve/loadgen-tools/root/usr/lib/python3/dist-packages")
        import ijson
    with open(path, "rb") as f:
        for index, item in enumerate(ijson.items(f, "item")):
            yield index, item


def text_of(turns):
    return [t.get("value") for t in turns if isinstance(t.get("value"), str)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path(paths["engine"]) / "data/ShareGPT.json")
    p.add_argument("--model", choices=("flash", "27b"), required=True)
    p.add_argument("--variant", choices=("1x", "in2x", "out2x"), default="1x")
    p.add_argument("--requests", type=int, default=600)
    p.add_argument("--rate", type=float, default=1.0, help="Poisson arrivals a second")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER[a.model])
    count = lambda s: len(tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
    frame = count(HEAD + TAIL)
    rng = random.Random(a.seed)
    # Conversations read ahead for an in2x prompt stay queued: each is still a request of its own.
    rows, at, ahead, items = [], 0.0, [], conversations(a.dataset)
    while len(rows) < a.requests:
        index, item = ahead.pop(0) if ahead else next(items)
        turns = item.get("conversations") or []
        if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
            continue
        prompt, answer = turns[0].get("value"), turns[1].get("value")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        n_prompt, n_out = count(prompt), count(answer)
        if n_prompt < 4 or n_out < 4 or n_prompt > 1024 or n_prompt + n_out > 2048:
            continue
        text = HEAD + prompt + TAIL
        if a.variant == "in2x":
            # Twice the rendered prompt's tokens: the prompt, then the text after it in the source.
            want = 2 * count(text) - frame
            stream, j = "\n\n".join(text_of(turns)), 0
            while count(stream) < want + 8:
                if j == len(ahead):
                    ahead.append(next(items))
                stream += "\n\n" + "\n\n".join(text_of(ahead[j][1].get("conversations") or []))
                j += 1
            ids = tok.encode(stream, add_special_tokens=False).ids
            for k in range(want, want + 8):
                text = HEAD + tok.decode(ids[:k], skip_special_tokens=False) + TAIL
                if count(text) >= frame + want:
                    break
        n_in = count(text)
        out = 2 * n_out if a.variant == "out2x" else n_out
        at += rng.expovariate(a.rate)
        rows.append(dict(case_id=f"sharegpt-{index}", model_id=MODEL_ID[a.model], input_tokens=n_in,
                         output_tokens=out, shape=f"{n_in}/{out}", text=text, arrival_ns=int(at * 1e9),
                         references={}, source=SOURCE, source_index=index, source_id=item.get("id")))
    out =a.output or Path(__file__).resolve().parents[1] / "bench/corpora" / f"sharegpt-{a.variant}-{a.model}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
    ins = sorted(r["input_tokens"] for r in rows)
    outs = sorted(r["output_tokens"] for r in rows)
    print(json.dumps(dict(output=str(out), variant=a.variant, requests=len(rows), rate=a.rate, seed=a.seed,
                          span_s=round(rows[-1]["arrival_ns"] / 1e9, 1), input_median=ins[len(ins) // 2],
                          input_max=ins[-1], output_median=outs[len(outs) // 2], output_max=outs[-1],
                          last_source_index=rows[-1]["source_index"])))


if __name__ == "__main__":
    main()
