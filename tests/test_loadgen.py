#!/usr/bin/env python3
"""CPU-only transport milestone, not a model result or final performance run.

Drive the compiled binary against real HTTP/SSE sockets: split TCP writes,
cumulative and delta IDs, short streams, wrong tokens, and TRT text-only mode.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("binary", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)


async def main():
    async def serve(reader, writer):
        try:
            header = await reader.readuntil(b"\r\n\r\n")
            length = int(
                next(
                    x.split(b":", 1)[1]
                    for x in header.split(b"\r\n")
                    if x.lower().startswith(b"content-length:")
                )
            )
            body = json.loads(await reader.readexactly(length))
            kind = "sglang" if "text" in body else "openai"
            text = body.get("text", body.get("prompt"))
            short = text.endswith("short")
            bad = text.endswith("bad")
            trt = body.get("detokenize", False)
            assert isinstance(text, str), "Tokenization must be performed on the server boundary"
            if trt:
                assert "return_token_ids" not in body
            count = 127 if short else 128
            lines = []
            tokens = []
            for i in range(count):
                token = i + 10 + (1 if bad and i == 0 else 0)
                tokens.append(token)
                if kind == "sglang":
                    data = dict(
                        output_ids=tokens.copy(),
                        text="a" * (i + 1),
                        meta_info=dict(
                            finish_reason={"type": "length"} if i == count - 1 else None
                        ),
                    )
                else:
                    choice = dict(
                        index=0,
                        text="b" if trt and bad and i == 0 else "a",
                        finish_reason="length" if i == count - 1 else None,
                    )
                    if not trt:
                        choice["token_ids"] = [token]
                    data = dict(choices=[choice], usage=dict(completion_tokens=i + 1))
                lines.append(("data: " + json.dumps(data) + "\n\n").encode())
            response = (
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                + b"".join(lines)
                + b"data: [DONE]\n\n"
            )
            # Deliberately cut headers, UTF/JSON boundaries and SSE lines across writes.
            for lo, hi in [(0, 7), (7, 59), (59, 127), (127, len(response))]:
                writer.write(response[lo:hi])
                await writer.drain()
                await asyncio.sleep(0)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    corpus = a.output / "cases.jsonl"
    with corpus.open("w") as f:
        for i in range(1000):
            row = dict(
                case_id=str(i),
                shape="128/128",
                text=f"CPU fixture {i} " + ["good", "short", "bad"][i % 3],
                references={
                    k: dict(output_ids=list(range(10, 138)), output_text="a" * 128)
                    for k in ["sglang-stock", "vllm", "trtllm"]
                },
            )
            f.write(json.dumps(row) + "\n")
    for engine, protocol in [("sglang-stock", "sglang"), ("vllm", "openai"), ("trtllm", "openai")]:
        output = a.output / (engine + ".json")
        raw = a.output / (engine + ".jsonl")
        config = a.output / (engine + "-config.json")
        config.write_text(
            json.dumps(
                dict(
                    engine=engine,
                    protocol=protocol,
                    model="CPU-fixture",
                    url=f"http://127.0.0.1:{port}/generate",
                    corpus=str(corpus),
                    shape="128/128",
                    rate=100,
                    duration_s=0.5,
                    seed=19,
                    output=str(output),
                    raw_output=str(raw),
                    diagnostic=True,
                    unit_fixture=True,
                    dispatch_cpu=min(os.sched_getaffinity(0)),
                    io_cpus=[max(os.sched_getaffinity(0))],
                    io_spin=False,
                    qemu_pids=[os.getpid()],
                )
            )
        )
        process = await asyncio.create_subprocess_exec(
            str(a.binary.resolve()), str(config), stdout=asyncio.subprocess.DEVNULL
        )
        assert await process.wait() == 0
        result = json.loads(output.read_text())
        records = [json.loads(line) for line in raw.read_text().splitlines()]
        expected = {r["case_id"]: ["good", "short", "bad"][int(r["case_id"]) % 3] for r in records}
        assert not result["plan_affinity_qualified"] and result["diagnostic"]
        assert result["failed_or_short"] == sum(x == "short" for x in expected.values())
        assert result["per_token_sse_qualified"]
        assert (
            result["guest_host_cpu_seconds"] >= 0
            and result["guest_host_cpu_seconds_per_1000_output_tokens"] >= 0
        )
        if engine == "trtllm":
            assert result["exact_gate"] == "final_text" and result["exact_gate_unavailable"] == 0
            assert result["exact_streams"] == sum(x == "good" for x in expected.values())
            assert result["mismatched_complete_streams"] == sum(
                x == "bad" for x in expected.values()
            )
            assert result["interactive_slo"]["goodput_rps_with_exact"] is not None
        else:
            assert result["exact_streams"] == sum(x == "good" for x in expected.values())
            assert result["mismatched_complete_streams"] == sum(
                x == "bad" for x in expected.values()
            )
        assert "ttft_p999_ms" not in result, "P99.9 requires 20000 requests"
        print(
            engine,
            "requests",
            result["requests"],
            "transport/gate PASS",
            "dispatch P999 us",
            round(result["dispatch_p999_us"], 3),
        )
    server.close()
    await server.wait_closed()


asyncio.run(main())
