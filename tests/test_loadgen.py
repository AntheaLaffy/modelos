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

# A script, run by `./modelos test unit` with a compiled binary and an output
# directory. Importing it (unittest discovery loads every test_*.py beside the
# code) must not parse argv, so the parse and the run stay behind __main__.
a = None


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
            if text.startswith("replay-model-") and kind == "openai":
                assert body["model"] == text.split()[0].removeprefix("replay-")
            assert isinstance(text, str), "Tokenization must be performed on the server boundary"
            if trt:
                assert "return_token_ids" not in body
            budget = body.get("sampling_params", {}).get(
                "max_new_tokens", body.get("max_tokens", 128)
            )
            count = budget - 1 if short else budget
            lines = []
            tokens = []
            for i in range(count):
                token = i + 10 + (1 if bad and i == 0 else 0)
                tokens.append(token)
                if kind == "sglang":
                    data = dict(
                        output_ids=([999] if not bad and i == 0 else tokens.copy()) + ([i + 11] if i < count - 1 and i % 3 == 0 else []),
                        text="a" * (i + 1),
                        meta_info=dict(
                            completion_tokens=i + 1,
                            finish_reason={"type": "abort"} if i == count - 1 else None
                        ),
                    )
                else:
                    choice = dict(
                        index=0,
                        text="b" if trt and bad and i == 0 else "a",
                        finish_reason="abort" if i == count - 1 else None,
                    )
                    if not trt:
                        choice["token_ids"] = [token]
                    data = dict(choices=[choice], usage=dict(completion_tokens=i + 1))
                lines.append(("data: " + json.dumps(data) + "\n\n").encode())
            response = (
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                + b"".join(lines)
            )
            # Intermediate IDs can change; abort labels and absent DONE never veto counts.
            # Deliberately cut headers, UTF/JSON boundaries and SSE lines across writes.
            for lo, hi in [(0, 7), (7, 59), (59, 127), (127, len(response))]:
                writer.write(response[lo:hi])
                await writer.drain()
                await asyncio.sleep(0)
        except (asyncio.IncompleteReadError, ConnectionError):
            # The client deliberately closes mid-stream to test abort handling.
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
    for engine, protocol in [("sglang-stock", "sglang"), ("vllm", "openai"), ("trtllm", "openai"),
                             ("modelos", "sglang"), ("unreferenced", "openai")]:
        output = a.output / (engine + ".json")
        raw = a.output / (engine + ".jsonl")
        config = a.output / (engine + "-config.json")
        config.write_text(
            json.dumps(
                dict(
                    engine=engine,
                    reference_engine="sglang-stock" if engine == "modelos" else engine,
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
        model_rows = result['models']
        assert len(model_rows)==1 and model_rows[0]['requests']==result['requests']
        assert model_rows[0]['fraction_complete']==result['complete']/result['requests']
        assert 0 < model_rows[0]['fraction_complete'] < 1

        assert (
            result["guest_host_cpu_seconds"] >= 0
            and result["guest_host_cpu_seconds_per_1000_output_tokens"] >= 0
        )
        if engine == "unreferenced":
            assert result["exact_gate_unavailable"] == result["complete"]
            assert result["mismatch_rate_complete"] is None
            assert result["interactive_slo"]["goodput_rps_with_exact"] is None
        elif engine == "trtllm":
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
    # A finite source pool does not restrict a measured arrival window.
    small = a.output / "small-cases.jsonl"
    small.write_text("\n".join(corpus.read_text().splitlines()[:3])+"\n")
    wrapped_config = json.loads(config.read_text())
    wrapped_config.update(corpus=str(small),output=str(a.output/"wrapped.json"),raw_output=str(a.output/"wrapped.jsonl"))
    wrapped = a.output / "wrapped-config.json";wrapped.write_text(json.dumps(wrapped_config))
    process = await asyncio.create_subprocess_exec(str(a.binary),str(wrapped));assert await process.wait()==0
    observed=json.loads((a.output/"wrapped.json").read_text())
    records=[json.loads(line) for line in (a.output/"wrapped.jsonl").read_text().splitlines()]
    assert observed["requests"]>3 and observed["corpus_unique_prompts"]==3
    assert observed["corpus_reused_requests"]==observed["requests"]-3
    assert [r["request_index"] for r in records]==list(range(len(records)))
    assert observed["failed_or_short"]==sum(int(r["case_id"])%3==1 for r in records)
    print("FINITE_CORPUS_TRACE_PASS unique=3 independent_arrivals=",len(records))
    # The same compiled generator consumes arbitrary lengths and recorded ties,
    # repeated prefixes, per-request model routing and one uniform time scale.
    replay = a.output / "replay.jsonl"
    rows = []
    for i, (arrival, length, budget) in enumerate(
        [(0, 7, 3), (0, 12, 2), (2000000, 7, 3), (3000000, 91, 5)]
    ):
        model = "model-" + str(i % 2)
        rows.append(
            dict(
                case_id=f"replay-{i}",
                arrival_ns=arrival,
                input_tokens=length,
                output_tokens=budget,
                shape=f"{length}/{budget}",
                text=f"replay-{model} good",
                model_id=model,
                prefix_group="shared",
                references={
                    "vllm": dict(output_ids=list(range(10, 10 + budget)), output_text="a" * budget)
                },
            )
        )
    replay.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config_row = dict(
        engine="vllm",
        protocol="openai",
        model="unused-default",
        url=f"http://127.0.0.1:{port}/v1/completions",
        replay=str(replay),
        model_map={
            model: dict(model=model, url=f"http://127.0.0.1:{port}/v1/completions")
            for model in ["model-0", "model-1"]
        },
        replay_time_scale=2,
        output=str(a.output / "replay-summary.json"),
        raw_output=str(a.output / "replay-raw.jsonl"),
        diagnostic=True,
        unit_fixture=True,
        dispatch_cpu=min(os.sched_getaffinity(0)),
        io_cpus=[max(os.sched_getaffinity(0))],
        io_spin=False,
    )

    async def replay_process(config):
        path = a.output / "replay-config.json"
        path.write_text(json.dumps(config))
        process = await asyncio.create_subprocess_exec(
            str(a.binary.resolve()),
            str(path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, errors = await process.communicate()
        return process.returncode, errors.decode()

    code, errors = await replay_process(config_row)
    assert code == 0, errors
    summary = json.loads(Path(config_row["output"]).read_text())
    raw = [json.loads(line) for line in Path(config_row["raw_output"]).read_text().splitlines()]
    assert summary["requests"] == summary["complete"] == summary["exact_streams"] == 4
    assert summary["arrival_mode"] == "replay" and summary["replay_time_scale"] == 2
    assert [r["case_id"] for r in raw] == [r["case_id"] for r in rows]
    assert [r["due_offset_ns"] for r in raw] == [2 * r["arrival_ns"] for r in rows]
    assert [r["model_id"] for r in raw] == [r["model_id"] for r in rows]
    assert all(r["prefix_group"] == "shared" for r in raw)
    code, errors = await replay_process(dict(config_row, model_map={}))
    assert code != 0 and "Multiple logical models" in errors
    collapsed = {
        model: dict(model="same-worker", url=config_row["url"]) for model in ["model-0", "model-1"]
    }
    code, errors = await replay_process(dict(config_row, model_map=collapsed))
    assert code != 0 and "must not collapse" in errors
    # ModelOS ignores the body model name for Instance selection. Distinct
    # aliases on a single default URL still denote one worker, not two models.
    aliases = {model: dict(model=model, url=config_row["url"]) for model in ["model-0", "model-1"]}
    code, errors = await replay_process(dict(config_row, engine="modelos", protocol="sglang", model_map=aliases))
    assert code != 0 and "must not collapse" in errors
    rows[-1]["arrival_ns"] = 1
    replay.write_text("".join(json.dumps(row) + "\n" for row in rows))
    code, errors = await replay_process(config_row)
    assert code != 0 and "file order" in errors
    print("recorded replay arbitrary lengths/ties/order/model routing PASS")
    # Preflight the committed multi-Instance smoke corpus with the real
    # compiled parser/transport before spending a GPU boot on its schema.
    smoke = Path(__file__).resolve().parents[1] / "eval/bench/corpora/multi-image-smoke.jsonl"
    smoke_cfg = dict(config_row, engine="modelos", protocol="sglang", replay=str(smoke),
                     replay_time_scale=.000001, allow_missing_reference=True,
                     output=str(a.output / "multi-image-schema.json"),
                     raw_output=str(a.output / "multi-image-schema.jsonl"),
                     model_map={f"qwen-copy-{i}": dict(model="Qwen3-0.6B", url=f"http://127.0.0.1:{port}/generate/{i+1}") for i in range(3)})
    code, errors = await replay_process(smoke_cfg)
    assert code == 0, errors
    measured = json.loads(Path(smoke_cfg["output"]).read_text())
    assert measured["requests"] == measured["complete"] == 6
    assert measured["complete_output_tokens"] == 48
    print("committed multi-Instance corpus compiled schema/transport PASS (CPU fixture only)")
    # Run the original agent corpus through the actual parser and HTTP/SSE
    # transport too. Missing model_id denotes the existing default identity;
    # neither adding IDs to the corpus nor a GPU boot is needed to test it.
    agent = Path(__file__).resolve().parents[1] / "eval/bench/corpora/agent-trace-2k-swesmith.jsonl"
    original = agent.read_bytes()
    agent_rows = [json.loads(line) for line in original.splitlines()]
    assert len(agent_rows) == 16 and all("model_id" not in row for row in agent_rows)
    agent_cfg = dict(smoke_cfg, replay=str(agent), capture_reference=True,
        model_map={"": dict(model="Qwen3-0.6B", url=f"http://127.0.0.1:{port}/generate")},
        output=str(a.output / "agent-schema.json"), raw_output=str(a.output / "agent-schema.jsonl"))
    code, errors = await replay_process(agent_cfg)
    assert code == 0, errors
    measured = json.loads(Path(agent_cfg["output"]).read_text())
    observed = [json.loads(line) for line in Path(agent_cfg["raw_output"]).read_text().splitlines()]
    assert measured["requests"] == measured["complete"] == 16
    assert measured["complete_output_tokens"] == 1024
    assert [row["case_id"] for row in observed] == [row["case_id"] for row in agent_rows]
    assert all(row["model_id"] == "" for row in observed)
    assert all(row["output_tokens"] == 64 for row in observed)
    assert [row["due_offset_ns"] for row in observed] == [int(row["arrival_ns"] * .000001) for row in agent_rows]
    assert agent.read_bytes() == original
    # An implicit default beside a named model still needs distinct routes.
    implicit = dict(rows[0]); implicit.pop("model_id")
    mixed = [implicit, dict(rows[1], arrival_ns=rows[0]["arrival_ns"])]
    replay.write_text("".join(json.dumps(row) + "\n" for row in mixed))
    code, errors = await replay_process(config_row)
    assert code != 0 and "Multiple logical models" in errors
    print("original sixteen-turn implicit-identity agent corpus: 16/16 and 1024 fixture tokens PASS (CPU only)")
    server.close()
    await server.wait_closed()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(main())
