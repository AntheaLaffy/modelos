#!/usr/bin/env python3
"""CPU-only milestone for the actual upstream closed-loop client's adapters."""

import json
import sys
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.eval.boundary import measure

short = False
native_failure = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path.endswith("reset_prefix_cache") or self.path.endswith("flush_cache"):
            return self.do_GET()
        native = self.path.endswith("/generate")
        texts = body.get("text", body.get("prompt"))
        assert texts == ["first", "second"], texts
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        trt = body.get("detokenize", False)
        count = 2 if short else 3
        for step in [count - 1] if native and native_failure == "coalesced" else range(count):
            for index in range(2):
                if native:
                    data = dict(
                        index=index,
                        text="a" * (step + 1),
                        output_ids=[10 + index] * (step + 1),
                        meta_info=dict(
                            completion_tokens=step + 1,
                            finish_reason={
                                "type": "abort" if native_failure == "abort" else "length"
                            }
                            if step == count - 1
                            else None,
                        ),
                    )
                else:
                    c = dict(
                        index=index, text="a", finish_reason="length" if step == count - 1 else None
                    )
                    if not trt:
                        c["token_ids"] = [10 + index]
                    data = dict(choices=[c], usage=dict(completion_tokens=step + 1))
                self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
        if native_failure != "missing-done":
            self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    cases = [
        dict(input_ids=[i], text=text, output_ids=[10 + i] * 3, output_text="aaa")
        for i, text in enumerate(["first", "second"])
    ]
    try:
        for name, backend, token_ids in [
            ("sglang", "sglang", True),
            ("vllm", "vllm", True),
            ("trt-text", "vllm", False),
        ]:
            row, output = measure(
                f"http://127.0.0.1:{server.server_port}",
                cases
                if token_ids
                else [{k: v for k, v in c.items() if k != "output_ids"} for c in cases],
                1,
                3,
                Path(sys.argv[1]),
                name,
                backend=backend,
                token_ids=token_ids,
                strict_gate=False,
                cache_policy="flush" if token_ids else "block-reuse-disabled",
            )
            assert row["completion_token_counts"] == [3, 3]
            assert row["token_ids_available"] == token_ids
            assert row["exact_streams"] == 2
            assert row["exact_gate"] == ("token_ids_and_text" if token_ids else "final_text")
            print(name, "CPU HTTP text, full stream, gate PASS")
        for mode in ["abort", "coalesced", "missing-done"]:
            native_failure = mode
            try:
                measure(
                    f"http://127.0.0.1:{server.server_port}",
                    cases,
                    1,
                    3,
                    Path(sys.argv[1]),
                    mode,
                    strict_gate=False,
                )
            except (AssertionError, ValueError, RuntimeError):
                print(mode, "native stream correctly rejected")
            else:
                raise AssertionError("Invalid native stream credited: " + mode)
        native_failure = None
        short = True
        try:
            measure(
                f"http://127.0.0.1:{server.server_port}",
                cases,
                1,
                3,
                Path(sys.argv[1]),
                "short",
                backend="vllm",
                strict_gate=False,
            )
        except AssertionError:
            print("short OpenAI stream correctly rejected")
        else:
            raise AssertionError("Short stream credited as complete")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
