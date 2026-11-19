"""Exercise the recorded-arrival adapter with the original implicit-ID trace."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval import arrivals


class ArrivalIdentity(unittest.TestCase):
    def test_original_agent_trace_references_and_replay_keep_implicit_identity(self):
        source = Path(__file__).resolve().parents[1] / "eval/bench/corpora/agent-trace-2k-swesmith.jsonl"
        original = source.read_bytes()
        cases = [json.loads(line) for line in original.splitlines()]
        self.assertEqual(len(cases), 16)
        self.assertTrue(all("model_id" not in row for row in cases))
        lengths = {row["text"]: row["input_tokens"] for row in cases}
        tokenizer = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: SimpleNamespace(
            encode=lambda text, **_: SimpleNamespace(ids=list(range(lengths[text])))
        )))
        references, replayed, flushes = [], [], []

        def reference(base, case, **kwargs):
            self.assertEqual(base, "http://worker")
            self.assertEqual(kwargs["model_name"], "perf")
            self.assertEqual(len(case["input_ids"]), case["input_tokens"])
            references.append(case["case_id"])
            return dict(output_ids=[17] * case["output_tokens"], output_text="reference")

        def client(command, **kwargs):
            load = json.loads(Path(command[1]).read_text())
            self.assertEqual(load["model_map"], {"": dict(url="http://worker/generate", model="perf")})
            self.assertEqual(load["replay_time_scale"], 1.0)
            self.assertEqual(load["timeout_ms"], 120000)
            rows = [json.loads(line) for line in Path(load["replay"]).read_text().splitlines()]
            for observed, expected in zip(rows, cases):
                self.assertNotIn("model_id", observed)
                self.assertNotIn("input_ids", observed)
                self.assertEqual({key: value for key, value in observed.items() if key != "references"},
                                 {key: value for key, value in expected.items() if key != "references"})
                self.assertEqual(len(observed["references"]["sglang-stock"]["output_ids"]), 64)
            replayed.append(rows)
            Path(load["output"]).write_text(json.dumps(dict(requests=16, complete=16,
                failed_or_short=0, mismatched_complete_streams=0, exact_gate_unavailable=0)))

        config = dict(engine="sglang-stock", replay=str(source), tokenizer_file="unused",
                      replay_time_scale=1.0, open_repeats=1, request_timeout_ms=120000)
        activation = dict(base="http://worker", served_model="perf", launcher="launcher", qemu_pids=[])
        harness = SimpleNamespace(_flush_cache_with_retry=lambda *args: flushes.append(args))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"tokenizers": tokenizer}), \
                patch.object(arrivals, "original_worker", side_effect=reference), \
                patch.object(arrivals.subprocess, "run", side_effect=client):
            result = arrivals.run(Path(folder), config, activation, harness=harness)
        self.assertTrue(result["pass_"])
        self.assertEqual(references, [row["case_id"] for row in cases])
        self.assertEqual(len(replayed), 1)
        self.assertEqual(len(flushes), 17)  # Sixteen independent references, then one timed trace.
        self.assertEqual(source.read_bytes(), original)

    def test_distinct_explicit_identities_still_need_distinct_workers(self):
        cases = [dict(model_id="a"), dict(model_id="b")]
        config = dict(engine="sglang-stock")
        with self.assertRaisesRegex(ValueError, "explicit model_map"):
            arrivals.routes(cases, config, "http://worker", "perf")
        config["model_map"] = {name: dict(url="http://worker/generate", model=name) for name in ("a", "b")}
        with self.assertRaisesRegex(ValueError, "same worker"):
            arrivals.routes(cases, config, "http://worker", "perf")


if __name__ == "__main__":
    unittest.main()
