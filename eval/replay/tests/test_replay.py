"""Step replay: the event reader, the cost fit, and the replay itself.

Every test builds its own log, so what is asserted is the module's rule and not
a particular job's numbers. The last test reads a real retained job when one is
present, and skips otherwise, so the suite is safe without the data.
"""

import glob
import json
import tempfile
import unittest
from pathlib import Path

from eval.replay import cost, events, replay

# One prompt at 100 tokens costing 1 us per token, one decode window of 20 rows
# at 2 us per row, and a first token 30 us after the prompt began. The lines are
# the owner's own format, including the nested phase the replay must not sum.
LOG = """\
ROLE_FLASH_PROMPT idx=0 request=1 count=100 tokens=1 2 3 last=4
ROLE_FLASH_PREFILL_TIME skip_copies=0 status=0 tokens=99 total_ns=100000 ple_ns=7 gpu_wait_ns=40000 runs=9 launches=90 bind_ns=700 copies=9 copy_bytes=90 resident_experts=6 segments=6
ROLE_FLASH_PREFILL_STAGES upload_ns=4 post_ns=5 complete_wait_ns=39999 cpu_work_ns=900 draft_ns=3000 gpu_expert_ns=60000 gpu_streamed=9
ROLE_FLASH_FIRST idx=0 first_token=2 position=99
ROLE_FLASH_DECODE policy=strata workers=8 windows=4 rows=20 routed=96 cpu_rows=20 cpu_experts=9 step_ns=40000 router_wait_ns=9 expert_input_ns=9 expert_cpu_ns=9 ple_ns=9 commit_ns=9 policy_ns=9 metadata_ns=9 poll_ns=9 draft_ns=9 plan_ns=9 device_ns=30000
ROLE_FLASH_KERNEL program=abc launches=12 ns=3000
"""


def job(directory, log=LOG, observed=None):
    root = Path(directory)
    (root / "log").write_text(log)
    if observed is None:
        observed = [{"case_id": "c0", "complete": True, "input_tokens": 100,
                     "ttft_ms": 0.130, "tpot_ms": 0.002, "output_tokens": 20}]
    (root / "observed.jsonl").write_text("".join(json.dumps(row) + "\n" for row in observed))
    return root / "log", root / "observed.jsonl"


class Parse(unittest.TestCase):
    def test_values_may_be_lists_and_symbols(self):
        role, kind, fields = events.parse_line(
            "ROLE_FLASH_PROMPT idx=0 tokens=1 2 3 policy=strata last=-1")
        self.assertEqual((role, kind), ("FLASH", "PROMPT"))
        self.assertEqual(fields["tokens"], (1, 2, 3))
        self.assertEqual(fields["policy"], "strata")
        self.assertEqual(fields["last"], -1)

    def test_a_line_that_is_not_a_flash_event_is_not_one(self):
        self.assertIsNone(events.parse_line("ROLE_FLASH_HTTP_READY"))
        self.assertIsNone(events.parse_line("ordinary log text"))

    def test_the_two_grammars_print_numbers_differently(self):
        # The Flash stages print decimal; the graph stages print a fixed
        # 16-digit hex field with no `0x` through put_hex. A reader that
        # parsed one as the other would price a 16 ns Round at 22 ns or a
        # 281-copy Round at 641, and neither would look wrong.
        self.assertEqual(events.parse_line("ROLE_FLASH_DECODE step_ns=16000000")[2]["step_ns"],
                         16000000)
        fields = events.parse_line(
            "t=00000005831f1e6f ROLE_GRAPH_ROUND prepared template=0000000000000002"
            " t=00000005831f1e6f rows=0000000000000008 copies=0000000000000119")[2]
        self.assertEqual(fields["t"], 23674691183)
        self.assertEqual(fields["template"], 2)
        self.assertEqual(fields["rows"], 8)
        self.assertEqual(fields["copies"], 281)
        self.assertEqual(fields["record"], "prepared")

    def test_a_prompt_owns_its_following_phase_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            log, _ = job(temporary)
            records = events.requests(log)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["prompt"]["count"], 100)
        self.assertEqual(records[0]["prefill"]["total_ns"], 100000)
        self.assertEqual(len(records[0]["decode"]), 1)


class Fit(unittest.TestCase):
    def test_a_phase_that_tracks_its_unit_gets_a_slope(self):
        entry = cost.fit([(rows, 5 * rows + 100) for rows in (10, 20, 30, 40, 50)])
        self.assertEqual(entry["kind"], "linear")
        self.assertAlmostEqual(entry["slope_ns_per_unit"], 5)
        self.assertAlmostEqual(entry["intercept_ns"], 100)
        self.assertAlmostEqual(cost.predict(entry, 60), 400)

    def test_too_few_samples_is_a_constant_not_an_interpolation(self):
        entry = cost.fit([(1, 10), (2, 20)])
        self.assertEqual(entry["kind"], "constant")
        self.assertIsNone(entry.get("slope_ns_per_unit"))
        # A constant ignores its argument, which is the honest prediction when
        # the recording cannot separate the phase from its own noise.
        self.assertEqual(cost.predict(entry, 1000), cost.predict(entry, 1))

    def test_a_scattered_phase_reports_its_spread_rather_than_a_slope(self):
        entry = cost.fit([(rows, 1000 if rows % 2 else 0) for rows in range(1, 9)])
        self.assertEqual(entry["kind"], "constant")
        self.assertEqual(entry["median_ns_max"] - entry["median_ns_min"] > 0, True)

    def test_an_unmeasured_phase_predicts_nothing_not_zero(self):
        self.assertIsNone(cost.predict(cost.fit([]), 10))


class Replay(unittest.TestCase):
    def test_first_token_is_the_prompt_plus_its_tail_not_a_summed_phase_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary)
            result = replay.job(log, observed)
        row = result["paired"][0]
        # The prompt is 100 us and the tail 30 us; the prompt's own `gpu_wait`
        # and `complete_wait` are inside it and must not be added again.
        self.assertAlmostEqual(row["first_ns"], 130000, delta=1)
        self.assertAlmostEqual(row["first_ratio"], 1.0, places=2)

    def test_per_token_time_is_the_window_cost_over_the_tokens_it_produced(self):
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary)
            result = replay.job(log, observed)
        # One window of 40 us covering 4 windows, over 20 output tokens: the
        # interval costs 10 us per window, and per token that is 2 us.
        self.assertAlmostEqual(result["paired"][0]["per_token_ns"], 2000, delta=1)

    def test_per_token_time_divides_by_tokens_emitted_not_by_rows(self):
        # A speculative window emits several tokens per row: 20 rows produced
        # 40 tokens on this request. Dividing the window's 40 us by rows gives
        # 2 us per token; by tokens emitted it is 1 us, which is what the
        # recording's own per-token time is. Measured on
        # bench-flash-full-r1-c1, where rows over emitted ran 2.0 to 3.5.
        log_text = LOG.replace(
            "ROLE_FLASH_FIRST idx=0 first_token=2 position=99",
            "ROLE_FLASH_FIRST idx=0 first_token=2 position=99\n"
            "ROLE_FLASH_SPECULATION windows=4 emitted=40 draft_rounds=3 draft_ns=9")
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary, log=log_text)
            result = replay.job(log, observed)
        self.assertAlmostEqual(result["paired"][0]["per_token_ns"], 1000, delta=1)

    def test_a_window_is_priced_by_its_cpu_share_when_one_was_fitted(self):
        # Two windows, same rows, different CPU share, costs that follow the
        # share: the replay must reproduce the higher-share one as more costly.
        lines = []
        # A line needs MIN_SLOPE_SAMPLES points, so the scene records four
        # shares along the same relation rather than two.
        for share, cost_ns in ((0.05, 20000), (0.10, 30000), (0.15, 35000), (0.20, 40000)):
            routed, cpu = 1000, int(1000 * share)
            lines.append(
                f"ROLE_FLASH_PROMPT idx=0 request=1 count=100 tokens=1 last=2\n"
                f"ROLE_FLASH_PREFILL_TIME skip_copies=0 status=0 tokens=99 total_ns=100000 "
                f"ple_ns=7 gpu_wait_ns=40000 runs=9 launches=90 bind_ns=700 copies=9 copy_bytes=90 "
                f"resident_experts=6 segments=6\n"
                f"ROLE_FLASH_DECODE policy=strata workers=8 windows=2 rows=100 routed={routed} "
                f"cpu_rows={cpu} cpu_experts=9 step_ns={cost_ns * 2} router_wait_ns=9 device_ns=9\n")
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary, log="".join(lines),
                                observed=[{"case_id": f"c{index}", "complete": True,
                                           "ttft_ms": 0.13, "tpot_ms": 0.0002,
                                           "output_tokens": 100} for index in range(4)])
            result = replay.job(log, observed)
        self.assertEqual(result["cost_table"]["cpu_share"]["kind"], "linear")
        self.assertLess(result["paired"][0]["per_token_ns"],
                        result["paired"][-1]["per_token_ns"])

    def test_a_table_fitted_elsewhere_predicts_this_job(self):
        # A table fitted on the job it replays has a zero residual by
        # construction, so it cannot show that a policy change is ranked. The
        # held-out job must be predicted by a rule fitted on the OTHER one.
        def scene(share, cost_ns, path):
            path.mkdir(parents=True, exist_ok=True)
            lines = "".join(
                f"ROLE_FLASH_PROMPT idx={index} request={index + 1} count=100 tokens=1 last=2\n"
                f"ROLE_FLASH_PREFILL_TIME skip_copies=0 status=0 tokens=99 total_ns=100000 "
                f"ple_ns=7 gpu_wait_ns=40000 runs=9 launches=90 bind_ns=700 copies=9 copy_bytes=90 "
                f"resident_experts=6 segments=6\n"
                f"ROLE_FLASH_DECODE policy=strata workers=8 windows=1 rows=100 "
                f"routed=1000 cpu_rows={int(1000 * one)} cpu_experts=9 step_ns={total} "
                f"router_wait_ns=9 device_ns=9\n"
                for index, (one, total) in enumerate(zip(share, cost_ns)))
            observed = [{"case_id": f"c{index}", "complete": True, "ttft_ms": 0.13,
                         "tpot_ms": total / 1e6 / 100, "output_tokens": 100}
                        for index, total in enumerate(cost_ns)]
            return job(path, log=lines, observed=observed)
        with tempfile.TemporaryDirectory() as temporary:
            # Four shares on one line, which is what a slope needs.
            fit_log, fit_observed = scene((0.02, 0.04, 0.06, 0.08),
                                           (300000, 340000, 380000, 420000),
                                           Path(temporary) / "fit")
            held_log, held_observed = scene((0.05,), (360000,), Path(temporary) / "held")
            result = replay.job(held_log, held_observed, [(fit_log, fit_observed)])
            own = replay.job(held_log, held_observed)
        # Fit elsewhere: the rule carries a slope and its range.
        rule = result["cost_table"]["cpu_share"]
        self.assertEqual(rule["kind"], "linear")
        self.assertAlmostEqual(rule["x_max"], 0.08)
        # The held-out prediction lands on the line the other job measured.
        predicted = result["paired"][0]["per_token_ns"]
        self.assertAlmostEqual(predicted, 360000 / 100, delta=0.05 * 360000 / 100)
        # Fit on itself: one point, so no slope, and the constant is its own
        # cost -- the residual is zero because there was nothing to predict.
        self.assertEqual(own["cost_table"]["cpu_share"]["kind"], "constant")

    def test_a_share_past_the_fitted_range_is_named(self):
        # A linear rule predicts inside its range; past it the slope is an
        # extrapolation. The replay must say which requests left the range.
        def scene(lines_of, path):
            path.mkdir(parents=True, exist_ok=True)
            text = "".join(
                f"ROLE_FLASH_PROMPT idx=0 request=1 count=100 tokens=1 last=2\n"
                f"ROLE_FLASH_PREFILL_TIME skip_copies=0 status=0 tokens=99 total_ns=100000 "
                f"ple_ns=7 gpu_wait_ns=40000 runs=9 launches=90 bind_ns=700 copies=9 copy_bytes=90 "
                f"resident_experts=6 segments=6\n"
                f"ROLE_FLASH_DECODE policy=strata workers=8 windows=1 rows=100 routed=1000 "
                f"cpu_rows={int(1000 * share)} cpu_experts=9 step_ns={cost_ns} "
                f"router_wait_ns=9 device_ns=9\n"
                for share, cost_ns in lines_of)
            return job(path, log=text,
                       observed=[{"case_id": f"c{index}", "complete": True, "ttft_ms": 0.13,
                                  "tpot_ms": 0.001, "output_tokens": 100}
                                 for index in range(len(lines_of))])
        with tempfile.TemporaryDirectory() as temporary:
            fit_log, fit_observed = scene(((0.02, 300000), (0.04, 340000),
                                           (0.06, 380000), (0.08, 420000)),
                                          Path(temporary) / "fit")
            held_log, held_observed = scene(((0.30, 900000),), Path(temporary) / "held")
            result = replay.job(held_log, held_observed, [(fit_log, fit_observed)])
        flagged = [row for row in result["paired"] if row.get("extrapolated_share")]
        self.assertEqual(len(flagged), 1)
        self.assertAlmostEqual(flagged[0]["extrapolated_share"][1], 0.30)

    def test_the_tail_is_measured_from_the_job_and_absent_without_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary)
            with_observations = replay.table(events.requests(log), replay.observed(observed).values())
            without = replay.table(events.requests(log))
        self.assertEqual(with_observations["first_tail_ns"]["median_ns"], 30000)
        self.assertNotIn("first_tail_ns", without)

    def test_a_scene_with_no_decode_window_predicts_no_per_token_time(self):
        log_text = LOG.replace("ROLE_FLASH_DECODE", "ROLE_FLASH_OTHER")
        with tempfile.TemporaryDirectory() as temporary:
            log, observed = job(temporary, log=log_text)
            result = replay.job(log, observed)
        self.assertIsNone(result["paired"][0]["per_token_ns"])

PATCHLOG = """\
ROLE_FLASH_PATCHPOINT step=0 kind=0 rows=1 publication=0 point=0 producer=44 consumer=45 start_ns=1000 end_ns=1100 valid=1
ROLE_FLASH_PATCHPOINT step=0 kind=0 rows=1 publication=0 point=1 producer=48 consumer=49 start_ns=1000 end_ns=1600 valid=1
ROLE_FLASH_PATCHPOINT step=1 kind=0 rows=6 publication=0 point=0 producer=44 consumer=45 start_ns=2000 end_ns=2100 valid=1
ROLE_FLASH_PATCHPOINT step=1 kind=0 rows=6 publication=0 point=1 producer=48 consumer=49 start_ns=2000 end_ns=4000 valid=1
ROLE_FLASH_PATCHPOINT step=2 kind=0 rows=6 publication=0 point=0 producer=44 consumer=45 start_ns=5000 valid=0
"""


class Patchpoints(unittest.TestCase):
    def _log(self, temporary, text=PATCHLOG):
        path = Path(temporary) / "patch.log"
        path.write_text(text)
        return path

    def test_a_patchpoint_is_the_interval_the_device_stamped(self):
        with tempfile.TemporaryDirectory() as temporary:
            records = list(events.patchpoints(self._log(temporary)))
        self.assertEqual([row[4] for row in records], [100, 600, 100, 2000, None])

    def test_two_points_of_one_step_are_priced_separately(self):
        # A Step's kernel and its owner handshake are different costs at the
        # same row count; one key for both would average them.
        with tempfile.TemporaryDirectory() as temporary:
            table, invalid = replay.patches(events.patchpoints(self._log(temporary)))
        self.assertEqual(invalid, 1)
        self.assertEqual(sorted(table), ["0:1:0", "0:1:1", "0:6:0", "0:6:1"])
        self.assertEqual(table["0:6:1"]["median_ns"], 2000)
        self.assertEqual(table["0:1:1"]["median_ns"], 600)

    def test_an_unobserved_pair_is_counted_not_averaged(self):
        with tempfile.TemporaryDirectory() as temporary:
            table, invalid = replay.patches(events.patchpoints(self._log(temporary)))
        self.assertEqual(invalid, 1)
        self.assertEqual(table["0:6:0"]["samples"], 1)

    def test_a_job_without_observed_rows_still_prices_its_patchpoints(self):
        # A witness scene scores itself and writes no requests-observed.jsonl;
        # reading the serial log alone must still yield the table.
        with tempfile.TemporaryDirectory() as temporary:
            log, _ = job(temporary)
            Path(log).write_text(LOG + PATCHLOG)
            result = replay.job(log, Path(temporary) / "absent.jsonl")
        self.assertEqual(result["paired"], [])
        self.assertIn("0:6:1", result["patchpoints"])


IDLELOG = """\
ROLE_FLASH_PROMPT idx=0 request=1 count=10 tokens=1 2 last=3
ROLE_FLASH_DECODE policy=strata workers=6 windows=24 rows=6 routed=96 cpu_rows=20 step_ns=24000
ROLE_FLASH_PATCHPOINT step=0 kind=0 rows=6 publication=0 point=0 producer=1 consumer=2 start_ns=1000 end_ns=2100 valid=1
ROLE_FLASH_PATCHPOINT step=0 kind=0 rows=6 publication=0 point=1 producer=3 consumer=4 start_ns=6000 end_ns=9000 valid=1
ROLE_FLASH_PATCHPOINT step=1 kind=0 rows=6 publication=0 point=0 producer=1 consumer=2 start_ns=10000 end_ns=11000 valid=1
ROLE_FLASH_PATCHPOINT step=1 kind=0 rows=6 publication=0 point=1 producer=3 consumer=4 start_ns=12000 end_ns=13000 valid=1
"""


class Execution(unittest.TestCase):
    def test_execution_is_the_time_between_points_not_inside_them(self):
        # Two steps, one request. Step 0 spans 1000 to 9000 with 1100 and 3000
        # ns inside points, so 4900 ns of it is execution; step 1 is contiguous
        # and has none. A point's length is the device waiting for the host, so
        # a table fitted from durations alone cannot see the 4900 of work.
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "execution.log"
            path.write_text(IDLELOG)
            rows = events.execution(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["windows"], 24)
        self.assertEqual(rows[0]["span_ns"], 8000 + 3000)
        self.assertEqual(rows[0]["waiting_ns"], 1100 + 3000 + 1000 + 1000)
        self.assertEqual(rows[0]["execution_ns"], 4900)
        self.assertAlmostEqual(rows[0]["execution_fraction"], 4900 / 11000, places=6)

    def test_a_step_split_across_requests_follows_the_window_counts(self):
        # The step ordinal runs across the whole log, so a request's steps are
        # its own cumulative window count, not every step in the file.
        # The first request owns steps 0 and 1, so its window count is 2; the
        # second request's steps therefore start at ordinal 2, not at 0.
        text = IDLELOG.replace("windows=24", "windows=2") + (
            "ROLE_FLASH_PROMPT idx=0 request=2 count=20 tokens=1 2 last=3\n"
            "ROLE_FLASH_DECODE policy=strata workers=6 windows=10 rows=6 routed=96 cpu_rows=20 step_ns=24000\n"
            "ROLE_FLASH_PATCHPOINT step=2 kind=0 rows=6 publication=0 point=0 producer=1 consumer=2 start_ns=20000 end_ns=21000 valid=1\n")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "idle.log"
            path.write_text(text)
            rows = events.execution(path)
        self.assertEqual([row["count"] for row in rows], [10, 20])
        self.assertEqual(rows[1]["span_ns"], 1000)
        self.assertEqual(rows[1]["execution_ns"], 0)

class Rounds(unittest.TestCase):
    """A graph run's own per-Round intervals."""

    def test_a_round_prices_the_fence_interval_and_keeps_a_missing_one_a_gap(self):
        log = (
            "t=0000000100000000 ROLE_GRAPH_ROUND prepared template=0000000000000002"
            " t=0000000100000000 rows=0000000000000008 kernels=000000000000084d"
            " copies=0000000000000119 serial=0000000000000001 works=0000000000000001\n"
            "t=0000000100000000 ROLE_GRAPH_ROUND fenced serial=0000000000000001"
            " t=00000001000186a0\n"
            "t=0000000100000000 ROLE_GRAPH_ROUND token=0000000000000029"
            " rows=0000000000000008 serial=0000000000000001 accepted=0000000000000001"
            " moved=0000000000000001\n"
            # A second Round that prepares and never fences is a gap, not a
            # fast Round: the device's observation never arrived.
            "t=0000000100020000 ROLE_GRAPH_ROUND prepared template=0000000000000002"
            " t=0000000100020000 rows=0000000000000008 serial=0000000000000002\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "log"
            path.write_text(log)
            rounds = list(events.rounds(path))
        self.assertEqual(len(rounds), 2)
        first, second = rounds
        self.assertEqual(first["elapsed_ns"], 0x186a0, "1e5 ns between prepared and fenced")
        self.assertEqual(first["template"], 2)
        self.assertEqual(first["rows"], 8)
        self.assertEqual(first["moved"], 1)
        self.assertIsNone(second["elapsed_ns"], "an unfenced Round is a gap")

    def test_the_rename_does_not_hide_the_earlier_runs(self):
        # `5a9b9673` renamed the stages' log role from the model to the format
        # on 11-18; a reader that knows only one name silently reads nothing
        # from half the retained runs.
        for role in ("FLASH", "GRAPH"):
            log = (f"t=0000000100000000 ROLE_{role}_ROUND prepared"
                   " template=0000000000000000 t=0000000100000000"
                   " rows=0000000000000001 serial=0000000000000001\n"
                   f"t=0000000100000000 ROLE_{role}_ROUND fenced"
                   " serial=0000000000000001 t=00000001000003e8\n")
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "log"
                path.write_text(log)
                rounds = list(events.rounds(path))
            self.assertEqual(len(rounds), 1, role)
            self.assertEqual(rounds[0]["elapsed_ns"], 1000, role)


class Retained(unittest.TestCase):
    """Against a real job, when one is on this host."""

    def test_a_retained_flash_job_replays_within_the_range_it_was_measured_at(self):
        # Any retained job whose serial log carries prompt lines will do: the
        # test is the module's rule against real text, not one job's numbers.
        chosen = None
        for log in sorted(glob.glob("/workspaces/modelos/jobs/*flash*/guest/eval-boot.log"),
                          reverse=True):
            observed = Path(log).parent.parent / "requests-observed.jsonl"
            if observed.exists() and "ROLE_FLASH_PROMPT" in Path(log).read_text(errors="replace"):
                chosen = (log, str(observed))
                break
        if not chosen:
            self.skipTest("no retained Flash job with prompt lines on this host")
        result = replay.job(*chosen)
        paired = [row for row in result["paired"] if row.get("first_ratio")]
        self.assertTrue(paired, "the job produced no comparable request")
        # The replay is a ranker, not a clock: its first-token prediction is
        # within the 0.7 to 1.2 band the recorded jobs show, and a prediction
        # outside it means a phase was summed that the recording nests.
        for row in paired:
            self.assertGreater(row["first_ratio"], 0.6)
            self.assertLess(row["first_ratio"], 1.3)

    def test_a_retained_graph_job_predicts_its_first_token(self):
        # E's acceptance: a recorded run replays on the CPU and predicts its
        # first token. The graph path's per-Round intervals are the whole of
        # that cost, so no wall clock is involved - sum the Rounds before the
        # one that first accepts a token.
        chosen = None
        for job in sorted(glob.glob("/workspaces/modelos/jobs/graph-native-route-*"),
                          reverse=True):
            log = Path(job) / "guest" / "eval-boot.log"
            done = Path(job) / "done.json"
            if log.is_file() and done.is_file():
                import json
                elapsed = json.loads(done.read_text()).get("flash_request", {}).get("elapsed_seconds")
                rounds = list(events.rounds(log))
                first = next((index for index, row in enumerate(rounds)
                              if row.get("accepted")), None)
                if elapsed and first is not None:
                    chosen = (job, elapsed, rounds, first)
                    break
        if not chosen:
            self.skipTest("no retained graph job with a first-token Round on this host")
        job, elapsed, rounds, first = chosen
        self.assertTrue(all(row["elapsed_ns"] is not None for row in rounds[:first + 1]),
                        f"{job}: a Round before the first token has no fence")
        predicted = sum(row["elapsed_ns"] for row in rounds[:first + 1]) / 1e9
        # The prediction counts only the Rounds, and the observation is the
        # job's own wall clock for the request, which includes the host's work
        # outside them. They are within a few percent on every retained run;
        # the band is wide enough to be a prediction and narrow enough to fail
        # if the Round interval were misread (a decimal-for-hex Round is off by
        # orders of magnitude, not percent).
        self.assertGreater(predicted / elapsed, 0.9, f"{job}: {predicted:.2f}s vs {elapsed:.2f}s")
        self.assertLess(predicted / elapsed, 1.1, f"{job}: {predicted:.2f}s vs {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()