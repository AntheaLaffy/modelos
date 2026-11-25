import json
import unittest

from eval import m3_agentx_state as m3


class AgentStateTest(unittest.TestCase):
    def test_gaps_peaks_and_idle_residency(self):
        trace = {"requests": [
            {"t": 0, "in": 100, "out": 10, "api_time": 2.0, "type": "s"},
            {"t": 12, "in": 300, "out": 20, "api_time": 4.0, "think_time": 10.0, "type": "s"},
            {"t": 20, "type": "subagent", "requests": [
                {"t": 20, "in": 50, "out": 5, "api_time": 1.0, "think_time": 0.5, "type": "s"}]},
        ]}
        r = m3.analyse([json.dumps(trace)])
        self.assertEqual(r["sessions"], 1)
        self.assertEqual(r["requests"], 3)
        self.assertEqual(r["gap_s"]["main"]["max"], 10.0)
        self.assertEqual(r["gap_s"]["sub"]["max"], 0.5)
        self.assertEqual(r["session_peak_tokens"]["max"], 320)
        b = m3.KV_BYTES_PER_TOKEN
        idle = 110 * b * 10.0  # the first turn's context waits through the gap
        busy = 110 * b * 2.0 + 320 * b * 4.0 + 55 * b * 1.0
        self.assertAlmostEqual(r["kv_residency"]["idle_fraction"], idle / (idle + busy))

    def test_room_is_what_the_27b_leaves(self):
        self.assertGreater(m3.KV_ROOM_27B, 0)
        self.assertLess(m3.KV_ROOM_27B, m3.VRAM_FREE)


if __name__ == "__main__":
    unittest.main()
