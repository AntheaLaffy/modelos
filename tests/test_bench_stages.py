"""Startup observations survive direct submission and failed suite attempts."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

from eval.bench import bench, stages, suite


class StartupStages(unittest.TestCase):
    def test_stage_fields_from_api_logs_and_original_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = [dict(event=field, start_ns=0, end_ns=1_000_000_000, status=0)
                      for field in ('driver_init_s', 'pinned_staging_s')]
            events.append(dict(event='graph', start_ns=2_000_000_000,
                end_ns=4_000_000_000, status=0, executable='0x1',
                memory_bytes=128, free_before_bytes=1024, free_after_bytes=896))
            (root/'m1-api-1.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            (root/'server.log').write_text('Loading weights took 3.5 seconds\n')
            (root/'requests-observed.jsonl').write_text(json.dumps(
                dict(case_id='original-request', ttft_ms=250, complete=True))+'\n')
            result = stages.collect(root)
            self.assertEqual({k: result[k] for k in stages.FIELDS if k != 'weight_load_components_s'},
                dict(driver_init_s=1.0, pinned_staging_s=1.0, graph_capture_s=2.0,
                     graph_count=1, graph_memory_bytes=128, first_token_s=0.25))
            self.assertEqual(result['weight_load_components_s'][0]['seconds'], 3.5)

    def test_direct_submission_requires_the_stage_observer(self):
        name = 'm1-27b-sglang-stages-sample20'
        config = json.loads(bench.scene_path(name).read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture, stages = root/'capture.so', root/'stages.so'
            capture.touch()
            config['timeline_capture']['library'] = str(capture)
            config['timeline_capture']['stages']['library'] = str(stages)
            args = argparse.Namespace(experiment=name, build=root, output=root/'job',
                                      wait=True, dry_run=True)
            with self.assertRaisesRegex(FileNotFoundError, 'stages.so'):
                bench.cmd_run(args, scene_override=config)

    def test_failed_historical_attempt_keeps_measured_stages(self):
        name = 'm1-27b-vllm-stages-sample20'
        stages = dict(driver_init_s=0.35, pinned_staging_s=0.05,
                      graph_capture_s=2.76, graph_count=335,
                      graph_memory_bytes=180355072, first_token_s=None)
        history = [dict(commit='measured-commit', runner='modelos-g485',
            parts={'RQ5-M1': dict(jobs=[dict(points=[name], job='/jobs/attempt',
                exitcode=1, censored=False, stages=stages,
                missing_outputs=['first_token_s'])])})]
        report = dict(commit='report-commit', reused=[], missing_outputs=[],
                      parts={'RQ5-M1': dict(jobs=[], native_counter_sources=[])})
        suite.figure_inputs(report, history)
        observed = report['parts']['RQ5-M1']['baseline_stages'][0]
        for field, value in stages.items():
            if value is not None:
                self.assertEqual(observed['fields'][field],
                    dict(source='attempt', commit='measured-commit', value=value))
        self.assertIsNone(observed['fields']['first_token_s'])
        self.assertEqual(history[0]['parts']['RQ5-M1']['jobs'][0]['exitcode'], 1)
