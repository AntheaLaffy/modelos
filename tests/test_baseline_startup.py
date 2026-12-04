"""Baseline preparation and delayed startup without a guest or GPU."""
from contextlib import nullcontext
from email.message import Message
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eval import perf
from eval.bench.inputs import provision
from eval.bench.aegaeon_process import ModelProcess
from tools.paths import paths


class BaselineStartup(unittest.TestCase):
    def test_input_transfer_keeps_html_files_instead_of_following_their_links(self):
        with tempfile.TemporaryDirectory(dir=paths['baselines']) as directory:
            root = Path(directory)
            target = root/'payload'
            manual = b'<html><title>Manual</title><a href="absent.bin">Example\xa0</a></html>'
            def response(url, timeout):
                body = manual if url.endswith('manual.html') else b'<title>Directory listing for /</title><a href="manual.html">Manual</a>'
                stream = io.BytesIO(body)
                stream.headers = Message()
                stream.headers['Content-Type'] = 'text/html'
                stream.headers['Content-Length'] = str(len(body))
                stream.url = url.rstrip('/')+'/'
                return stream
            with patch('eval.bench.inputs.urlopen', side_effect=response) as fetch:
                missing = provision(root, [('stock', dict(artifacts=[dict(path=str(target))]))], root, fetch=True)
            self.assertEqual(missing, [])
            self.assertEqual((target/'manual.html').read_bytes(), manual)
            self.assertEqual(fetch.call_count, 2)

    def test_stock_guest_inputs_are_required_before_submission(self):
        from eval.bench.suite import scene
        for name in ['rq1-count-2-'+b for b in ('aegaeon', 'resident-timeslice', 'mps', 'sleep1', 'sleep2', 'sllm-native')]+['m1-27b-vllm-stages-sample20', 'm1-27b-sglang-stages-sample20', 'rq5-27b-vllm-sample20']:
            self.assertNotIn('disk', scene(name))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stock = {key: root/key for key in ('stock_init', 'stock_root', 'stock_kernel')}
            with patch.dict(paths, stock):
                missing = provision(root, [('sglang', dict(lifecycle=dict(engine='sglang-stock')))], root)
                self.assertEqual({r['path'] for r in missing}, {str(p) for p in stock.values()})
                for path in stock.values(): path.touch()
                self.assertEqual(provision(root, [('sglang', dict(engine='sglang-stock'))], root), [])
                missing = provision(root, [('sglang', dict(engine='sglang-stock', disk=str(root/'absent')))], root)
                self.assertEqual([r['path'] for r in missing], [str(root/'absent')])
                for path in stock.values(): path.unlink()
                self.assertEqual(provision(root, [('native', dict(engine='modelos'))], root), [])
    def test_lifecycle_loading_can_finish_after_the_http_setup_allowance(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job/'lifecycle').mkdir()
            cfg = dict(engine='vllm', python='unused', oracle_provenance={},
                       lifecycle=dict(models=[{}, {}]), payload=['unused'],
                       ready_timeout_s=240, request_timeout_ms=120000)
            (job/'inputs.json').write_text(json.dumps(dict(perf=cfg)))
            vm = SimpleNamespace(host='unused', run_dir=job/'guest', poll=lambda: None, verify=Mock())
            def warming(_):
                (job/'lifecycle/ready.json').write_text('{}')
            with patch.object(perf, 'verify'), patch('signal.signal'), \
                 patch.object(perf, '_batch_client', return_value=nullcontext(object())), \
                 patch.object(perf, '_client_ready'), \
                 patch.object(perf, 'launch', return_value=nullcontext(vm)) as launch, \
                 patch.object(perf, 'served_model', return_value='perf'), \
                 patch.object(perf, '_client_result', return_value=dict(pass_=True)), \
                 patch.object(perf, 'vendor', return_value=0x10de), \
                 patch.object(perf.time, 'monotonic', side_effect=[0, 300]), \
                 patch.object(perf.time, 'sleep', side_effect=warming):
                self.assertEqual(perf.guest(job), 0)
            self.assertTrue(json.loads((job/'perf-done.json').read_text())['pass_'])
            self.assertTrue(launch.call_args.kwargs['no_disk'])
            vm.verify.assert_called_once()
    def test_worker_loading_and_measured_calls_use_separate_timeouts(self):
        with tempfile.TemporaryDirectory() as directory:
            connection, child, process = Mock(), Mock(), Mock()
            connection.recv_bytes.side_effect = [
                json.dumps(dict(event='ready', state=dict(parked=True))).encode(),
                json.dumps(dict(event='result', result=7)).encode()]
            with patch('eval.bench.aegaeon_process.Pipe', return_value=(connection, child)), \
                 patch('eval.bench.aegaeon_process.subprocess.Popen', return_value=process):
                model = ModelProcess(Path(directory)/'config.json', Path(directory)/'worker.log', 180)
                self.assertTrue(model.initial_state['parked'])
                self.assertEqual(model.call('step'), 7)
            self.assertEqual([c.args[0] for c in connection.poll.call_args_list], [1200, 180])
            child.close.assert_called_once()

if __name__ == '__main__':
    unittest.main()
