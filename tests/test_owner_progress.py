# SPDX-License-Identifier: MIT
"""Host monitor wire/error checks; no guest or model execution."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from tests.owner_progress import OwnerProgress


class OwnerProgressTests(unittest.TestCase):
    def check_monitor(self, failed):
        called = threading.Event()
        commands = []
        class Monitor:
            def qmp(self, execute, arguments):
                command = arguments['command-line']
                commands.append((execute, command))
                if failed:
                    called.set()
                    raise OSError('monitor unavailable')
                if command == 'info registers':
                    return 'RIP=ffffffff81000000 RSP=ffffffff82000000'
                if command.startswith('x '):
                    called.set()
                    return 'ffffffff82000000: 0xffffffff81000010'
                return ''
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job/'guest').mkdir()
            (job/'guest/eval-boot.log').write_bytes(b'original serial')
            observation = OwnerProgress(Monitor(), job).start()
            self.assertTrue(called.wait(1))
            observation.event()
            observation.close()
            receipt = json.loads(observation.path.read_text())
            sample = receipt['samples'][0]
            if failed:
                self.assertIn('monitor unavailable', sample['error'])
            else:
                self.assertIn('0xffffffff81000010', sample['stack'])
                self.assertEqual(sample['serial_bytes'], len(b'original serial'))
                self.assertEqual(commands[:3], [
                    ('human-monitor-command','cpu 0'),
                    ('human-monitor-command','info registers'),
                    ('human-monitor-command','x /64gx 0xffffffff82000000')])

    def test_reads_the_bsp_stack_and_original_serial_position(self):
        self.check_monitor(False)

    def test_a_monitor_error_is_only_observation_data(self):
        self.check_monitor(True)

    def test_stream_observation_continues_after_the_first_event(self):
        sampled = threading.Event()
        state = {}
        class Monitor:
            def qmp(self, execute, arguments):
                observation = state.get('observation')
                if arguments['command-line'].startswith('x ') and observation is not None and observation.last_event_ns is not None:
                    sampled.set()
                if arguments['command-line'] == 'info registers':
                    return 'RIP=ffffffff81000000 RSP=ffffffff82000000'
                return ''
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job/'guest').mkdir()
            (job/'guest/eval-boot.log').write_bytes(b'original serial')
            observation = OwnerProgress(Monitor(),job)
            state['observation'] = observation
            observation.event()
            observation.start()
            self.assertTrue(sampled.wait(1))
            self.assertFalse(observation.finished.is_set())
            observation.close()
            samples=json.loads(observation.path.read_text())['samples']
            self.assertTrue(any(s['phase']=='stream' and s['last_event_monotonic_ns'] is not None for s in samples))
