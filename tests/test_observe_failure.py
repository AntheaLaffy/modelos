# SPDX-License-Identifier: MIT
"""Failure-path monitor/debugger ownership; no actual VM or GPU."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from eval.observe_failure import observe


class FailureObservationTests(unittest.TestCase):
    def run_case(self, running, debugger_error=None, monitor_error=False):
        calls = []
        class Monitor:
            def qmp(self, command, arguments=None):
                calls.append((command, arguments))
                if monitor_error:
                    raise OSError('original monitor unavailable')
                if command == 'query-status':
                    return dict(running=running)
                if command == 'query-pci':
                    return [dict(id=dict(vendor=0x10de), regions=[dict(bar=0, type='memory', size=0x4000000, address=0x80000000)])]
                return {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'inputs.json').write_text(json.dumps(dict(build={}, native_request=dict(image_key=4))))
            with patch('eval.observe_failure.subprocess.run', side_effect=debugger_error,
                       return_value=subprocess.CompletedProcess(['gdb'], 0)) as run:
                receipt = observe(Monitor(), root, Path('/canonical/vmlinux'), ValueError('named refusal'))
            self.assertEqual(receipt['original_error'], "ValueError('named refusal')")
            self.assertEqual(json.loads((root/'boot-failure-observation/result.json').read_text()), receipt)
            if monitor_error:
                self.assertFalse(receipt['observed'])
                self.assertIn('monitor unavailable', receipt['error'])
                run.assert_not_called()
            else:
                script = (root/'boot-failure-observation/observe.gdb').read_text()
                self.assertIn('thread apply all bt 12', script)
                self.assertIn('observe_native_failure_gdb.py', script)
                self.assertIn('detach\nquit', script)
                self.assertTrue(any(c == 'human-monitor-command' and 'gdbserver unix:' in a['command-line'] for c,a in calls))
                self.assertEqual(any(c == 'cont' for c,_ in calls), running)
                self.assertEqual(receipt['observed'], debugger_error is None)
            return receipt

    def test_reads_the_same_guest_and_resumes_after_debugger_timeout(self):
        self.run_case(True)
        receipt = self.run_case(True, subprocess.TimeoutExpired(['gdb'], 20))
        self.assertIn('TimeoutExpired', receipt['error'])

    def test_does_not_resume_an_already_paused_or_unavailable_guest(self):
        self.run_case(False)
        self.run_case(False, monitor_error=True)

    def test_controller_observes_before_guest_exit_and_keeps_the_original_error(self):
        from contextlib import contextmanager
        from eval import job
        events = []
        @contextmanager
        def launch(*args, **kwargs):
            events.append('guest entered')
            try:
                yield object()
            finally:
                events.append('guest exited')
        def observer(*args):
            events.append('observed same guest')
            raise OSError('observer unavailable')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'inputs.json').write_text(json.dumps(dict(suite='boot', boundary='fixture',
                mode='native-request', observe_owner=True, gpu=True, role_memory_mib=32768,
                build=dict(kernel='/canonical/build/arch/x86/boot/bzImage', disk='/sole/image.raw'))))
            with patch.object(job, 'BASE', root), \
                 patch.object(job, 'record', return_value=dict(pass_=False)), \
                 patch('signal.signal'), \
                 patch('eval.guest.launch', launch), \
                 patch('eval.boot.run', side_effect=ValueError('original boot refusal')), \
                 patch('eval.observe_failure.observe', side_effect=observer), \
                 patch.object(job.subprocess, 'run', return_value=subprocess.CompletedProcess(['nm'], 0)):
                self.assertEqual(job._run(root), 1)
            receipt = json.loads((root/'done.json').read_text())
            self.assertEqual(receipt['error'], "ValueError('original boot refusal')")
            self.assertIn('observer unavailable', receipt['boot_failure_observation']['error'])
        self.assertEqual(events, ['guest entered', 'observed same guest', 'guest exited'])
