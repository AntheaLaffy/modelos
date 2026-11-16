# SPDX-License-Identifier: MIT
"""Read-only BSP progress samples for a pending functional model response.

OwnerProgress samples the existing QMP monitor before and during SSE.
The job keeps registers, stack words and serial positions for offline lookup
against its actual ELF. It changes no guest memory, breakpoint, scheduler,
request or pass condition. These diagnostic samples do not qualify timings.
"""
import re
import threading
import time
from eval.result import save


class OwnerProgress:
    def __init__(self, vm, job):
        self.vm = vm
        self.path = job / 'native-request-owner.json'
        self.serial = job / 'guest/eval-boot.log'
        self.finished = threading.Event()
        self.wake = threading.Event()
        self.last_event_ns = None
        self.thread = None
        self.samples = []

    def start(self):
        self.thread = threading.Thread(target=self._observe, daemon=True)
        self.thread.start()
        return self

    def event(self):
        first = self.last_event_ns is None
        self.last_event_ns = time.monotonic_ns()
        if first:
            self.wake.set()

    def close(self):
        self.finished.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join()
        self._save()

    def _save(self):
        save(self.path, dict(
            boundary='Read-only host QMP BSP registers/stack before and during SSE; sampled execution is diagnostic, not a performance measurement or pass condition',
            samples=self.samples))

    def _observe(self):
        while not self.finished.is_set():
            sample = dict(started_monotonic_ns=time.monotonic_ns(),
                          phase='headers' if self.last_event_ns is None else 'stream',
                          last_event_monotonic_ns=self.last_event_ns)
            try:
                self.vm.qmp('human-monitor-command', {'command-line': 'cpu 0'})
                registers = self.vm.qmp('human-monitor-command', {'command-line': 'info registers'})
                sample['registers'] = registers
                rsp = re.search(r'\bRSP=([0-9a-fA-F]+)', registers)
                if rsp is not None:
                    sample['stack'] = self.vm.qmp('human-monitor-command',
                        {'command-line': 'x /64gx 0x' + rsp.group(1)})
                sample['serial_bytes'] = self.serial.stat().st_size
            except Exception as error:
                sample['error'] = repr(error)
            sample['ended_monotonic_ns'] = time.monotonic_ns()
            self.samples.append(sample)
            try:
                self._save()
            except Exception:
                # Observation failure never changes functional completion.
                return
            # The first event wakes a pending cold-start sample. During the
            # stream read registers/stack at 20ms intervals, enough to observe
            # the recorded 265ms pause. This controls only host sampling; it
            # never changes request settings, guest work or completion.
            self.wake.wait(1 if self.last_event_ns is None else .02)
            self.wake.clear()
