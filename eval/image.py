# SPDX-License-Identifier: MIT
"""The whole OS image as one Unit of the change controller.

The update receipt stays pending until the trial is kept. A candidate that
crashes during evaluation is paused and leaves the undo point in place.
"""
from contextlib import contextmanager
import json
from pathlib import Path

from eval import checkpoint, replace


class Image:
    requires, actions, replaces_guest = (), ('replace',), True

    def __init__(self, device, timeout=60):
        self.device, self.timeout = Path(device).absolute(), timeout
        self.path = self.device.with_suffix('.json')
        self.report = {}

    @contextmanager
    def _open(self, undo=None):
        """Take the mailbox lock for one step, so eval.replace works between them."""
        if undo and undo['device'] != str(self.device):
            raise ValueError('undo record belongs to a different guest')
        with replace.channel(self.device) as buf:
            current = json.loads(self.path.read_text())
            with checkpoint.monitor(current['monitor'], self.device, self.timeout) as call:
                yield checkpoint.Recovery(call, self.path, buf, self.timeout), current

    @staticmethod
    def _pending(current, undo):
        """Whether the update receipt still holds the undo point of this trial."""
        return current.get('undo', {}).get('previous') == undo['previous']

    @staticmethod
    def _original(current, undo):
        """The update never began or is already undone. Only the log offset may move."""
        return dict(current, log_start=0) == dict(undo['previous'], log_start=0)

    def prepare(self, action, payload):
        if action not in self.actions or set(payload) != {'candidate'}:
            raise ValueError('expected one candidate commit')
        with self._open() as (point, current):
            if 'undo' in current:
                raise RuntimeError('commit or roll back the previous image first')
            if not point.serves(current['generation']):
                raise RuntimeError('guest is not serving the receipt generation')
            restart = bool(current.get('refusal') or checkpoint.blocked(point.call))
            if restart and current['generation']:
                raise ValueError('undo needs a restart, which returns to the installed cold image '
                                 'and not to the running one')
            _, _, reuse = replace.load(current, payload['candidate'])
        self.report = dict(recovery='restart' if restart else 'checkpoint')
        return dict(device=str(self.device), previous=current, resets=restart,
                    accepted=dict(running=payload['candidate'], generation=current['generation'] + 1,
                                  reuse_weights=reuse))

    def apply(self, action, payload, undo):
        with self._open(undo) as (point, current):
            if current != undo['previous']:
                raise RuntimeError('another update changed the receipt')
            image, reuse, _ = replace.load(current, payload['candidate'])
            self.report.update(replace.enter(point, point.begin(current), image, reuse, payload['candidate']))

    def keep(self, action, undo):
        with self._open(undo) as (point, current):
            if not self._pending(current, undo):
                raise RuntimeError('another update changed the receipt')
            point.accept(current, **undo['accepted'])

    def undo(self, action, undo):
        with self._open(undo) as (point, current):
            if self._pending(current, undo):
                self.report['undone_by'] = point.finish(current, True)
            elif self._original(current, undo):
                self.report['undone_by'] = 'nothing pending'
            else:
                raise RuntimeError('another update changed the receipt')

    def restored(self, action, undo):
        with self._open(undo) as (point, current):
            return self._original(current, undo) and point.serves(current['generation'])

    def release(self, action, undo):
        """Give up the undo point. May be repeated."""
        with self._open(undo) as (point, current):
            if self._pending(current, undo):
                point.finish(current, False)
            elif 'undo' in current or any(current[k] != v for k, v in undo['accepted'].items()):
                raise RuntimeError('another update changed the receipt')
