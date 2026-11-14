"""Step replay: read a recorded Flash job's events and predict its times.

`docs/design.md` line 71. This is the null GPU: no device, no kernel, only the
cost table fitted from the recording. A policy change is ranked by replaying it
in CPU minutes before it costs a GPU run.
"""

from serve.replay import cost, events, replay

__all__ = ("cost", "events", "replay")