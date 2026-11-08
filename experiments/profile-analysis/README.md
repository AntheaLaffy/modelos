# Retained GPU capture analysis

These postprocessors consume recorded traces and counter output; they do not launch a guest or establish serving latency. `path-analyze.py` clips Kineto observations to client windows, `trace.py` reports interval unions, and `ncu.py` summarizes observed device counters. Missing GPU observations are reported as unavailable, never as measured zero work or a failed serving run.

Use `./modelos perf --compare` for current paired serving measurements. Both ModelOS GPU producers publish `serve/platform/profile.h` counters, interpreted once by `serve/eval/counters.py`; overlapping intervals remain overlapping. These external capture tools stay here for questions requiring deeper kernel evidence. Historical reports retain their original paths and commands; Git retains those source revisions.
