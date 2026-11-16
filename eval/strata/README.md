# Strata

The unchanged upstream engine as the measurement side: its HTTP baseline, its
token reference, and the capture of what one real request produces.

## What it is

`bench.py` runs the packaged engine's HTTP baseline or an untimed token
reference, and meters one request. `oracle.py` produces the reference output a
guest result is compared against; `job.py` imports its `execute` and `freeze`.
`capture.py` and `cpu_capture.py` record a larger Flash context, on the
existing GPU queue/launcher and on the CPU plan respectively. `observe.py`
counts the Expert files a run actually reads. `http_client.py` is the one
client every consumer above shares (`lifecycle.py` imports its `upstream`).

Nothing here reimplements the engine: the baseline is the packaged binary as
built, and the reference is its own output.

## Public interface

`bench.main` (the baseline entry the eval framework launches),
`oracle.{freeze, execute}`, `capture.{freeze, execute}`,
`cpu_capture.plan`, `http_client.observe`, and `http_client.upstream` (SGLang's
serving module re-exported, which `lifecycle.py` imports).

## Depends on

`eval.artifacts`, `eval.guest` and `eval.result` (the artifact, launcher and
result records), and the packaged engine image. `eval.job` and
`eval.lifecycle` import this module, not the reverse. Knows no
ModelOS runtime type.

## Test

Reached through `./modelos bench` and the baseline jobs it runs; a unit test
here would only test the packaged engine, so the job's own recorded output is
the check. `eval/strata/__pycache__` is build litter, not content.