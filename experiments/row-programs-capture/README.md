# Row-Program capture

One capture of Strata on the Flash 128/128 prompt that records the first solo
window of every row count (1 to 8) and the first draft-head prompt pass and
draft round of every row count, so min_p window sizing can run row-exact
Programs. `run.sh OUT` builds the recorder, runs the capture guest, and turns
the recording into a Program family with the existing `tools/offload` chain
(`capture_state`, `capture_program`, `capture_frames`, `capture_banks`,
`link_programs`, `program_family`).

- `guest.py` is `serve/core/strata-guest.py` as of 766d6f92^, with the bench
  next to it, the prompt-ID and recorder options, and the retired health
  helper replaced by an error.
- `bench.py` is the bench of capture run 20261105T065958Z, with a matrix
  request on given input IDs and output length.
- `recorder.py` adds the `rows` selector to that run's recorder source.

Delete this directory once the family's Flash result is recorded.
