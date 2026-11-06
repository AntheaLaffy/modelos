# Retired system-owned test and launch paths

These preserve the original bytes of the ModelOS lane-specific runners,
private kernel builders and old bootstrap/service entry points. They are
historical evidence, not supported commands and not parallel implementations.
The only entry is `./modelos build` and `./modelos test unit|cpu|gpu|perf`.

Migration acceptance is recorded in `docs/handoff/tests.md`: fresh-image r4
passed direct text/ID streams, compiled load, real 5% netem loss, model-object
moves, core roles, high RAM, idle/NMI and six malformed/absent Image cases.
GPU short gates and the retained owner capability checks use the same oracle
and launcher. Unaccepted B24/B48/prefix scenarios remain explicitly not_run.
M5 component/offload witness sources retain their historical boundary; archiving
them does not qualify full-model offload on this image.

Full-path/bare-name consumers and queued manifests were checked with
`tools/harness_inventory.py`, and processes were checked before each move.
Apparent external consumers were historical callers moved with this set or
basename matches (for example capture.py and linux-disk.py); stock Linux
SGLang/vLLM/TensorRT-LLM/Strata baseline harnesses were not moved or retuned.
Hardware capture parsers, production math and the active build libraries stay.
Old source references in immutable receipts remain old provenance; use the
archived source or its original Git commit to inspect them, not a new profile.
