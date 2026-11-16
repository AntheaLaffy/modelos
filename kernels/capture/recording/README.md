# Recording readers

These host tools read original module, graph, launch and allocation recordings.
They do not execute model Steps or provide GPU arithmetic.

`entry_identity.fingerprint(path, name)` returns original normalized section
bytes, relocation referents and supported metadata for direct comparison. No
input, output or report digest is computed. The entry library consumes this
representation; the inventory reader supplies ELF sections and parameter ABI.

Run the selected `tests.test_entry_identity` metadata cases and the retained
original-module case. These are CPU serializer checks, not GPU qualification.

`worker_reference.py` records original-worker reference responses and
`reference_probe.py` reads the worker's Image layout. Their names describe
functions; original engine/module provenance inside records stays unchanged.
