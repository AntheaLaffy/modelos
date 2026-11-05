# Storage and harness failure

Owner: test/infrastructure. Preserve this ENOSPC attempt; prevent result
collection from aborting on an empty suite JSON, reserve collection headroom,
and rerun all from a new clean snapshot. Product owners receive no false
regression verdict from an unexecuted integration guest.
