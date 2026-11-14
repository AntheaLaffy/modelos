#!/usr/bin/env bash
# Temporary citation guard: only the coordinator may repair docs/design.md.
printf '%s\n' 'Historical harness removed; use ./modelos test unit|cpu|gpu|perf.' >&2
exit 2
