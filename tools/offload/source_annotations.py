#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Declare the original Prefill mapped grouping table's host/device writers.

This edits only host metadata in the existing annotated source tree. Kernel
payloads, launch arguments and the recorder's strict coverage check stay owned
by their original producers.
"""
import argparse
from pathlib import Path

ANCHOR = "                m.grp_tk = T * K;\n"
ROLES = """                // ModelOS: mapped ids are device output; the remaining tables are CPU input.
                if (modelos_strata_host_role) {
                    modelos_strata_host_role(m.grp_host, m.grp_tk * sizeof(int32_t),
                                             2, "prefill:group_ids");
                    modelos_strata_host_role(m.grp_host + m.grp_tk,
                                             (m.grp_n - m.grp_tk) * sizeof(int32_t),
                                             1, "prefill:group_inputs");
                }
"""

def prefill_host_roles(text):
    """Annotate the successful mapped allocation once, or reject source drift."""
    if text.count(ANCHOR) != 1:
        raise ValueError("Prefill mapped grouping allocation is missing or ambiguous")
    expected = ANCHOR + ROLES
    if "prefill:group_ids" in text or "prefill:group_inputs" in text:
        if text.count(expected) != 1:
            raise ValueError("Prefill grouping roles differ from this source annotation")
        return text
    return text.replace(ANCHOR, expected, 1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing annotated Strata source directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = args.source / "src/prefill/prefill.cpp"
    before = path.read_text()
    after = prefill_host_roles(before)
    if not args.dry_run and after != before:
        path.write_text(after)
    print("Prefill mapped grouping roles: " + ("already present" if before == after else
          "ready" if args.dry_run else "applied"))

if __name__ == "__main__":
    main()
