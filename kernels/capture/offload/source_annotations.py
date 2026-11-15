#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Declare the original Prefill mapped grouping table's host/device writers.

This edits only host metadata in the existing annotated source tree. Kernel
payloads, launch arguments and the recorder's strict coverage check stay owned
by their original producers.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.source_layout import annotation, header

def function_span(text, signature):
    start = text.index(signature)
    body = text.index('{', start)
    depth, end = 1, body + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return start, end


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

GATHER = "        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);"
GATHER_WRITTEN = """        const bool gathered = ss.ple.table->gather_batch(
            m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
        if (gathered && modelos_strata_host_written)
            modelos_strata_host_written(m.ple_emb_host[buf], (size_t) T * N * sizeof(float));
        return gathered;"""

def prefill_ple_writes(text):
    """Publish only the successfully gathered rows, after the actual CPU writer."""
    if text.count(GATHER_WRITTEN) == 1 and GATHER not in text:
        return text
    if text.count(GATHER) != 1 or "const bool gathered = ss.ple.table" in text:
        raise ValueError("Prefill PLE gather publication is missing or ambiguous")
    return text.replace(GATHER, GATHER_WRITTEN, 1)

def qsa_state_layout(text):
    """Observe successful host state construction, after its initialization fence."""
    signature = "uint64_t qsa_state_init("
    start, end = function_span(text, signature)
    body = text[start:end]
    anchor = "    cudaDeviceSynchronize();\n    return c.used;"
    replacement = "    cudaDeviceSynchronize();\n" + annotation() + "    return c.used;"
    if replacement in body:
        return text
    if body.count(anchor) != 1 or "modelos_strata_q8_layout" in body:
        raise ValueError("QSA state initialization fence is missing or ambiguous")
    text = text[:start] + body.replace(anchor, replacement) + text[end:]
    include = '#include "modelos-source-state.h"\n'
    if include not in text:
        text = include + text
    return text

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing annotated Strata source directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    path = args.source / "src/prefill/prefill.cpp"
    before = path.read_text()
    after = prefill_ple_writes(prefill_host_roles(before))
    layer = args.source / "src/core/layer.cpp"
    old_layer = layer.read_text()
    new_layer = qsa_state_layout(old_layer)
    if not args.dry_run:
        if after != before:
            path.write_text(after)
        if new_layer != old_layer:
            layer.write_text(new_layer)
        include = args.source / "include/modelos-source-state.h"
        if not include.exists() or include.read_text() != header():
            include.write_text(header())
    print("Original host write/state annotations: " + ("already present" if before == after and old_layer == new_layer else
          "ready" if args.dry_run else "applied"))

if __name__ == "__main__":
    main()
